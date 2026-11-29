"""Read-only training monitoring. Reports never change optimizers or stop jobs.

Window thresholds are descriptive heuristics, NOT significance tests. This file
is deliberately outside fingerprinted experiment packages.
"""

import argparse
import csv
import fcntl
import io
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = "sparse-attention-recovery-v1-b2-tksa-5-seed20261013"
EXTENDED = "sparse-attention-constant27-v1-seed20261013"
OUTPUT = ROOT / "experiment_results/sparse_attention_reports/constant27"
TASKS = dict(denoise="去噪平均", derain="去雨", dehaze="去雾", deblur="去模糊", enhance="低光照")
PREFIX = "val_delta_psnr_"
RULES = dict(window=5, trend_epsilon_db=.002, haze_tolerance_db=.02,
             large_regression_db=.2, regression_epochs=3,
             loss_multiple=2., loss_epochs=2)


def read_logs(paths):
    epochs, raw = {}, []
    for path in paths:
        text = path.read_text()
        # CSVLogger may be writing the last row. Never diagnose a partial row.
        text = text[:text.rfind('\n') + 1]
        for row in csv.DictReader(io.StringIO(text)):
            if not row.get('epoch'):
                continue
            try:
                epoch = int(float(row['epoch'])) + 1
            except ValueError:
                continue
            row['_epoch'] = epoch
            raw.append(row)
            if all(row.get(PREFIX + task) for task in TASKS):
                values = {task: float(row[PREFIX + task]) for task in TASKS}
                if all(math.isfinite(v) for v in values.values()):
                    epochs[epoch] = values
    return epochs, raw


def means(epochs, start, end):
    if not all(i in epochs for i in range(start, end + 1)):
        return None
    return {task: statistics.mean(epochs[i][task] for i in range(start, end + 1)) for task in TASKS}


def window_report(epochs, end, start=13):
    recent = means(epochs, end - 4, end)
    if recent is None:
        return None
    previous = means(epochs, end - 9, end - 5) if end - 9 >= start else None
    changes = {t: recent[t] - previous[t] for t in TASKS} if previous else None
    assessment = '首个5轮窗口，尚无同阶段前5轮均值；不作10轮平台判断。'
    if changes:
        eps = RULES['trend_epsilon_db']
        haze = changes['dehaze'] >= -RULES['haze_tolerance_db']
        recent_haze = [epochs[i]['dehaze'] for i in range(end - 2, end + 1)]
        haze_falling = (all(a > b for a, b in zip(recent_haze, recent_haze[1:]))
                       and recent_haze[0] - recent_haze[-1] > RULES['haze_tolerance_db'])
        if all(changes[t] > eps for t in ('denoise', 'derain', 'enhance')) and haze and not haze_falling:
            assessment = '雨噪和低光照均值继续改善，去雾未明显恶化：建议保持训练设置。'
        elif all(changes[t] <= eps for t in TASKS):
            assessment = ('最近10轮的两组5轮均值未显示明确正向改善：需要人工检查学习率、'
                          '任务权衡与优化；不认定结构无效，不自动降学习率或停训。')
        else:
            assessment = '各任务趋势不一致或变化很小：继续观察并检查任务权衡，不自动调整。'
    return dict(kind='window', key=f'window-{end}', end_epoch=end,
        recent_range=[end - 4, end], previous_range=[end - 9, end - 5] if previous else None,
        latest=epochs[end], recent_mean=recent, previous_mean=previous,
        mean_changes=changes, assessment=assessment,
        note='均为固定验证集相对官方权重的PSNR差值；第13轮包含学习率恢复预热；阈值非统计显著性判据。',
        rules=RULES)


def anomalies(epochs, raw):
    events = []
    for row in raw:
        for key, value in row.items():
            if not value or not (key.startswith(('train_loss', 'val_', 'gradient_norm'))):
                continue
            try:
                nonfinite = not math.isfinite(float(value))
            except (ValueError, TypeError):
                continue
            if nonfinite:
                events.append(dict(kind='alert', key=f"nonfinite-{row['_epoch']}-{row.get('step')}-{key}",
                    end_epoch=row['_epoch'], assessment=f'非有限数值：{key}={value}。立即检查；报告器不修改训练。'))
    for end in sorted(epochs):
        # Compare against a preceding 5-epoch reference, not the official model:
        # an inherited low-light deficit must not be mislabeled new divergence.
        reference = means(epochs, end - 7, end - 3)
        if reference and all(i in epochs for i in range(end - 2, end + 1)):
            for task in TASKS:
                if all(epochs[i][task] < reference[task] - RULES['large_regression_db']
                       for i in range(end - 2, end + 1)):
                    events.append(dict(kind='alert', key=f'regression-{end}-{task}', end_epoch=end,
                        assessment=f'{TASKS[task]}连续3轮低于此前5轮均值超过0.2 dB：请提前检查，不能等到下一次定期报告。'))
    losses = {}
    for row in raw:
        if row.get('train_loss_epoch'):
            value = float(row['train_loss_epoch'])
            if math.isfinite(value):
                losses[row['_epoch']] = value
    for end in sorted(losses):
        if all(i in losses for i in range(end - 4, end + 1)):
            ref = statistics.median(losses[i] for i in range(end - 4, end - 1))
            if ref > 0 and all(losses[i] > 2 * ref for i in (end - 1, end)):
                events.append(dict(kind='alert', key=f'loss-spike-{end}', end_epoch=end,
                    assessment='连续2轮平均训练损失超过此前3轮中位数的2倍：疑似不稳定，请检查；不据单个batch判定发散。'))
    return events


def render(event):
    header = f"\n[{'每5轮报告' if event['kind'] == 'window' else '提前警告'}] 第 {event['end_epoch']} 轮"
    if event['kind'] != 'window':
        return header + '\n' + event['assessment'] + '\n'
    lines = [header, f"最近窗口 {event['recent_range']}；前一窗口 {event['previous_range'] or '不足5轮'}",
             '任务       最新ΔPSNR    最近5轮均值    前5轮均值    均值变化']
    for task, name in TASKS.items():
        prior = f"{event['previous_mean'][task]:+.4f}" if event['previous_mean'] else '—'
        change = f"{event['mean_changes'][task]:+.4f}" if event['mean_changes'] else '—'
        lines.append(f"{name:<8} {event['latest'][task]:+.4f}       {event['recent_mean'][task]:+.4f}       {prior:<10} {change}")
    lines += [event['assessment'], event['note'], '仅汇报；不会自动停训或降学习率。']
    return '\n'.join(lines) + '\n'


class Reporter:
    def __init__(self, output=OUTPUT, run_names=(RECOVERY, EXTENDED), root=ROOT):
        self.output, self.root, self.run_names = Path(output), Path(root), run_names

    def poll(self, emit=True):
        paths = []
        for name in self.run_names:
            paths += sorted((self.root / 'experiment_logs' / name).glob('version_*/metrics.csv'),
                            key=lambda p: int(p.parent.name.split('_')[-1]))
        epochs, raw = read_logs(paths)
        events = anomalies(epochs, raw)
        if epochs:
            for end in range(17, max(epochs) + 1, 5):
                report = window_report(epochs, end)
                if report:
                    events.append(report)
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / 'report.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            log_path = self.output / 'reports.log'
            if not log_path.exists():
                log_path.write_text('自动验证报告：第17、22、27轮汇报；异常提前警告。仅建议，不自动停训或降学习率。\n')
            for event in sorted(events, key=lambda e: (e['end_epoch'], e['key'])):
                path = self.output / (event['key'] + '.json')
                if path.exists():
                    continue
                message = render(event)
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(event, ensure_ascii=False, indent=2) + '\n')
                temporary.replace(path)
                with (self.output / 'reports.log').open('a') as out:
                    out.write(message)
                if emit:
                    print(message, flush=True)
        return max(epochs, default=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--stop-at', type=int, default=17, help='Only stop this read-only watcher, never training')
    args = parser.parse_args()
    reporter = Reporter()
    reporter.output.mkdir(parents=True, exist_ok=True)
    # A separate lock for the standalone watcher; offline launcher's poll()
    # still shares the event-deduplication lock above.
    with (reporter.output / 'watcher.lock').open('a') as lock:
        if args.watch:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('已有自动报告监视器运行；没有重复启动。', flush=True)
                return
        while True:
            epoch = reporter.poll()
            if not args.watch or epoch >= args.stop_at:
                break
            time.sleep(10)


if __name__ == '__main__':
    main()
