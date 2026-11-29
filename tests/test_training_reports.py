import csv
import json

import pytest

from experiments import training_reports as reports


def series(start=13, end=27, slope=.01):
    return {e: {t: slope*(e-start) for t in reports.TASKS} for e in range(start, end+1)}


def test_windows_use_completed_five_epochs_no_partial_or_cross_phase():
    values = series(end=22)
    first = reports.window_report(values, 17)
    assert first['previous_mean'] is None
    second = reports.window_report(values, 22)
    assert second['recent_range'] == [18,22]
    assert second['previous_range'] == [13,17]
    assert second['mean_changes']['derain'] == pytest.approx(.05)
    assert '建议保持' in second['assessment']
    assert reports.window_report(values, 27) is None
    del values[16]
    assert reports.window_report(values, 17) is None


def test_plateau_is_advisory_and_large_regressions_are_early():
    values = series(end=22, slope=0.)
    result = reports.window_report(values, 22)
    assert '不自动' in result['assessment'] and '最近10轮' in result['assessment']
    for epoch in (18,19,20):
        values[epoch]['derain'] = -.3
    alarms = reports.anomalies(values, [])
    assert any(e['key'] == 'regression-20-derain' for e in alarms)
    assert not any(e['key'] == 'regression-19-derain' for e in alarms)


def test_inherited_lowlight_deficit_is_not_new_divergence():
    values = series(end=22, slope=0.)
    for row in values.values():
        row['enhance'] = -.7
    assert reports.anomalies(values, []) == []


def test_nonfinite_and_epoch_loss_spikes():
    raw = [dict(_epoch=13, step='10', train_loss_step='nan')]
    assert reports.anomalies({}, raw)[0]['kind'] == 'alert'
    raw = [dict(_epoch=i+13, train_loss_epoch=str(x)) for i,x in enumerate([.01,.01,.01,.03,.04])]
    assert reports.anomalies({}, raw)[0]['key'] == 'loss-spike-17'


def test_report_is_idempotent_and_handles_partial_csv(tmp_path, capsys):
    folder = tmp_path/'experiment_logs/run/version_0'
    folder.mkdir(parents=True)
    path = folder/'metrics.csv'
    fields = ['epoch'] + [reports.PREFIX+t for t in reports.TASKS]
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in range(13,18):
            writer.writerow(dict(epoch=e-1, **{reports.PREFIX+t:.01*e for t in reports.TASKS}))
        f.write('17,')
    reporter = reports.Reporter(tmp_path/'reports', ('run',), tmp_path)
    assert reporter.poll() == 17
    assert '每5轮报告' in capsys.readouterr().out
    reporter.poll()
    assert capsys.readouterr().out == ''
    event = json.loads((tmp_path/'reports/window-17.json').read_text())
    assert event['previous_mean'] is None
    assert len(list((tmp_path/'reports').glob('window-*.json'))) == 1


def test_haze_regression_prevents_unqualified_continue():
    values = series(end=22)
    for e in range(18,23):
        values[e]['dehaze'] = -.1
    assert '建议保持' not in reports.window_report(values,22)['assessment']
