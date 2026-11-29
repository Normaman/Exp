import csv
from pathlib import Path

import pytest
import torch

from experiments import evaluate_cross_scale_snapshots as runner


def setup_snapshots(tmp_path,monkeypatch,last_epoch=40):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'source_digest',lambda:'code')
    args=runner.parser().parse_args([])
    run_name=f'{args.tag}-cross-40-seed20261013'
    directory=tmp_path/'experiment_checkpoints'/run_name
    directory.mkdir(parents=True)
    cfg=dict(source_sha256='code',arm='cross',run_name=run_name,epochs=40)
    def save(name,epoch):
        torch.save(dict(epoch=epoch-1,global_step=epoch*384,
            context_spatial_optimizer_steps=dict(attempted=epoch*384,successful=epoch*384),
            hyper_parameters=dict(cross_scale_encoder_version=1,study_configuration=cfg,
                                  model_variant=runner.VARIANTS['cross'])),directory/name)
    save('best-balanced-017-0.1320.ckpt',18);save('last.ckpt',last_epoch)
    return args,directory


def test_reads_header_epochs_and_keeps_best_last_outputs_separate(tmp_path,monkeypatch):
    args,directory=setup_snapshots(tmp_path,monkeypatch)
    before={p:p.read_bytes() for p in directory.iterdir()}
    snapshots=runner.select_snapshots(args)
    assert [(r['role'],r['epoch']) for r in snapshots]==[('best',18),('last',40)]
    commands=[runner.command(args,r,tmp_path/'output') for r in snapshots]
    names=[c[c.index('--result-name')+1] for c in commands]
    assert names==['cross-best-epoch018-full','cross-last-epoch040-full']
    for cmd in commands:
        assert '--save-images' in cmd and '--resume-evaluation' in cmd
        assert cmd[cmd.index('--max-images')+1]=='0'
        assert cmd[cmd.index('--seed')+1]=='0'
        assert cmd[cmd.index('--tile-tasks')+1]=='deblur'
        assert cmd[cmd.index('--tasks')+1:cmd.index('--seed')]==list(runner.TASKS)
        assert '--amp' not in cmd
    assert all(path.read_bytes()==content for path,content in before.items())


def test_incomplete_last_is_rejected_or_explicitly_named_latest(tmp_path,monkeypatch):
    args,_=setup_snapshots(tmp_path,monkeypatch,last_epoch=39)
    with pytest.raises(ValueError,match='39/40'):runner.select_snapshots(args)
    args.which=['best']
    assert len(runner.select_snapshots(args))==1
    args.which=['last'];args.allow_incomplete_last=True
    last=runner.select_snapshots(args)[0]
    assert last['label']=='latest' and last['epoch']==39


def test_ambiguous_best_and_changed_source_rejected(tmp_path,monkeypatch):
    args,directory=setup_snapshots(tmp_path,monkeypatch)
    other=directory/'best-balanced-018-0.14.ckpt'
    other.write_bytes((directory/'best-balanced-017-0.1320.ckpt').read_bytes())
    with pytest.raises(ValueError,match='唯一'):runner.select_snapshots(args)
    other.unlink();monkeypatch.setattr(runner,'source_digest',lambda:'changed')
    with pytest.raises(ValueError,match='源码'):runner.select_snapshots(args)


def test_report_lists_both_snapshots_and_last_minus_best(tmp_path,monkeypatch):
    args,_=setup_snapshots(tmp_path,monkeypatch)
    records=runner.select_snapshots(args)
    output=tmp_path/'results'
    for record,psnr,ssim in zip(records,(38.1,38.2),(.981,.982)):
        cmd=runner.command(args,record,output)
        path=output/runner.VARIANTS['cross']/cmd[cmd.index('--result-name')+1]/'summary_metrics.csv'
        path.parent.mkdir(parents=True)
        with path.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['dataset','num_images','psnr','ssim'])
            writer.writeheader();writer.writerow(dict(dataset='derain_rain100l',num_images=100,psnr=psnr,ssim=ssim))
    runner.report(args,records,output)
    rows=list(csv.DictReader((output/'cross-best-last-full-comparison.csv').open()))
    assert rows[0]['best_epoch']=='18' and rows[0]['last_epoch']=='40'
    assert float(rows[0]['delta_psnr'])==pytest.approx(.1)
    assert float(rows[0]['delta_ssim'])==pytest.approx(.001)


def test_dry_run_never_launches_gpu_or_writes(tmp_path,monkeypatch):
    setup_snapshots(tmp_path,monkeypatch)
    monkeypatch.setattr('sys.argv',['runner','--dry-run'])
    monkeypatch.setattr(runner,'ensure_gpu_idle',lambda:pytest.fail('Dry run must not touch GPU'))
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**kw:pytest.fail('Dry run must not start subprocess'))
    runner.main()
    assert not (tmp_path/'experiment_results').exists()
