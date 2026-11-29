"""Only synthetic snapshots/configs; no real fitting is invoked."""
import copy
import json
import sys
from pathlib import Path
import pytest
import torch
from experiments import extend_structure_frequency_fitting as extension
from experiments.structure_frequency_chain.model import ARMS, PREFIX
from experiments.structure_frequency_chain.runtime import preparation_fingerprint
from utils.evaluation_progress import atomic_json, protocol_digest, file_digest


def previous(tmp_path):
    root=tmp_path/'old'
    return dict(version=1,arm='encoder',model_variant='cart_ablation_'+PREFIX+'encoder',seed=19,
        source_checkpoint='frozen-source.ckpt',source_checkpoint_sha256='frozen-source',source_epoch=91,
        source_sha256='frozen-code',training_data_sha256='frozen-data',patch_size=192,batch_size=2,
        samples_per_epoch=3072,prepare_max_steps=1024,prepare_check_every=128,prepare_per_task=4,
        prepare_lr=1e-4,init_tolerance=.15,epochs=20,lr=1e-5,backbone_lr=5e-6,new_module_lr=5e-5,
        replacement_lr=5e-5,precision='bf16-mixed',num_workers=2,
        run_name='old-encoder-20-seed19',report_directory=str(root/'encoder'),preparation_directory=str(root/'preparation'))


def snapshot(cfg):
    p=torch.nn.Parameter(torch.ones(2))
    optimizer=torch.optim.AdamW([p],lr=cfg['prepare_lr'])
    p.sum().backward();optimizer.step()
    markers={'_structure_frequency_version':torch.tensor(1),'_structure_frequency_arm':torch.tensor(2),'test.weight':torch.randn(2)}
    saved=dict(preparation_fingerprint=preparation_fingerprint(cfg),step=1024,selected_step=896,
        state_dict=markers,best_state=copy.deepcopy(markers),optimizer=optimizer.state_dict(),
        best={a:dict(passed=False,task_delta_psnr={'dehaze':-1.}) for a in ARMS})
    report=dict(preparation_fingerprint=preparation_fingerprint(cfg),updates_executed=1024,selected_step=896,passed=False)
    return saved,report


def test_cap_extension_keeps_all_settings_and_shared_preparation(tmp_path):
    old=previous(tmp_path)
    jobs=extension.configurations(old,'synthetic-extended',4096)
    assert [c['arm'] for c in jobs]==list(ARMS)
    assert len({preparation_fingerprint(c) for c in jobs})==1
    allowed={'arm','model_variant','prepare_max_steps','run_name','report_directory','preparation_directory','study_fingerprint'}
    for cfg in jobs:
        assert all(cfg[k]==v for k,v in old.items() if k not in allowed)
        assert cfg['study_fingerprint']==protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})
    with pytest.raises(ValueError):extension.configurations(old,'synthetic-extended',1024)
    with pytest.raises(ValueError):extension.configurations(old,'../escape',4096)


def test_reject_wrong_step_recipe_optimizer_or_already_passed(tmp_path):
    cfg=previous(tmp_path);saved,report=snapshot(cfg)
    assert extension.validate_snapshot(cfg,saved,report)==1024
    for field,value in [('step',1000),('selected_step',2000),('preparation_fingerprint','changed')]:
        bad=copy.deepcopy(saved);bad[field]=value
        with pytest.raises(RuntimeError):extension.validate_snapshot(cfg,bad,report)
    bad=copy.deepcopy(saved);bad['optimizer']['param_groups'][0]['lr']=1e-3
    with pytest.raises(RuntimeError,match='LR differs'):extension.validate_snapshot(cfg,bad,report)
    with pytest.raises(RuntimeError,match='already passed'):extension.validate_snapshot(cfg,saved,{**report,'passed':True})


def test_dry_run_no_writes_then_setup_preserves_weights_moments_and_old_files(tmp_path,monkeypatch):
    cfg=previous(tmp_path);cfg['study_fingerprint']=protocol_digest(cfg)
    old_root=Path(cfg['preparation_directory']);old_root.mkdir(parents=True)
    (old_root/'preparation.lock').touch()
    saved,report=snapshot(cfg)
    torch.save(saved,old_root/'fit-last.pt');atomic_json(old_root/'report.json',report)
    config=tmp_path/'configuration.json';atomic_json(config,cfg)
    original_hashes={p:file_digest(p) for p in (config,old_root/'fit-last.pt',old_root/'report.json')}
    monkeypatch.setattr(extension.runtime,'ROOT',tmp_path)
    monkeypatch.setattr(extension.runtime,'check',lambda *a,**kw:None)
    monkeypatch.setattr(extension,'ensure_gpu_idle',lambda:None)
    argv=['extend','--from-config',str(config),'--tag','extension','--max-steps','4096']
    destination=tmp_path/'experiment_results/structure_frequency_chain/extension'
    monkeypatch.setattr(sys,'argv',[*argv,'--dry-run']);extension.main()
    assert not destination.exists()
    monkeypatch.setattr(sys,'argv',[*argv,'--setup-only']);extension.main()
    new=torch.load(destination/'preparation/fit-last.pt',weights_only=False)
    assert new['step']==1024 and new['selected_step']==896
    for key in ('state_dict','best_state'):
        assert all(torch.equal(v,new[key][k]) for k,v in saved[key].items())
    assert new['optimizer']['param_groups']==saved['optimizer']['param_groups']
    for pid,state in saved['optimizer']['state'].items():
        assert all(torch.equal(v,new['optimizer']['state'][pid][k]) for k,v in state.items())
    assert all(file_digest(p)==h for p,h in original_hashes.items())
    assert len(list(destination.glob('*/configuration.json')))==3
    # Re-running setup must never overwrite a more advanced continuation.
    new['step']=1536
    torch.save(new,destination/'preparation/fit-last.pt')
    extension.main()
    assert torch.load(destination/'preparation/fit-last.pt',weights_only=False)['step']==1536
    assert json.loads((destination/'fitting-extension.json').read_text())['additional_max_steps']==3072
