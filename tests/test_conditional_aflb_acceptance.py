"""Synthetic CPU-only acceptance tests: no user training, images or GPU."""
import copy
import json
from pathlib import Path

import pytest
import torch

from net.model_original import AdaIR as Original
from experiments.conditional_aflb.model import AdaIR
from experiments.conditional_aflb import run,runtime,transfer,accept_preparation as accepted

KW=dict(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture
def fitted(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    torch.manual_seed(7)
    source=Original(**KW)
    with torch.no_grad():
        for name in ('fre1','fre2','fre3'):
            getattr(source,name).para1.fill_(.05);getattr(source,name).para2.fill_(.02)
    source_path=tmp_path/'original.ckpt'
    torch.save(dict(state_dict={'net.'+k:v for k,v in source.state_dict().items()}),source_path)
    root=tmp_path/'Train';root.mkdir()
    args=run.parser().parse_args(['--train-root',str(root),'--init-backbone',str(source_path),
        '--validation-fraction','.1','--max-width','8','--batch-size','2','--accumulate','4',
        '--epochs','20','--schedule','constant','--warmup-epochs','0','--lr','2e-5',
        '--backbone-lr','2e-6','--new-module-lr','2e-5','--fit-steps','1024','--fit-lr','2e-4'])
    cfg=runtime.configuration(args,'unconditioned',{},'synthetic-split',3072)
    student=AdaIR(arm='unconditioned',max_width=8,**KW)
    transfer.copy_backbone(student,source.state_dict());transfer.copy_interfaces(student,source.state_dict())
    transfer.zero_condition_heads(student)
    modules=transfer.module_state(student);recipe=transfer.shared_recipe(cfg)
    best=dict(step=1024,tasks=dict(deblur=dict(psnr=29.35,count=2),derain=dict(psnr=37.93,count=2)),
              delta_psnr=dict(deblur=-.65,derain=-.07),worst_delta=-.65)
    report=dict(recipe_sha256=runtime.digest(recipe),passed=False,selected_step=1024,best=best,
        source=dict(deblur=dict(psnr=30.,count=2),derain=dict(psnr=38.,count=2)),history=[best])
    directory=tmp_path/'failed-preparation'
    runtime.atomic_json(directory/'configuration.json',recipe);runtime.atomic_json(directory/'report.json',report)
    runtime.atomic_checkpoint(directory/'fit-last.ckpt',dict(recipe_sha256=runtime.digest(recipe),
        step=1024,best=best,best_state=modules,modules_state=modules))
    monkeypatch.setattr(accepted,'AdaIR',lambda **kw:AdaIR(**kw,**KW))
    return dict(args=args,cfg=cfg,source=source,directory=directory,modules=modules,output=tmp_path/'accepted.ckpt')


def test_explicit_acceptance_preserves_failed_report_and_checkpoint(fitted):
    f=fitted;before=(f['directory']/'report.json').read_bytes()
    sha=runtime.file_digest(f['directory']/'fit-last.ckpt')
    with pytest.raises(ValueError,match='accept-regression'):
        accepted.export(f['directory'],f['output'],1024,'test')
    with pytest.raises(RuntimeError,match='step differs'):
        accepted.export(f['directory'],f['output'],768,'test',True)
    assert not f['output'].exists()
    accepted.export(f['directory'],f['output'],1024,'Explicit synthetic test approval',True)
    payload=accepted.read_artifact(f['output'])
    assert payload['acceptance']['threshold_passed'] is False
    assert payload['acceptance']['accepted_with_regression'] is True
    assert payload['original_report']['passed'] is False
    assert (f['directory']/'report.json').read_bytes()==before
    assert runtime.file_digest(f['directory']/'fit-last.ckpt')==sha
    for key,value in f['modules'].items():assert torch.equal(value,payload['modules_state'][key])
    with pytest.raises(FileExistsError):accepted.export(f['directory'],f['output'],1024,'test',True)


def test_accepted_B_E_initialization_never_refits_and_shares_exact_function(fitted,monkeypatch,tmp_path):
    f=fitted;accepted.export(f['directory'],f['output'],1024,'test approval',True)
    f['args'].accepted_preparation=f['output']
    monkeypatch.setattr(transfer,'prepare',lambda *a,**k:pytest.fail('Accepted fit was re-fitted'))
    nets=[]
    for arm in ('unconditioned','joint'):
        cfg=runtime.configuration(f['args'],arm,{},'synthetic-split',3072)
        net=AdaIR(arm=arm,max_width=8,**KW)
        transfer.initialize(net,cfg,[],[],tmp_path/'fresh'/'preparation',torch.device('cpu'))
        assert all(p.requires_grad for name,p in net.named_parameters() if not transfer.is_replacement_key(name))
        assert net.fre1.skip_scale.requires_grad and net.fre1.residual_scale.requires_grad
        for key,value in f['modules'].items():assert torch.equal(value,net.state_dict()[key])
        nets.append(net.eval())
    x=torch.rand(1,3,32,32)
    with torch.inference_mode():torch.testing.assert_close(nets[0](x),nets[1](x),rtol=0,atol=0)
    report=json.loads((tmp_path/'fresh'/'preparation'/'report.json').read_text())
    assert report['passed'] is False and report['accepted_with_regression'] is True
    assert report['acceptance']['selected_step']==1024


def test_acceptance_rejects_changed_recipe_nonfinite_weights_and_nonzero_heads(fitted):
    f=fitted;accepted.export(f['directory'],f['output'],1024,'test approval',True)
    f['args'].accepted_preparation=f['output'];f['args'].batch_size=4
    with pytest.raises(RuntimeError,match='recipe differs'):
        runtime.configuration(f['args'],'joint',{},'synthetic-split',3072)
    state=copy.deepcopy(f['modules']);key=next(iter(state));state[key].fill_(float('nan'))
    with pytest.raises(RuntimeError,match='Nonfinite'):accepted.validate_modules(state,f['cfg'])
    state=copy.deepcopy(f['modules']);state['fre1.spatial.condition_qk.weight'].fill_(.1)
    with pytest.raises(RuntimeError,match='heads must remain zero'):accepted.validate_modules(state,f['cfg'])
    sha=runtime.file_digest(f['output']);f['output'].write_bytes(b'changed artifact')
    with pytest.raises(RuntimeError,match='content changed'):accepted.read_artifact(f['output'],sha)


def test_accepted_dry_run_metadata_does_not_build_model_and_requires_training_switch(fitted,monkeypatch):
    f=fitted;accepted.export(f['directory'],f['output'],1024,'test approval',True)
    f['args'].accepted_preparation=f['output']
    monkeypatch.setattr(accepted,'AdaIR',lambda **kw:pytest.fail('Metadata/dry-run built a model'))
    cfg=runtime.configuration(f['args'],'joint',{},'synthetic-split',3072)
    runtime.check_configuration(cfg)
    assert cfg['accepted_preparation']['selected_fit_step']==1024
    assert cfg['accepted_preparation']['threshold_passed'] is False
    f['args'].prepare_only=True
    with pytest.raises(ValueError,match='train-after-prepare'):run.validate_args(f['args'])
