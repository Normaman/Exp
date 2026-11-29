import copy
import torch
import pytest
from experiments.starir_local_frequency.operators import WindowDCT,oracle_step,LocalFrequencyCorrection,auxiliary_loss
from experiments.starir_local_frequency.model import StarIR
from third_party.starir_reference.official_all_in_one_model import StarIR as Official


@pytest.fixture(autouse=True)
def cpu_threads():
    n=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize('shape',[(2,3,16,20),(1,3,13,19),(1,3,3,5)])
def test_dct_overlap_round_trip(shape):
    transform=WindowDCT(8);x=torch.randn(*shape,requires_grad=True)
    z,info=transform.analysis(x);y=transform.synthesis(z,info)
    torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-6)
    y.square().mean().backward();assert torch.isfinite(x.grad).all()


def test_oracle_step_and_zero_energy():
    z=torch.zeros(1,3,8,8);d=torch.ones_like(z)
    for truth,expected in [(d*.3,.3),(-d,0.),(d*2,1.)]:
        a,valid=oracle_step(z,d,truth)
        torch.testing.assert_close(a,torch.full_like(a,expected));assert valid.all()
        assert ((z+a*d-truth)**2).sum()<=((z+d-truth)**2).sum()+1e-6
    a,valid=oracle_step(z,z,d);assert not valid.any();assert torch.isfinite(a).all()


def test_official_parity_and_common_initialization():
    kwargs=dict(dim=8,num_blocks=[1,1,1],num_refinement_blocks=1)
    torch.manual_seed(4);official=Official(**kwargs)
    torch.manual_seed(4);baseline=StarIR('baseline',**kwargs)
    torch.manual_seed(4);changed=StarIR('contribution',**kwargs)
    for key,value in official.state_dict().items():
        assert torch.equal(value,baseline.state_dict()[key])
        assert torch.equal(value,changed.state_dict()[key])
    x=torch.rand(1,3,32,64)
    with torch.no_grad():
        torch.testing.assert_close(official(x),baseline(x),rtol=0,atol=0)
        torch.testing.assert_close(baseline(x),changed(x),rtol=0,atol=0)
        odd=torch.rand(1,3,35,47)
        assert baseline(odd).shape==odd.shape
        torch.testing.assert_close(baseline(odd),changed(odd),rtol=0,atol=0)


def test_rgb_state_supervision_backward_and_active_intervention():
    module=LocalFrequencyCorrection(8,'contribution')
    # Activate a synthetic candidate without any optimizer/training run.
    with torch.no_grad():module.proposal[-1].bias.fill_(.02)
    x=torch.rand(1,8,16,16,requires_grad=True);observed=torch.rand(1,3,32,32)
    native,record=module(x,observed,True)
    image,gain=auxiliary_loss([record],torch.rand(1,3,32,32),True)
    (native.abs().mean()+image+gain).backward()
    for p in module.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    module.audit_mode='bypass';bypassed,_=module(x.detach(),observed)
    torch.testing.assert_close(bypassed,x.detach())
    assert not torch.allclose(native,bypassed)


def test_gate_supervision_not_equivalent_to_plain_image_loss():
    torch.manual_seed(1);module=LocalFrequencyCorrection(8,'gated')
    with torch.no_grad():module.proposal[-1].bias.fill_(.02)
    _,record=module(torch.rand(1,8,16,16),torch.rand(1,3,16,16),True)
    gt=torch.rand(1,3,16,16)
    a,no_gain=auxiliary_loss([record],gt,False)
    b,gain=auxiliary_loss([record],gt,True)
    assert torch.equal(a,b) and no_gain==0 and gain>0


def test_strict_native_round_trip():
    kwargs=dict(dim=8,num_blocks=[1,1,1],num_refinement_blocks=1)
    a=StarIR('contribution',**kwargs);b=StarIR('contribution',**kwargs)
    b.load_state_dict(copy.deepcopy(a.state_dict()),strict=True)
    with torch.no_grad():
        x=torch.rand(1,3,32,32)
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)


def test_dct_stays_fp32_under_autocast():
    transform=WindowDCT()
    x=torch.rand(1,3,16,16)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        z,shape=transform.analysis(x);out=transform.synthesis(z,shape)
    assert z.dtype==out.dtype==torch.float32
    torch.testing.assert_close(x,out,atol=2e-6,rtol=2e-6)


def test_synthetic_lightning_checkpoint_resume(tmp_path):
    """Two synthetic CPU updates, no real data, no GPU/formal study launch."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader,Sampler
    from lightning.pytorch.callbacks import ModelCheckpoint
    from experiments.starir_local_frequency.train import Experiment,SelectedCheckpoint

    class EpochSampler(Sampler):
        def __iter__(self):return iter([0])
        def __len__(self):return 1
        def set_epoch(self,epoch):self.epoch=epoch

    samples=[([str(t),t],torch.rand(3,32,32),torch.rand(3,32,32)) for t in (1,3,4,5,6)]
    train=DataLoader(samples,batch_size=1,sampler=EpochSampler())
    val=DataLoader(samples,batch_size=1)
    cfg=dict(arm='contribution',lr=1e-4,warmup_updates=1,epochs=2,
        image_aux_weight=.05,gain_weight=.01,result_dir=str(tmp_path/'results'))

    def model():
        obj=Experiment(cfg)
        obj.net=StarIR('contribution',dim=8,num_blocks=[1,1,1],num_refinement_blocks=1)
        class Full:
            sample_ids=[dict(clean_id=str(t),de_type=t) for t in (1,3,4,5,6)]
            def __getitem__(self,i):return samples[i]
        obj.full_dataset=Full();obj.full_indices=list(range(5))
        return obj

    def trainer(epochs):
        best=SelectedCheckpoint(dirpath=tmp_path/'ckpt',filename='best-{epoch}',monitor='val_score',mode='max',save_top_k=1)
        last=ModelCheckpoint(dirpath=tmp_path/'ckpt',save_top_k=0,save_last=True)
        return pl.Trainer(accelerator='cpu',max_epochs=epochs,logger=False,callbacks=[best,last],
            num_sanity_val_steps=0,enable_progress_bar=False,enable_model_summary=False)
    a=trainer(1);a.fit(model(),train,val)
    last=tmp_path/'ckpt/last.ckpt'
    payload=torch.load(last,weights_only=False)
    assert payload['global_step']==1 and payload['optimizer_states'][0]['state']
    b=trainer(2);b.fit(model(),train,val,ckpt_path=last)
    assert b.global_step==2
    assert (tmp_path/'results/full-validation-002.json').exists()
    assert len(list((tmp_path/'ckpt').glob('best-*.ckpt')))==1


def test_standard_cpu_evaluation_and_incremental_resume(tmp_path,monkeypatch):
    """Only tiny generated fixtures; never the user's real test set/GPU."""
    import csv
    import json
    import sys
    import numpy as np
    from PIL import Image
    from experiments.starir_local_frequency import evaluate
    from experiments.starir_local_frequency.runtime import source_digest
    from utils.evaluation_progress import protocol_digest
    root=tmp_path/'data'
    folders=['denoise/bsd68','derain/Rain100L/input','derain/Rain100L/target',
        'enhance/lol/input','enhance/lol/target','dehaze/input','dehaze/target',
        'deblur/gopro/input','deblur/gopro/target']
    for folder in folders:
        p=root/folder;p.mkdir(parents=True)
        Image.fromarray(np.random.default_rng(4).integers(0,256,(32,32,3),dtype=np.uint8)).save(p/'1.png')
    cfg=dict(arm='baseline',source_sha256=source_digest())
    cfg['fingerprint']=protocol_digest(cfg)
    checkpoint=tmp_path/'model.ckpt'
    torch.save(dict(state_dict={'net.'+k:v for k,v in StarIR('baseline').state_dict().items()},
        hyper_parameters=dict(configuration=cfg,model_variant='starir_lf_baseline')),checkpoint)
    argv=['evaluate','--ckpt',str(checkpoint),'--cpu','--data-root',str(root),
        '--output-root',str(tmp_path/'results'),'--denoise-sigmas','25','--max-images','1',
        '--save-images','--resume-evaluation']
    monkeypatch.setattr(sys,'argv',argv)
    evaluate.main();evaluate.main()
    folder=tmp_path/'results/starir_lf_baseline/model'
    with (folder/'per_image_metrics.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==5 and all(__import__('pathlib').Path(r['restored']).is_file() for r in rows)
    assert json.loads((folder/'evaluation_complete.json').read_text())['num_images']==5
