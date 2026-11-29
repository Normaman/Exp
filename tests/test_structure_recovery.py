"""Synthetic CPU tests only. Never launch real-image/GPU training."""
import copy
import sys
import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.structure_recovery.model import AdaIR,ARMS,PREFIX,STAGES
from experiments.structure_recovery.operators import WindowResponse,UpdateCalibration,AUDITS
from experiments.structure_recovery.losses import reconstruction_loss,output_gradient_ratio

KW=dict(dim=8,num_blocks=[3,2,2,1],num_refinement_blocks=1,heads=[1,2,4,8])


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def make(arm='spectral_fft',source=None):
    torch.manual_seed(13)
    source=Source(configuration='bottleneck_afem_rfem_afem',**KW) if source is None else source
    return AdaIR(configuration=PREFIX+arm,source_state=source.state_dict(),width=8,**KW)


@pytest.mark.parametrize('shape',[(1,3,32,48),(1,3,40,56)])
def test_all_four_arms_exactly_preserve_source_output_and_every_original_tensor(shape):
    torch.manual_seed(7);source=Source(configuration='bottleneck_afem_rfem_afem',**KW).eval()
    original=copy.deepcopy(source.state_dict());x=torch.rand(*shape)
    with torch.inference_mode():
        expected=source(x)
        for arm in ARMS:
            model=make(arm,source).eval()
            torch.testing.assert_close(model(x),expected,rtol=0,atol=0)
            for key,value in original.items():assert torch.equal(model.state_dict()[key],value),key
            assert {stage:len(model.update_calibrators[stage]) for stage in STAGES}==dict(
                decoder_level2=2,decoder_level1=3,refinement=1)
            assert not hasattr(model,'detail_reconstruction')
            assert all(p.requires_grad for n,p in model.named_parameters() if not model.is_permanently_frozen_parameter(n))


@pytest.mark.parametrize('mode',['local','spectral'])
def test_zero_filter_exact_identity_and_non_multiple8_padding(mode):
    value=torch.randn(2,4,13,21,requires_grad=True)
    operator=WindowResponse(4,mode)
    torch.testing.assert_close(operator(value),value,rtol=0,atol=0)
    with torch.no_grad():operator.delta.normal_(std=.03)
    actual=operator(value);assert (actual-value).square().mean()>0
    actual.square().mean().backward();assert torch.isfinite(operator.delta.grad).all()
    torch.testing.assert_close(operator(value,bypass=True),value,rtol=0,atol=0)


def test_operator_really_changes_original_update_not_only_appending_an_independent_output():
    op=UpdateCalibration(4,8,'spectral').eval()
    current=torch.randn(1,4,8,16);update=torch.randn_like(current)*.2;native=current+update
    reference=torch.randn(1,8,8,16)
    with torch.no_grad():op.readout.bias[:4].fill_(float(torch.atanh(torch.tensor(-.9))))
    torch.testing.assert_close(op(current,native,reference),current+.1*update,rtol=1e-5,atol=1e-6)
    op.audit_mode='bypass';torch.testing.assert_close(op(current,native,reference),native,rtol=0,atol=0)


@pytest.mark.parametrize('arm',['local_fft','spectral_fft'])
def test_nonzero_updates_have_gradients_all_interventions_and_native_roundtrip(arm):
    net=make(arm)
    with torch.no_grad():
        for stage in net.update_calibrators.values():
            for layer in stage:
                layer.readout.weight.normal_(std=.03);layer.filter.delta.normal_(std=.02)
    net.collect_recovery_diagnostics(True)
    x=torch.rand(1,3,32,48);actual=net(x)
    actual.square().mean().backward()
    for n,p in net.named_parameters():
        if net.is_recovery_parameter(n):assert p.grad is not None and torch.isfinite(p.grad).all(),n
    assert net.recovery_diagnostics()['correction_rms']>0
    loaded=make(arm);loaded.load_state_dict(copy.deepcopy(net.state_dict()))
    net.eval();loaded.eval()
    with torch.inference_mode():
        native=net(x);torch.testing.assert_close(loaded(x),native,rtol=0,atol=0)
        for mode in AUDITS[1:]:
            net.set_recovery_audit(mode)
            assert (net(x)-native).square().mean()>0,mode
        net.set_recovery_audit('native')
    wrong=make('spectral_l1' if arm=='spectral_fft' else 'local_l1')
    with pytest.raises(RuntimeError,match='arm/version'):wrong.load_state_dict(net.state_dict())
    source={n:v for n,v in net.state_dict().items() if not net.is_added_state(n)}
    source.pop(next(iter(source)))
    with pytest.raises(RuntimeError,match='Complete'):net.load_source(source)


def test_fft_matches_starir_128_convention_and_preserves_phase_information():
    torch.manual_seed(11)
    p=torch.rand(2,3,128,128,requires_grad=True);target=torch.rand_like(p)
    loss,parts=reconstruction_loss(p,target,.1,128)
    difference=torch.fft.fft2(p)-torch.fft.fft2(target)
    official=.1*torch.view_as_real(difference).abs().mean()
    torch.testing.assert_close(parts['weighted_fft'],official,rtol=1e-5,atol=2e-6)
    torch.testing.assert_close(loss,(p-target).abs().mean()+official,rtol=1e-5,atol=2e-6)
    loss.backward();assert torch.isfinite(p.grad).all()
    # Translation changes phase without changing spectral magnitude.
    shifted=target.roll(1,-1)
    torch.testing.assert_close(torch.fft.fft2(shifted).abs(),torch.fft.fft2(target).abs(),rtol=1e-4,atol=1e-4)
    _,phase_parts=reconstruction_loss(shifted,target,.1,128)
    assert phase_parts['weighted_fft']>0


def test_all_samples_get_fft_and_zero_weight_is_exact_l1_and_fp32_under_autocast():
    p=torch.rand(5,3,32,48,requires_grad=True);target=torch.zeros_like(p)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        total,parts=reconstruction_loss(p,target,.1,128)
    assert total.dtype==torch.float32 and parts['fft']>0
    contributions=torch.autograd.grad(parts['weighted_fft'],p)[0]
    assert all(float(g.abs().sum())>0 for g in contributions)
    zero,_=reconstruction_loss(p,target,0)
    torch.testing.assert_close(zero,(p-target).abs().mean(),rtol=0,atol=0)
    assert output_gradient_ratio(p,target,.1)>0
    for weight in (-1,float('nan')):
        with pytest.raises(ValueError):reconstruction_loss(p,target,weight)
    with pytest.raises(RuntimeError,match='Nonfinite'):reconstruction_loss(p*float('nan'),target)


def test_first_step_readout_gradients_and_bf16_backward():
    net=make()
    with torch.autocast('cpu',dtype=torch.bfloat16):prediction=net(torch.rand(1,3,32,32))
    loss,_=reconstruction_loss(prediction,torch.zeros_like(prediction),.1)
    loss.backward()
    for stage in net.update_calibrators.values():
        for layer in stage:
            assert layer.readout.weight.grad is not None and torch.isfinite(layer.readout.weight.grad).all()
            assert layer.readout.weight.grad.abs().sum()>0


def test_optimizer_configuration_capacity_and_native_checkpoint_guards(monkeypatch,tmp_path):
    from experiments.structure_recovery import runtime,run
    from experiments.structure_recovery.train import optimizer_groups
    args=run.parser().parse_args([])
    assert args.arms==['spectral_fft'] and args.epochs==20
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    monkeypatch.setattr(runtime,'source_digest',lambda:'code')
    monkeypatch.setattr(runtime,'training_data_digest',lambda:'data')
    inspection=(dict(seed=17,source_epoch=100,official_checkpoint='official',official_sha256='sha'),26,'source')
    cfg=runtime.configuration(args,'spectral_fft',inspection)
    runtime.check(cfg,training=False)
    assert cfg['fft_weight']==.01 and cfg['fft_reference_size']==128
    assert runtime.configuration(args,'spectral_l1',inspection)['fft_weight']==0
    net=make();groups=optimizer_groups(net,cfg)
    ids=[id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in net.parameters() if p.requires_grad}
    assert {g['name'] for g in groups}=={'main_backbone','frequency_shared','existing_adapters','recovery_updates'}
    # Local control is slightly LARGER; do not claim exact parameter equality.
    assert make('local_l1').parameter_summary()['added']>net.parameter_summary()['added']
    payload=dict(hyper_parameters=runtime.hparams(cfg),epoch=0,global_step=384,
        successful_updates=384,validated_epoch=1,state_dict=net.state_dict())
    monkeypatch.setattr(runtime,'load_payload',lambda p:payload)
    assert runtime.native_checkpoint('fake',cfg)[1]==1
    payload['validated_epoch']=0
    with pytest.raises(RuntimeError):runtime.native_checkpoint('fake',cfg)
    with pytest.raises(RuntimeError):runtime.check(dict(cfg,fft_weight=.2),training=False)


def test_dry_run_never_launches_training_or_creates_configuration(monkeypatch,tmp_path):
    from experiments.structure_recovery import run
    cfg=dict(arm='spectral_fft',report_directory=str(tmp_path/'absent'),epochs=20,patch_size=192,
        samples_per_epoch=3072,batch_size=2,accumulate_grad_batches=4,fft_weight=.1,fft_normalization='test',scope='test')
    monkeypatch.setattr(sys,'argv',['run','--dry-run'])
    monkeypatch.setattr(run,'configurations',lambda args:[cfg])
    monkeypatch.setattr(run.subprocess,'run',lambda *a,**k:pytest.fail('Dry-run launched training'))
    run.main();assert not (tmp_path/'absent').exists()


def test_cpu_loss_training_validation_rolling_checkpoint_and_native_resume(monkeypatch,tmp_path):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset,DataLoader,SequentialSampler
    from experiments.structure_recovery import train,runtime
    import experiments.adair_skip_matching.train as bookkeeping
    from utils.dataset_utils import TASK_NAMES
    cfg=dict(arm='spectral_fft',model_variant='cart_ablation_structure_recovery_spectral_fft',width=8,
        backbone_lr=5e-6,lr=1e-5,new_module_lr=5e-5,recovery_lr=1e-4,fft_weight=.01,fft_reference_size=128,
        source_epoch=50,source_afem_epoch=26,epochs=2,samples_per_epoch=5,batch_size=1,
        accumulate_grad_batches=1,full_validation_every=1,audit_per_task=1,
        report_directory=str(tmp_path/'reports'),official_checkpoint='fake-official')
    class FakeData(Dataset):
        def __init__(self):
            self.sample_ids=[dict(de_type=t,clean_id=str(t)) for t in (1,3,4,5,6)]
            self.x=torch.rand(5,3,32,32,generator=torch.Generator().manual_seed(19))
        def __len__(self):return 5
        def __getitem__(self,i):return ((str(i),self.sample_ids[i]['de_type']),self.x[i],self.x[i]*.9)
    class EpochSampler(SequentialSampler):
        def __init__(self,data):super().__init__(data);self.epoch=0;self.used=[]
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):self.used.append(self.epoch);return super().__iter__()
    data=FakeData();sampler=EpochSampler(data)
    training=DataLoader(data,batch_size=1,sampler=train.SourceAlignedSampler(sampler,cfg['source_epoch']))
    validation=DataLoader(data,batch_size=1)
    original=train.AdaIR;monkeypatch.setattr(train,'AdaIR',lambda **kwargs:original(**kwargs,**KW))
    reference=torch.nn.Conv2d(3,3,1)
    monkeypatch.setattr(bookkeeping,'Official',lambda **kwargs:copy.deepcopy(reference))
    monkeypatch.setattr(bookkeeping,'load_payload',lambda path:reference.state_dict())
    def full(*args):
        deltas={TASK_NAMES[t]:.01 for t in (1,3,4,5,6)}
        return dict(score=.01,delta_vs_source=deltas,metrics={},deltas=deltas)
    monkeypatch.setattr(bookkeeping,'full_validation',full)
    source=Source(configuration='bottleneck_afem_rfem_afem',**KW)
    module=train.Experiment(cfg,source_state=source.state_dict())
    path=tmp_path/'checkpoints/last.ckpt'
    def trainer(epochs,sanity):
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,logger=False,
            callbacks=[train.make_latest_checkpoint(path.parent)],enable_progress_bar=False,
            enable_model_summary=False,num_sanity_val_steps=sanity,log_every_n_steps=1)
    trainer(1,-1).fit(module,training,validation)
    payload,epoch=runtime.native_checkpoint(path,cfg)
    assert epoch==1 and payload['successful_updates']==5 and payload['initial_crop']
    assert len(payload['optimizer_states'][0]['param_groups'])==4
    resumed=train.Experiment(cfg)
    trainer(2,0).fit(resumed,training,validation,ckpt_path=path)
    assert resumed.successful_updates==10 and resumed.validated_epoch==2 and sampler.used==[50,51]
    assert (tmp_path/'reports/full-validation-002.json').is_file()
