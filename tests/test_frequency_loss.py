import copy
import inspect
import json
from pathlib import Path
import pytest
import torch
from torch import nn
from experiments.frequency_loss.losses import spectral_error,restoration_loss,output_gradient_statistics

torch.set_num_threads(2)
TINY = dict(dim=8,num_blocks=[4,6,1,1],num_refinement_blocks=1,heads=[1,2,2,4])


def test_focal_matches_independent_published_default_with_detached_weights():
    p = torch.randn(2,3,16,24,requires_grad=True);t = torch.randn_like(p)
    expected_error = torch.fft.fft2(p,norm='ortho')-torch.fft.fft2(t,norm='ortho')
    stack = torch.stack((expected_error.real,expected_error.imag),-1)
    with torch.no_grad():
        distance = stack.square().sum(-1).sqrt()
        weights = distance/distance.flatten(-2).amax(-1)[...,None,None]
    expected = (weights*stack.square().sum(-1)).flatten(1).mean(1)
    actual = spectral_error(p,t,'focal')
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    g1 = torch.autograd.grad(actual.sum(),p,retain_graph=True)[0]
    g2 = torch.autograd.grad(expected.sum(),p)[0]
    torch.testing.assert_close(g1,g2,atol=1e-7,rtol=1e-5)


@pytest.mark.parametrize('kind',['fft','focal'])
def test_spectral_zero_errors_have_finite_zero_gradients_and_phase_matters(kind):
    p = torch.rand(2,3,15,19,requires_grad=True)
    loss = spectral_error(p,p.detach(),kind).mean();loss.backward()
    assert loss.item() == 0 and torch.isfinite(p.grad).all() and p.grad.abs().sum()==0
    # Translation retains the Fourier magnitude, but must not be a zero loss.
    target = torch.roll(p.detach(),1,dims=-1)
    torch.testing.assert_close(torch.fft.fft2(p.detach()).abs(),torch.fft.fft2(target).abs(),atol=1e-4,rtol=1e-4)
    assert spectral_error(p,target,kind).min()>0


def test_parseval_plain_spectral_l2_is_exactly_spatial_mse():
    e = torch.randn(2,3,17,19)
    f = torch.fft.fft2(e,norm='ortho')
    torch.testing.assert_close(f.abs().square().mean(),e.square().mean())


@pytest.mark.parametrize('kind',['fft','focal'])
def test_rain_noise_mask_preserves_other_sample_gradients_and_full_batch_denominator(kind):
    p = torch.rand(5,3,16,16,requires_grad=True);t = torch.rand_like(p)
    tasks = torch.tensor([1,3,4,5,6])
    control,_ = restoration_loss(p,t,tasks,'l1');base = torch.autograd.grad(control,p,retain_graph=True)[0]
    loss,parts = restoration_loss(p,t,tasks,kind,weight=.2,ramp=.5)
    grad = torch.autograd.grad(loss,p)[0]
    torch.testing.assert_close(grad[2:],base[2:],atol=0,rtol=0)
    torch.testing.assert_close(parts['spectral'],spectral_error(p[:2],t[:2],kind).sum()/5)
    assert not torch.equal(grad[:2],base[:2])
    other,_ = restoration_loss(p[2:],t[2:],tasks[2:],kind,weight=.2)
    torch.testing.assert_close(other,(p[2:]-t[2:]).abs().mean(),atol=1e-7,rtol=1e-6)


def test_bf16_autocast_frequency_math_stays_fp32_and_output_stats_need_no_model_gradients():
    p = torch.randn(1,3,16,16,dtype=torch.bfloat16);t = torch.randn_like(p)
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
        values = [spectral_error(p,t,k) for k in ['fft','focal']]
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in values)
    stats = output_gradient_statistics(p,t)
    assert stats['pixel_gradient_norm']>0 and all(stats[k]['gradient_ratio']>0 for k in ['fft','focal'])


def test_calibration_is_shared_training_only_and_fixed_scalar_after_reload(tmp_path,monkeypatch):
    from experiments.frequency_loss import calibrate as module
    from utils.evaluation_progress import file_digest
    class Model(nn.Module):
        def __init__(self,**kw):super().__init__();self.anchor = nn.Parameter(torch.tensor(.02))
        def forward(self,x):return x+self.anchor
    source=tmp_path/'source.ckpt';model=Model();torch.save(model.state_dict(),source)
    seen=[]
    class Sampler:
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):return iter((i,i,self.epoch) for i in range(8))
    class Dataset:
        is_training=True
        sample_ids=[dict(de_type=t) for t in [4,1,3,6,1,3,5,1]]
        sampler=Sampler()
        def __init__(self,args):assert args.dataset_split=='train'
        def __getitem__(self,key):
            seen.append(key);x=torch.arange(3*16*16).reshape(3,16,16).float()/1000
            return ['train-'+str(key[0]),self.sample_ids[key[0]]['de_type']],x,x+.01
    monkeypatch.setattr(module,'AdaIR',Model);monkeypatch.setattr(module,'FiveTaskDataset',Dataset)
    cfg=dict(source_checkpoint=str(source),source_checkpoint_sha256=file_digest(source),source_sha256='code',
        training_data_sha256='data',seed=20261013,source_epoch=65,calibration_per_task=2,
        frequency_gradient_ratio=.1,maximum_frequency_weight=10.,calibration_path=str(tmp_path/'calibration.json'))
    data=module.calibrate(cfg,'cpu')
    assert [k[0] for k in seen]==[1,2,4,5]
    assert all(k[2]==65 for k in seen) and model.anchor.grad is None
    assert module.load_calibration(cfg)==data
    seen.clear();assert module.calibrate(cfg,'cpu')==data and not seen
    bad=copy.deepcopy(data);bad['weights']['fft']*=2
    Path(cfg['calibration_path']).write_text(json.dumps(bad))
    with pytest.raises(RuntimeError,match='content changed'):module.load_calibration(cfg)


def test_configurations_keep_architecture_source_sampler_budget_identical_except_loss():
    from experiments.frequency_loss.run import parser,configurations,command
    from utils.evaluation_progress import protocol_digest
    jobs=configurations(parser().parse_args([]))
    assert len(jobs)==3
    for cfg in jobs:
        assert cfg['source_epoch']==65 and cfg['epochs']==30 and cfg['backbone_scope']=='all'
        assert cfg['denoise_sigma']==25 and cfg['frequency_loss_scope']=='rain_noise'
        assert cfg['study_fingerprint']==protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})
        assert json.loads(json.dumps(cfg))==cfg
        argv=command(cfg,Path('/tmp/loss.json'))
        assert argv[3]=='experiments.frequency_loss.train'
        assert argv[argv.index('--init-backbone')+1]==cfg['source_checkpoint']
        assert argv[argv.index('--samples-per-epoch')+1]=='3072'
    identical=[{k:v for k,v in cfg.items() if k not in ('arm','run_name','report_directory','loss','study_fingerprint')} for cfg in jobs]
    assert identical[0]==identical[1]==identical[2]


def experiment(tmp_path,monkeypatch,arm='fft'):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from experiments.frequency_loss import train
    from experiments.star_encoder_transfer.model import AdaIR
    from net.model_frequency_expert_ablation import AdaIR as Official
    from experiments.frequency_loss.runtime import register
    from experiments.frequency_loss.run import command
    reference=tmp_path/'official.ckpt';torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='star_encoder_transfer_l2_joint',**TINY))
    monkeypatch.setattr(train,'load_calibration',lambda cfg:dict(weights=dict(fft=.1,focal=1.),integrity='calibration'))
    cfg=dict(arm=arm,epochs=30,run_name='toy',source_epoch=65,source_checkpoint=str(reference),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,audit_per_task=1,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',
        official_sha256='toy',full_validation_every=5,report_directory=str(tmp_path/'reports'),
        frequency_warmup_updates=384,frequency_loss_scope='rain_noise')
    register();p=shared.build_parser();p.add_argument('--study-config',type=Path);p.add_argument('--five-task-profile')
    args=p.parse_args(command(cfg,tmp_path/'cfg.json')[4:]);args.init_backbone=None
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kw={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kw[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise AssertionError(name)
    m=train.FrequencyLossExperiment(**kw,study_configuration=cfg)
    m.log=lambda *a,**kw:None;m.log_dict=lambda *a,**kw:None
    return m


@pytest.mark.parametrize('arm',['l1','fft','focal'])
def test_formal_loss_training_backbone_updates_and_checkpoint_recipe_survives(tmp_path,monkeypatch,arm):
    module=experiment(tmp_path,monkeypatch,arm)
    assert all(p.requires_grad for n,p in module.net.named_parameters() if not module.net.is_permanently_frozen_parameter(n))
    loss=module.training_step((['ids',torch.tensor([1,3])],torch.rand(2,3,32,32),torch.rand(2,3,32,32)),0)
    loss.backward();assert module.net.patch_embed.proj.weight.grad.abs().sum()>0
    opt=module.configure_optimizers()['optimizer'];module.on_before_optimizer_step(opt);opt.step()
    module._optimizer_attempted_steps=1
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    assert module.hparams.frequency_loss_version==1 and module._optimizer_successful_steps==1


def test_lightning_native_resume_and_full_image_only_best_selection(tmp_path,monkeypatch):
    import test_star_encoder as prior
    from experiments.frequency_loss import train
    monkeypatch.setattr(prior,'experiment',lambda p,mp,unused:experiment(p,mp,'fft'))
    prior.test_lightning_sparse_full_validation_selection_and_native_resume(tmp_path,monkeypatch)


def test_native_star_full_validation_and_cache_under_training_parser(tmp_path,monkeypatch):
    import train_experiment as shared
    from experiments.frequency_loss import validation
    from experiments.star_encoder_startup_fix import stable_dataset_defaults
    from experiments.star_encoder_transfer.model import AdaIR
    source=AdaIR(configuration='star_encoder_transfer_l2_joint',**TINY).eval()
    checkpoint=tmp_path/'source.ckpt';torch.save(source.state_dict(),checkpoint)
    monkeypatch.setattr(validation,'AdaIR',lambda **kw:AdaIR(**kw,**TINY))
    images=[torch.rand(3,64,64) for _ in range(5)]
    class Dataset:
        sample_ids=[dict(de_type=t,clean_id=str(t)) for t in (1,3,4,5,6)]
        def __init__(self,args):assert args.dataset_split=='validation'
        def __getitem__(self,i):
            return [str(i),self.sample_ids[i]['de_type']],images[i],images[i]
    class Official(nn.Module):
        def __init__(self):super().__init__();self.anchor=nn.Parameter(torch.tensor(0.))
        def forward(self,x):return x+.05+self.anchor*0
    monkeypatch.setattr(validation,'FullValidationDataset',Dataset)
    monkeypatch.setattr(validation,'select_indices',lambda *a:list(range(5)))
    cfg=dict(seed=20261013,source_epoch=65,source_checkpoint=str(checkpoint),source_checkpoint_sha256='source',
        official_sha256='official',training_data_sha256='data',report_directory=str(tmp_path/'reports'))
    default_parser=shared.build_parser
    def training_parser():
        p=default_parser();p.add_argument('--study-config',required=True);return p
    monkeypatch.setattr(shared,'build_parser',training_parser)
    with stable_dataset_defaults(default_parser):
        result=validation.full_validation(source,Official(),cfg)
    assert len(result['records'])==5
    assert all(v==0 for v in result['delta_vs_source'].values())
    def forbidden(**kw):raise AssertionError('Source must use existing reference cache')
    monkeypatch.setattr(validation,'AdaIR',forbidden)
    with stable_dataset_defaults(default_parser):
        cached=validation.full_validation(source,Official(),cfg)
    assert json.loads(json.dumps(result))==json.loads(json.dumps(cached))
    assert shared.build_parser is training_parser


def test_checkpoint_status_rejects_wrong_loss_arm_and_partial_epochs(tmp_path):
    from test_value_source_resume import snapshot
    from experiments.frequency_loss.run import checkpoint_status
    cfg,cp,_=snapshot(0,tmp_path);cfg.update(arm='fft',epochs=30)
    cp['hyper_parameters'].update(frequency_loss_version=1,study_configuration=cfg)
    cp['state_dict']['net._star_transfer_arm']=torch.tensor(3)
    progress=cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current']
    progress.update({k:370 for k in progress})
    torch.save(cp,tmp_path/'last.ckpt')
    assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    wrong=copy.deepcopy(cfg);wrong['arm']='focal'
    with pytest.raises(RuntimeError,match='configuration changed'):checkpoint_status(wrong,tmp_path)
    cp['global_step']-=1;torch.save(cp,tmp_path/'last.ckpt')
    with pytest.raises(RuntimeError,match='complete finite'):checkpoint_status(cfg,tmp_path)


def test_training_entrypoint_binds_native_source_and_parser_fix(monkeypatch):
    import train_experiment as shared
    from experiments.frequency_loss import train,runtime,validation
    original=train.base.StarEncoderExperiment
    builder=shared.build_parser
    def check():
        assert train.base.StarEncoderExperiment is train.FrequencyLossExperiment
        assert train.base.full_validation is validation.full_validation
        assert train.base.paths is runtime.paths
        from experiments.star_encoder import data
        def cli():
            p=builder();p.add_argument('--study-config',required=True);return p
        old=shared.build_parser;shared.build_parser=cli
        try:assert data.dataset_args(dict(seed=1,source_epoch=65),'validation').patch_size==192
        finally:shared.build_parser=old
    monkeypatch.setattr(train.base,'main',check)
    train.main()
    assert train.base.StarEncoderExperiment is original


def test_evaluation_entrypoint_preserves_loss_arm_in_manifest(tmp_path,monkeypatch):
    import sys
    import evaluate_experiment as shared
    from experiments.frequency_loss import evaluate,runtime
    cp=dict(hyper_parameters=dict(frequency_loss_version=1,study_configuration=dict(source_sha256=runtime.source_digest(),arm='fft')),
            state_dict={'net._star_transfer_arm':torch.tensor(3)})
    p=tmp_path/'last.ckpt';torch.save(cp,p)
    monkeypatch.setattr(sys,'argv',['evaluate','--ckpt',str(p)])
    previous=lambda *a:{}
    monkeypatch.setattr(shared,'evaluation_protocol',previous)
    def check():assert shared.evaluation_protocol(None,'star')['frequency_loss_arm']=='fft'
    monkeypatch.setattr(shared,'main',check);evaluate.main()
    assert shared.evaluation_protocol is previous
    cp['hyper_parameters']['study_configuration']['arm']='wrong';torch.save(cp,p)
    with pytest.raises(RuntimeError,match='Wrong loss study'):evaluate.main()
