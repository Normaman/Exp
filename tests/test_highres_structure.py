import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.cross_scale_encoder.model import AdaIR as Carrier
from experiments.highres_structure.model import AdaIR,ARMS
from experiments.highres_structure.operators import WindowReferences,FullResolutionEncoder
from experiments.highres_structure.run import parser,configuration,train_command
from experiments.highres_structure.train import HighResExperiment
from experiments.highres_structure.runtime import register

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def make(arm):return AdaIR(configuration='highres_structure_'+arm,**TINY)


@pytest.mark.parametrize('arm',ARMS)
def test_trained_carrier_preserved_at_initialization_and_native_roundtrip(arm):
    carrier=Carrier(configuration='cross_scale_encoder_cross',**TINY).eval()
    for layer in carrier.encoder_fusion:layer.output.weight.data.normal_(std=.03)
    model=make(arm).eval();result=model.load_state_dict(carrier.state_dict(),strict=False)
    assert not result.unexpected_keys
    assert all(n.startswith(model.allowed_missing_from_original()) for n in result.missing_keys)
    image=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(image),carrier(image),atol=0,rtol=0)
    if arm!='control':model.full_resolution_fusion.weight.data.normal_(std=.02)
    native=make(arm).eval();native.load_state_dict(model.state_dict())
    with torch.no_grad():torch.testing.assert_close(native(image),model(image),atol=0,rtol=0)
    with pytest.raises(RuntimeError):model.load_state_dict(make('conv' if arm!='conv' else 'match').state_dict())
    with pytest.raises(RuntimeError):model.load_state_dict(Official(configuration='original',**TINY).state_dict(),strict=False)


@pytest.mark.parametrize('shape',((1,1),(5,9),(8,8),(11,17)))
def test_uniform_references_match_valid_window_means_without_wraparound(shape):
    height,width=shape;layer=WindowReferences(4,5)
    value=torch.randn(1,4,height,width);descriptor=torch.randn(1,5,height,width)
    expected=torch.zeros_like(value)
    for shift in (0,4):
        for y in range(height):
            for x in range(width):
                top=(y+shift)//8*8-shift;left=(x+shift)//8*8-shift
                region=value[:,:,max(top,0):min(top+8,height),max(left,0):min(left+8,width)]
                expected[:,:,y,x]+=.5*region.mean((-2,-1))
    torch.testing.assert_close(layer(value,descriptor,'uniform'),expected,atol=2e-7,rtol=2e-6)
    ones=torch.ones_like(value)
    torch.testing.assert_close(layer(ones,descriptor,'uniform'),ones,atol=2e-7,rtol=2e-6)


def test_reference_selection_reaches_beyond_three_by_three():
    layer=WindowReferences(4,5)
    value=torch.zeros(1,4,8,8);value[:,:,7,7]=1
    out=layer(value,torch.randn(1,5,8,8),'uniform')
    torch.testing.assert_close(out[:,:,0,0],torch.full((1,4),1/128))


@pytest.mark.parametrize('arm',('match','conv'))
@pytest.mark.parametrize('bf16',(False,True))
def test_two_encoders_new_parameters_learn_after_first_transfer_update(arm,bf16):
    model=make(arm).train()
    # Random carriers have zero context-fusion outputs; actual trained carriers do not.
    for layer in model.encoder_fusion:layer.output.weight.data.normal_(std=.03)
    optimizer=torch.optim.AdamW([p for n,p in model.named_parameters() if model.is_adapter_parameter(n)],lr=1e-3)
    image=torch.rand(1,3,32,48);target=torch.rand_like(image)
    for step in range(2):
        model.zero_grad(set_to_none=True)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):out=model(image)
        F.l1_loss(out.float(),target).backward()
        for name,p in model.named_parameters():
            if model.is_adapter_parameter(name):
                assert p.grad is not None and torch.isfinite(p.grad).all(),name
                if step:assert p.grad.abs().sum()>0,name
        optimizer.step()
    assert not hasattr(model,'highres_detail')
    assert hasattr(model.context_encoder,'detail_encoder') and len(model.context_encoder.stages)==3
    with torch.no_grad():
        full,scales=model.context_encoder(image)
        assert full.shape[-2:]==image.shape[-2:]
        assert [s.shape[-2:] for s in scales]==[(16,24),(8,12),(4,6)]
        torch.testing.assert_close(full[:,:3],image,atol=0,rtol=0)


def test_content_and_reference_interventions_affect_restoration_and_capacity_is_near():
    model=make('match').eval()
    for layer in model.encoder_fusion:layer.output.weight.data.normal_(std=.03)
    model.full_resolution_fusion.weight.data.normal_(std=.1)
    model.context_encoder.stages[0].detail_project.weight.data.normal_(std=.02)
    image=torch.rand(1,3,32,48)
    with torch.no_grad():
        native=model(image)
        for mode in ('bypass','self','uniform','shuffle','no_fine_fusion','no_coarse_injection'):
            model.context_encoder.audit_mode=mode
            assert (model(image)-native).square().mean()>0,mode
        model.context_encoder.audit_mode='native'
    modules=[FullResolutionEncoder(24,3,arm) for arm in ('match','conv')]
    counts=[sum(p.numel() for p in m.parameters()) for m in modules]
    assert abs(counts[0]-counts[1])/max(counts)<.01
    for prefix in ('appearance.','value_encoder.','descriptor.'):
        torch.manual_seed(3);a=FullResolutionEncoder(24,3,'match')
        torch.manual_seed(3);b=FullResolutionEncoder(24,3,'conv')
        for name,p in a.state_dict().items():
            if name.startswith(prefix):torch.testing.assert_close(p,b.state_dict()[name],atol=0,rtol=0)


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official=tmp_path/'official.ckpt';initial=tmp_path/'carrier.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),official)
    torch.save(Carrier(configuration='cross_scale_encoder_cross',**TINY).state_dict(),initial)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register();args=parser().parse_args(['--official',str(official),'--init-ckpt',str(initial)])
    args.initial_info=dict(sha256='initial',epoch=18,run_name='carrier',source_sha256='carrier-code')
    cfg=configuration(args,arm,'code','data','official');cfg['report_directory']=str(tmp_path/'reports')
    cli=shared.build_parser();cli.add_argument('--study-config',type=Path)
    parsed=cli.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    assert parsed.init_backbone==initial and parsed.reference_backbone==official
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(parsed,key):kwargs[name]=getattr(parsed,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    module=HighResExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    return module


@pytest.mark.parametrize('arm',ARMS)
def test_real_l1_optimizer_groups_native_restore_and_validation_diagnostics(tmp_path,monkeypatch,arm):
    model=experiment(tmp_path,monkeypatch,arm)
    optimizer=model.configure_optimizers()['optimizer']
    expected=dict(frequency_shared=5e-6,main_backbone=2e-6)
    if arm!='control':expected['new_modules']=5e-5
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==expected
    batch=((['a'],torch.tensor([3])),torch.rand(1,3,32,32),torch.rand(1,3,32,32))
    loss=model.training_step(batch,0)
    torch.testing.assert_close(loss,F.l1_loss(model.net(batch[1]),batch[2]),atol=0,rtol=0)
    loss.backward();model.on_before_optimizer_step(optimizer);optimizer.step();model._optimizer_attempted_steps=1
    cp=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=1)
    model.on_save_checkpoint(cp);model.on_load_checkpoint(cp)
    assert model._optimizer_successful_steps==1
    model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])))
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):model.validation_step((([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
        model.on_validation_epoch_end()
    assert len(model._interventions)==(24 if arm=='match' else 16 if arm=='conv' else 0)
    if arm!='control':assert model.net.context_encoder.audit_mode=='native'


@pytest.mark.parametrize('arm',ARMS)
def test_resume_selects_newer_full_snapshot_and_preserves_optimizer_groups(tmp_path,arm):
    from test_value_source_resume import snapshot
    from experiments.highres_structure.run import checkpoint_status
    cfg,old,_=snapshot(0,tmp_path);_,new,best=snapshot(1,tmp_path);cfg['arm']=arm
    for cp in (old,new):
        cp['hyper_parameters'].update(highres_structure_version=1,study_configuration=cfg)
        if arm=='control':cp['optimizer_states'][0]['param_groups']=[g for g in cp['optimizer_states'][0]['param_groups'] if g['name']!='new_modules']
    torch.save(old,tmp_path/'last.ckpt');torch.save(new,best)
    assert checkpoint_status(cfg,tmp_path)==(best,False)


def test_missing_eval_weights_fail_before_initialization_scan(tmp_path,monkeypatch):
    import experiments.highres_structure.run as run
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.setattr(run.test_helpers,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['run','--phase','evaluate'])
    monkeypatch.setattr(run,'training_data_digest',lambda:pytest.fail('Must reject missing weights before data scan'))
    with pytest.raises(RuntimeError,match='Train that arm first'):run.main()
