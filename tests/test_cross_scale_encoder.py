import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from net.model_frequency_expert_ablation import AdaIR as Official
from experiments.cross_scale_encoder.model import AdaIR, ARMS
from experiments.cross_scale_encoder.operators import NativeGridAttention, make_fusion as ScaleFusion
from experiments.cross_scale_encoder.run import parser, configuration, train_command
from experiments.cross_scale_encoder.train import CrossScaleExperiment
from experiments.cross_scale_encoder.runtime import register

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[1,1,1,1], num_refinement_blocks=1, heads=[1,1,2,4])


def make(arm):
    return AdaIR(configuration='cross_scale_encoder_'+arm, **TINY)


@pytest.mark.parametrize('arm', ARMS)
def test_official_exact_initialization_and_native_roundtrip(arm):
    official = Official(configuration='original', **TINY).eval()
    model = make(arm).eval()
    result = model.load_state_dict(official.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(n.startswith(model.allowed_missing_from_original()) for n in result.missing_keys)
    image = torch.rand(1,3,32,48)
    with torch.no_grad():
        torch.testing.assert_close(model(image), official(image), atol=0, rtol=0)
    if arm != 'original':
        for layer in model.encoder_fusion:
            layer.output.weight.data.normal_(std=.01)
    restored = make(arm).eval()
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(image), model(image), atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        model.load_state_dict(make('conv' if arm!='conv' else 'cross').state_dict())
    with pytest.raises(RuntimeError):
        model.load_state_dict({'output.weight': official.output.weight}, strict=False)


def test_uniform_conditioned_aggregation_is_neighbour_average_and_preserves_constants():
    layer = ScaleFusion(8,4,8,'cross')
    with torch.no_grad():
        layer.value.weight.copy_(torch.eye(8)[:,:,None,None])
        layer.output.weight.copy_(torch.eye(8)[:,:,None,None])
        for parameter in layer.local.parameters(): parameter.zero_()
    image = torch.randn(1,8,4,6)
    context, coarse = torch.randn(1,4,4,6), torch.randn(1,8,2,3)
    expected = F.avg_pool2d(F.pad(image,(1,1,1,1),mode='replicate'),3,1)
    torch.testing.assert_close(layer(image,context,coarse),expected,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(layer(torch.ones_like(image),context,coarse),torch.ones_like(image))


@pytest.mark.parametrize('arm', ('resize','conv','cross'))
@pytest.mark.parametrize('bf16', (False,True))
def test_zero_initial_projection_then_upstream_learning_and_odd_coarse_shapes(arm,bf16):
    layer = ScaleFusion(16,4,8,arm)
    optimizer = torch.optim.AdamW(layer.parameters(),lr=1e-3)
    detail = torch.randn(2,16,6,10)
    context, coarse = torch.randn(2,4,6,10), torch.randn(2,8,3,5)
    target = torch.randn_like(detail)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):
            out = layer(detail,context,coarse)
        if step==0: torch.testing.assert_close(out,detail,atol=0,rtol=0)
        F.l1_loss(out.float(),target).backward()
        for name,p in layer.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            if step: assert p.grad.abs().sum()>0, name
        optimizer.step()
    assert (layer(detail,context,coarse)-detail).square().mean()>0


def test_real_inputs_conditions_and_coarse_context_influence_downstream_and_skips():
    model = make('cross').eval()
    for layer in model.encoder_fusion:
        layer.output.weight.data.normal_(std=.05)
    image = torch.rand(1,3,32,48)
    with torch.no_grad():
        native = model(image)
        for layer in model.encoder_fusion:
            for mode in ('bypass','shuffle','same_scale'):
                layer.audit_mode = mode
                assert (native-model(image)).square().mean()>0, mode
            layer.audit_mode = 'native'
    model(image).square().mean().backward()
    for name,p in model.named_parameters():
        if model.is_adapter_parameter(name):
            assert p.grad is not None and p.grad.abs().sum()>0, name
    assert model.encoder_level1[0].attn.qkv.weight.grad.abs().sum()>0


def test_context_weights_identical_and_capacity_near_with_all_active_parameters():
    torch.manual_seed(74);conv = make('conv')
    torch.manual_seed(74);conditioned = make('cross')
    for name,p in conv.context_encoder.state_dict().items():
        torch.testing.assert_close(p,conditioned.context_encoder.state_dict()[name],atol=0,rtol=0)
    for c,width in ((96,24),(192,48)):
        a,b = [ScaleFusion(c,width,width*2,arm) for arm in ('conv','cross')]
        counts = [sum(p.numel() for p in m.parameters()) for m in (a,b)]
        assert abs(counts[0]-counts[1])/max(counts)<.01


def experiment(tmp_path,monkeypatch,arm):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official=tmp_path/'official.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),official)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register()
    cfg=configuration(parser().parse_args(['--official',str(official)]),arm,'code','data','official')
    cfg['report_directory']=str(tmp_path/'reports')
    cli=shared.build_parser();cli.add_argument('--study-config',type=Path)
    args=cli.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    assert args.cart_backbone_scope=='all'
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    model=CrossScaleExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')
    model.log=lambda *a,**kw:None;model.log_dict=lambda *a,**kw:None
    return model


@pytest.mark.parametrize('arm', ARMS)
def test_optimizer_encoder_unfreezing_l1_validation_audits_and_resume(tmp_path,monkeypatch,arm):
    model = experiment(tmp_path,monkeypatch,arm)
    optimizer = model.configure_optimizers()['optimizer']
    rates = dict(frequency_shared=5e-6,main_backbone=2e-6)
    if arm!='original': rates['new_modules']=5e-5
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==rates
    assert all(p.requires_grad for n,p in model.net.named_parameters() if n.startswith(('encoder_','latent.','decoder_')))
    batch=((['a'],torch.tensor([3])),torch.rand(1,3,32,32),torch.rand(1,3,32,32))
    loss=model.training_step(batch,0)
    torch.testing.assert_close(loss,F.l1_loss(model.net(batch[1]),batch[2]),atol=0,rtol=0)
    loss.backward();model.on_before_optimizer_step(optimizer);optimizer.step();model._optimizer_attempted_steps=1
    checkpoint=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=1)
    model.on_save_checkpoint(checkpoint);model.on_load_checkpoint(checkpoint)
    assert model._optimizer_successful_steps==1
    model._trainer=SimpleNamespace(sanity_checking=False,current_epoch=4,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])))
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):
            model.validation_step((([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
        model.on_validation_epoch_end()
    assert len(model._interventions)==(0 if arm=='original' else 32 if arm=='cross' else 24)
    assert all(layer.audit_mode=='native' for layer in getattr(model.net,'encoder_fusion',[]))


def test_missing_evaluation_checkpoint_fails_before_data_scan(tmp_path,monkeypatch):
    import experiments.cross_scale_encoder.run as run
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run.test_helpers,'ROOT',tmp_path)
    monkeypatch.setattr('sys.argv',['run','--phase','evaluate'])
    monkeypatch.setattr(run,'training_data_digest',lambda:pytest.fail('Must reject missing weights before scanning data'))
    with pytest.raises(RuntimeError,match='Train that arm first'):run.main()


@pytest.mark.parametrize('arm', ARMS)
def test_resume_selects_newer_best_preserves_files_and_checks_optimizer_groups(tmp_path,arm):
    from test_value_source_resume import snapshot
    from experiments.cross_scale_encoder.run import checkpoint_status
    cfg,old,_=snapshot(0,tmp_path)
    _,new,best=snapshot(1,tmp_path)
    cfg['arm']=arm
    for cp in (old,new):
        cp['hyper_parameters'].update(cross_scale_encoder_version=1,study_configuration=cfg)
        if arm=='original':
            cp['optimizer_states'][0]['param_groups']=[g for g in cp['optimizer_states'][0]['param_groups'] if g['name']!='new_modules']
    torch.save(old,tmp_path/'last.ckpt');torch.save(new,best)
    before={p:p.read_bytes() for p in (tmp_path/'last.ckpt',best)}
    assert checkpoint_status(cfg,tmp_path)==(best,False)
    assert all(p.read_bytes()==content for p,content in before.items())
    new['optimizer_states'][0]['param_groups'][-1]['lr']=.1
    torch.save(new,best)
    with pytest.raises(RuntimeError,match='rates'):checkpoint_status(cfg,tmp_path)


def test_evaluator_rejects_wrong_implementation_before_inference(tmp_path,monkeypatch):
    import experiments.cross_scale_encoder.evaluate as evaluate
    path=tmp_path/'wrong.ckpt'
    torch.save(dict(hyper_parameters=dict(cross_scale_encoder_version=1,study_configuration=dict(source_sha256='changed'))),path)
    monkeypatch.setattr('sys.argv',['evaluate','--ckpt',str(path)])
    monkeypatch.setattr('evaluate_experiment.main',lambda:pytest.fail('Must reject changed source before inference'))
    with pytest.raises(RuntimeError,match='implementation'):evaluate.main()


@pytest.mark.parametrize('shape',((1,1),(2,3),(3,5)))
def test_native_grid_uniform_attention_averages_only_valid_coarse_neighbours(shape):
    height,width=shape
    layer=NativeGridAttention(4,2,4)
    layer.value.weight.data.copy_(torch.eye(4)[:,:,None,None])
    coarse=torch.randn(1,4,height,width)
    detail=torch.randn(1,4,2*height,2*width)
    same=torch.randn(1,2,2*height,2*width)
    sums=F.avg_pool2d(coarse,3,1,1,divisor_override=1)
    counts=F.avg_pool2d(torch.ones(1,1,height,width),3,1,1,divisor_override=1)
    expected=(sums/counts).repeat_interleave(2,-2).repeat_interleave(2,-1)
    torch.testing.assert_close(layer(detail,same,coarse,uniform=True),expected,atol=2e-7,rtol=2e-6)


def test_native_grid_attention_matches_explicit_pixelwise_reference():
    torch.manual_seed(93)
    layer=NativeGridAttention(8,3,4)
    detail,same,coarse=torch.randn(1,8,4,6),torch.randn(1,3,4,6),torch.randn(1,4,2,3)
    actual=layer(detail,same,coarse)
    query=layer.query(torch.cat((detail,same),1)).reshape(1,4,8,4,6)
    key=layer.key(coarse).reshape(1,4,8,2,3)
    value=layer.value(coarse).reshape(1,4,2,2,3)
    expected=torch.zeros_like(actual)
    for head in range(4):
        for y in range(4):
            for x in range(6):
                logits=[];values=[]
                for dy in (-1,0,1):
                    for dx in (-1,0,1):
                        cy,cx=y//2+dy,x//2+dx
                        if not (0<=cy<2 and 0<=cx<3):continue
                        q=F.normalize(query[0,head,:,y,x],dim=0)
                        k=F.normalize(key[0,head,:,cy,cx],dim=0)
                        score=(q*k).sum()*layer.log_temperature[head].exp().squeeze()
                        score=score+layer.relative_bias[head,2*(y%2)+x%2,3*(dy+1)+dx+1]
                        logits.append(score);values.append(value[0,head,:,cy,cx])
                weights=torch.stack(logits).softmax(0)
                expected[0,2*head:2*head+2,y,x]=(weights[:,None]*torch.stack(values)).sum(0)
    torch.testing.assert_close(actual,expected,atol=2e-7,rtol=3e-6)


def test_cross_path_never_interpolates_and_uniform_or_shuffle_changes_selection(monkeypatch):
    layer=ScaleFusion(16,4,8,'cross')
    layer.output.weight.data.normal_(std=.1)
    detail,same,coarse=torch.randn(1,16,6,10),torch.randn(1,4,6,10),torch.randn(1,8,3,5)
    monkeypatch.setattr(F,'interpolate',lambda *a,**kw:pytest.fail('Cross path must select native coarse-grid values'))
    native=layer(detail,same,coarse)
    for mode in ('uniform','shuffle','same_scale','bypass'):
        layer.audit_mode=mode
        assert (layer(detail,same,coarse)-native).square().mean()>0


@pytest.mark.parametrize('bf16',(False,True))
def test_activation_checkpointing_preserves_outputs_and_parameter_gradients(bf16):
    model=make('cross').train()
    for layer in model.encoder_fusion:layer.output.weight.data.normal_(std=.03)
    eager=copy.deepcopy(model)
    eager._stage=lambda module,value:module(value)
    image=torch.rand(1,3,32,48)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):
        actual=model(image);expected=eager(image)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    for (name,p),(other,q) in zip(model.named_parameters(),eager.named_parameters()):
        assert name==other
        if p.grad is None:assert q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)


def test_resize_arm_keeps_previous_fusion_function_with_nonzero_trained_style_weights():
    from experiments.multiscale_encoder.model import AdaIR as Previous
    previous=Previous(configuration='multiscale_encoder_conditioned',**TINY).eval()
    for layer in previous.encoder_fusion:layer.output.weight.data.normal_(std=.03)
    model=make('resize').eval();state=model.state_dict()
    for name,value in previous.state_dict().items():
        if not name.startswith('_multiscale_encoder_'):state[name]=value
    model.load_state_dict(state)
    image=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(image),previous(image),atol=0,rtol=0)
