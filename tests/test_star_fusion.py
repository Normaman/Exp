import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import lightning.pytorch as pl
from torch.utils.data import DataLoader,Dataset,Sampler
from lightning.pytorch.callbacks import ModelCheckpoint

from net.model_frequency_expert_ablation import AdaIR as Official
from net.model_original import FreRefine
from third_party.starir_reference.official_all_in_one_model import StarModule
from experiments.star_fusion.operators import CrossBandStar,ReplacementRefine,ConvInteraction
from experiments.star_fusion.model import AdaIR,ARMS,TARGET
from experiments.star_fusion.runtime import register
from experiments.star_fusion.run import parser,configuration,train_command,checkpoint_status,report
from experiments.star_fusion.train import FusionExperiment,guard_best_checkpoint

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def make(arm):return AdaIR(configuration='star_fusion_'+arm,**TINY)


@pytest.mark.parametrize('arm',ARMS)
def test_exact_official_start_pure_roundtrip_and_strict_loading(arm):
    original=Official(configuration='original',**TINY).eval();model=make(arm).eval()
    # A randomly initialized carrier has fre3.para1=0 and hides every fusion
    # change. Exercise the active frequency path, as in pretrained AdaIR.
    original.fre3.para1.data.fill_(.25)
    result=model.load_state_dict(original.state_dict(),strict=False)
    assert not result.unexpected_keys and all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    image=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(image),original(image),atol=0,rtol=0)
    model.set_replacement_progress(1.)
    native=make(arm).eval();native.load_state_dict(model.state_dict(),strict=True)
    assert native.replacement_complete
    with torch.no_grad():torch.testing.assert_close(model(image),native(image),atol=0,rtol=0)
    assert not any('star_ffn' in k or 'routing.' in k for k in model.state_dict())
    with pytest.raises(RuntimeError):model.load_state_dict(make('conv' if arm!='conv' else 'star').state_dict())
    with pytest.raises(RuntimeError):model.load_state_dict({'output.weight':original.output.weight},strict=False)


def test_two_input_star_reduces_to_official_star_when_inputs_equal():
    torch.manual_seed(63)
    adapted=CrossBandStar(16);reference=StarModule(16,False)
    adapted.fft_FSAS.data.normal_(mean=1,std=.05)
    reference.load_state_dict(adapted.state_dict(),strict=True)
    image=torch.randn(2,16,16,24)
    actual=adapted(image,image);expected=reference(image)
    torch.testing.assert_close(actual,expected,atol=2e-7,rtol=3e-5)
    actual.square().mean().backward();expected.square().mean().backward()
    for (name,p),(_,q) in zip(adapted.named_parameters(),reference.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=2e-7,rtol=3e-4,msg=lambda m:name+': '+m)


@pytest.mark.parametrize('mode',('star','conv'))
def test_old_gates_not_executed_at_full_replacement_and_all_new_paths_learn(mode):
    layer=ReplacementRefine(16,mode);layer.set_progress(1.);layer.capture=True
    def forbidden(*args):raise AssertionError('Old gates must not run at full replacement')
    handles=[layer.SpatialGate.register_forward_pre_hook(forbidden),layer.ChannelGate.register_forward_pre_hook(forbidden)]
    low=torch.randn(2,16,9,13,requires_grad=True);high=torch.randn_like(low,requires_grad=True)
    try:
        output=layer(low,high);output.square().mean().backward()
    finally:
        for h in handles:h.remove()
    assert low.grad.abs().sum()>0 and high.grad.abs().sum()>0
    for name,p in layer.replacement.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
    assert all(p.grad is None and not p.requires_grad for p in layer.SpatialGate.parameters())
    assert all(p.grad is None and not p.requires_grad for p in layer.ChannelGate.parameters())
    assert layer.cache['correction_rms']>0


@pytest.mark.parametrize('bf16',[False,True])
def test_migration_zero_is_native_and_full_shape_edges_are_safe(bf16):
    layer=ReplacementRefine(16,'star');original=FreRefine(16)
    original.load_state_dict({k:v for k,v in layer.state_dict().items() if not k.startswith('replacement')})
    for h,w in ((1,1),(7,11),(16,24)):
        low,high=torch.randn(1,16,h,w),torch.randn(1,16,h,w)
        layer.set_progress(0.)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):
            a,b=layer(low,high),original(low,high)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        layer.set_progress(1.)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):out=layer(low,high)
        assert out.shape==low.shape and torch.isfinite(out).all()
        out.float().square().mean().backward()


def test_conv_has_similar_active_capacity_without_dummy_parameters():
    star,conv=CrossBandStar(96),ConvInteraction(96)
    counts=[sum(p.numel() for p in model.parameters()) for model in (star,conv)]
    assert counts==[43584,43473]
    assert abs(counts[0]-counts[1])/counts[0]<.003


def experiment(tmp_path,monkeypatch,arm='star'):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    official=tmp_path/'official.ckpt'
    pretrained=Official(configuration='original',**TINY)
    pretrained.fre3.para1.data.fill_(.25)
    torch.save(pretrained.state_dict(),official)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda variant,**kw:make(variant.rsplit('_',1)[-1]))
    register();cfg=configuration(parser().parse_args(['--official',str(official)]),arm,'code','data','official')
    cfg['report_directory']=str(tmp_path/'reports')
    cli=shared.build_parser();cli.add_argument('--study-config',type=Path)
    args=cli.parse_args(train_command(cfg,tmp_path/'configuration.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,p in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif p.default is inspect.Parameter.empty:raise AssertionError(name)
    return FusionExperiment(**kwargs,study_configuration=cfg,updates_per_epoch=384,warmup_updates=0,
        lr_start_factor=1.,lr_min_factor=1.,study_fingerprint=cfg['study_fingerprint'],
        source_sha256='code',training_data_sha256='data',official_sha256='official',training_precision='bf16-mixed')


@pytest.mark.parametrize('arm',ARMS)
def test_l1_groups_freezing_step_based_bridge_and_resume(tmp_path,monkeypatch,arm):
    model=experiment(tmp_path,monkeypatch,arm)
    model.log=lambda *a,**kw:None;model.log_dict=lambda *a,**kw:None
    model._optimizer_attempted_steps=model._optimizer_successful_steps=1535
    model.net.set_replacement_progress(1535/1536)
    batch=((['a','b'],torch.tensor([3,2])),torch.rand(2,3,32,32),torch.rand(2,3,32,32))
    loss=model.training_step(batch,0)
    torch.testing.assert_close(loss,F.l1_loss(model.net(batch[1]),batch[2]),atol=0,rtol=0)
    loss.backward()
    assert not any(p.requires_grad for n,p in model.net.named_parameters() if n.startswith('encoder_'))
    assert all(p.requires_grad for n,p in model.net.named_parameters() if n.startswith('latent.'))
    for n,p in model.net.named_parameters():
        if n.startswith((TARGET+'.SpatialGate.',TARGET+'.ChannelGate.')):
            assert p.requires_grad==(arm=='original')
        if model.net.is_adapter_parameter(n):assert p.grad is not None and p.grad.abs().sum()>0
    configured=model.configure_optimizers();optimizer=configured['optimizer']
    rates=dict(frequency_shared=5e-6)
    if arm!='original':rates['new_modules']=5e-5
    rates['main_backbone']=2e-6
    assert {g['name']:g['lr'] for g in optimizer.param_groups}==rates
    recorded={}
    model.log_dict=lambda values,**kwargs:recorded.update(values)
    model.on_before_optimizer_step(optimizer)
    assert torch.isfinite(recorded['grad_fusion_new_l2'])
    if arm!='original':assert recorded['grad_fusion_new_l2']>0
    optimizer.step();configured['lr_scheduler']['scheduler'].step()
    assert model.net.replacement_complete
    model._optimizer_attempted_steps=1536
    cp=dict(hyper_parameters=copy.deepcopy(dict(model.hparams)),state_dict=model.state_dict(),global_step=1536)
    model.on_save_checkpoint(cp);model.on_load_checkpoint(cp)
    if arm!='original':
        bad=copy.deepcopy(cp);bad['state_dict']['net.'+TARGET+'.replacement_progress'].zero_()
        with pytest.raises(RuntimeError,match='progress|stage'):model.on_load_checkpoint(bad)


def test_validation_audits_and_pure_stage_reporting(tmp_path,monkeypatch):
    model=experiment(tmp_path,monkeypatch)
    model.log=lambda *a,**kw:None;model.log_dict=lambda *a,**kw:None
    model.net.set_replacement_progress(1.)
    model._trainer=SimpleNamespace(current_epoch=4,sanity_checking=False,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=i,clean_id=str(i)) for i in range(7)])))
    with torch.no_grad():
        model.on_validation_epoch_start()
        for i in range(7):model.validation_step((([str(i)],torch.tensor([i])),torch.rand(1,3,32,32),torch.rand(1,3,32,32)),i)
        model.on_validation_epoch_end()
    assert len(model._interventions)==12 and model.net.get_submodule(TARGET).audit_mode=='native'
    row=json.loads((tmp_path/'reports/validation-005.json').read_text())
    assert row['eligible_for_selection'] and row['replacement_progress']==1.
    assert (tmp_path/'reports/fusion-interventions-005.json').is_file()


def test_report_never_picks_higher_scoring_migration_epoch(tmp_path):
    path=tmp_path/'star';path.mkdir()
    fields=dict(denoise=.01,derain=.02,dehaze=.03,deblur=.04,enhance=.05)
    for epoch,score,eligible in ((1,10.,False),(4,.01,True)):
        (path/f'validation-{epoch:03d}.json').write_text(json.dumps(dict(epoch=epoch,score=score,deltas=fields,eligible_for_selection=eligible)))
    report(tmp_path,['star'])
    import csv
    row=list(csv.DictReader((tmp_path/'validation_comparison.csv').open()))[0]
    assert row['best_epoch']=='4'


def test_defaults_reuse_existing_original_and_eval_rejects_migration_weights(tmp_path,monkeypatch):
    args=parser().parse_args([])
    assert args.arms==['star','conv'] and args.replacement_updates==1536
    from experiments.star_fusion import evaluate
    path=tmp_path/'migration.ckpt'
    torch.save(dict(hyper_parameters=dict(star_fusion_version=1,study_configuration=dict(arm='star')),
                    state_dict={'net.'+TARGET+'.replacement_progress':torch.tensor(.5)}),path)
    monkeypatch.setattr('sys.argv',['evaluate','--ckpt',str(path)])
    with pytest.raises(RuntimeError,match='fully replaced'):evaluate.main()
    payload=torch.load(path,weights_only=False)
    payload['state_dict']['net.'+TARGET+'.replacement_progress'].fill_(1.)
    payload['hyper_parameters']['study_configuration']['source_sha256']='wrong-implementation'
    torch.save(payload,path)
    with pytest.raises(RuntimeError,match='implementation differs'):evaluate.main()


def test_checkpoint_selection_accepts_early_last_without_best_then_newer_pure_best(tmp_path):
    from test_value_source_resume import snapshot
    cfg,early,_=snapshot(0,tmp_path);_,pure,best=snapshot(3,tmp_path)
    cfg.update(arm='star',replacement_updates=1536)
    for cp,alpha in ((early,.25),(pure,1.)):
        cp['hyper_parameters'].update(star_fusion_version=1,study_configuration=cfg)
        cp['state_dict']['net.'+TARGET+'.replacement_progress']=torch.tensor(alpha)
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt')
    assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(pure,best)
    assert checkpoint_status(cfg,tmp_path)[0]==best
    pure['state_dict']['net.'+TARGET+'.replacement_progress'].fill_(.75)
    torch.save(pure,best)
    with pytest.raises(RuntimeError,match='progress|migration'):checkpoint_status(cfg,tmp_path)


def test_lightning_migration_checkpoint_eligibility_and_early_native_resume(tmp_path):
    from train_experiment import make_latest_checkpoint
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    from experiments.reference_recovery_fast.run import equal_tree
    class EpochSampler(Sampler):
        def __init__(self,epoch=0):self.epoch=epoch
        def set_epoch(self,epoch):self.epoch=epoch
        def __len__(self):return 8
        def __iter__(self):return iter((self.epoch,i) for i in range(8))
    class Images(Dataset):
        def __len__(self):return 8
        def __getitem__(self,key):
            epoch,index=key;return torch.tensor((epoch+index+1)/10),epoch
    class Tiny(pl.LightningModule):
        def __init__(self):
            super().__init__();self.net=torch.nn.Linear(1,1);self.net.replacement_complete=False;self.seen=[]
        def training_step(self,batch,index):
            x,epoch=batch;self.seen.extend(int(e) for e in epoch)
            return (self.net(x[:,None])-1).square().mean()
        def on_validation_epoch_start(self):self.net.replacement_complete=self.current_epoch>=1
        def validation_step(self,batch,index):self.log('val_score',100. if self.current_epoch==0 else float(self.current_epoch),on_epoch=True)
        def configure_optimizers(self):return torch.optim.Adam(self.parameters(),lr=.01)
    def trainer(epochs,directory,restarting=False):
        best=ModelCheckpoint(dirpath=directory,filename='best-balanced-{epoch:03d}-{val_score:.4f}',monitor='val_score',mode='max',
            save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
        guard_best_checkpoint(best)
        callbacks=([BalancedCheckpointResume(best)] if restarting else [])+[best,make_latest_checkpoint(directory)]
        return pl.Trainer(accelerator='cpu',devices=1,max_epochs=epochs,accumulate_grad_batches=4,logger=False,
            enable_model_summary=False,enable_progress_bar=False,num_sanity_val_steps=0,callbacks=callbacks)
    def loader(epoch=0):return DataLoader(Images(),batch_size=2,sampler=EpochSampler(epoch))
    val=DataLoader(torch.ones(2),batch_size=1)
    torch.manual_seed(57);base=Tiny();a,b,c=[copy.deepcopy(base) for _ in range(3)]
    ta=trainer(3,tmp_path/'continuous');ta.fit(a,train_dataloaders=loader(),val_dataloaders=val)
    tb=trainer(1,tmp_path/'split');tb.fit(b,train_dataloaders=loader(),val_dataloaders=val)
    assert not list((tmp_path/'split').glob('best-balanced-*.ckpt'))
    tc=trainer(3,tmp_path/'split',True)
    tc.fit(c,train_dataloaders=loader(1),val_dataloaders=val,ckpt_path=tmp_path/'split/last.ckpt',weights_only=False)
    assert c.seen==[1]*8+[2]*8
    assert ta.global_step==tc.global_step==3
    for p,q in zip(a.parameters(),c.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
    assert equal_tree(ta.optimizers[0].state_dict(),tc.optimizers[0].state_dict())
    checkpoint=torch.load(next((tmp_path/'split').glob('best-balanced-*.ckpt')),weights_only=False)
    assert checkpoint['epoch']==2  # migration score100 must never win
