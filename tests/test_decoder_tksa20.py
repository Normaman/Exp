import copy
import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from experiments.decoder_tksa20.model import AdaIR,RESTORATION_STAGES,VERSION_KEY
from experiments.multiscale_tksa.model import AdaIR as Decoder16,EXISTING
from experiments.soft_tksa.model import AdaIR as Donor
from experiments.sparse_attention.operators import SparseChannelAttention
from experiments.decoder_tksa20.runtime import register
from experiments.decoder_tksa20.run import parser,configuration,command,checkpoint_status,evaluation_commands
from experiments.decoder_tksa20.train import CompleteDecoderExperiment

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def test_full_model_has_exactly20_sparse_attention_blocks_in_complete_restoration_path():
    model=AdaIR()
    assert {name:len(getattr(model,name)) for name in RESTORATION_STAGES}==dict(decoder_level3=6,decoder_level2=6,decoder_level1=4,refinement=4)
    assert all(isinstance(b.attn,SparseChannelAttention) for n in RESTORATION_STAGES for b in getattr(model,n))
    assert sum(isinstance(m,SparseChannelAttention) for m in model.modules())==20
    assert len(model.added_targets)==19
    assert not any(isinstance(b.attn,SparseChannelAttention) for n in ('encoder_level1','encoder_level2','encoder_level3','latent') for b in getattr(model,n))


def test_donor_weights_and_exact_dense_start_preserved_then_native_recursive_resume():
    source=Donor(configuration='soft_tksa_soft',**TINY).eval();model=AdaIR(**TINY).eval()
    result=model.load_state_dict(source.state_dict(),strict=False)
    assert not result.unexpected_keys and all(k.startswith(model.allowed_missing_from_original()) for k in result.missing_keys)
    assert len(model.added_targets)==5
    for key,value in source.state_dict().items():torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
    x=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(model(x),source(x),atol=0,rtol=0)
    model.set_multiscale_progress(.5)
    assert model.refinement[0].attn._progress==.5 and model.get_submodule(EXISTING)._progress==1.
    outer=nn.Module();outer.net=model
    clone=nn.Module();clone.net=AdaIR(**TINY).eval();clone.load_state_dict(outer.state_dict())
    assert clone.net.refinement[0].attn._progress==.5
    with torch.no_grad():torch.testing.assert_close(clone.net(x),model(x),atol=0,rtol=0)
    bad=Decoder16(configuration='multiscale_tksa_all',**TINY).state_dict()
    with pytest.raises(RuntimeError,match='16-layer'):model.load_state_dict(bad,strict=False)
    corrupt=dict(model.state_dict());corrupt.pop('refinement.0.attn.qkv.weight')
    with pytest.raises(RuntimeError):model.load_state_dict(corrupt)


@pytest.mark.parametrize('bf16',(False,True))
def test_refinement_and_all_other_sparse_layers_get_finite_gradients(bf16):
    model=AdaIR(**TINY).train();model.set_multiscale_progress(1.)
    x=torch.rand(2,3,32,32)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):loss=F.l1_loss(model(x).float(),torch.rand_like(x))
    loss.backward()
    for name in (*model.added_targets,EXISTING):
        p=model.get_submodule(name).mixture_logits
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
    assert model.refinement[0].attn.qkv.weight.grad.abs().sum()>0


def test_cli_emits_new20_layer_variant_and_preserves_five_task_recipe():
    args=parser().parse_args([])
    assert args.epochs==40 and args.sparse_updates==1536 and '20' in args.tag
    # Framework reuse is bound only while the new entry point runs.
    from experiments.multiscale_tksa import run as parent
    from experiments.decoder_tksa20 import run
    from experiments.decoder_tksa20.runtime import VARIANTS,source_digest
    old={k:getattr(parent,k) for k in ('VARIANTS','source_digest')}
    try:
        parent.VARIANTS=VARIANTS;parent.source_digest=source_digest
        cfg=configuration(args)
        argv=command(cfg,Path('/tmp/configuration.json'))
    finally:
        for key,value in old.items():setattr(parent,key,value)
    assert cfg['attention_blocks']==20 and cfg['new_sparse_blocks']==19
    assert cfg['replacement_stages']==list(RESTORATION_STAGES)
    assert argv[3]=='experiments.decoder_tksa20.train'
    assert argv[argv.index('--model-variant')+1]=='cart_ablation_decoder_tksa20_all'
    assert argv[argv.index('--de-type')+1:argv.index('--five-task-profile')]==['denoise_25','derain','dehaze','deblur','enhance']


def test_resume_rejects16_layer_metadata_and_validates20_progress_buffers(tmp_path):
    from test_value_source_resume import snapshot
    cfg,early,_=snapshot(0,tmp_path);_,pure,best=snapshot(3,tmp_path)
    cfg.update(arm='all',sparse_updates=1536,validation_cases=370)
    for cp,progress in ((early,.25),(pure,1.)):
        cp['hyper_parameters'].update(multiscale_tksa_version=1,decoder_tksa20_version=1,study_configuration=cfg)
        state=cp['state_dict'];state['net._decoder_tksa20_version']=torch.tensor(1);state['net._multiscale_progress']=torch.tensor(progress)
        for stage,count in [('decoder_level3',6),('decoder_level2',6),('decoder_level1',4),('refinement',4)]:
            for i in range(count):state[f'net.{stage}.{i}.attn.sparse_progress']=torch.tensor(1. if (stage,i)==('decoder_level1',2) else progress)
        val=cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current'];val.update({k:370 for k in val})
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt');assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(pure,best);assert checkpoint_status(cfg,tmp_path)[0]==best
    pure['state_dict'].pop('net.refinement.3.attn.sparse_progress');torch.save(pure,best)
    with pytest.raises(RuntimeError,match='exactly20'):checkpoint_status(cfg,tmp_path)


def test_native_training_class_preserves_optimizer_and_refinement_trainability(tmp_path,monkeypatch):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    from experiments.multiscale_tksa import run as parent_run
    from experiments.decoder_tksa20.runtime import VARIANTS
    register()
    monkeypatch.setattr(parent_run,'VARIANTS',VARIANTS)
    reference=tmp_path/'official.ckpt';source=tmp_path/'donor.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference)
    torch.save(Donor(configuration='soft_tksa_soft',**TINY).state_dict(),source)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(**TINY))
    cfg=dict(arm='all',epochs=40,run_name='toy',source_epoch=40,source_checkpoint=str(source),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,sparse_updates=1536,
        five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',training_data_sha256='toy',official_sha256='toy',
        report_directory=str(tmp_path/'reports'))
    # Build the common option set; the model factory is deliberately mocked.
    p=shared.build_parser();p.add_argument('--study-config',type=Path);p.add_argument('--five-task-profile')
    args=p.parse_args(command(cfg,tmp_path/'cfg.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr')
    kwargs={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kwargs[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise AssertionError(name)
    module=CompleteDecoderExperiment(**kwargs,study_configuration=cfg)
    module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    opt=module.configure_optimizers()['optimizer']
    assert module.net.refinement[0].attn.qkv.weight.requires_grad
    assert not module.net.encoder_level1[0].attn.qkv.weight.requires_grad
    assert {g['name']:g['lr'] for g in opt.param_groups}==dict(frequency_shared=5e-6,new_modules=5e-5,main_backbone=2e-6)
    module._optimizer_attempted_steps=1535;module._optimizer_successful_steps=1535
    module.net.set_multiscale_progress(1535/1536)
    image=torch.rand(1,3,32,32)
    module.training_step(((['a'],torch.tensor([1])),image,torch.rand_like(image)),0).backward()
    module.on_before_optimizer_step(opt);opt.step();module._optimizer_attempted_steps+=1
    assert module.net.fully_sparse and module.net.refinement[0].attn._progress==1.
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=1536)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    assert module.hparams.decoder_tksa20_version==1
