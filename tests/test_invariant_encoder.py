import copy
import inspect
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from experiments.invariant_encoder.model import AdaIR,ARMS
from experiments.invariant_encoder.operators import EncoderStructureAttention,clean_relations,windows,reference_mask
from experiments.invariant_encoder.data import PairedSampler,PairedDataset
from experiments.invariant_encoder.losses import aligned_pair,relation_alignment,bounded_auxiliary_weight
from experiments.invariant_encoder.run import parser,configuration,command,checkpoint_status
from experiments.invariant_encoder.train import InvariantEncoderExperiment
from experiments.invariant_encoder.runtime import register
from experiments.spatial_frequency.model import AdaIR as Dual
from experiments.multiscale_tksa.data import TASKS,TASK_IDS,FiveTaskDataset

torch.set_num_threads(2)
TINY=dict(dim=8,num_blocks=[3,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])


def source():
    m=Dual(configuration='spatial_frequency_dual',**TINY).eval();m.set_fusion_progress(1.)
    with torch.no_grad():
        for s in ('fre1','fre2','fre3'):
            getattr(m,s).legacy.para1.fill_(.5);getattr(m,s).fusion.fuse.weight.normal_(std=.02)
    return m


def dataset_args(split='train',arm='aligned'):
    from train_experiment import build_parser
    a=build_parser().parse_args([])
    a.de_type=list(TASKS);a.seed=20261013;a.dataset_split=split;a.validation_fraction=.1;a.patch_size=32
    a.samples_per_epoch=3072;a.five_task_profile='uniform_five';a.encoder_study_arm=arm;a.initial_sampler_epoch=53
    return a


def test_sampler_exact_family_quotas_pair_positions_and_native_epoch_reconstruction():
    records=[dict(de_type=t,clean_id=str(i)) for t in TASK_IDS for i in range(3)]
    same=PairedSampler(records,3072,13,paired=True);independent=PairedSampler(records,3072,13,paired=False)
    same.set_epoch(53);independent.set_epoch(53);a=list(same);b=list(independent)
    assert len(a)==3072 and [k[1] for k in a]==list(range(3072))
    tasks=lambda keys:[1 if k[3]==2 else records[k[0]]['de_type'] for k in keys]
    assert tasks(a)==tasks(b)
    count=Counter(tasks(a));assert max(count.values())-min(count.values())<=1
    assert sum(k[3]==1 for k in a)==307 and sum(k[3]==2 for k in a)==307
    for i in range(0,len(a),2):
        if a[i][3]==1:assert a[i+1][0]==a[i][0] and a[i+1][3]==2
    assert list(same)==a
    same.set_epoch(54);assert list(same)!=a


def test_real_paired_crops_are_identical_gt_distinct_inputs_and_do_not_leak_rng():
    d=PairedDataset(dataset_args());keys=list(d.sampler);i=next(i for i,k in enumerate(keys) if k[3]==1)
    py,npstate,ts=random.getstate(),np.random.get_state(),torch.get_rng_state()
    a,b=d[keys[i]],d[keys[i+1]]
    assert a[0][1:]==[3,keys[i][1]//2] and b[0][1:]==[1,keys[i][1]//2]
    torch.testing.assert_close(a[2],b[2],atol=0,rtol=0);assert not torch.equal(a[1],b[1])
    assert random.getstate()==py and torch.equal(torch.get_rng_state(),ts)
    for x,y in zip(np.random.get_state(),npstate):assert np.array_equal(x,y)
    # Reconstruction of either view is independent of cache/prefetch order.
    torch.testing.assert_close(d[keys[i+1]][1],b[1],atol=0,rtol=0)
    base=PairedDataset(dataset_args(arm='control'));control_keys=list(base.sampler)
    torch.testing.assert_close(base[control_keys[i]][1],a[1],atol=0,rtol=0)
    assert base[control_keys[i+1]][0][2]==-1
    loader=DataLoader(d,batch_size=2,sampler=d.sampler,num_workers=2)
    for j,(metadata,x,y) in enumerate(loader):
        if aligned_pair(metadata):torch.testing.assert_close(y[0],y[1],atol=0,rtol=0);break
        if j>20:pytest.fail('No paired batch in real worker path')


def test_validation_inventory_and_inputs_are_unchanged_and_rain_scenes_disjoint():
    args=dataset_args('validation');a=PairedDataset(args);b=FiveTaskDataset(args)
    assert len(a)==len(b)==370
    for index in (0,100,200,369):
        x,y=a[index],b[index];assert x[0][1]==y[0][1]
        torch.testing.assert_close(x[1],y[1],atol=0,rtol=0);torch.testing.assert_close(x[2],y[2],atol=0,rtol=0)
    from utils.dataset_utils import validation_group_key
    train=PairedDataset(dataset_args())
    keys=lambda d:{validation_group_key(s) for s in d.sample_ids if s['de_type']==3}
    assert keys(a).isdisjoint(keys(train))


@pytest.mark.parametrize('arm',ARMS)
def test_exact_source_start_structure_replacements_and_recursive_resume(arm):
    donor=source();m=AdaIR(configuration='invariant_encoder_'+arm,**TINY).eval()
    result=m.load_state_dict(donor.state_dict(),strict=False)
    assert not result.unexpected_keys and all(k.startswith(m.allowed_missing_from_original()) for k in result.missing_keys)
    assert sum(isinstance(x,EncoderStructureAttention) for x in m.modules())==(2 if arm in ('match','aligned') else 0)
    x=torch.rand(1,3,32,48)
    with torch.no_grad():torch.testing.assert_close(m(x),donor(x),atol=0,rtol=0)
    m.set_fusion_progress(.5);outer=nn.Module();outer.net=m;clone=nn.Module();clone.net=AdaIR(configuration='invariant_encoder_'+arm,**TINY).eval()
    clone.load_state_dict(outer.state_dict())
    with torch.no_grad():torch.testing.assert_close(outer.net(x),clone.net(x),atol=0,rtol=0)
    assert float(m._fusion_progress)==1.
    corrupt=dict(donor.state_dict());corrupt.pop('output.weight')
    with pytest.raises(RuntimeError):m.load_state_dict(corrupt,strict=False)


def test_live_matching_controls_values_and_native_inference_needs_no_clean_image():
    m=AdaIR(configuration='invariant_encoder_aligned',**TINY).eval();m.load_state_dict(source().state_dict(),strict=False);m.set_fusion_progress(1.)
    x=torch.rand(1,3,32,48)
    with torch.no_grad():
        native=m(x)
        for mode in ('uniform','shuffle','oracle','enc1:uniform','enc2:uniform'):
            m.set_audit_mode(mode)
            changed=m(x,oracle_clean=torch.rand_like(x) if mode=='oracle' else None)
            assert torch.isfinite(changed).all() and (changed-native).square().mean()>0,mode
        m.set_audit_mode('oracle')
        with pytest.raises(RuntimeError,match='explicit clean'):m(x)
        m.set_audit_mode('native');torch.testing.assert_close(m(x),native,atol=0,rtol=0)


@pytest.mark.parametrize('bf16',(False,True))
def test_auxiliary_gradient_is_confined_to_structure_heads_main_loss_updates_encoder(bf16):
    m=AdaIR(configuration='invariant_encoder_aligned',**TINY).train();m.load_state_dict(source().state_dict(),strict=False);m.set_fusion_progress(1.)
    x=torch.rand(2,3,32,32);clean=torch.rand(1,3,32,32).repeat(2,1,1,1)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):out,features=m(x,return_features=True);aux=relation_alignment(m,features,clean)
    aux.backward()
    assert m.patch_embed.proj.weight.grad is None
    for n,p in m.named_parameters():
        if p.grad is not None:assert '.structure' in n and torch.isfinite(p.grad).all(),n
    assert m.get_submodule(m.targets[0]).structure.stem.weight.grad.abs().sum()>0
    m.zero_grad(set_to_none=True)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):loss=F.l1_loss(m(x).float(),clean)
    loss.backward()
    assert m.patch_embed.proj.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_teacher_masks_self_and_padding_and_retains_brightness_compatibility():
    image=torch.ones(1,3,8,8)*.2;two=image.clone();two[:,:,:,4:]=.8
    a=clean_relations(image,(8,8));b=clean_relations(two,(8,8))
    assert torch.isfinite(a).all() and a.diagonal(dim1=-2,dim2=-1).max()==0
    assert (a-b).abs().sum()>0
    for size in [(1,1),(3,5),(9,13)]:
        t=clean_relations(image,size);torch.testing.assert_close(t.sum(-1),torch.ones_like(t.sum(-1)),atol=2e-6,rtol=0)
        assert torch.isfinite(t).all()
    rec=torch.tensor(.02,requires_grad=True);aux=torch.tensor(3.,requires_grad=True)
    weight=bounded_auxiliary_weight(rec,aux,.01,1.)
    assert not weight.requires_grad and weight*aux<=.05*rec+1e-9


def test_match_and_aligned_have_identical_capacity_and_initial_parameters():
    donor=source().state_dict();a=AdaIR(configuration='invariant_encoder_match',**TINY);b=AdaIR(configuration='invariant_encoder_aligned',**TINY)
    a.load_state_dict(donor,strict=False);b.load_state_dict(donor,strict=False)
    for n,p in a.named_parameters():torch.testing.assert_close(p,dict(b.named_parameters())[n],atol=0,rtol=0)


def test_cli_fully_unfreezes_encoder_without_changing_image_budget():
    args=parser().parse_args([]);cfg=configuration(args,'aligned');argv=command(cfg,Path('/tmp/encoder.json'))
    assert cfg['source_epoch']==40+cfg['source_completed_epochs'] and cfg['backbone_scope']=='all'
    assert argv[3]=='experiments.invariant_encoder.train'
    assert argv[argv.index('--cart-backbone-scope')+1]=='all'
    assert argv[argv.index('--batch-size')+1]=='2' and argv[argv.index('--samples-per-epoch')+1]=='3072'
    assert cfg['relation_weight']==.01 and cfg['migration_updates']==3072


def test_native_checkpoint_selection_migration_and_optimizer_state(tmp_path):
    from test_value_source_resume import snapshot
    cfg,early,_=snapshot(0,tmp_path);_,pure,best=snapshot(3,tmp_path)
    cfg.update(arm='aligned',migration_updates=1536,validation_cases=370)
    for cp,progress in [(early,.25),(pure,1.)]:
        cp['hyper_parameters'].update(invariant_encoder_version=1,study_configuration=cfg)
        cp['state_dict']['net._encoder_progress']=torch.tensor(progress)
        p=cp['loops']['fit_loop']['epoch_loop.val_loop.batch_progress']['current'];p.update({k:370 for k in p})
    early['callbacks']['best'].update(best_model_path='',best_k_models={},best_model_score=None)
    torch.save(early,tmp_path/'last.ckpt');assert checkpoint_status(cfg,tmp_path)[0]==tmp_path/'last.ckpt'
    torch.save(pure,best);assert checkpoint_status(cfg,tmp_path)[0]==best
    pure['state_dict']['net._encoder_progress'].fill_(.5);torch.save(pure,best)
    with pytest.raises(RuntimeError):checkpoint_status(cfg,tmp_path)


def test_training_real_scopes_shadow_aux_checkpointing_and_validation(tmp_path,monkeypatch):
    import train_experiment as shared
    import experiments.context_spatial.train as context
    from net.model_frequency_expert_ablation import AdaIR as Official
    reference=tmp_path/'official.ckpt';donor=tmp_path/'dual.ckpt'
    torch.save(Official(configuration='original',**TINY).state_dict(),reference);torch.save(source().state_dict(),donor)
    monkeypatch.setattr(context,'FrequencyAdaIR',lambda **kw:Official(**kw,**TINY))
    monkeypatch.setattr(shared,'build_model',lambda *a,**kw:AdaIR(configuration='invariant_encoder_aligned',**TINY))
    cfg=dict(arm='aligned',epochs=40,run_name='toy',source_epoch=53,source_checkpoint=str(donor),official_checkpoint=str(reference),
        precision='bf16-mixed',lr=5e-6,backbone_lr=2e-6,new_module_lr=5e-5,migration_updates=3072,audit_per_task=1,
        relation_weight=.01,loss='paired_L1_KL',five_task_profile='uniform_five',study_fingerprint='toy',source_sha256='toy',
        training_data_sha256='toy',official_sha256='toy',report_directory=str(tmp_path/'reports'))
    register();p=shared.build_parser();p.add_argument('--study-config',type=Path);p.add_argument('--five-task-profile')
    args=p.parse_args(command(cfg,tmp_path/'cfg.json')[4:])
    mapping=dict(learning_rate='lr',max_epochs='epochs',new_module_learning_rate='new_module_lr',cart_backbone_learning_rate='cart_backbone_lr');kw={}
    for name,param in inspect.signature(shared.AdaIRExperiment.__init__).parameters.items():
        if name=='self':continue
        key=mapping.get(name,name)
        if hasattr(args,key):kw[name]=getattr(args,key)
        elif param.default is inspect.Parameter.empty:raise AssertionError(name)
    module=InvariantEncoderExperiment(**kw,study_configuration=cfg);module.log=lambda *a,**kw:None;module.log_dict=lambda *a,**kw:None
    opt=module.configure_optimizers()['optimizer']
    assert module.net.encoder_level1[0].attn.qkv.weight.requires_grad
    assert module.net.patch_embed.proj.weight.requires_grad
    assert all(not p.requires_grad for n,p in module.net.named_parameters() if '.legacy.channel_cross_agg.' in n)
    module._optimizer_attempted_steps=3071;module._optimizer_successful_steps=3071;module.net.set_fusion_progress(3071/3072)
    clean=torch.rand(1,3,32,32).repeat(2,1,1,1);batch=((['rain','noise'],torch.tensor([3,1]),torch.tensor([0,0])),torch.rand_like(clean),clean)
    module.training_step(batch,0).backward();module.on_before_optimizer_step(opt);opt.step();module._optimizer_attempted_steps+=1
    assert module.net.fully_fused
    cp=dict(hyper_parameters=copy.deepcopy(dict(module.hparams)),state_dict=module.state_dict(),global_step=3072)
    module.on_save_checkpoint(cp);module.on_load_checkpoint(cp)
    module._trainer=SimpleNamespace(sanity_checking=False,current_epoch=9,
        val_dataloaders=SimpleNamespace(dataset=SimpleNamespace(sample_ids=[dict(de_type=t,clean_id=str(t)) for t in TASK_IDS])))
    with torch.no_grad():
        module.on_validation_epoch_start()
        for i,t in enumerate(TASK_IDS):module.validation_step((([str(t)],torch.tensor([t]),torch.tensor([-1])),clean[:1],clean[:1]),i)
        module.on_validation_epoch_end()
    assert len(module._interventions)==30
    assert 'derain_near_clean_structure_mse' in module._region_stats
