import copy
import pytest
import torch

from experiments.bottleneck_afem.model import AdaIR
from experiments.relation_source_audit import capture_relations
from experiments.relation_retention_audit import (
    conditions,intervene,paired_effects,parser,run,select_prior_samples,summarize_effects,
)


def tiny():
    torch.set_num_threads(2);torch.manual_seed(19)
    model=AdaIR(configuration='bottleneck_afem_rfem_afem',dim=8,num_blocks=[3,2,2,1],
                num_refinement_blocks=1,heads=[1,2,4,8]).eval().requires_grad_(False)
    for name in ('fre1','fre2','fre3'):model.get_submodule(name).para1.fill_(.4)
    return model


@torch.inference_mode()
def test_gain_one_clean_identity_matches_native_all_stages_and_weights_unchanged():
    net=tiny();x=torch.rand(1,3,32,48);state=copy.deepcopy(net.state_dict())
    native=net(x)
    with capture_relations(net,['fre2']) as cache:net(x)
    for condition in conditions(gains=(1.,)):
        if condition['upstream']=='clean_qk_shuffle':continue
        with intervene(net,condition,cache):actual=net(x)
        torch.testing.assert_close(actual,native,rtol=1e-5,atol=2e-6)
    for key,value in net.state_dict().items():torch.testing.assert_close(value,state[key],rtol=0,atol=0)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())


@torch.inference_mode()
def test_factorial_conditions_finite_and_fre3_uses_decoder_input():
    net=tiny();x,y=torch.rand(1,3,32,48),torch.rand(1,3,32,48)
    with capture_relations(net,['fre2']) as cache:net(y)
    cases=conditions();assert len(cases)==27 and len({c['name'] for c in cases})==27
    for condition in cases:
        with intervene(net,condition,cache) as stats:out=net(x)
        assert out.shape==x.shape and torch.isfinite(out).all()
        assert len(stats)==int(condition['downstream'] is not None)
    condition=dict(upstream='native',downstream='fre3',gain=0.)
    seen=[]
    with intervene(net,condition,cache):
        handle=net.fre3.register_forward_hook(lambda m,i,o:seen.append((i[1].clone(),o.clone())))
        net(x);handle.remove()
    torch.testing.assert_close(seen[0][0],seen[0][1],rtol=0,atol=0)


@torch.inference_mode()
@pytest.mark.parametrize('stage',('decoder_level2','decoder_level1','refinement'))
def test_stage_zero_gain_restores_first_block_input_not_only_last_block_input(stage):
    net=tiny();x=torch.rand(1,3,32,48);seen={}
    sequence=net.get_submodule(stage)
    with intervene(net,dict(upstream='native',downstream=stage,gain=0.),{}):
        a=sequence[0].register_forward_pre_hook(lambda m,i:seen.update(input=i[0].clone()))
        b=sequence[-1].register_forward_hook(lambda m,i,o:seen.update(output=o.clone()))
        net(x);a.remove();b.remove()
    torch.testing.assert_close(seen['input'],seen['output'],rtol=0,atol=0)


def test_hooks_removed_even_after_failure():
    net=tiny()
    with pytest.raises(RuntimeError,match='intentional'):
        with intervene(net,dict(upstream='clean_qk',downstream='refinement',gain=.5),{}):
            raise RuntimeError('intentional')
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())


def test_factorial_effect_excludes_attenuation_main_effect():
    common=dict(task='derain',sample=1,scene='one',image='rain-24.png')
    rows=[]
    for upstream,stage,gain,psnr,error in (
        ('native',None,1.,30.,.1),('clean_qk',None,1.,30.1,.08),
        ('native','fre3',.5,29.,.12),('clean_qk','fre3',.5,29.3,.07)):
        rows.append(dict(**common,upstream=upstream,downstream=stage,gain=gain,
                         psnr=psnr,ssim=.9,region_near_clean_structure_mse=error))
    raw=paired_effects(rows);assert len(raw)==1
    assert raw[0]['interaction_psnr']==pytest.approx(.2)
    assert raw[0]['combined_delta_psnr']==pytest.approx(-.7)
    assert raw[0]['interaction_region_near_clean_structure_mse']==pytest.approx(-.03)
    summary=summarize_effects(raw)
    assert summary[0]['interaction_psnr_ci95_low'] is None


def test_prior_samples_preserve_order_identity_and_tasks():
    class Dataset:sample_ids=[dict(de_type=1,clean_id='a'),dict(de_type=3,clean_id='b')]
    prior=dict(samples=[dict(index=999,de_type=3,clean_id='b'),dict(index=456,de_type=1,clean_id='a')])
    assert select_prior_samples(Dataset(),prior,['derain','denoise_25'],20)==[1,0]
    with pytest.raises(ValueError,match='absent'):
        select_prior_samples(Dataset(),dict(samples=[]),['derain'],20)


def test_dry_run_and_invalid_gains_do_not_write(tmp_path):
    output=tmp_path/'audit'
    run(parser().parse_args(['--output',str(output),'--dry-run']))
    assert not output.exists()
    for gain in ('nan','1.2','-.1'):
        with pytest.raises(ValueError):run(parser().parse_args(['--gains',gain,'--dry-run']))
