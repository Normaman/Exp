import copy
import pytest
import torch

from experiments.relation_mechanism_audit import (
    branch_statistics,capture_projections,center_conditions,center_intervention,parser,
    relation_statistics,robust_stats,robustness_report,run,
)
from experiments.bottleneck_afem.model import AdaIR


def test_spatially_constant_features_have_dc_only_uniform_positive_correlations():
    q=torch.arange(1.,5.)[None,:,None,None].expand(1,4,8,8).clone()
    native=dict(q=q,k=q*.7,v=torch.randn_like(q))
    stats=relation_statistics(native,dict(q=q,k=q),2,torch.ones(2,1,1))
    assert stats['ac_component_norm_balance']==pytest.approx(0.,abs=1e-6)
    assert stats['attention_vs_uniform_row_l1']==pytest.approx(0.,abs=1e-6)
    assert stats['attention_vs_dc_only_row_l1']==pytest.approx(0.,abs=1e-6)
    assert stats['clean_vs_native_payload_relative_rms']==pytest.approx(0.,abs=1e-6)


def test_centered_features_have_ac_only_and_exact_correlation_decomposition():
    torch.manual_seed(19)
    q,k=torch.randn(1,8,6,6),torch.randn(1,8,6,6)
    q-=q.mean((-2,-1),keepdim=True);k-=k.mean((-2,-1),keepdim=True)
    native=dict(q=q,k=k,v=torch.randn_like(q))
    stats=relation_statistics(native,dict(q=q,k=k),2,torch.ones(2,1,1))
    assert stats['ac_component_norm_balance']==pytest.approx(1.,abs=1e-5)
    assert stats['dc_ac_reconstruction_max_abs']<1e-6
    assert stats['clean_vs_native_attention_row_l1']==pytest.approx(0.,abs=1e-6)


@torch.inference_mode()
def test_hooks_are_observational_and_no_clean_values_are_stored():
    torch.set_num_threads(2);torch.manual_seed(19)
    net=AdaIR(configuration='bottleneck_afem_rfem_afem',dim=8,num_blocks=[3,2,2,1],
              num_refinement_blocks=1,heads=[1,2,4,8]).eval().requires_grad_(False)
    weights=copy.deepcopy(net.state_dict());x=torch.rand(1,3,32,48);expected=net(x)
    sites=['fre2.channel_cross_agg','fre3.channel_cross_l']
    with capture_projections(net,sites) as clean:actual=net(x)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert all(set(v)=={'q','k'} for v in clean.values())
    with capture_projections(net,sites,True) as native:net(x)
    assert all({'q','k','v'}.issubset(v) for v in native.values())
    assert {'current','projected_output','fre_output'}.issubset(native[sites[0]])
    module=net.get_submodule(sites[0])
    stats=branch_statistics(native[sites[0]],clean[sites[0]],module,net.fre2)
    assert stats['projection_reconstruction_relative_error']<1e-6
    assert stats['fre_sum_reconstruction_relative_error']<1e-6
    assert stats['clean_ca_delta_to_fre_output_rms']==pytest.approx(0.,abs=1e-6)
    for key,value in net.state_dict().items():torch.testing.assert_close(value,weights[key],rtol=0,atol=0)
    with pytest.raises(RuntimeError,match='intentional'):
        with capture_projections(net,sites):raise RuntimeError('intentional')
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())


def test_robust_stats_expose_a_single_image_reversing_the_mean():
    stats=robust_stats([1.,-.02,-.03,-.01],['a','b','c','d'],100)
    assert stats['mean']>0 and stats['median']<0 and stats['leave_largest_gain_out']<0
    assert stats['leave_one_out_min']<0<stats['leave_one_out_max']


def test_joint_improvements_must_occur_in_the_same_image():
    rows=[]
    for sample,structure,residual in ((0,.08,.12),(1,.12,.08)):
        base=dict(task='derain',sample=sample,scene=str(sample),image=str(sample),psnr=30.,delta_psnr=0.,
                  region_near_clean_structure_mse=.1,region_rain_affected_mse=.1)
        rows.append(dict(base,intervention='native'))
        changed=dict(base,psnr=30.1,delta_psnr=.1,region_near_clean_structure_mse=structure,
                     region_rain_affected_mse=residual)
        rows.extend([dict(changed,intervention='clean_qk__none'),dict(changed,intervention='clean_qk_shuffle__none')])
    report,details=robustness_report(rows,100)
    assert report['configurations'][0]['joint_improvement_images']==0
    assert not any(r['psnr_and_both_regions_improved'] for r in details)


def test_dry_run_writes_nothing(tmp_path):
    output=tmp_path/'out'
    run(parser().parse_args(['--output',str(output),'--dry-run']))
    assert not output.exists()


@torch.inference_mode()
def test_blind_centering_probe_preserves_v_and_beta_zero_and_cleanup():
    from net.model_original import Chanel_Cross_Attention
    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__();self.fre2=torch.nn.Module()
            self.fre2.channel_cross_agg=Chanel_Cross_Attention(4,2,False)
    torch.set_num_threads(2);torch.manual_seed(12)
    net=Holder().eval();module=net.fre2.channel_cross_agg
    x,y=torch.randn(1,4,4,6),torch.randn(1,4,4,6)
    native=module(x,y)
    condition=dict(targets=['fre2'],mode='center',beta=0.)
    with center_intervention(net,condition):torch.testing.assert_close(module(x,y),native,rtol=0,atol=0)
    condition['beta']=1.
    q=module.q_dwconv(module.q(x)).reshape(1,2,2,24)
    k,v=module.kv_dwconv(module.kv(y)).chunk(2,1)
    k,v=k.reshape(1,2,2,24),v.reshape(1,2,2,24)
    q,k=q-q.mean(-1,keepdim=True),k-k.mean(-1,keepdim=True)
    q,k=torch.nn.functional.normalize(q,dim=-1),torch.nn.functional.normalize(k,dim=-1)
    expected=module.project_out((((q@k.transpose(-2,-1))*module.temperature).softmax(-1)@v).reshape(1,4,4,6))
    with center_intervention(net,condition):actual=module(x,y)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    with pytest.raises(RuntimeError,match='intentional'):
        with center_intervention(net,condition):raise RuntimeError('intentional')
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
    cases=center_conditions();assert len(cases)==19 and len({c['name'] for c in cases})==19


@torch.inference_mode()
def test_all_blind_centering_conditions_finite_and_leave_source_weights_unchanged():
    torch.set_num_threads(2);torch.manual_seed(19)
    net=AdaIR(configuration='bottleneck_afem_rfem_afem',dim=8,num_blocks=[3,2,2,1],
              num_refinement_blocks=1,heads=[1,2,4,8]).eval().requires_grad_(False)
    for name in ('fre2','fre3'):net.get_submodule(name).para1.fill_(.4)
    state=copy.deepcopy(net.state_dict());image=torch.rand(1,3,32,48)
    baseline=net(image)
    for case in center_conditions():
        with center_intervention(net,case):actual=net(image)
        assert actual.shape==image.shape and torch.isfinite(actual).all()
        if case['mode']=='native':torch.testing.assert_close(actual,baseline,rtol=0,atol=0)
    for key,value in net.state_dict().items():torch.testing.assert_close(value,state[key],rtol=0,atol=0)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
