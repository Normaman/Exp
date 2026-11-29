import copy
import pytest
import torch
from experiments.grid_stage_localization import conditions,intervene,direction_descriptor,measure
from experiments.fre_attenuation_audit import masks_for
from net.model_frequency_expert_ablation import AdaIR


def tiny():
    torch.set_num_threads(2);torch.manual_seed(14)
    return AdaIR(configuration='frequency',dim=8,num_blocks=[1,1,1,1],
                 num_refinement_blocks=1,heads=[1,1,2,4]).eval().requires_grad_(False)


@torch.inference_mode()
def test_gate_controls_preserve_rms_and_scales_and_cleanup():
    net=tiny();x=torch.rand(1,3,32,32);state=copy.deepcopy(net.state_dict())
    # Explicit gate calls keep test independent of zero learned Fre para1.
    for which in ('channel','spatial'):
        for mode in ('flat','clean'):
            c=dict(name='test',kind='gate',target='fre2',gate=which,mode=mode,mix=.5)
            with intervene(net,c,x) as stats:
                out=net(x)
            assert torch.isfinite(out).all() and len(stats)==1
            assert abs(stats[0]['native_rms']-stats[0]['changed_rms'])<1e-6
    for k,v in net.state_dict().items():torch.testing.assert_close(v,state[k],atol=0,rtol=0)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())


def test_directional_response_identifies_selective_contrast_loss():
    y=torch.arange(32).float()[:,None];x=torch.arange(32).float()[None,:]
    a=.1*torch.sin(x*.7).expand(32,32);b=.1*torch.sin(y*1.1).expand(32,32)
    target=(.5+a+b)[None,None].expand(1,3,-1,-1).clone()
    observed=target.clone();m=masks_for(observed,target,3);roi=(2,2,30,30)
    descriptor=direction_descriptor(target,m,roi)
    perfect=measure(target,observed,target,m,roi,descriptor)
    reduced=measure((.5+.5*a+b)[None,None].expand_as(target),observed,target,m,roi,descriptor)
    assert abs(perfect['direction0_gain']-1)<1e-6 and abs(perfect['direction1_gain']-1)<1e-6
    gains=sorted([reduced['direction0_gain'],reduced['direction1_gain']])
    assert abs(gains[0]-.5)<.08 and abs(gains[1]-1)<.08


def test_bounded_conditions_and_hook_cleanup_on_error():
    items=conditions()
    assert len(items)==41 and len({r['name'] for r in items})==41
    assert sum(r['kind']=='group' for r in items)==16
    net=tiny()
    with pytest.raises(RuntimeError):
        with intervene(net,dict(kind='group',target='decoder_level1',part='ffn',gain=.9),torch.rand(1,3,32,32)):
            raise RuntimeError('intentional')
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
