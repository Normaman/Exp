import copy
import torch
import pytest
from experiments.cross_band_kernel.operators import CrossBandKernel
from experiments.cross_band_kernel.model import AdaIR,optimizer_groups
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.afr_fre.resume_safe import SnapshotSampler


def test_kernel_shape_gradients_and_interventions():
    torch.manual_seed(23)
    core = CrossBandKernel(8,groups=2,row_chunk=2)
    s,l,h = [torch.randn(2,8,5,7,requires_grad=True) for _ in range(3)]
    native = core(s,l,h)
    assert native.shape == s.shape
    native.square().mean().backward()
    for name,p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
        assert p.grad.abs().sum()>0,name
    for mode in ("no_cross","shuffle_condition","flat_spectrum","shuffle_gains"):
        core.audit = mode
        changed = core(s,l,h)
        assert (changed-native).abs().max()>1e-7,mode
    core.audit = "native"
    assert torch.equal(core(s,l,h),native)


def test_cross_band_values_really_transferred():
    core = CrossBandKernel(4,groups=1)
    with torch.no_grad():
        core.kernel_head.weight.zero_();core.kernel_head.bias.zero_()
        core.gain_head.weight.zero_();core.gain_head.bias.zero_()
        core.base_kernel.zero_()
        # Only high -> low; output fusion selects ZL.
        core.base_kernel[1,0,0,0,1,1]=1
        core.fuse.weight.zero_()
        for i in range(4):core.fuse.weight[i,i,0,0]=1
    s,l,h = [torch.randn(1,4,3,5) for _ in range(3)]
    assert torch.allclose(core(s,l,h),h,atol=1e-6)
    core.audit="no_cross"
    assert core(s,l,h).abs().max()==0


def test_complete_three_scale_replacement_and_source_loading():
    opts = dict(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source = Source(**opts)
    state = copy.deepcopy(source.state_dict())
    net = AdaIR(**opts,source_state=state)
    for i in (1,2,3):
        fre = getattr(net,f"fre{i}")
        assert not hasattr(fre.guide,"frequency_refine")
        assert not hasattr(fre.guide,"channel_cross_agg")
        assert torch.equal(fre.guide.conv1.weight,state[f"fre{i}.conv1.weight"])
        assert torch.equal(fre.para1,state[f"fre{i}.para1"])
    assert torch.equal(net.output.weight,state["output.weight"])
    groups = optimizer_groups(net,5e-6,1e-5,5e-5)
    assert len(groups)==3 and all(p.requires_grad for p in net.parameters())
    net.eval()
    image = torch.rand(1,3,32,32)
    assert net(image).shape==image.shape
    restored = AdaIR(**opts)
    restored.load_state_dict(net.state_dict(),strict=True)
    assert torch.equal(restored.eval()(image),net(image))
    with pytest.raises(RuntimeError):net.load_state_dict(state)


def test_epoch_snapshot_same_after_resume():
    samples = [{"de_type":t} for t in (1,3,4,5,6)]
    a = SnapshotSampler(samples,32,27);a.set_epoch(7)
    iterator=iter(a)
    first=next(iterator)
    a.set_epoch(8)
    continuous=[first,*iterator]
    b = SnapshotSampler(samples,32,27);b.set_epoch(7)
    assert continuous==list(b)
