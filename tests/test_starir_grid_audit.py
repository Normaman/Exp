import pytest
import torch

from experiments.starir_grid_audit import intervene, conditions, capture
from experiments.starir_local_frequency.model import StarIR


def tiny():
    torch.set_num_threads(2);torch.manual_seed(7)
    return StarIR('baseline',dim=8,num_blocks=(1,1,1),num_refinement_blocks=1).eval().requires_grad_(False)


@pytest.mark.parametrize('mode',['attn_fft_identity','ffn_fft_identity'])
@torch.inference_mode()
def test_identity_filter_neutralization(mode):
    net=tiny();x=torch.rand(1,3,32,32)
    before=net(x)
    with intervene(net,['encoder_level1'],mode):after=net(x)
    # Official freshly initialized FFT weights are ones. Neutralization must
    # equal native filtering, up to FFT roundtrip floating point error.
    torch.testing.assert_close(after,before,atol=2e-6,rtol=2e-5)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())


@pytest.mark.parametrize('mode',['attn_gain','ffn_gain','spatial_identity','channel_identity'])
@torch.inference_mode()
def test_changes_outputs_without_changing_parameters(mode):
    net=tiny();x=torch.rand(1,3,32,32);state={k:v.clone() for k,v in net.state_dict().items()}
    before=net(x)
    with intervene(net,['decoder_level1'],mode):after=net(x)
    assert not torch.equal(before,after)
    assert torch.equal(net(x),before)
    for key,value in net.state_dict().items():assert torch.equal(value,state[key])


@torch.inference_mode()
def test_capture_and_cleanup_on_error():
    net=tiny();x=torch.rand(1,3,32,32);before=net(x)
    with capture(net) as maps:after=net(x)
    assert torch.equal(after,before) and len(maps)==8
    with pytest.raises(RuntimeError):
        with intervene(net,['decoder_level1'],'attn_fft_identity'):raise RuntimeError('test')
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
    assert len(conditions())==38
