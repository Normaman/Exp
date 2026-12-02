import pytest
import torch

from experiments.coherent_band_recovery.diagnose_trained import (
    capture, neutral_shuffle_check, operation, shuffled_scores,
)
from experiments.coherent_band_recovery.local_audit import state_digest
from experiments.coherent_band_recovery.model import AdaIR
from experiments.coherent_band_recovery.operators import BandSpatialRecovery
from experiments.local_band_transfer_v2.model import AdaIR as V2


@pytest.fixture(autouse=True)
def seeded():
    torch.set_num_threads(2);torch.manual_seed(19)


def test_corrected_shuffle_does_not_move_fixed_boundary_prior():
    check=neutral_shuffle_check()
    assert check['native_rms']==check['corrected_shuffled_scores_rms']==0
    assert check['old_shuffled_weights_rms']>0


@pytest.mark.parametrize('shape',[(1,1),(4,5),(12,13)])
def test_corrected_shuffle_retains_destination_mask_and_prior(shape):
    op=BandSpatialRecovery(8)
    state,guide=torch.randn(1,16,*shape),torch.randn(1,16,*shape)
    p,p0=shuffled_scores(op,state,guide)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p,p0.expand_as(p),rtol=0,atol=0)
    torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]),rtol=1e-6,atol=1e-6)


def test_diagnostic_contexts_restore_methods_and_weights():
    source=V2(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4],
              configuration='fre_replace_v2_proposal').eval()
    net=AdaIR(source).eval()
    x=torch.randn(1,3,32,32)
    before=state_digest(net)
    with torch.no_grad():
        normal=net(x)
        with operation(net,'shuffle_scores'),capture(net) as stats:
            corrected=net(x)
        torch.testing.assert_close(normal,corrected,rtol=0,atol=0)
    for level in (1,2,3):
        op=getattr(net.backbone,f'fre{level}').spatial
        assert op.audit=='native' and 'probabilities' not in op.__dict__
        assert stats[level]['probability_change_rms']==0
        assert stats[level]['learned_spatial_variation_rms']==0
    assert state_digest(net)==before


def test_nonzero_scores_can_be_intervened_without_altering_parameters():
    source=V2(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4],
              configuration='fre_replace_v2_proposal').eval()
    net=AdaIR(source).eval()
    for level in (1,2,3):
        torch.nn.init.normal_(getattr(net.backbone,f'fre{level}').spatial.score[-1].weight,std=.2)
    before=state_digest(net);x=torch.randn(1,3,32,32)
    with torch.no_grad():
        normal=net(x)
        with operation(net,'shuffle_scores'):changed=net(x)
    assert not torch.allclose(normal,changed)
    assert state_digest(net)==before


@pytest.mark.parametrize('shape',[(1,1),(12,13)])
def test_image_shared_scores_preserve_neutral_init(shape):
    from experiments.coherent_band_recovery.diagnose_locality import mean_scores
    op=BandSpatialRecovery(8)
    state,guide=torch.randn(1,16,*shape),torch.randn(1,16,*shape)
    p,p0=mean_scores(op,state,guide)
    torch.testing.assert_close(p,p0.expand_as(p),rtol=0,atol=0)


def test_locality_probe_restores_values_and_methods():
    from experiments.coherent_band_recovery.diagnose_locality import probe
    source=V2(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4],
              configuration='fre_replace_v2_proposal').eval()
    net=AdaIR(source).eval();before=state_digest(net);x=torch.randn(1,3,32,32)
    for mode in ('image_shared_scores','identity_values','shared_scores_identity_values'):
        with torch.no_grad(),probe(net,mode):
            result=net(x)
            assert torch.isfinite(result).all()
        for level in (1,2,3):
            op=getattr(net.backbone,f'fre{level}').spatial
            assert 'probabilities' not in op.__dict__
            assert all(not value._forward_hooks for value in op.values)
    assert state_digest(net)==before
