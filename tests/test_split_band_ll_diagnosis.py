import importlib.util
from pathlib import Path

import pytest
import torch

from experiments.split_band_recovery.model import AdaIR

spec = importlib.util.spec_from_file_location("ll_diagnosis",Path(__file__).resolve().parents[1]/"scripts/diagnose_split_band_ll.py")
diagnosis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnosis)


@pytest.mark.parametrize("shape",[(1,3,32,32),(2,3,32,48)])
def test_cached_prefix_matches_complete_forwards_and_restores_audit(shape):
    torch.manual_seed(3)
    net = AdaIR(dim=8,num_blocks=[3,2,1,1],num_refinement_blocks=1,heads=[1,1,2,4]).eval()
    with torch.no_grad():
        for i in (1,2,3):
            fre = getattr(net,f"fre{i}")
            fre.para1.fill_(.1)
            fre.para2.fill_(.2)
            for layer in (*fre.core.intra_outputs,*fre.core.cross_outputs):
                layer.weight.normal_(std=.03)
    image = torch.rand(shape)
    with torch.inference_mode():
        results = diagnosis.cached_predictions(net,image)
        for case,levels in diagnosis.CASES.items():
            net.set_intervention("no_ll_intra" if levels else "native",levels or (1,2,3))
            full = net(image)
            assert torch.equal(full,results[case]),case
        net.set_intervention("native")
    assert all(getattr(net,f"fre{i}").core.audit=="native" for i in (1,2,3))


def test_aggregation_is_paired_and_records_outlier_direction():
    rows=[]
    for change in (.1,-.2,.4):
        cases={case:dict(psnr=30+(0 if case=="native" else change),ssim=.9,
                        keep_gradient_mae=.01,affected_pixel_mse=.001,flat_pixel_mse=.0001)
               for case in diagnosis.CASES}
        rows.append(dict(task="derain",cases=cases,source_reference=dict(psnr=31,ssim=.95)))
    result=diagnosis.aggregate(rows)["derain"]
    assert result["no_ll_all"]["count"]==3
    assert result["no_ll_all"]["positive_count"]==2
    assert result["no_ll_all"]["delta_psnr"]==pytest.approx(.1)
    assert result["native"]["delta_source_psnr"]==pytest.approx(-1)
