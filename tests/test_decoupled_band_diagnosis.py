import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.coherent_band_recovery.operators import BandSpatialRecovery
from experiments.decoupled_band_recovery.operators import DecoupledRecovery
from experiments.decoupled_band_recovery.diagnose_inference import probe,summarize,outliers,select_samples


def test_portable_samples_keep_exact_noise_and_targets_across_paths(tmp_path):
    from experiments.decoupled_band_recovery.export_inference import lossless_uint8
    from experiments.decoupled_band_recovery.diagnose_inference import portable_samples
    from experiments.coherent_band_recovery.training import identity
    from experiments.local_band_transfer_v2.cached_validation import content_identity
    cfg=dict(patch_size=16,train_root="/server/path")
    pixels=torch.randint(0,256,(2,3,16,16),dtype=torch.uint8)
    x,y=pixels.float().div(255).unbind(0)
    assert torch.equal(lossless_uint8(x),pixels[0])
    path=tmp_path/"samples.pt"
    saved=dict(version=1,seed=3,training_recipe_sha256=identity(cfg),encoding="lossless_uint8_div255",
               samples=[dict(dataset_index=15,content_sha256=content_identity(x,y))],pairs=pixels[None])
    torch.save(saved,path)
    samples,read=portable_samples(path,cfg,3)
    _,xx,yy=read(15)
    torch.testing.assert_close(xx,x,rtol=0,atol=0);torch.testing.assert_close(yy,y,rtol=0,atol=0)
    with pytest.raises(RuntimeError,match="lossy export"):lossless_uint8(torch.full_like(x,.123456))
    saved['pairs'][0,0,0,0,0]^=1;torch.save(saved,path)
    with pytest.raises(RuntimeError,match="Input tensors changed"):portable_samples(path,cfg,3)


def test_reference_removal_retains_exact_A_R_and_restores_methods_on_exception():
    torch.set_num_threads(2);torch.manual_seed(9)
    op=DecoupledRecovery(BandSpatialRecovery(8),arm="decoupled_local")
    nn.init.normal_(op.score[-1].weight,std=.3)
    for value in op.values:nn.init.normal_(value[-1].weight,std=.1)
    fre={f"fre{i}":SimpleNamespace(spatial=op if i==1 else copy.deepcopy(op)) for i in (1,2,3)}
    net=SimpleNamespace(backbone=SimpleNamespace(**fre))
    x,g=torch.randn(1,8,12,14),torch.randn(1,8,12,14)
    native=op(x,g);op.audit="identity_values";reference_only=op(x,g);op.audit="native"
    with probe(net,"without_reference"):
        values_only=op(x,g)
    torch.testing.assert_close(values_only,native-reference_only,rtol=3e-5,atol=1e-6)
    assert "probabilities" not in op.__dict__ and op.audit=="native"
    with probe(net,"fixed_references"):fixed=op(x,g)
    assert float((fixed-values_only).detach().abs().max())>1e-5
    with pytest.raises(RuntimeError):
        with probe(net,"without_reference"):raise RuntimeError("test")
    assert "probabilities" not in op.__dict__ and op.audit=="native"
    torch.testing.assert_close(op(x,g),native,rtol=0,atol=0)


def test_complete_rain_haze_and_reproducible_random_twenty_noise():
    ds=SimpleNamespace(base=SimpleNamespace(sample_ids=[dict(de_type=t) for t in [1]*100+[3]*20+[4]*162]))
    a=select_samples(ds,12);b=select_samples(ds,12);c=select_samples(ds,13)
    assert a==b and a!=c and len(a)==202
    assert a[:20]==list(range(100,120)) and a[40:]==list(range(120,282))


def test_summary_does_not_compare_unpaired_samples_and_outlier_means():
    rows=[]
    for i,delta in enumerate([-1.,-.5,.1,.2,.3,.4,.5,.6,.7,.8,.9]):
        for mode,p in [("common_base",30.),("native",30.+delta),("off",30.+delta+.1)]:
            rows.append(dict(task="dehaze",dataset_index=i,image=str(i),mode=mode,psnr=p,ssim=.9))
    rows.append(dict(task="dehaze",dataset_index=999,image="unpaired",mode="native",psnr=0.,ssim=0.))
    summary=summarize(rows)
    off=next(r for r in summary if r["mode"]=="off")
    assert off["count"]==11 and off["delta_native"]==pytest.approx(.1)
    result=outliers(rows)
    assert result["count"]==11 and result["negative_count"]==2
    assert result["worst"][0]["dataset_index"]==0
    assert result["mean_without_worst10"]==pytest.approx(.9)
