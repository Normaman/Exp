"""Synthetic CPU wiring/migration check; NEVER a training or efficacy test."""
import argparse
import json

import torch
from torch import nn

from .model import AdaIR
from experiments.local_band_transfer_v2.model import AdaIR as V2
from experiments.local_band_transfer_v2.diagnose import intervention


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full-size",action="store_true",help="Full-size network, still synthetic 32px images")
    args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(20261202)
    options={} if args.full_size else dict(dim=8,num_blocks=[1,1,1,1],num_refinement_blocks=1,heads=[1,1,2,4])
    source=V2(configuration="fre_replace_v2_proposal",**options).eval()
    # Not a checkpoint; activate the base for a meaningful migration check.
    with torch.no_grad():
        for level in (1,2,3):
            fre=getattr(source,f"fre{level}")
            fre.para1.fill_(.3)
            nn.init.normal_(fre.frequency_refine.band_update[-1].weight,std=.01)
    image,target=torch.rand(1,3,32,32),torch.rand(1,3,32,32)
    with torch.no_grad(),intervention(source,"zero_messages"):
        expected=source(image)
    report={"synthetic_only":True,"optimizer_steps":0,"performance_claim":False,
            "full_size":args.full_size,"source_parameters":sum(p.numel() for p in source.parameters()),"arms":{}}
    for basis in ("polyphase","haar"):
        torch.manual_seed(20261202)
        net=AdaIR(source,basis=basis).eval()
        output=net(image)
        gap=float((output.detach()-expected).abs().max())
        torch.testing.assert_close(output,expected,rtol=1e-5,atol=2e-6)
        (output-target).abs().mean().backward()
        norms={f"fre{level}":float(getattr(net.backbone,f"fre{level}").spatial.score[-1].weight.grad.norm())
               for level in (1,2,3)}
        if not all(v>0 for v in norms.values()):raise RuntimeError("Dead first-backward score head")
        report["arms"][basis]=dict(parameters=sum(p.numel() for p in net.parameters()),
                                  initial_max_abs_gap_vs_zero_message_source=gap,first_score_head_grad_norm=norms)
        del net,output
    if len({v["parameters"] for v in report["arms"].values()})!=1:raise RuntimeError("Capacity control mismatch")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
