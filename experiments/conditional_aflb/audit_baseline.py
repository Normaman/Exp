"""No-training CPU audit of original versus nonempty-mask control."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import torch
from net.model_original import FreModule
from .mask_control import NonemptyMaskFreModule
from .runtime import ROOT,atomic_json


def audit(patch=128):
    if patch<8 or patch%8:raise ValueError('Patch must be multiple8')
    rows=[]
    with torch.random.fork_rng(devices=[]),torch.inference_mode():
        torch.manual_seed(7)
        for name,divisor in (('fre1',8),('fre2',4),('fre3',2)):
            size=patch//divisor
            original=FreModule(16,4,False).eval()
            control=NonemptyMaskFreModule.from_original(original).eval()
            image=torch.rand(1,3,size,size)
            high,low=original.fft(image);fixed_high,fixed_low=control.fft(image)
            mask=control.low_mask(control.conv1(image))
            rows.append(dict(stage=name,feature_size=[size,size],original_size_factor=size//128,
                original_low_rms=float(low.square().mean().sqrt()),
                control_low_rms=float(fixed_low.square().mean().sqrt()),
                control_low_mask_bins=int(mask.sum()),control_mask_fraction=float(mask.mean()),
                high_response_change_rms=float((high-fixed_high).square().mean().sqrt())))
    source=ROOT/'net/model_original.py'
    module=ast.parse(source.read_text())
    cls=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=='FreModule')
    fft=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='fft')
    function_hash=hashlib.sha256(ast.dump(fft,include_attributes=False).encode()).hexdigest()
    provenance=json.loads((Path(__file__).parent/'official_provenance.json').read_text())
    return dict(kind='Synthetic CPU initialization/geometry audit; NO training or real-image benchmark',
        patch=patch,local_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        official_provenance=provenance,local_fft_ast_sha256=function_hash,
        pinned_official_fft_ast_matches_local=function_hash==provenance['fft_ast_sha256'],
        measurements=rows,conclusion='Nonempty low guide demonstrated, restoration benefit NOT demonstrated',
        interpretation='Do not infer the entire mined low branch is zero: its cross-attention can still read nonzero current-feature V')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--patch-size',type=int,default=128)
    p.add_argument('--output',type=Path,default=ROOT/'experiment_results/conditional_aflb_audit/baseline_mask.json')
    args=p.parse_args();torch.set_num_threads(2)
    result=audit(args.patch_size);atomic_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2));print('Saved',args.output)


if __name__=='__main__':main()
