"""Explicitly accept an already fitted candidate WITHOUT changing its gate result.

CPU-only export/verification; never launches fitting, evaluation or training.
Original failed reports/checkpoints remain immutable. A fresh training tag uses
the accepted tensor artifact, not a relaxed threshold or old-code resume.
"""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path

import torch

from .model import AdaIR,VERSION
from .runtime import atomic_checkpoint,atomic_json,digest,file_digest
from .transfer import original_state,shared_recipe,is_replacement_key

KIND='conditional_aflb_explicit_acceptance_v1'


def validate_modules(modules,recipe,source=None):
    with torch.device('meta'):
        reference=AdaIR(arm='unconditioned',max_width=recipe['max_width'],window=recipe['window'],
                        row_chunk=recipe['row_chunk'])
    expected={k:v for k,v in reference.state_dict().items() if is_replacement_key(k)}
    if set(modules)!=set(expected):raise RuntimeError('Accepted state must contain exactly three complete V2 replacement modules')
    for key,value in modules.items():
        if not isinstance(value,torch.Tensor) or value.shape!=expected[key].shape or value.dtype!=expected[key].dtype:
            raise RuntimeError(f'Accepted module shape/dtype mismatch: {key}')
        if not torch.isfinite(value).all():raise RuntimeError(f'Nonfinite accepted module tensor: {key}')
        if key.endswith(('spatial.condition_qk.weight','spectral.condition_coefficients.2.weight',
                         'spectral.condition_coefficients.2.bias')) and torch.count_nonzero(value):
            raise RuntimeError('Shared B/E conditional output heads must remain zero at acceptance')
    if source is not None:
        for name in ('fre1','fre2','fre3'):
            for target,original in (('skip_scale','para2'),('residual_scale','para1')):
                if not torch.equal(modules[name+'.'+target].reshape(-1),source[name+'.'+original].reshape(-1)):
                    raise RuntimeError('Copied source scales changed during fitting; inspect migration before acceptance')


def read_artifact(path,expected_sha=None):
    path=Path(path)
    if expected_sha is not None and file_digest(path)!=expected_sha:
        raise RuntimeError('Accepted initialization artifact content changed')
    payload=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    record=payload.get('acceptance',{})
    if payload.get('kind')!=KIND or record.get('version')!=VERSION or record.get('accepted_with_regression') is not True:
        raise RuntimeError('Expected an explicitly accepted V2 regression artifact')
    if record.get('acceptance_id')!=digest({k:v for k,v in record.items() if k!='acceptance_id'}):
        raise RuntimeError('Acceptance metadata changed')
    if record.get('threshold_passed') is not False or not math.isfinite(record.get('worst_delta',float('nan'))):
        raise RuntimeError('Acceptance must retain the original finite failed-gate result')
    return payload


def artifact_identity(path):
    """Read-only metadata for dry-run: no model/GPU initialization."""
    path=Path(path).resolve(strict=True);sha=file_digest(path)
    record=read_artifact(path,sha)['acceptance']
    return dict(path=str(path),sha256=sha,acceptance_id=record['acceptance_id'],
        selected_fit_step=record['selected_step'],threshold_passed=False,accepted_with_regression=True,
        delta_psnr=record['delta_psnr'])


def verify_recipe(cfg,payload):
    ignored={'code_sha256','initialization','accepted_preparation'}
    current={k:v for k,v in shared_recipe(cfg).items() if k not in ignored}
    original={k:v for k,v in payload['original_recipe'].items() if k not in ignored}
    if current!=original:
        differing=sorted(k for k in current.keys()|original.keys() if current.get(k)!=original.get(k))
        raise RuntimeError(f'Accepted fitting/training data or recipe differs: {differing}; do not silently import')


def load_for_training(cfg,source,directory):
    identity=cfg['accepted_preparation'];payload=read_artifact(identity['path'],identity['sha256'])
    if artifact_identity(identity['path'])!=identity:raise RuntimeError('Accepted artifact identity mismatch')
    verify_recipe(cfg,payload)
    if payload['acceptance']['source_sha256']!=cfg['source_sha256']:
        raise RuntimeError('Accepted fitting used a different original checkpoint')
    validate_modules(payload['modules_state'],cfg,source)
    directory=Path(directory)
    # New-run provenance only; never rewrite the original failed report.
    report=dict(payload['original_report'],accepted_with_regression=True,threshold_passed=False,
                acceptance=payload['acceptance'],accepted_artifact=identity,
                note='Explicitly accepted residual migration damage; no additional fitting and no claim that the original gate passed')
    target=directory/'report.json'
    if target.exists() and json.loads(target.read_text())!=report:raise RuntimeError('Changed accepted initialization provenance')
    atomic_json(target,report)
    return payload['modules_state']


def export(preparation_dir,output,expected_step,reason,accept_regression=False):
    if not accept_regression:raise ValueError('Explicit --accept-regression is required; the gate was NOT passed')
    if not reason.strip():raise ValueError('An explicit acceptance reason is required')
    preparation_dir=Path(preparation_dir).resolve(strict=True);output=Path(output)
    if output.exists() or output.with_suffix('.json').exists():raise FileExistsError('Do not overwrite an acceptance artifact')
    recipe=json.loads((preparation_dir/'configuration.json').read_text())
    report=json.loads((preparation_dir/'report.json').read_text());checkpoint=preparation_dir/'fit-last.ckpt'
    before=file_digest(checkpoint);saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    if recipe['version']!=VERSION or saved['recipe_sha256']!=digest(recipe) or report['recipe_sha256']!=digest(recipe):
        raise RuntimeError('Fitting report, recipe and checkpoint do not match')
    if saved['best']!=report['best'] or report.get('passed') is not False:
        raise RuntimeError('Expected the saved, reported failed-gate best candidate')
    best=saved['best']
    if best['step']!=expected_step or report.get('selected_step')!=expected_step:
        raise RuntimeError('Selected fitting step differs from explicit approval')
    if best['step']>saved['step'] or best['step']>recipe['fit_steps']:raise RuntimeError('Invalid selected fitting step')
    if not all(math.isfinite(v) for v in best['delta_psnr'].values()):raise RuntimeError('Nonfinite migration metric')
    if best['worst_delta']!=min(best['delta_psnr'].values()):raise RuntimeError('Inconsistent worst-task metric')
    state=original_state(recipe);modules=saved['best_state']
    validate_modules(modules,recipe,state)
    if before!=file_digest(checkpoint):raise RuntimeError('Fitting checkpoint changed during acceptance')
    record=dict(version=VERSION,accepted_at_utc=datetime.now(timezone.utc).isoformat(),
        accepted_with_regression=True,threshold_passed=False,reason=reason,
        source_preparation_dir=str(preparation_dir),source_fit_sha256=before,
        source_recipe_sha256=digest(recipe),source_report_sha256=file_digest(preparation_dir/'report.json'),
        source_sha256=recipe['source_sha256'],selected_step=expected_step,
        original_tolerance=recipe['fit_tolerance'],delta_psnr=best['delta_psnr'],worst_delta=best['worst_delta'])
    record['acceptance_id']=digest(record)
    atomic_checkpoint(output,dict(kind=KIND,acceptance=record,modules_state=modules,
        original_recipe=recipe,original_report=report))
    atomic_json(output.with_suffix('.json'),dict(acceptance=record,artifact_sha256=file_digest(output)))
    print(json.dumps(artifact_identity(output),ensure_ascii=False,indent=2),flush=True)
    print('Accepted tensors exported on CPU; NO fitting or formal training started.',flush=True)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preparation-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-step',type=int,required=True)
    p.add_argument('--reason',required=True)
    p.add_argument('--accept-regression',action='store_true')
    args=p.parse_args();export(args.preparation_dir,args.output,args.expected_step,args.reason,args.accept_regression)


if __name__=='__main__':main()
