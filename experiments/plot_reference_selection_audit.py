"""Summarize frozen diagnostics; shared-gradient heatmaps exclude new gamma."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    if not (args.directory/'complete.json').exists():raise RuntimeError('Audit has not completed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=['latent','decoder_tail','fre3_shared']
    tasks=['denoise','derain','dehaze','deblur','enhance']
    reports=[]
    paths=sorted(args.directory.glob('*/summary.json'))
    fig,axes=plt.subplots(len(groups),len(paths),figsize=(6*len(paths),5*len(groups)),squeeze=False)
    for column,path in enumerate(paths):
        report=json.loads(path.read_text());reference=report['references'];gradients=report['gradients']
        auxiliary=path.parent/'auxiliary_gradients.csv';by_group={}
        if auxiliary.exists():
            for r in csv.DictReader(auxiliary.open()):
                if r['aux_to_reconstruction']:
                    by_group.setdefault(r['group'],[]).append(float(r['aux_to_reconstruction']))
        result=dict(checkpoint=report['checkpoint'],epoch=report['epoch'],
            immutable=all(report[k] for k in ('state_unchanged','checkpoint_unchanged','no_grad_accumulation')),
            reference_effects=[r for r in reference['interventions'] if r['mode'] in ('bypass','clean_descriptor_relations')],
            auxiliary_gradient_ratios={key:dict(min=min(v),median=statistics.median(v),max=max(v)) for key,v in by_group.items()},
            repeated_negative_shared_pairs=[r for r in gradients['pairs'] if r['group'] in groups
                and r['valid_rounds']>=3 and r['negative_rounds']==r['valid_rounds'] and r['mean_cosine']<-.1],
            candidates=reference['candidates'])
        reports.append(result)
        for row,group in enumerate(groups):
            matrix=np.eye(len(tasks))
            for r in gradients['pairs']:
                if r['group']==group:
                    a,b=tasks.index(r['task_a']),tasks.index(r['task_b'])
                    matrix[a,b]=matrix[b,a]=r['mean_cosine'] if r['mean_cosine'] is not None else np.nan
            ax=axes[row,column];plot=ax.imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm')
            ax.set_xticks(range(len(tasks)),tasks,rotation=35,ha='right')
            ax.set_yticks(range(len(tasks)),tasks)
            ax.set_title(path.parent.name+' / '+group)
            for a in range(len(tasks)):
                for b in range(len(tasks)):
                    ax.text(b,a,f'{matrix[a,b]:.2f}',ha='center',va='center',fontsize=9)
            fig.colorbar(plot,ax=ax,fraction=.046,pad=.04)
    fig.suptitle('Raw L1 gradient cosine: mean of 3 training batches per task\nFrozen FP32 checkpoints; local evidence, not a PCGrad effectiveness test',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(args.directory/'shared_gradient_cosines.png',dpi=170)
    fig.savefig(args.directory/'shared_gradient_cosines.pdf')
    plt.close(fig)
    (args.directory/'analysis_summary.json').write_text(json.dumps(dict(models=reports,notes=[
        'Small-sample holdout interventions; no trained wider-search model is being scored.',
        'Broader oracle candidates necessarily improve the metric used to choose them; clean RGB mismatch is also reported.',
        'Auxiliary ratios are groupwise and vary by minibatch. New local_correction includes the scalar gamma.',
        'Repeated negative means negative in three sampled batches, not persistence across training checkpoints.',
        'Joint directional derivatives are for gradient descent, not the saved AdamW optimizer.']),indent=2)+'\n')
    print('Saved analysis and heatmaps:',args.directory)


if __name__=='__main__':main()
