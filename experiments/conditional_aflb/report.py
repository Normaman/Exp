"""Read-only matched B/E comparison; never selects using a test set."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from .runtime import digest


def matched_reports(directory):
    directory=Path(directory);configs={};histories={}
    for arm in ('unconditioned','joint'):
        path=directory/arm/'configuration.json'
        if not path.exists():raise FileNotFoundError(f'No {arm} recipe yet: {path}')
        cfg=json.loads(path.read_text())
        if cfg['arm']!=arm or cfg['fingerprint']!=digest({k:v for k,v in cfg.items() if k!='fingerprint'}):
            raise ValueError(f'Changed arm/configuration: {path}')
        configs[arm]={k:v for k,v in cfg.items() if k not in ('arm','model_variant','fingerprint')}
        path=directory/arm/'history.json'
        if not path.exists():raise FileNotFoundError(f'No completed epoch: {path}')
        histories[arm]={r['epoch']:r for r in json.loads(path.read_text()) if r.get('validation') is not None}
    if configs['unconditioned']!=configs['joint']:raise ValueError('B/E data, budget, initialization or optimization recipes differ')
    epochs=sorted(set(histories['unconditioned'])&set(histories['joint']))
    if not epochs:raise ValueError('No common validated epoch; do not compare unequal training stages or test-selected checkpoints')
    return histories,epochs


def comparison(directory):
    histories,epochs=matched_reports(directory);epoch=epochs[-1]
    b,e=(histories[arm][epoch]['validation'] for arm in ('unconditioned','joint'))
    if set(b['tasks'])!=set(e['tasks']) or any(b['tasks'][k]['count']!=e['tasks'][k]['count'] for k in b['tasks']):
        raise ValueError('Validation tasks/image counts differ')
    tasks={task:dict(B=row['psnr'],E=e['tasks'][task]['psnr'],delta_E_minus_B=e['tasks'][task]['psnr']-row['psnr'],
                     B_ssim=row['ssim'],E_ssim=e['tasks'][task]['ssim']) for task,row in b['tasks'].items()}
    regions={}
    for task,values in b.get('regions',{}).items():
        for name,row in values.items():
            other=e.get('regions',{}).get(task,{}).get(name)
            if other is None:continue
            if (row['images'],row['pixels'])!=(other['images'],other['pixels']):
                raise ValueError(f'Region masks/support differ: {task}/{name}')
            regions[f'{task}/{name}']=dict(B=row['mse'],E=other['mse'],images=row['images'],pixels=row['pixels'],
                percent_change=(100*(other['mse']/row['mse']-1) if row['mse']>0 else None),lower_is_better=True)
    interventions=defaultdict(list)
    audit_epochs=[i for i in epochs if histories['joint'][i]['validation'].get('condition_interventions')]
    audit_epoch=audit_epochs[-1] if audit_epochs else None
    for row in (histories['joint'][audit_epoch]['validation']['condition_interventions'] if audit_epoch else []):
        interventions[(row['task'],row['mode'])].append(row)
    audits=[dict(task=key[0],mode=key[1],count=len(rows),
        mean_delta_psnr=statistics.mean(r['delta_psnr'] for r in rows),
        mean_absolute_delta_psnr=statistics.mean(abs(r['delta_psnr']) for r in rows),
        mean_output_change_rms=statistics.mean(r['output_change_rms'] for r in rows)) for key,rows in interventions.items()]
    windows={}
    # Compare the same common epochs, not each arm's separately selected best.
    for label,window in (('recent5',epochs[-5:]),('previous5',epochs[-10:-5])):
        if len(window)==5:
            windows[label]=dict(epochs=window,
                B=statistics.mean(histories['unconditioned'][i]['validation']['macro_psnr'] for i in window),
                E=statistics.mean(histories['joint'][i]['validation']['macro_psnr'] for i in window))
            windows[label]['delta_E_minus_B']=windows[label]['E']-windows[label]['B']
    initialization={}
    initial_paths=[Path(directory)/arm/'initial_validation.json' for arm in ('unconditioned','joint')]
    if all(path.exists() for path in initial_paths):
        initial_b,initial_e=(json.loads(path.read_text()) for path in initial_paths)
        if set(initial_b['tasks'])!=set(b['tasks']) or set(initial_e['tasks'])!=set(b['tasks']):
            raise ValueError('Initialization and current validation tasks differ')
        preparation=Path(directory)/'preparation'/'report.json'
        source=json.loads(preparation.read_text()).get('source',{}) if preparation.exists() else {}
        for task,row in b['tasks'].items():
            ib,ie=initial_b['tasks'][task],initial_e['tasks'][task]
            if abs(ib['psnr']-ie['psnr'])>1e-6 or ib['count']!=ie['count']:
                raise ValueError('B/E formal initialization metrics differ; inspect the shared migration before attributing gains')
            initialization[task]=dict(initial_psnr=ib['psnr'],
                B_minus_initial=row['psnr']-ib['psnr'],E_minus_initial=e['tasks'][task]['psnr']-ie['psnr'])
            if task in source:
                initialization[task].update(source_psnr=source[task]['psnr'],
                    B_minus_source=row['psnr']-source[task]['psnr'],
                    E_minus_source=e['tasks'][task]['psnr']-source[task]['psnr'])
    return dict(epoch=epoch,protocol='Matched TRAIN-side fixed crops, not official test; no performance/novelty conclusion from one seed',
        tasks=tasks,macro_delta=e['macro_psnr']-b['macro_psnr'],regions=regions,
        condition_interventions=audits,condition_intervention_epoch=audit_epoch,windows=windows,initialization=initialization,
        note='Small mean PSNR intervention alone does not prove a path unused; inspect absolute changes, output RMS and region errors together')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,required=True)
    args=p.parse_args();result=comparison(args.study_dir)
    print('Task                    B PSNR       E PSNR       E-B')
    for task,row in result['tasks'].items():print(f'{task:20s} {row["B"]:11.5f} {row["E"]:11.5f} {row["delta_E_minus_B"]:+10.5f}')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
