import copy
import json
from pathlib import Path
import pytest
import torch
from torch import nn

from experiments import frequency_loss_all as unified
from experiments.frequency_loss.losses import restoration_loss
from utils.evaluation_progress import file_digest,protocol_digest

torch.set_num_threads(2)


@pytest.mark.parametrize('arm',['fft','focal'])
def test_all_task_loss_and_gradients_are_independent_of_task_labels(arm):
    p=torch.rand(5,3,16,16,requires_grad=True);t=torch.rand_like(p)
    labels=torch.tensor([1,3,4,5,6]);changed=torch.tensor([6,6,6,6,6])
    a,parts=restoration_loss(p,t,labels,arm,weight=.2,scope='all')
    b,other=restoration_loss(p,t,changed,arm,weight=.2,scope='all')
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    ga=torch.autograd.grad(a,p,retain_graph=True)[0];gb=torch.autograd.grad(b,p,retain_graph=True)[0]
    torch.testing.assert_close(ga,gb,atol=0,rtol=0)
    pixel,_=restoration_loss(p,t,labels,'l1')
    gp=torch.autograd.grad(pixel,p)[0]
    assert parts['selected_fraction']==other['selected_fraction']==1
    assert all(not torch.equal(ga[i],gp[i]) for i in range(5))


def test_uniform_configurations_and_child_commands_restore_parent_identity():
    original=unified.queue.source_digest()
    with unified.uniform_entrypoints():
        args=unified.queue.parser().parse_args([])
        assert args.tag=='frequency-loss-all-v1' and args.frequency_scope=='all'
        jobs=unified.queue.configurations(args)
        for cfg in jobs:
            assert cfg['frequency_loss_scope']=='all' and cfg['calibration_tasks']==[1,3,4,5,6]
            assert cfg['source_sha256']==unified.source_digest()
            assert cfg['study_fingerprint']==protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})
            assert unified.queue.command(cfg,Path('/tmp/unified.json'))[3]==unified.MODULE
            assert unified.calibration.recipe(cfg)['tasks']==[1,3,4,5,6]
        bad=unified.queue.parser().parse_args(['--frequency-scope','rain_noise'])
        with pytest.raises(ValueError,match='same spectral'):unified.queue.configurations(bad)
    assert unified.queue.source_digest()==original


def test_calibration_uses_equal_crops_from_all_five_tasks_and_one_shared_weight(tmp_path,monkeypatch):
    base=unified.calibration
    class Model(nn.Module):
        def __init__(self,**kw):super().__init__();self.anchor=nn.Parameter(torch.tensor(.03))
        def forward(self,x):return x+self.anchor
    checkpoint=tmp_path/'source.ckpt';torch.save(Model().state_dict(),checkpoint)
    drawn=[]
    class Sampler:
        def set_epoch(self,epoch):self.epoch=epoch
        def __iter__(self):return iter((i,i,self.epoch) for i in range(10))
    class Dataset:
        is_training=True
        sample_ids=[dict(de_type=t) for t in (1,3,4,5,6)*2]
        sampler=Sampler()
        def __init__(self,args):assert args.dataset_split=='train'
        def __getitem__(self,key):
            drawn.append(key);x=torch.rand(3,16,16)
            return ['train-'+str(key[0]),self.sample_ids[key[0]]['de_type']],x,x+.01
    monkeypatch.setattr(base,'AdaIR',Model);monkeypatch.setattr(base,'FiveTaskDataset',Dataset)
    cfg=dict(source_checkpoint=str(checkpoint),source_checkpoint_sha256=file_digest(checkpoint),source_sha256='code',
        training_data_sha256='data',seed=20261013,source_epoch=65,calibration_per_task=2,frequency_loss_scope='all',
        frequency_gradient_ratio=.1,maximum_frequency_weight=10.,calibration_path=str(tmp_path/'calibration.json'))
    with unified.uniform_entrypoints():
        result=unified.calibrate(cfg,'cpu')
        assert len(result['records'])==10
        assert {t:sum(r['task']==t for r in result['records']) for t in unified.TASKS}=={t:2 for t in unified.TASKS}
        assert set(result['weights'])=={'fft','focal'}
        assert set(result['per_task_output_gradient_ratio']['fft'])=={'1','3','4','5','6'}
        assert base.load_calibration(cfg)==result
        drawn.clear();assert unified.calibrate(cfg,'cpu')==result and not drawn
    assert file_digest(checkpoint)==cfg['source_checkpoint_sha256']


@pytest.mark.parametrize('argument,entry',[('--study-config','train'),('--ckpt','evaluate')])
def test_child_training_and_evaluation_use_uniform_recipe_and_source(monkeypatch,argument,entry):
    import sys
    module=getattr(unified,entry)
    before=module.source_digest
    seen=[]
    def fake():
        seen.append(True)
        assert module.source_digest()==unified.source_digest()
        assert unified.calibration.recipe(dict(source_checkpoint_sha256='x',source_sha256='c',training_data_sha256='d',
            source_epoch=65,calibration_per_task=4,frequency_gradient_ratio=.1,maximum_frequency_weight=10,seed=1))['tasks']==[1,3,4,5,6]
    monkeypatch.setattr(module,'main',fake)
    monkeypatch.setattr(sys,'argv',['unified',argument,'/tmp/unused'])
    unified.main()
    assert seen and module.source_digest is before


def test_evaluation_queue_launches_own_evaluator_and_preserves_checkpoint_args(tmp_path,monkeypatch,capsys):
    cfg=dict(report_directory=str(tmp_path/'star'),arm='fft')
    (tmp_path/'star').mkdir();(tmp_path/'star/configuration.json').write_text(json.dumps(cfg))
    command=['python','-u','-m','experiments.frequency_loss.evaluate','--ckpt','/tmp/cp','--save-images']
    with unified.uniform_entrypoints():
        with monkeypatch.context() as mp:
            args=unified.queue.parser().parse_args(['--phase','evaluate','--dry-run'])
            mp.setattr(unified.queue,'configurations',lambda a:[cfg])
            mp.setattr(unified.queue.base,'evaluation_commands',lambda a,c:[command.copy()])
            unified.evaluation_queue(args)
    output=capsys.readouterr().out
    assert unified.MODULE in output and '--ckpt /tmp/cp --save-images' in output
