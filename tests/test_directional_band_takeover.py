import copy
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.directional_band_recovery.model import AdaIR, Source
from experiments.directional_band_takeover.transition import Takeover, progress

OPTS = dict(dim=8, num_blocks=[3,2,1,1], num_refinement_blocks=1, heads=[1,1,2,4])


@pytest.fixture(autouse=True)
def threads():
    count = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(count)


def models():
    torch.manual_seed(41)
    teacher = Source(**OPTS).eval().requires_grad_(False)
    with torch.no_grad():
        for i in (1,2,3):
            getattr(teacher, f'fre{i}').para1.fill_(.2)
            getattr(teacher, f'fre{i}').para2.fill_(.02)
    state = copy.deepcopy(teacher.state_dict())
    student = AdaIR(**OPTS, source_state=state).eval()
    return student, teacher, state


def test_schedule_is_update_based_and_becomes_exactly_pure():
    cfg = dict(transition_epochs=5, updates_per_epoch=384, mix_start=.1, feature_weight=.01)
    assert progress(cfg, 0).mix == .1
    assert progress(cfg, 0).feature_weight == .01
    assert progress(cfg, 1919).mix == 1.
    assert progress(cfg, 1919).feature_weight == 0.
    assert progress(cfg, 1920).phase == 'pure_new'
    assert progress(cfg, 10000).mix == 1.
    assert progress({**cfg, 'transition_epochs':0}, 0).phase == 'pure_new'
    assert progress(cfg, 99) == progress(dict(cfg), 99)  # Resume has no local epoch counter.
    with pytest.raises(ValueError):
        progress(cfg, -1)


def test_zero_mix_recovers_teacher_chain_and_one_mix_is_exact_native(monkeypatch):
    student, teacher, _ = models()
    image = torch.rand(1,3,32,40)
    state_before = copy.deepcopy(student.state_dict())
    with torch.no_grad():
        reference, native = teacher(image), student(image)
        with Takeover(student, teacher, 0., collect_feature=False):
            mixed = student(image)
        assert torch.equal(mixed, reference)
        for i in (1,2,3):
            monkeypatch.setattr(getattr(teacher,f'fre{i}'), 'forward',
                lambda *a: (_ for _ in ()).throw(AssertionError('Pure path computed teacher')))
        with Takeover(student, teacher, 1., collect_feature=False):
            assert torch.equal(student(image), native)
    assert all(torch.equal(v, student.state_dict()[k]) for k,v in state_before.items())
    assert not student._takeover_active


def test_teacher_receives_actual_student_features_and_hooks_are_temporary():
    student, teacher, _ = models()
    image = torch.rand(1,3,32,40, requires_grad=True)
    received, sent, handles = {}, {}, []
    for i in (1,2,3):
        handles.append(getattr(student,f'fre{i}').register_forward_pre_hook(
            lambda m,a,i=i: sent.update({i:a[1].detach().clone()})))
        handles.append(getattr(teacher,f'fre{i}').register_forward_pre_hook(
            lambda m,a,i=i: received.update({i:a[1].detach().clone()})))
    try:
        with Takeover(student, teacher, .25) as transfer:
            prediction = student(image)
            feature = transfer.feature_loss()
        (prediction.square().mean() + .01*feature).backward()
        assert set(sent) == set(received) == {1,2,3}
        assert all(torch.equal(sent[i], received[i]) for i in sent)
        assert image.grad is not None and torch.isfinite(image.grad).all()
        assert student.fre1.output.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in teacher.parameters())
    finally:
        for handle in handles:
            handle.remove()
    assert all(not getattr(student,f'fre{i}')._forward_hooks for i in (1,2,3))


def test_frozen_teacher_preserves_backbone_input_gradients_at_zero_mix():
    student, teacher, _ = models()
    image = torch.rand(1,3,32,32, requires_grad=True)
    with Takeover(student, teacher, 0., collect_feature=False):
        student(image).square().mean().backward()
    # No new contribution at mix0, but do NOT detach the old computation.
    assert student.patch_embed.proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_context_failure_cleanup_and_nested_guard():
    student, teacher, _ = models()
    with pytest.raises(RuntimeError, match='example'):
        with Takeover(student, teacher, .5):
            raise RuntimeError('example')
    assert not student._takeover_active
    assert all(not getattr(student,f'fre{i}')._forward_hooks for i in (1,2,3))
    with Takeover(student, teacher, .5):
        with pytest.raises(RuntimeError, match='Nested'):
            with Takeover(student, teacher, .5):
                pass
    with pytest.raises(ValueError):
        Takeover(student, teacher.requires_grad_(True), .5)


def test_import_pretraining_initialization_keeps_tensors_and_refuses_changed_seed(tmp_path, monkeypatch):
    from experiments.directional_band_takeover import prepare as module
    from experiments.band_channel_recovery.prepare import save
    from experiments.coherent_band_recovery.training import identity
    from utils.evaluation_progress import atomic_json, file_digest
    student, _, state = models()
    source = tmp_path/'source.pt'
    torch.save(dict(state_dict=state), source)
    old_cfg = {k:None for k in module.COMPATIBILITY}
    old_cfg.update(study='directional_band_recovery', arm='directional', seed=41,
        init_ckpt=str(source), source_sha256=file_digest(source), code_sha256={}, lists_sha256={})
    old_dir = tmp_path/'old'
    path = old_dir/'preparation/prepared.pt'
    save(path, student, preparation_signature=identity(old_cfg), selected_fit_update=512)
    atomic_json(old_dir/'configuration.json', old_cfg)
    atomic_json(path.parent/'report.json', dict(complete=True, preparation_signature=identity(old_cfg),
        prepared_sha256=file_digest(path), selected_fit_update=512))
    cfg = dict(old_cfg, study='directional_band_takeover', tag='new', prepared_from=str(path),
        prepared_from_sha256=file_digest(path), prepared_from_recipe_sha256=identity(old_cfg))
    monkeypatch.setattr(module, 'directories', lambda cfg:(tmp_path/'new', tmp_path/'weights'))
    monkeypatch.setattr(module, 'AdaIR', lambda **kw:AdaIR(**OPTS, **kw))
    output = module.prepare(cfg)
    from train_experiment import load_model_weights
    assert all(torch.equal(v, load_model_weights(output)[k]) for k,v in student.state_dict().items())
    assert module.verified_prepared(cfg) == output
    with pytest.raises(RuntimeError, match='seed'):
        module.checked_upstream(path, dict(cfg, seed=42))
    with pytest.raises(RuntimeError):
        module.verified_prepared(dict(cfg, tag='changed'))


def test_native_training_resume_and_pure_validation_selection(tmp_path, monkeypatch):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader
    from experiments.directional_band_takeover import train as module
    from experiments.coherent_band_recovery.training import identity
    from experiments.band_channel_recovery.prepare import save
    from train_experiment import make_latest_checkpoint
    student, _, state = models()
    source_path = tmp_path/'source.pt'
    torch.save(dict(state_dict=state), source_path)
    cfg = dict(arm='directional', seed=41, init_ckpt=str(source_path), tag='synthetic', epochs=3,
        backbone_lr=5e-6, retained_lr=1e-5, new_lr=5e-5, source_sha256='synthetic',
        patch_size=32, train_root=str(tmp_path), lists_sha256={}, code_sha256={},
        tasks=['denoise_25','derain','dehaze','deblur','enhance'], intervention_crops_per_task=1,
        updates_per_epoch=2, transition_epochs=2, mix_start=.1, feature_weight=.01)
    prepared = tmp_path/'prepared.pt'
    save(prepared, student, preparation_signature=identity(cfg), selected_fit_update=0)
    monkeypatch.setattr(module, 'AdaIR', lambda **kw:AdaIR(**OPTS, **kw))
    monkeypatch.setattr(module, 'Source', lambda:Source(**OPTS))
    monkeypatch.setattr(module, 'directories', lambda cfg:(tmp_path, tmp_path/'weights'))
    gen = torch.Generator().manual_seed(984)
    def example(t):
        return ([str(t),t,str(t)],torch.rand(3,32,32,generator=gen),torch.rand(3,32,32,generator=gen))
    training = [example(1),example(3)]
    validation = [example(t) for t in (1,3,4,5,6)]
    class Data(pl.LightningDataModule):
        def __init__(self, start):
            super().__init__()
            self.start_epoch=start
            self.sampler=SimpleNamespace(last_iterator_epoch=start)
        def train_dataloader(self): return DataLoader(training, batch_size=1)
        def val_dataloader(self): return DataLoader(validation, batch_size=1)
    def trainer(total):
        best = ModelCheckpoint(dirpath=tmp_path/'weights', monitor='val_macro_delta_psnr',
            mode='max', filename='best-pure-{epoch}', save_top_k=1, save_on_train_epoch_end=False)
        return pl.Trainer(accelerator='cpu', devices=1, max_epochs=total, logger=False,
            callbacks=[best,make_latest_checkpoint(tmp_path/'weights')], enable_progress_bar=False,
            enable_model_summary=False, num_sanity_val_steps=-1 if total==1 else 0,
            default_root_dir=tmp_path), best
    first = module.StudyExperiment(cfg,prepared)
    tr, _ = trainer(1)
    tr.fit(first,datamodule=Data(0))
    saved = tmp_path/'weights/last.ckpt'
    resumed = module.StudyExperiment(cfg,prepared)
    tr, best = trainer(3)
    tr.fit(resumed,datamodule=Data(1),ckpt_path=str(saved),weights_only=False)
    payload = torch.load(saved,map_location='cpu',weights_only=False)
    assert payload['epoch']==2 and payload['global_step']==6
    assert payload['takeover_selection_path']=='pure_new'
    assert payload.get('lr_schedulers',[]) == []
    assert [g['lr'] for g in payload['optimizer_states'][0]['param_groups']] == [5e-6,1e-5,5e-5]
    assert all(int(slot['step'])==6 for slot in payload['optimizer_states'][0]['state'].values())
    assert set(payload['state_dict']) == {'net.'+k for k in student.state_dict()}
    assert all('reference' not in k and 'teacher' not in k for k in payload['state_dict'])
    history=json.loads((tmp_path/'history.json').read_text())
    assert len(history)==3 and history[0]['takeover']['mix'] < 1
    assert history[1]['takeover']['mix']==1 and history[2]['takeover']['phase']=='pure_new'
    assert best.monitor=='val_macro_delta_psnr'
    assert best.best_model_score.item()==pytest.approx(max(r['macro_delta_psnr'] for r in history))
    assert history[2]['takeover']['mixed_macro_delta_psnr']==pytest.approx(history[2]['macro_delta_psnr'])
    assert not resumed.net._takeover_active
    with pytest.raises(RuntimeError):
        resumed.on_load_checkpoint(dict(payload,takeover_schema=2))


def test_cli_dry_run_is_read_only_and_uses_separate_directory(tmp_path):
    import subprocess
    import sys
    from experiments.cross_band_kernel.run import LISTS
    from experiments.directional_band_takeover.run import ROOT
    train=tmp_path/'Train'
    for name in ('Denoise','Derain/rainy','Derain/gt','Dehaze/synthetic','Dehaze/original',
                 'Deblur/blur','Deblur/sharp','Enhance/low','Enhance/gt'):
        (train/name).mkdir(parents=True,exist_ok=True)
    lists=tmp_path/'lists'
    for name in LISTS:
        path=lists/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('synthetic-read-only-cli\n')
    source=tmp_path/'source.pt'
    torch.save(dict(synthetic=True),source)
    tag='takeover-dry-'+tmp_path.name
    command=[sys.executable,'-m','experiments.directional_band_takeover.run','--dry-run',
        '--init-ckpt',str(source),'--train-root',str(train),'--lists-root',str(lists),'--tag',tag]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '5 transition + 25 pure-new' in result.stdout and '384 updates/epoch' in result.stdout
    assert not (ROOT/'experiment_results/directional_band_takeover'/tag).exists()
    result=subprocess.run(command+['--transition-epochs','30'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode != 0
