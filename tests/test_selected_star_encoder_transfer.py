import json

import pytest
import torch

from experiments import select_star_encoder_transfer as selected
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest


def fixture_selection(tmp_path, monkeypatch):
    from experiments.star_encoder_transfer import model
    tiny = dict(dim=8,num_blocks=[4,6,1,1],num_refinement_blocks=1,heads=[1,2,2,4])
    real = model.AdaIR
    monkeypatch.setattr(model, 'AdaIR', lambda **kw: real(**kw, **tiny))
    net = model.AdaIR(configuration='star_encoder_transfer_l2_joint')
    origin, output = tmp_path/'origin', tmp_path/'selected'
    prep = origin/'preparation'
    prep.mkdir(parents=True)
    cfg = dict(arm='l2_joint', source_sha256=selected.transfer_digest(), epochs=40)
    cfg['study_fingerprint'] = protocol_digest(cfg)
    atomic_json(origin/'configuration.json', cfg)
    metrics = dict(enhance=-.281, derain=-.0398, denoise_25=-.0055, dehaze=.3726, deblur=.0162)
    report = dict(study_fingerprint=cfg['study_fingerprint'], best_additional_step=2048,
                  passed=False, after_fit=dict(task_delta_psnr=metrics))
    atomic_json(prep/'report.json', report)
    atomic_json(prep/'fit-2048.json', dict(task_delta_psnr=metrics))
    best = net.state_dict()
    last = {k:v.clone() for k,v in best.items()}
    key = 'encoder_level2.4.ffn.project_out.weight'
    last[key] = last[key]+10
    torch.save(dict(study_fingerprint=cfg['study_fingerprint'],best_step=2048,
                    best=dict(task_delta_psnr=metrics),best_state=best,state_dict=last), prep/'fit-last.pt')
    return origin, output, key, best


def test_selected_export_keeps_failed_gate_and_uses_best_not_last(tmp_path, monkeypatch):
    origin, output, key, best = fixture_selection(tmp_path, monkeypatch)
    hashes = {str(p):file_digest(p) for p in origin.rglob('*') if p.is_file()}
    cfg = selected.selected_configuration(origin, output)
    assert not selected.check_selected(cfg)
    selected.export_selected(cfg)
    assert selected.check_selected(cfg)
    report = json.loads((output/'preparation/report.json').read_text())
    assert report['passed'] is False and report['accepted_for_training'] is True
    cp = torch.load(output/'preparation/prepared.ckpt',weights_only=False)
    torch.testing.assert_close(cp['state_dict']['net.'+key],best[key],atol=0,rtol=0)
    assert hashes == {str(p):file_digest(p) for p in origin.rglob('*') if p.is_file()}
    selected.export_selected(cfg)


def test_reject_changed_original_fitting_evidence(tmp_path, monkeypatch):
    origin, output, _, _ = fixture_selection(tmp_path, monkeypatch)
    cfg = selected.selected_configuration(origin, output)
    (origin/'preparation/report.json').write_text('{}')
    with pytest.raises(RuntimeError,match='evidence changed'):
        selected.export_selected(cfg)


def test_reject_tampered_selection_or_weight(tmp_path, monkeypatch):
    origin, output, _, _ = fixture_selection(tmp_path, monkeypatch)
    cfg = selected.selected_configuration(origin, output)
    selected.export_selected(cfg)
    weight = output/'preparation/prepared.ckpt'
    weight.write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='provenance changed'):
        selected.check_selected(cfg)
    cfg['initialization_decision']['migration_gate_passed'] = True
    with pytest.raises(RuntimeError,match='explicit selection'):
        selected.check_selected(cfg)
