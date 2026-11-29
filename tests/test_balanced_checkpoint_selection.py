import json
import math

import pytest
import torch

from experiments.balanced_checkpoint_selection import balanced_score, scan


def metrics(rain, haze):
    return dict(denoise_15=.01, denoise_25=.02, denoise_50=.03,
                derain=rain, dehaze=haze, deblur=.1, enhance=-.1)


def test_no_gate_and_equal_task_weights():
    assert balanced_score(metrics(-.002, .3)) > balanced_score(metrics(.002, .2))
    assert balanced_score(metrics(-.002, .3)) == pytest.approx(.0636)
    with pytest.raises(ValueError):
        balanced_score(metrics(math.nan, .3))


def test_saved_copy_tracks_improvement_preserves_native_state(tmp_path):
    ckpts = tmp_path / 'checkpoints'; ckpts.mkdir()
    reports = tmp_path / 'reports'; reports.mkdir()
    seen = {}
    for epoch, rain, haze in [(1, .002, .2), (2, -.002, .3), (3, .01, .1)]:
        record = dict(epoch=epoch, deltas=metrics(rain, haze))
        (reports / f'validation-{epoch:03d}.json').write_text(json.dumps(record))
        payload = dict(epoch=epoch-1, global_step=epoch*384,
            hyper_parameters=dict(joint_configuration=dict(report_directory=str(reports))),
            state_dict=dict(weight=torch.tensor([epoch])), optimizer_states=[{'step': epoch*384}])
        torch.save(payload, ckpts / 'last.ckpt')
        original = (ckpts / 'last.ckpt').read_bytes()
        result = scan(ckpts, reports, seen)
        assert result['epoch'] == min(epoch, 2)
        assert (ckpts / 'last.ckpt').read_bytes() == original
        if epoch < 3:
            assert (ckpts / 'best-balanced.ckpt').read_bytes() == original
    selected = torch.load(ckpts / 'best-balanced.ckpt', weights_only=False)
    assert selected['optimizer_states'][0]['step'] == 768
    assert scan(ckpts, reports, {})['epoch'] == 2
