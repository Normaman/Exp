import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from net.model_original import Chanel_Cross_Attention, FreRefine, Attention
from experiments.fre_region.model import AdaIR as SoftCarrier
from experiments.fre_region_v2.model import AdaIR
from experiments.fre_region_v2.operators import ValuePreservingAttention, NormalizedNeighborhoodCondition, ARMS
from experiments.fre_region_v2.train import optimizer_groups, interventions
from experiments.fre_region_v2.run import parser, prepare
from experiments.fre_region_v2.runtime import digest, code_digest, native_checkpoint


KW = dict(dim=16, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, window=4)


class ValuePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def setUp(self): torch.manual_seed(93)

    def test_global_operator_matches_original_with_nondivisible_windows(self):
        old = Chanel_Cross_Attention(16, 4, False)
        new = ValuePreservingAttention(16, 4, False, window=4, arm='global')
        new.load_state_dict(old.state_dict(), strict=False)
        s, f, l, h = [torch.randn(2, 16, 7, 11) for _ in range(4)]
        torch.testing.assert_close(new(s, f, l, h), old(s, f), atol=2e-6, rtol=2e-5)

    def test_one_partial_window_has_same_global_and_regional_relation(self):
        m = ValuePreservingAttention(16, 4, False, window=8)
        values = [torch.randn(1, 16, 3, 5) for _ in range(4)]
        m.intervention = 'global_only'; left = m(*values)
        m.intervention = 'regional_only'; right = m(*values)
        torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)

    def test_condition_encoder_has_finite_gradients_in_all_layers(self):
        m = ValuePreservingAttention(16, 4, False, window=4)
        values = [torch.randn(1, 16, 8, 12, requires_grad=True) for _ in range(4)]
        m(*values).square().mean().backward()
        for name, p in m.conditioner.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.abs().sum()), 0, name)
        self.assertGreater(float(m.kv.weight.grad.abs().sum()), 0)
        self.assertGreater(float(m.project_out.weight.grad.abs().sum()), 0)

    def test_condition_branch_reduces_source_scale_sensitivity(self):
        condition = NormalizedNeighborhoodCondition(16, 4)
        values = [torch.randn(1, 16, 9, 11) for _ in range(3)]
        torch.testing.assert_close(condition(*values), condition(*[x*scale for x, scale in zip(values, (10, 30, 50))]), atol=3e-5, rtol=3e-4)

    def test_shuffle_reorders_within_batch_one(self):
        m = ValuePreservingAttention(16, 4, False, window=4)
        values = [torch.randn(1, 16, 8, 12) for _ in range(4)]
        native = m(*values); m.intervention = 'shuffle_condition'
        self.assertGreater(float((native-m(*values)).detach().abs().max()), 1e-7)

    def test_unused_conditioners_are_explicitly_frozen(self):
        for arm in ('global', 'fixed'):
            m = ValuePreservingAttention(16, 4, False, arm=arm)
            self.assertTrue(all(not p.requires_grad for p in m.conditioner.parameters()))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def setUp(self): torch.manual_seed(93)

    def test_all_three_fre_restore_value_modules_and_original_backbone(self):
        net = AdaIR(**KW)
        for i in (1, 2, 3):
            fre = getattr(net, f'fre{i}')
            self.assertIsInstance(fre.frequency_refine, FreRefine)
            self.assertIsInstance(fre.channel_cross_agg, ValuePreservingAttention)
            self.assertFalse(hasattr(fre, 'cooperative'))
        self.assertIsInstance(net.encoder_level2[0].attn, Attention)
        self.assertFalse(any('expert' in n or 'tksa' in n or 'rfem' in n for n, _ in net.named_parameters()))

    def test_A_full_network_matches_same_soft_control_carrier(self):
        torch.manual_seed(13); carrier = SoftCarrier(arm='control', **KW).eval()
        torch.manual_seed(13); repaired = AdaIR(arm='global', **KW).eval()
        with torch.no_grad():
            for i in (1, 2, 3):
                getattr(carrier, f'fre{i}').para1.fill_(.25)
                getattr(repaired, f'fre{i}').para1.fill_(.25)
            image = torch.rand(1, 3, 32, 40)
            torch.testing.assert_close(repaired(image), carrier(image), atol=3e-6, rtol=3e-5)

    def test_all_shared_states_identical_across_ABC(self):
        states = []
        for arm in ARMS:
            torch.manual_seed(31); states.append(AdaIR(arm=arm, **KW).state_dict())
        for name in states[0]:
            if name.startswith('_fre_region_v2_'): continue
            for other in states[1:]: torch.testing.assert_close(states[0][name], other[name], atol=0, rtol=0, msg=name)

    def test_three_scale_backward_and_checkpoint_markers(self):
        net = AdaIR(**KW)
        with torch.no_grad():
            for i in (1, 2, 3): getattr(net, f'fre{i}').para1.fill_(.2)
        image = torch.rand(1, 3, 32, 40); output = net(image)
        output.square().mean().backward()
        for i in (1, 2, 3):
            grad = getattr(net, f'fre{i}').channel_cross_agg.conditioner.head.weight.grad
            self.assertTrue(torch.isfinite(grad).all()); self.assertGreater(float(grad.abs().sum()), 0)
        clone = AdaIR(**KW); clone.load_state_dict(net.state_dict())
        torch.testing.assert_close(clone(image), output.detach(), atol=0, rtol=0)
        with self.assertRaisesRegex(RuntimeError, 'V2'):
            AdaIR(arm='fixed', **KW).load_state_dict(net.state_dict())
        with self.assertRaisesRegex(RuntimeError, 'V2'):
            net.load_state_dict(SoftCarrier(arm='proposal', **KW).state_dict())

    def test_single_scale_intervention_does_not_change_other_scales(self):
        net = AdaIR(**KW); net.set_intervention('global_only', scales=(2,))
        self.assertEqual([getattr(net, f'fre{i}').channel_cross_agg.intervention for i in (1, 2, 3)],
                         ['native', 'global_only', 'native'])
        net.set_intervention('native')
        self.assertTrue(all(getattr(net, f'fre{i}').channel_cross_agg.intervention == 'native' for i in (1, 2, 3)))

    def test_optimizer_keeps_trained_value_weights_in_frequency_group(self):
        for arm in ARMS:
            net = AdaIR(arm=arm, **KW)
            cfg = dict(backbone_lr=2e-6, frequency_lr=2e-5, new_module_lr=5e-5, lr=2e-5)
            groups = optimizer_groups(net, cfg)
            mapping = {id(p): g['name'] for g in groups for p in g['params']}
            ids = [id(p) for g in groups for p in g['params']]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), {id(p) for p in net.parameters() if p.requires_grad})
            self.assertEqual(mapping[id(net.fre2.channel_cross_agg.kv.weight)], 'frequency_shared')
            self.assertEqual(mapping[id(net.fre2.frequency_refine.proj.weight)], 'frequency_shared')
            if arm == 'condition': self.assertEqual(mapping[id(net.fre2.channel_cross_agg.conditioner.head.weight)], 'new_modules')


class RecipeTests(unittest.TestCase):
    def synthetic(self, arguments):
        records = [dict(task=t, input=f'/train/{t}/{i}.png', target=f'/train/{t}/{i}.png')
                   for t in ('denoise_25', 'derain', 'dehaze', 'deblur', 'enhance') for i in range(4)]
        with patch('experiments.fre_region_v2.run.inventory', return_value=(records, {})):
            return prepare(parser().parse_args(['--from-scratch', *arguments]))

    def test_default_ABC_recipe_has_independent_paths_and_same_split(self):
        _, manifest, jobs = self.synthetic([])
        self.assertEqual([x[0]['arm'] for x in jobs], list(ARMS))
        for cfg, path, command in jobs:
            self.assertEqual(cfg['model_variant'], 'fre_region_v2_'+cfg['arm'])
            self.assertEqual(cfg['split_sha256'], digest(manifest))
            self.assertEqual(cfg['samples_per_epoch']//cfg['batch_size'], 1536)
            self.assertIn('experiments.fre_region_v2.train', command)
            self.assertIn('fre_region_v2', str(path))

    def test_resume_queue_resumes_existing_A_but_starts_unstarted_BC(self):
        def exists(path):
            return path.name == 'last.ckpt' and path.parent.name.endswith('-global')
        with patch.object(Path, 'exists', exists):
            _, _, jobs = self.synthetic(['--resume'])
        self.assertIn('--resume', jobs[0][2])
        self.assertNotIn('--resume', jobs[1][2])
        self.assertNotIn('--resume', jobs[2][2])

    def test_native_checkpoint_rejects_partial_epoch(self):
        cfg = dict(version=2, arm='condition', model_variant='fre_region_v2_condition', code_sha256=code_digest(),
                   epochs=2, samples_per_epoch=8, batch_size=2, accumulate=2)
        cfg['fingerprint'] = digest(cfg)
        payload = dict(hyper_parameters=dict(model_variant=cfg['model_variant'], study_configuration=cfg),
            state_dict=dict(_fre_region_v2_version=torch.tensor(2), _fre_region_v2_arm=torch.tensor(2)),
            completed_epochs=1, successful_updates=1)
        with tempfile.TemporaryDirectory(prefix='fre-v2-test-') as directory:
            path = Path(directory)/'last.ckpt'; torch.save(payload, path)
            with self.assertRaisesRegex(RuntimeError, 'complete'): native_checkpoint(path)
            payload['successful_updates'] = 2; torch.save(payload, path)
            self.assertEqual(native_checkpoint(path)[0]['completed_epochs'], 1)


if __name__ == '__main__': unittest.main()
