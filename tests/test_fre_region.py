import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
from experiments.fre_region.operators import CooperativeAggregation, partition, unpartition
from experiments.fre_region.model import AdaIR, SoftFre, RegionalFre
from experiments.fre_region.train import BalancedSampler, optimizer_groups
from experiments.conditional_aflb.data import RestorationDataset
from net.model_original import Attention, FeedForward
from experiments.fre_region.run import parser, prepare
from experiments.fre_region.runtime import digest, code_digest, native_checkpoint


class RegionalAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_partition_roundtrip_with_partial_windows(self):
        value = torch.randn(2, 12, 9, 13)
        blocks, shape = partition(value, 8)
        self.assertEqual(blocks.shape, (2, 4, 12, 64))
        torch.testing.assert_close(unpartition(blocks, shape, 8), value, rtol=0, atol=0)

    def test_one_padded_region_equals_global_relation(self):
        module = CooperativeAggregation(16, 4, window=8)
        values = [torch.randn(2, 16, 3, 5) for _ in range(3)]
        module.intervention = 'global_only'; global_output = module(*values)
        module.intervention = 'regional_only'; local_output = module(*values)
        torch.testing.assert_close(local_output, global_output, atol=2e-6, rtol=2e-5)

    def test_global_matches_independent_dense_channel_formula(self):
        module = CooperativeAggregation(16, 4, window=4, arm='global')
        values = [torch.randn(2, 16, 7, 9) for _ in range(3)]
        q, k, v = module.qkv_local(module.qkv(module.joint(torch.cat(values, 1)))).chunk(3, 1)
        q, k, v = [x.reshape(2, 4, 4, 63) for x in (q, k, v)]
        attention = (nn.functional.normalize(q, dim=-1) @ nn.functional.normalize(k, dim=-1).transpose(-2, -1))*module.temperature
        expected = module.project_out((attention.softmax(-1) @ v).reshape(2, 16, 7, 9))
        torch.testing.assert_close(module(*values), expected, atol=2e-6, rtol=2e-5)

    def test_condition_and_all_value_inputs_receive_gradients(self):
        module = CooperativeAggregation(16, 4, window=4)
        values = [torch.randn(1, 16, 9, 11, requires_grad=True) for _ in range(3)]
        module(*values).square().mean().backward()
        for value in values:
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()), 0)
        for name, parameter in module.condition.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_spatial_shuffle_changes_batch_one_output(self):
        module = CooperativeAggregation(16, 4, window=4)
        # Enlarge condition variation for a numerical rather than statistical test.
        with torch.no_grad(): module.condition[-1].weight.mul_(100)
        values = [torch.randn(1, 16, 8, 12) for _ in range(3)]
        native = module(*values)
        module.intervention = 'shuffle_condition'
        self.assertGreater(float((module(*values)-native).detach().abs().max()), 1e-6)

    def test_nonconditioned_arms_ignore_only_condition_predictor(self):
        for arm in ('global', 'regional_shared'):
            module = CooperativeAggregation(16, 4, 4, arm)
            self.assertTrue(all(not p.requires_grad for p in module.condition.parameters()))
        module = CooperativeAggregation(16, 4, 4, 'regional_shared')
        values = [torch.randn(1, 16, 8, 8) for _ in range(3)]
        module(*values).square().mean().backward()
        self.assertGreater(float(module.shared_alpha.grad.abs().sum()), 0)


class CleanModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def small(self, arm='proposal'):
        return AdaIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, arm=arm, window=4)

    def test_all_three_replaced_original_backbone_and_one_afem(self):
        net = self.small()
        for i in (1, 2, 3):
            fre = getattr(net, f'fre{i}')
            self.assertIsInstance(fre, RegionalFre)
            self.assertFalse(hasattr(fre, 'frequency_refine'))
            self.assertFalse(hasattr(fre, 'channel_cross_agg'))
        self.assertIsInstance(net.encoder_level2[0].attn, Attention)
        self.assertIsInstance(net.decoder_level1[0].ffn, FeedForward)
        self.assertFalse(any('rfem' in n or 'expert' in n or 'tksa' in n for n, _ in net.named_parameters()))
        value = torch.randn(1, 128, 4, 5)
        torch.testing.assert_close(net.bottleneck_afem(value), value, atol=0, rtol=0)

    def test_shared_backbone_and_cutoff_initialization_across_arms(self):
        torch.manual_seed(2026); control = self.small('control')
        torch.manual_seed(2026); proposal = self.small('proposal')
        left, right = control.state_dict(), proposal.state_dict()
        for name in set(left) & set(right):
            if name.startswith('_fre_region_'): continue
            torch.testing.assert_close(left[name], right[name], atol=0, rtol=0, msg=name)

    def test_control_retains_only_old_interaction(self):
        net = self.small('control')
        self.assertTrue(all(hasattr(getattr(net, f'fre{i}'), 'frequency_refine') for i in (1, 2, 3)))
        self.assertFalse(any('.cooperative.' in n for n, _ in net.named_parameters()))

    def test_forward_backward_all_scales_and_native_strict_load(self):
        net = self.small()
        with torch.no_grad():
            for i in (1, 2, 3): getattr(net, f'fre{i}').para1.fill_(.2)
        image = torch.rand(1, 3, 32, 40)
        output = net(image)
        self.assertEqual(output.shape, image.shape)
        (output-image).square().mean().backward()
        for i in (1, 2, 3):
            parameter = getattr(net, f'fre{i}').cooperative.condition[-1].weight
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)
        duplicate = self.small(); duplicate.load_state_dict(net.state_dict())
        torch.testing.assert_close(duplicate(image), output.detach(), atol=0, rtol=0)
        with self.assertRaisesRegex(RuntimeError, 'arm/version'):
            self.small('feature_condition').load_state_dict(net.state_dict())

    def test_soft_mask_nonempty_and_cutoff_differentiable(self):
        fre = SoftFre(32, 4, False)
        high, low = fre.fft(torch.rand(1, 3, 8, 12))
        self.assertGreater(float(low.detach().abs().sum()), 0)
        self.assertGreater(float(fre.latest_frequency_stats['low_mask_fraction']), 0)
        (low.square().mean()+high.square().mean()).backward()
        self.assertGreater(float(fre.band_cutoff[-1].weight.grad.abs().sum()), 0)

    def test_optimizer_covers_all_and_only_trainable_parameters(self):
        net = self.small()
        cfg = dict(backbone_lr=2e-6, frequency_lr=2e-5, new_module_lr=5e-5, lr=2e-5)
        groups = optimizer_groups(net, cfg)
        ids = [id(p) for group in groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in net.parameters() if p.requires_grad})
        self.assertEqual({g['name']: g['lr'] for g in groups},
                         dict(backbone=2e-6, frequency_shared=2e-5, new_modules=5e-5))

    def test_balanced_sampler_resume_and_distinct_duplicate_augmentation(self):
        # No image reads: sampler only requires the virtual-index grouping.
        dataset = RestorationDataset([
            dict(task=t, input='/unused/a.png', target='/unused/a.png')
            for t in ('denoise_25', 'derain', 'dehaze', 'deblur', 'enhance')])
        sampler = BalancedSampler(dataset, 1000, 17)
        first = list(sampler); sampler.epoch = 3; third = list(sampler)
        other = BalancedSampler(dataset, 1000, 17); other.epoch = 3
        self.assertEqual(third, list(other))
        self.assertNotEqual(first, third)
        self.assertEqual(len({token for _, token in third}), 1000)


class RecipeTests(unittest.TestCase):
    def prepare_synthetic(self, arguments):
        records = [dict(task=task, input=f'/train/{task}/{i}.png', target=f'/train/{task}/{i}.png')
                   for task in ('denoise_25', 'derain', 'dehaze', 'deblur', 'enhance') for i in range(4)]
        with patch('experiments.fre_region.run.inventory', return_value=(records, {})):
            return prepare(parser().parse_args(arguments))

    def test_scratch_is_explicit_and_equal_peak_learning_rates(self):
        _, manifest, jobs = self.prepare_synthetic(['--from-scratch', '--arms', 'global', 'proposal'])
        self.assertEqual(len(jobs), 2)
        for cfg, _, command in jobs:
            self.assertIsNone(cfg['init_backbone'])
            self.assertEqual(cfg['lr'], 2e-4)
            self.assertEqual(cfg['backbone_lr'], cfg['new_module_lr'])
            self.assertEqual(cfg['split_sha256'], digest(manifest))
            self.assertEqual(cfg['samples_per_epoch']//cfg['batch_size'], 1536)
            self.assertNotIn('--resume', command)

    def test_changed_hyperparameters_get_a_different_fingerprint(self):
        _, _, left = self.prepare_synthetic(['--from-scratch'])
        _, _, right = self.prepare_synthetic(['--from-scratch', '--lr', '1e-4'])
        self.assertNotEqual(left[0][0]['fingerprint'], right[0][0]['fingerprint'])

    def test_partial_update_budget_rejected(self):
        with self.assertRaisesRegex(ValueError, 'divisible'):
            self.prepare_synthetic(['--from-scratch', '--samples-per-epoch', '3073'])

    def test_native_checkpoint_rejects_incomplete_epoch(self):
        cfg = dict(version=1, arm='proposal', model_variant='fre_region_proposal',
                   code_sha256=code_digest(), epochs=2, samples_per_epoch=8, batch_size=2, accumulate=2)
        cfg['fingerprint'] = digest(cfg)
        payload = dict(hyper_parameters=dict(model_variant=cfg['model_variant'], study_configuration=cfg),
                       state_dict=dict(_fre_region_version=torch.tensor(1), _fre_region_arm=torch.tensor(4)),
                       completed_epochs=1, successful_updates=1)
        with tempfile.TemporaryDirectory(prefix='fre-region-test-') as directory:
            path = Path(directory)/'last.ckpt'; torch.save(payload, path)
            with self.assertRaisesRegex(RuntimeError, 'complete'):
                native_checkpoint(path)
            payload['successful_updates'] = 2; torch.save(payload, path)
            self.assertEqual(native_checkpoint(path)[0]['completed_epochs'], 1)


if __name__ == '__main__': unittest.main()
