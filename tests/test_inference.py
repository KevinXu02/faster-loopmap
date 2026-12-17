"""Exercise dispatch and stop semantics without weights or a CUDA device."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from loopmap import AdaptiveStoppingConfig
from loopmap import LoopMapper as Upstream

from faster_loopmap.inference import LoopMapper, _sample_middle, _skip_clustering


class Routing(unittest.TestCase):
    def test_view_and_token_boundaries(self):
        for views, tokens, expected in (
            (8, 689, False),
            (24, 689, False),
            (25, 689, True),
            (64, 689, True),
            (64, 832, True),
            (64, 833, False),
            (64, 1041, False),
            (128, 689, False),
        ):
            with self.subTest(views=views, tokens=tokens):
                self.assertIs(_sample_middle(views, tokens, 53248), expected)

    def test_cluster_skip_boundaries(self):
        for views, tokens, expected in (
            (64, 1041, False),
            (99, 689, False),
            (100, 532, False),
            (100, 533, True),
            (128, 416, False),
            (128, 689, True),
            (256, 1041, True),
        ):
            with self.subTest(views=views, tokens=tokens):
                self.assertIs(_skip_clustering(views, tokens, 53248), expected)

    def setUp(self):
        self.mapper = LoopMapper.__new__(LoopMapper)
        self.mapper.device = torch.device("cpu")
        self.mapper.model = Mock(patch_token_start=17)
        self.mapper.model.accelerated_inference.dense_token_threshold = 53248
        self.images = torch.zeros((2, 3, 16, 16))

    def test_upstream_options(self):
        with patch.object(Upstream, "loop", return_value=42) as native:
            for opts in (
                {"memory_efficient": "auto"},
                {"accelerate": "off"},
                {"decode_steps": [2]},
                {"return_state": True},
                {"resume": object()},
                {"sequence_parallel": True},
                {},
            ):
                self.assertEqual(self.mapper.loop(self.images, **opts), 42)
                for k, value in opts.items():
                    self.assertEqual(native.call_args.kwargs[k], value)

    def run_case(self, views, signal, cutoff=0.2, steps=8, tokens=18, available=True):
        model = self.mapper.model
        images = self.images[:1].expand(views, -1, -1, -1)
        model.initialize_latent_state.return_value = SimpleNamespace(
            original_tokens=torch.empty(1, views, tokens, 1)
        )
        model.refine_latent_once.return_value = ([], 17, torch.ones(1))
        model.dense_head.return_value = torch.ones(1, views, 1, 1, 1)
        middle = Mock(return_value=([], torch.ones(1)))
        module = SimpleNamespace(sampled_refinement=Mock(return_value=middle))
        with (
            patch.dict("sys.modules", {"faster_loopmap.attention": module}),
            patch("faster_loopmap.inference._can_sample", return_value=available),
            patch(
                "faster_loopmap.inference.latent_stopping_signal",
                return_value=torch.tensor(signal),
            ),
            patch(
                "faster_loopmap.inference.may_exit",
                side_effect=lambda c, sz, s: len(c) >= 3,
            ),
            patch("faster_loopmap.inference.decode", return_value=object()),
        ):
            result = self.mapper._reconstruct(
                images, AdaptiveStoppingConfig(cutoff=cutoff, max_steps=steps)
            )
        self.assertEqual(len(result.signals), result.executed_steps - 1)
        self.assertEqual(model.dense_head.call_count, 1)
        self.retained = [call.args[1] for call in middle.call_args_list]
        return result, middle.call_count

    def test_long_camera_stop_decodes_immediately(self):
        result, count = self.run_case(100, 0.4, tokens=689)
        self.assertEqual((result.executed_steps, result.stopped, count), (5, True, 5))
        self.assertEqual(self.retained, ["none"] + ["dense"] * 4)
        self.mapper.model.refine_latent_once.assert_not_called()

    def test_long_fixed_budget(self):
        result, count = self.run_case(128, 0.1, tokens=689, cutoff=0, steps=4)
        self.assertEqual((result.executed_steps, result.stopped, count), (4, False, 4))
        self.assertEqual(self.retained, ["none", "none", "camera", "dense"])

    def test_long_fallback(self):
        result, count = self.run_case(256, 0.4, tokens=689, available=False)
        self.assertEqual((result.executed_steps, result.stopped, count), (5, True, 0))
        self.assertEqual(self.mapper.model.refine_latent_once.call_count, 5)

    def test_short_latent_stop(self):
        result, count = self.run_case(24, 0.1)
        self.assertEqual((result.executed_steps, result.stopped, count), (2, True, 0))
        self.assertEqual(self.mapper.model.camera_head.call_count, 1)

    def test_camera_stop(self):
        result, count = self.run_case(24, 0.4)
        self.assertEqual((result.executed_steps, result.stopped, count), (5, True, 0))

    def test_sampled_final_iteration(self):
        result, count = self.run_case(25, 0.4)
        self.assertEqual((result.executed_steps, result.stopped, count), (6, True, 4))
        self.assertEqual(self.mapper.model.refine_latent_once.call_count, 2)

    def test_fixed_budget(self):
        result, count = self.run_case(25, 0.1, cutoff=0)
        self.assertEqual((result.executed_steps, result.stopped, count), (8, False, 6))
