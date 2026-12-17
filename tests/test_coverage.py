"""CPU checks of the long-sequence policy without downloading weights."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from loopmap import AcceleratedInference

try:
    from faster_loopmap import attention
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    attention = None


@unittest.skipIf(attention is None, "requires Triton")
class Coverage(unittest.TestCase):
    def test_special_tokens_and_patch_budget(self):
        config = AcceleratedInference.from_preset("balanced")
        for views, count in [(100, 689), (256, 1041)]:
            args = views, count, 17, config, torch.device("cpu")
            ids, scale = attention._coverage_layout(0, *args)
            prefix = views * 17
            special = torch.arange(views * count).view(views, count)[:, :17]
            self.assertTrue(torch.equal(ids[:prefix], special.flatten()))
            patches = ids[prefix:]
            self.assertTrue((patches % count >= 17).all())
            self.assertTrue((patches < views * count).all())
            self.assertEqual(len(patches), max(2560, round(0.01 * views * count)))
            self.assertAlmostEqual(math.exp(scale) * len(patches), views * (count - 17))
            self.assertTrue(torch.equal(ids, attention._coverage_layout(0, *args)[0]))
            self.assertFalse(torch.equal(ids, attention._coverage_layout(1, *args)[0]))

    def test_special_keys_have_unit_weight(self):
        # Two exact keys of value 0 and a sampled key of value 1 representing
        # six patches give a total weight of 6 / (6 + 2) for the patches.
        def flash(q, k, v):
            out = v.mean(dim=2, keepdim=True).expand_as(q)
            return out, q.new_full(q.shape[:-1], math.log(k.shape[2]))

        q = torch.zeros(2, 5, 4)
        k = torch.zeros(2, 3, 4)
        v = k.clone()
        v[:, -1] = 1
        with patch.object(torch.ops.aten, "_scaled_dot_product_flash_attention", flash):
            out = attention._coverage_attention(q, k, v, 2, math.log(6))
        torch.testing.assert_close(out, torch.full((5, 8), 0.75))

    def test_global_routing_and_retention(self):
        register = {2, 6, 9, 14, 20}
        agg = SimpleNamespace(
            patch_rope=Mock(),
            depth=24,
            cached_layer_indices={4, 11, 17, 23},
            frame_blocks=list(range(24)),
            inter_frame_blocks=list(range(24)),
            inter_frame_attention_types=[
                "register" if i in register else "global" for i in range(24)
            ],
        )
        model = SimpleNamespace(
            aggregator=agg,
            patch_token_start=2,
            patch_size=16,
            token_fusion=None,
            accelerated_inference=AcceleratedInference.from_preset("balanced"),
            memory_efficient_inference=SimpleNamespace(
                chunk_tokens=128, frames_per_chunk=lambda _: 2
            ),
            _accelerated_session=SimpleNamespace(step=0),
        )
        x = torch.zeros(1, 3, 6, 4)
        with (
            patch.object(attention, "fused_ops") as fused,
            patch.object(attention, "_run_global_block_accelerated") as clustered,
            patch.object(attention, "_coverage_block") as coverage,
            patch.object(torch, "autocast"),
        ):
            fused.build_aggregator_input.return_value = x
            refine = attention.sampled_refinement(
                model, x, (32, 32), x.device, skip_clustering=True
            )
            for step, retain in enumerate(("none", "camera", "dense"), 1):
                outputs, _ = refine(None if step == 1 else x, retain)
                self.assertEqual(model._accelerated_session.step, step)
                if retain == "dense":
                    self.assertEqual(
                        {i for i, y in enumerate(outputs) if y is not None},
                        agg.cached_layer_indices,
                    )
                    self.assertEqual(outputs[-1].shape, (1, 3, 6, 8))
                elif retain == "camera":
                    self.assertEqual(outputs[-1].shape, (1, 3, 2, 8))
                else:
                    self.assertTrue(all(y is None for y in outputs))
        self.assertEqual(
            [c.args[0] for c in clustered.call_args_list],
            sorted(attention._PROTECT) * 3,
        )
        broad = sorted(set(range(24)) - register - set(attention._PROTECT))
        self.assertEqual(len(broad), 10)
        self.assertEqual([c.args[0] for c in coverage.call_args_list], broad * 3)
        self.assertIs(
            coverage.call_args_list[0].args[4], coverage.call_args_list[10].args[4]
        )
