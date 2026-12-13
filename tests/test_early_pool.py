"""Verify early-layer selection and the two independent scoring protocols."""

import json
from pathlib import Path

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from benchmarks import head_mix, pool_eval, pool_report
from benchmarks.head_transfer import LAYERS
from faster_loopmap import head, hybrid

ROOT = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("count", [2, 4, 7])
def test_cutoff_counts_global_layers_only(count):
    assert LAYERS[:7] == head_mix.EARLY_LAYERS
    assert not set(head._PROTECT).intersection(LAYERS[:7])
    pool = head_mix.early_pool(count)
    later = head.make()
    qkv = torch.randn(3, 1, 16, 4 * 66, 8)
    for idx, layer in enumerate(LAYERS):
        info = dict(layer=layer, frames=4, special=2, grid_hw=(8, 8))
        expected = hybrid.attend if idx < count else later
        torch.testing.assert_close(pool(*qkv, **info), expected(*qkv, **info))


def test_dense_queries_change_only_special_tokens():
    q, k, v = torch.randn(3, 1, 16, 4 * 66, 8)
    info = dict(layer=8, frames=4, special=2, grid_hw=(8, 8))
    fn = head_mix.early_pool(7, exact_special=True)
    actual = fn(q, k, v, **info).unflatten(2, (4, 66))
    dense = sdpa(q, k, v).unflatten(2, (4, 66))
    pooled = hybrid.attend(q, k, v, **info).unflatten(2, (4, 66))
    torch.testing.assert_close(actual[:, :, :, :2], dense[:, :, :, :2])
    torch.testing.assert_close(actual[:, :, :, 2:], pooled[:, :, :, 2:])
    with pytest.raises(ValueError):
        head_mix.early_pool(8)


def test_only_matching_inputs():
    item = dict(rgb_sha256="a", size_hw=[512, 512], unique_views=2)
    expected = dict(item, image_ids_sha256="bad-id-hash")
    with pytest.raises(ValueError, match="mismatch"):
        pool_report.check_input(expected, dict(item, images=["a", "b"]))


def test_pool_report_matches_cold_and_official_controls():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    data = read("early-pool")
    assert data["protocol"]["pool_sha256"] == pool_eval.source_digest()
    local = data["timing"]
    original = {x["scene"]: x for x in read("scale-pairs") if x["views"] == 100}
    assert len(local["samples"]) == len(original) == 35
    for s in local["samples"]:
        ref = original.pop(s["scene"])
        assert s["rgb_sha256"] == ref["rgb_sha256"]
        assert (
            s["methods"]["oneshot"]["sha256"]
            == ref["methods"]["fused"]["sha256"]
        )
        assert set(s["methods"]) == set(pool_report.METHODS)
        assert sorted(v["order"] for v in s["methods"].values()) == list(
            range(5)
        )
    assert pool_report.local_summary(local["samples"]) == local["groups"]["all"]
    wai = data["mapanything"]
    original = {
        (s["scene"], s["seed_offset"]): s
        for s in read("full")["samples"]
        if s["dataset"] == "tav2_wb" and s["views"] == 100
    }
    assert len(wai["samples"]) == len(original) == 50
    assert wai["groups"]["other_draws"]["count"] == 45
    for sample in wai["samples"]:
        ref = original.pop((sample["scene"], sample["seed_offset"]))
        assert sample["rgb_sha256"] == ref["rgb_sha256"]
        assert set(sample["methods"]) == set(pool_report.WAI)
        for key, value in sample["methods"]["oneshot"].items():
            assert value == ref["methods"]["oneshot"][key]
    assert pool_report.quality_summary(wai["samples"]) == wai["groups"]["all"]
