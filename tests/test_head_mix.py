"""Verify protected heads and sampling budgets independently of the model."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from benchmarks import head_mix, head_mix_report
from faster_loopmap import head, hybrid


@pytest.mark.parametrize("height", [21, 32])
@pytest.mark.parametrize("width", [2, 4])
def test_shifted_indices(height, width):
    stride = (2, width)
    area = 2 * width
    patches = height * 32
    layout = head_mix.shifted_layout((height, 32), stride)
    ids, order, inverse, count, ratio = layout(10, 16, patches, area, 17, "cpu")
    assert ratio == area
    assert count == len(head._PROTECT[10])
    assert torch.equal(order[inverse], torch.arange(16))
    block = torch.arange(area * (patches + 17)).view(area, -1)
    assert torch.equal(ids[: 17 * area], block[:, :17].flatten())
    sampled = ids[17 * area :].reshape(area, patches // area)
    local = sampled - block[:, 17:18]
    assert local.min() >= 0 and local.max() < patches
    assert torch.equal(local.flatten().sort().values, torch.arange(patches))


@pytest.mark.parametrize("layer", [1, 10, 12, 17, 19, 21, 23])
def test_protection_and_unmodified_hybrid(layer):
    torch.manual_seed(2)
    src = torch.randn(3, 1, 16, 4 * 66, 8)
    q, k, v = src
    meta = dict(layer=layer, frames=4, special=2, grid_hw=(8, 8))
    expected = hybrid.attend(q, k, v, **meta)
    dense = sdpa(q, k, v)
    keep = list(head._PROTECT.get(layer, ()))
    expected[:, keep] = dense[:, keep]
    torch.testing.assert_close(
        head_mix.protected_hybrid()(q, k, v, **meta), expected
    )


def test_early_pool_switches_to_by_head():
    torch.manual_seed(1)
    args = torch.randn(3, 1, 16, 4 * 66, 8)
    reference = head.make()
    with patch.object(head, "make", head_mix.early_pool):
        fn = head.make()
        for layer in (8, 9, 12):
            meta = dict(layer=layer, frames=4, special=2, grid_hw=(8, 8))
            target = hybrid.attend if layer < 9 else reference
            torch.testing.assert_close(fn(*args, **meta), target(*args, **meta))


def test_paired_samplers():
    results = Path(__file__).resolve().parents[1] / "results"

    def read(key):
        return json.loads((results / (key + ".json")).read_text())

    data = read("head-mix")
    source = {s["scene"]: s for s in read("components")["samples"]}
    long = {
        s["scene"]: s
        for s in read("scale-pairs")
        if s["views"] == 100 and s["scene"].startswith("tav2_wb-")
    }
    assert len(source) == 35 and len(long) == 5
    for subset, reference, control in [
        (data, source, "oneshot"),
        (data["tartanair_100"], long, "fused"),
    ]:
        samples = subset["samples"]
        assert sorted(s["scene"] for s in samples) == sorted(reference)
        for s in samples:
            original = reference[s["scene"]]
            assert s["rgb_sha256"] == original["rgb_sha256"]
            assert (
                s["methods"]["oneshot"]["sha256"]
                == original["methods"][control]["sha256"]
            )
            assert set(s["methods"]) == set(head_mix_report.METHODS)
            assert sorted(m["order"] for m in s["methods"].values()) == list(
                range(6)
            )
    for name, group in data["groups"].items():
        rows = [
            r
            for r in data["samples"]
            if name == "all" or r["scene"].startswith(name + "-")
        ]
        assert head_mix_report.summarize(rows) == group
    check = data["tartanair_100"]
    assert (
        head_mix_report.summarize(check["samples"])["methods"]
        == check["methods"]
    )


def test_article_uses_remeasured_controls():
    repo = Path(__file__).resolve().parents[1]
    report = json.loads((repo / "results/head-mix.json").read_text())
    js = (repo / "web/article-data.js").read_text()
    data = json.loads(js.split(" = ", 1)[1].strip()[:-1])["headMix"]
    for key, subset in {
        **report["groups"],
        "tav2_wb_100": report["tartanair_100"],
    }.items():
        assert data[key]["methods"] == subset["methods"]
        assert data[key]["n"] == subset["count"]
        assert tuple(data[key]["methods"]) == head_mix_report.METHODS
