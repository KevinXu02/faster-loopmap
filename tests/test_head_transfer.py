"""A fixed transfer mask and the original conditional 128-key block oracle."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.head_transfer import (
    FIXED,
    HEADS,
    LAYERS,
    VIEWS,
    concentration,
    images_from_array,
    sample_ids,
    selected,
    summarize,
)
from benchmarks.head_transfer_report import (
    OUTDOOR,
    metrics,
    split,
    validate_pool,
)


def test_query_sampling_and_rgb_selection():
    before = torch.random.get_rng_state()
    ids = sample_ids(16, 672)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(ids, sample_ids(16, 672))
    torch.testing.assert_close(ids // 168, torch.arange(64))
    images = np.broadcast_to(
        np.arange(100, dtype=np.uint8)[:, None, None, None], (100, 3, 4, 4)
    )
    chosen = images_from_array(images, 16)
    assert chosen.dtype == torch.float32
    np.testing.assert_array_equal(
        (chosen[:, 0, 0, 0].numpy() * 255).round(),
        np.rint(np.linspace(0, 99, 16)),
    )
    with pytest.raises(ValueError):
        images_from_array(images, 101)


def test_oracle_uses_whole_blocks_and_ceil():
    # Uniform keys. 768 patches = six 128-key blocks. The oracle takes two.
    q = torch.zeros(1, 2, 2 * (384 + 2), 4)
    result = summarize(q, q, 2, 2, sample_ids(2, 384))
    expected = torch.tensor([4 / 772, 260 / 772]).expand(2, -1)
    torch.testing.assert_close(result, expected)
    np.testing.assert_allclose(
        concentration(result.numpy()[None]), 1 / 3, atol=1e-7
    )


def test_special_keys_excluded_from_block_rank():
    # Frame boundaries fall inside blocks. Pool only after removing specials.
    rng = torch.Generator().manual_seed(9)
    q, k = torch.randn(2, 1, 2, 4 * 194, 8, generator=rng)
    ids = sample_ids(4, 192)
    got = summarize(q, k, 4, 2, ids)
    q_ids = ids + (ids // 192 + 1) * 2
    weights = torch.softmax((q[:, :, q_ids] @ k.mT) / 8**0.5, dim=-1)
    patches = torch.arange(4 * 194) % 194 >= 2
    special = weights[..., ~patches].sum(dim=-1)
    mass = weights[..., patches].unflatten(-1, (6, 128)).sum(dim=-1)
    oracle = special + mass.topk(2, dim=-1).values.sum(dim=-1)
    expected = torch.stack((special, oracle), dim=-1)[0].mean(dim=1)
    torch.testing.assert_close(got, expected)


def test_condition_after_averaging_and_strict_threshold():
    # Averaging separately normalized ratios would incorrectly give 0.55.
    stats = np.array([[0.90, 0.99], [0.10, 0.28]] * 2)
    assert concentration(stats) == pytest.approx(0.27)
    reference = np.zeros((len(LAYERS), HEADS))
    for layer, head in FIXED:
        reference[LAYERS.index(layer), head] = 0.8
    assert len(FIXED) == 55
    assert selected(reference) == FIXED
    scores = reference.copy()
    scores[LAYERS.index(10), 1] = 0.65
    scores[0, :2] = 0.66
    row = metrics(scores, reference)
    assert (row["hits"], row["missed"], row["fixed_only"]) == (54, 2, 1)
    assert row["jaccard"] == pytest.approx(54 / 57)
    assert row["precision"] == pytest.approx(54 / 55)
    assert row["recall"] == pytest.approx(54 / 56)


def test_stored_head_transfer():
    path = Path(__file__).resolve().parents[1] / "results/head-transfer.json"
    data = json.loads(path.read_text())
    assert set(map(tuple, data["protocol"]["fixed_heads"])) == FIXED
    calibration = data["calibration"]
    reference = np.array(calibration["scores"])
    assert selected(reference) == FIXED
    assert calibration["matches_fixed"]
    rows = data["samples"]
    validate_pool(rows)
    for row in rows:
        scores = np.array(row["scores"])
        assert scores.shape == (19, 16)
        for key, value in metrics(scores, reference).items():
            assert row[key] == pytest.approx(value)
    for dataset, expected in data["datasets"].items():
        assert split([r for r in rows if r["dataset"] == dataset]) == expected
    for name, expected, values in (
        ("matched_83", 83, set(data["datasets"]) - {"eth3d"}),
        ("outdoor_36", 36, set(OUTDOOR)),
    ):
        result = split([r for r in rows if r["dataset"] in values])
        assert result == data[name]
        for n in VIEWS:
            assert result["by_views"][str(n)]["n"] == expected
