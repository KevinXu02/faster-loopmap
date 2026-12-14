"""Check experimental backend isolation, kernel numerics and paired reports."""

import json
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.fusion import backend
from benchmarks.fusion.report import summarize
from faster_loopmap import attention, head

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="requires BF16 CUDA",
)


@pytest.mark.parametrize(
    "mode", ["current", "add", "packed", "packed-add", "deep", "flex"]
)
def test_restore_on_failure(mode):
    pytest.importorskip("triton")
    from faster_loopmap import fused

    original = (attention.sdpa, fused._block, head.make, head._combine)
    with pytest.raises(RuntimeError, match="interrupted"), backend(mode):
        assert (head.make is not original[2]) == (
            mode in {"packed", "packed-add", "deep"}
        )
        assert (fused._block is not original[1]) == (
            mode in {"add", "packed-add", "deep"}
        )
        assert (head._combine is not original[3]) == (mode == "flex")
        raise RuntimeError("interrupted")
    assert original == (attention.sdpa, fused._block, head.make, head._combine)
    with pytest.raises(ValueError), backend("unknown"):
        pytest.fail("Unsupported backend")


def _pair(scene="A", current=2.0, packed=1.5):
    common = dict(
        gpu="H100",
        torch="2.11",
        iterations=6,
        views=64,
        max_steps=32,
        scene=scene,
        events=[["_norm_rope", True]],
        input_sha256="rgb",
        output_sha256="pred",
        auc3=90,
        depth_pct=2,
        peak_gb=10,
    )
    return [
        dict(**common, method="current", first_s=current),
        dict(**common, method="packed", first_s=packed),
    ]


def test_ratio_of_means():
    result = summarize(_pair() + _pair("B", 10.0, 4.5))["summary"]["packed"]
    assert result["speedup"] == 2.0
    assert result["same_output"] == 2
    assert result["wins"] == 2


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("output_sha256", "other"),
        ("input_sha256", "other"),
        ("gpu", "H200"),
        ("events", [["compile", False]]),
        ("events", [["_mass_kernel", True]]),
        ("iterations", 33),
        ("first_s", float("nan")),
        ("method", "current"),
    ],
)
def test_reject_invalid_pair(key, value):
    pair = _pair()
    pair[1][key] = value
    with pytest.raises(ValueError):
        summarize(pair)


@gpu
@pytest.mark.parametrize("layer", [5, 10, 12, 19])
@pytest.mark.parametrize("grid", [(14, 19), (21, 32)])
@torch.inference_mode()
def test_packed_matches_original(layer, grid):
    # The 266-patch grid can draw one key twice at a stratum boundary.
    from benchmarks.fusion import packed

    torch.manual_seed(41)
    frames, special = 8, 17
    n = frames * (special + grid[0] * grid[1])
    options = dict(device="cuda", dtype=torch.bfloat16)
    q, k = torch.randn(1, n, 2, 16, 64, **options).transpose(1, 3).unbind(2)
    v = torch.randn(1, n, 3, 16, 64, **options).transpose(1, 3)[:, :, 2]
    meta = dict(layer=layer, frames=frames, special=special, grid_hw=grid)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        expected = head.make()(q, k, v, **meta)
        actual = packed.make()(q, k, v, **meta)
    assert actual.transpose(1, 2).is_contiguous()
    assert torch.equal(actual, expected)


@gpu
@torch.inference_mode()
def test_fused_residual():
    from benchmarks.fusion.residual import fused as run

    torch.manual_seed(68)
    x = torch.randn(1, 513, 1024, device="cuda")
    update = torch.randn_like(x, dtype=torch.bfloat16)
    scale = torch.randn(1024, device="cuda")
    norm = torch.nn.LayerNorm(1024, device="cuda")
    y, z = run(x, norm, update, scale)
    expected = torch.addcmul(x, update.float(), scale)
    assert y.dtype == torch.float32 and z.dtype == torch.bfloat16
    torch.testing.assert_close(y, expected)
    ref = norm(expected).bfloat16()
    torch.testing.assert_close(z, ref, atol=1e-4, rtol=0.008)
    assert torch.equal(run(x, None, update, scale)[0], y)
    assert torch.equal(run(expected, norm)[1], z)


DATA = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize(
    ("file", "scenes", "steps", "variants"),
    [
        ("h100", 19, 32, {"packed", "packed-add", "deep"}),
        ("a100", 6, 32, {"packed", "packed-add", "deep"}),
        ("h100-add", 6, 32, {"add", "packed-add"}),
        ("h100-flex", 2, 4, {"packed", "flex"}),
        ("a100-flex", 2, 4, {"packed", "flex"}),
    ],
)
def test_published_pairs(file, scenes, steps, variants):
    pairs = json.loads((DATA / "scale-pairs.json").read_text())
    expected = {(r["scene"], r["views"]): r["rgb_sha256"] for r in pairs}
    groups = json.loads((DATA / "fusion" / (file + ".json")).read_text())[
        "groups"
    ]
    assert [g["views"] for g in groups] == ([64] if steps == 4 else [64, 100])
    cohort = {r["scene"] for r in groups[0]["rows"]}
    for group in groups:
        assert group["max_steps"] == steps
        assert file.split("-")[0].upper() in group["gpu"]
        assert set(group["summary"]) == {"current"} | variants
        assert {r["scene"] for r in group["rows"]} == cohort
        for row in group["rows"]:
            assert row["input_sha256"] == expected[row["scene"], row["views"]]
            events = {name for name, _ in row["events"]}
            assert "_norm_rope" in events
            assert (
                ("_pack" in events)
                == ("_finish" in events)
                == (row["method"] in {"packed", "packed-add", "deep"})
            )
            assert ("_norm" in events) == (
                row["method"] in {"add", "packed-add", "deep"}
            )
        calculated = summarize(group["rows"], expected=scenes)
        assert {**calculated, "rows": group["rows"]} == group


def test_operator_measurements():
    runs = json.loads((DATA / "fusion" / "attention.json").read_text())["rows"]
    assert {r["device"].split()[1].split("-")[0] for r in runs} == {
        "H100",
        "A100",
        "H200",
    }
    seen = set()
    for row in runs:
        assert row["options"]["BACKEND"] == "TRITON"
        assert row["speedup"] == pytest.approx(row["flash_ms"] / row["ms"])
        key = (
            row["device"],
            tuple(sorted(row["options"].items())),
            row["process"],
            row["views"],
            row["heads"],
        )
        assert key not in seen
        seen.add(key)
    assert len(seen) == 60
