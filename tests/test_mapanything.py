"""Summary of tests in this file

- Released split ordering, official sampling seeds and fixed test resolution.
- Reference z depth, OpenCV camera axes and scalar-last quaternion encoding.
- Tiny LoopMap sees RGB only and preserves per-set image identities.
"""

import io
import json

import pytest
import torch
from loopmap import LoopMapper

pytest.importorskip("mapanything")


def test_official_split_and_subset_seeds(tmp_path):
    from mapanything.datasets.utils.data_splits import (
        ScanNetPPSplits,
        TartanAirV2Splits,
    )

    from benchmarks.evaluate import (
        configure,
        make_loader,
        split_lists,
    )

    cfg = configure(tmp_path, tmp_path, 8, 0)
    lists = split_lists()
    assert lists["scannetppv2"] == ScanNetPPSplits().test_split_scenes
    assert lists["tav2_wb"] == TartanAirV2Splits().test_split_scenes
    assert lists["eth3d"].index("pipes") == 7
    total = 0
    for key, scenes in lists.items():
        whole = make_loader(cfg, key, scenes, scenes, 10)
        total += len(whole)
        assert list(whole.sampler) == list(range(len(whole.dataset)))
        sample = make_loader(cfg, key, scenes, [scenes[2]], 2)
        ds = sample.dataset
        assert len(sample) == 2
        matching = [
            i for i in whole.sampler if whole.dataset._idxs_mapping[i] == 2
        ]
        assert list(sample.sampler) == matching[:2]
        assert [ds._idxs_seed_offset[i] for i in sample.sampler] == [0, 1]
        shifted = make_loader(cfg, key, scenes, [scenes[2]], 2, seed_offset=2)
        assert list(shifted.sampler) == matching[2:4]
        assert ds.dataset.seed == 777
        assert ds.dataset.max_num_retries == 0
        assert ds.dataset.data_norm_type == "identity"
        assert ds.dataset.num_views == 8
        height = 512 if key == "tav2_wb" else 336
        assert ds.dataset._resolutions == [(512, height)]
    assert total == 480


def _view(i):
    return dict(
        img=torch.rand(1, 3, 32, 48),
        data_norm_type=["identity"],
        dataset=["test"],
        label=["scene"],
        instance=[str(i)],
    )


def test_reference_reprojection():
    from benchmarks.evaluate import LoopMapAdapter

    view = _view(0)
    view.update(
        camera_pose=torch.tensor(
            [[[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1.0]]]
        ),
        camera_intrinsics=torch.tensor([[[8, 0, 2], [0, 9, 3], [0, 0, 1.0]]]),
        depthmap=torch.full((1, 32, 48, 1), 2.0),
    )
    adapter = LoopMapAdapter(None, "dense", 1, io.StringIO())
    pred = adapter([view])[0]
    torch.testing.assert_close(
        pred["cam_quats"][0], torch.tensor([0, 0, 0.5**0.5, 0.5**0.5])
    )
    torch.testing.assert_close(
        pred["pts3d"][0, 3, 6], torch.tensor([2.0, 4.0, 6.0])
    )
    torch.testing.assert_close(
        pred["pts3d_cam"][0, 3, 6], torch.tensor([1.0, 0.0, 2.0])
    )
    torch.testing.assert_close(
        pred["ray_directions"][0, 3, 2], torch.tensor([0.0, 0.0, 1.0])
    )


@pytest.mark.parametrize("method", ["dense"])
def test_rgb_only_forward(tiny_model, method):
    from benchmarks.evaluate import LoopMapAdapter

    log = io.StringIO()
    adapter = LoopMapAdapter(
        LoopMapper(tiny_model, device="cpu"), method, 3, log
    )
    outputs = adapter([_view(i) for i in (0, 1, 0)])
    assert len(outputs) == 3
    assert outputs[0]["pts3d"].shape == (1, 32, 48, 3)
    record = json.loads(log.getvalue())
    assert record["passes"] == 3
    assert record["unique_views"] == 2
    assert record["images"] == ["0", "1", "0"]
