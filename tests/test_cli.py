import numpy as np
import pytest
import torch
from loopmap import LoopMapper
from PIL import Image

from faster_loopmap import cli


@pytest.mark.parametrize("window", ["last", "stable"])
def test_camera_cli(tmp_path, tiny_model, monkeypatch, window):
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(3):
        Image.new("RGB", (48, 32), color=(i, 23, i * 100)).save(
            folder / f"{i}.png"
        )
    weights = tmp_path / "model.safetensors"
    weights.touch()
    dest = tmp_path / "out.npz"
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        lambda *_: LoopMapper(tiny_model, device="cpu"),
    )
    argv = [
        "--images",
        str(folder),
        "--method",
        "camera",
        "--steps",
        "5",
        "--window",
        window,
        "--long-side",
        "48",
        "--output",
        str(dest),
        "--checkpoint",
        str(weights),
    ]
    cli.main(argv)
    with np.load(dest, allow_pickle=False) as saved:
        assert saved["refinement_steps"] == 5
        assert saved["frames"].tolist() == ["0.png", "1.png", "2.png"]
        assert saved["window"] == window
        assert torch.from_numpy(saved["depth"]).isfinite().all()
    with pytest.raises(SystemExit):
        cli.main(argv)


@pytest.mark.parametrize(
    ("method", "native"), [("stack", False), ("oneshot", True), (None, False)]
)
def test_combined_cli(tmp_path, tiny_model, monkeypatch, method, native):
    folder = tmp_path / "images"
    folder.mkdir()
    for i in range(3):
        Image.new("RGB", (48, 32), color=(17, i, 32)).save(folder / f"{i}.png")
    weights = tmp_path / "weights.safetensors"
    weights.touch()
    dest = tmp_path / "output.npz"
    mapper = LoopMapper(tiny_model, device="cpu")
    monkeypatch.setattr(LoopMapper, "from_checkpoint", lambda *a: mapper)

    expected = method or "oneshot"

    def mock(m, images, *, max_steps, fused):
        assert m is mapper and max_steps == 4 and fused is not native
        return m.loop(images, max_steps=4, adaptive_stopping=False)

    monkeypatch.setattr(cli, "reconstruct_" + expected, mock)
    options = [
        "--images",
        str(folder),
        "--output",
        str(dest),
        "--checkpoint",
        str(weights),
        "--max-steps",
        "4",
        "--long-side",
        "48",
    ]
    if method is not None:
        options.extend(["--method", method])
    if native:
        options.append("--no-fuse")
    cli.main(options)
    with np.load(dest, allow_pickle=False) as z:
        assert bool(z["fused"]) is not native
        assert z["method"] == expected and z["window"] == "stable"
        assert bool(z["early_exit"]) and z["refinement_steps"] == 4
