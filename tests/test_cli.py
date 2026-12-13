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
