"""Verify the four original photo sequences in a local folder or ZIP file."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

MANIFEST = Path(__file__).resolve().parents[2] / "results/gallery-frames.json"


def verify(read, name, frames):
    """Match ordered sources and exact image bytes to the published manifest."""
    index = json.loads(read(f"{name}/frames.json"))
    if len(index) != len(frames):
        raise ValueError(f"Wrong number of photos in {name}")
    for i, (row, expected) in enumerate(zip(index, frames, strict=True)):
        suffix = Path(expected["source"]).suffix
        filename = f"images/{i:04d}{suffix}"
        if row["file"] != filename or any(
            row[k] != v for k, v in expected.items()
        ):
            raise ValueError(f"Frame order or metadata mismatch at {name}/{i}")
        digest = hashlib.sha256(read(f"{name}/{filename}")).hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"Image bytes differ at {name}/{filename}")


def check(read):
    for name, frames in json.loads(MANIFEST.read_bytes()).items():
        verify(read, name, frames)
        print(name, len(frames), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    path = parser.parse_args().photos
    if path.is_dir():
        check(lambda file: (path / file).read_bytes())
    else:
        with ZipFile(path) as archive:
            check(archive.read)
