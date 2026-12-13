"""Fetch only the 256 original cam0 photos matching the public Spires viewer.

Run python -m benchmarks.teaser.spires_fetch --data DATA, then
python -m benchmarks.teaser.spires --data DATA --output runs/spires-viewer.
Both commands accept --repo for a LoopMap checkout containing the website
commit, or --viewer for the downloaded lc-spires-christchurch-256.js.
"""

import argparse
import hashlib
import io
import json
import struct
import subprocess
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .spires import OXFORD_REV, SEQUENCE, match, viewer_poses

BASE = (
    "https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/resolve/"
    f"{OXFORD_REV}"
)
CALIBRATION = "calibration/calibration-sequences-2024-03-19"
SCENE = f"sequences/{SEQUENCE}"
ARCHIVE = f"{SCENE}/raw/images.zip"
SIZE = 10_837_829_831
OFFSET = SIZE - 7_000_000
TAIL_SHA = "5086c8e376624ab69b7718d898262cba0cb075b210211c5f43d0d97e8247269c"
SOURCES = (
    (
        f"{CALIBRATION}/cam0.yaml",
        "2e9c3dbb83617ed3816a28d99d976b397652f3c730bce89dc50d7cf153c6fd6e",
    ),
    (
        f"{CALIBRATION}/cam-lidar.yaml",
        "fa6fd40646923b4ddbacef763fad15f316fc6f8019eb5ab9b3aabfd57bed46e1",
    ),
    (
        f"{SCENE}/processed/trajectory/gt-tum.txt",
        "01b7c1bf7e2b80f9da058dfe39b043bc7509e33c887221aa1505eb11dbde0cae",
    ),
)


def get(path, start=None, size=None):
    cmd = ["curl", "-fsSL", "--retry", "5", "--max-time", "90"]
    if start is not None:
        cmd.extend(["-r", f"{start}-{start + size - 1}"])
    cmd.extend(["--max-filesize", str(size or 3_000_000), f"{BASE}/{path}"])
    return subprocess.check_output(cmd)


class Directory(io.BytesIO):
    """Expose a ZIP64 central directory using the full archive's offsets."""

    def tell(self):
        return OFFSET + super().tell()

    def seek(self, position, whence=0):
        if whence == 0:
            position -= OFFSET
        return OFFSET + super().seek(position, whence)


def original(entry):
    # This revision stores each JPEG with a 30-byte local header, the ASCII
    # filename and no extra fields. Fetch that entire record in one request.
    name = entry.filename.encode("ascii")
    size = 30 + len(name) + entry.compress_size
    data = get(ARCHIVE, entry.header_offset, size)
    if (
        len(data) != size
        or not data.startswith(b"PK\x03\x04")
        or struct.unpack_from("<HH", data, 26) != (len(name), 0)
        or data[30 : 30 + len(name)] != name
        or entry.compress_type != zipfile.ZIP_DEFLATED
    ):
        raise ValueError(f"Unexpected ZIP record for {entry.filename}")
    return zlib.decompress(data[30 + len(name) :], -15)


def fetch(args):
    root = args.data
    (root / "images").mkdir(parents=True, exist_ok=True)
    for path, expected in SOURCES:
        dest = root / Path(path).name
        data = dest.read_bytes() if dest.exists() else get(path)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected calibration or trajectory in {path}")
        if not dest.exists():
            dest.write_bytes(data)
    poses, times = match(root, viewer_poses(args.repo, args.viewer)[0])
    tail = get(ARCHIVE, OFFSET, SIZE - OFFSET)
    if hashlib.sha256(tail).hexdigest() != TAIL_SHA:
        raise ValueError("Oxford archive index changed")
    with zipfile.ZipFile(Directory(tail)) as archive:
        entries = [archive.getinfo(f"cam0/{stamp}.jpg") for stamp in times]

    def photo(i):
        entry = entries[i]
        name = f"images/{i:04d}.jpg"
        path = root / name
        data = path.read_bytes() if path.exists() else original(entry)
        if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
            raise ValueError(f"CRC or size mismatch for {entry.filename}")
        if not path.exists():
            path.write_bytes(data)
        return dict(
            index=i,
            file=name,
            source=entry.filename,
            timestamp=times[i],
            sha256=hashlib.sha256(data).hexdigest(),
            crc32=f"{entry.CRC:08x}",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = list(pool.map(photo, range(len(times))))
    manifest = root / "frames.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != frames:
            raise ValueError("Existing frame manifest differs")
    else:
        manifest.write_text(json.dumps(frames, indent=2) + "\n")
    path = root / "c2w.npy"
    if path.exists():
        if not np.array_equal(np.load(path), poses):
            raise ValueError("Existing poses differ")
    else:
        np.save(path, poses)
    print(f"Verified {len(frames)} original cam0 images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("../loopmap"))
    parser.add_argument("--viewer", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    fetch(parser.parse_args())
