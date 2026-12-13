"""Export only the measured trajectories, pass times and errors for the blog."""

import json
from pathlib import Path

ROOT = Path(__file__).parent


def compact(record):
    if record["views"] != 1024 or record["scene"] != "KITTI 00":
        raise ValueError("Expected the full KITTI 00 run")

    def points(line):
        if len(line) != record["views"]:
            raise ValueError("Incomplete trajectory")
        return [[round(x, 2), round(z, 2)] for x, z in line]

    methods = {}
    for method in ("loopmap", "faster"):
        m = record["methods"][method]
        if (
            not len(m["tracks"])
            == m["passes"]
            == len(m["seconds"])
            == len(m["scores"])
        ):
            raise ValueError("Mismatched timestamps")
        methods[method] = dict(
            seconds=m["seconds"],
            scores=m["scores"],
            tracks=[points(t) for t in m["tracks"]],
        )
    return dict(reference=points(record["reference"]), methods=methods)


if __name__ == "__main__":
    data = json.loads((ROOT.parent / "results/kitti.json").read_text())
    payload = json.dumps(compact(data), allow_nan=False, separators=(",", ":"))
    (ROOT / "route-data.js").write_text("const ROUTE = " + payload + ";\n")
