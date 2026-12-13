# KITTI odometry 00 inputs

Use the [KITTI odometry release](https://www.cvlibs.net/datasets/kitti/eval_odometry.php).
Under `dataset/`, extract the left RGB frames
[`sequences/00/image_2/*.png`](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip),
the matching [Velodyne scans](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip)
in `sequences/00/velodyne/*.bin`, and the [reference trajectory](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip)
in `poses/00.txt`. Extract `sequences/00/calib.txt` from the
[calibration archive](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_calib.zip)
last. The RGB archive's copy lacks the LiDAR transform `Tr`.

These 1,024 zero-based indices reproduce the camera order in the
[LoopMap KITTI 00 viewer](https://github.com/facebookresearch/loopmap/blob/4fc4788a7f99037535ffaac411a3e96eca3a95c9/qualitative/assets/reconstruction/lc-kitti-1024.js).
They span all 4,541 source frames, including both endpoints.

```python
from pathlib import Path

import numpy as np

from benchmarks.teaser.kitti import load_scene

ids = np.rint(np.linspace(0, 4540, 1024)).astype(int)
scene = load_scene(Path("runs/kitti/dataset"), ids, long_side=512)
```

The [loader](kitti.py) converts camera 0 poses to the rectified left color
camera using the full translation from `P2`. It expresses poses relative to
the first selected color frame. LoopMap resizes 1241 × 376 RGB to 512 × 160
at this setting. The same pixel-center transform updates the intrinsics.

Each selected scan projects through `Tr` and `P2` to the resized image.
A pixel keeps the nearest positive camera z in meters. Unobserved pixels
remain NaN. This single-scan reference is sparse and can disagree with RGB
at occlusion boundaries and on moving objects. It uses no temporal fusion
or depth completion.

## Check the frame selection

The published viewer shows 17 snapshots from iteration 1 to iteration 32. We used the camera positions in its first layer to verify the image indices, then ran both methods again and saved every iteration. The reference trajectory has the coordinate system of KITTI camera 0. Apply the offset of camera 2 before comparing it with the viewer.

Save the [original viewer data](https://github.com/facebookresearch/loopmap/blob/4fc4788a7f99037535ffaac411a3e96eca3a95c9/qualitative/assets/reconstruction/lc-kitti-1024.js) as `lc-kitti-1024.js` alongside your working directory's `runs` folder. This reads the viewer's data as JSON without executing the script.

```python
import json
from pathlib import Path

import numpy as np

root = Path("runs/kitti/dataset")
payload = Path("lc-kitti-1024.js").read_bytes().split(b"] = ", 1)[1]
demo = json.loads(payload.strip().rstrip(b";"))
gt = np.array(demo["layers"][0]["c2w"]).reshape(1024, 4, 4)
poses = np.loadtxt(root / "poses/00.txt").reshape(-1, 3, 4)
lines = (root / "sequences/00/calib.txt").read_text().splitlines()
p2 = next(row for row in lines if row.startswith("P2:"))
p = np.array(p2.split()[1:], dtype=float).reshape(3, 4)
offset = -np.linalg.solve(p[:, :3], p[:, 3])
centers = poses[:, :, 3] + poses[:, :, :3] @ offset
ids = np.rint(np.linspace(0, 4540, 1024)).astype(int)
np.testing.assert_allclose(centers[ids], gt[:, :3, 3], atol=1e-6, rtol=0)
np.testing.assert_allclose(poses[ids, :, :3], gt[:, :3, :3], atol=1e-5, rtol=0)
```
