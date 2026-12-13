"""Cache deterministic ETH3D frame decodes within one loader worker.

Every sample goes through the upstream sampler, preprocessing and scoring.
Repeated frame IDs reuse the result of decoding and resizing the same file.
"""

import copy

from . import evaluate


class CachedETH3D(evaluate.ETH3DWAI):
    def _sample_view_indices(self, *args, **kwargs):
        selected = super()._sample_view_indices(*args, **kwargs)
        self.requested = list(map(int, selected))
        self.missing = list(
            dict.fromkeys(i for i in self.requested if i not in self.cache)
        )
        return self.missing

    def _get_views(self, sampled_idx, num_views_to_sample, resolution):
        if self.aug_crop > 1:
            raise ValueError("The frame cache requires deterministic crops")
        if not hasattr(self, "frames"):
            self.frames = {}
        key = (int(sampled_idx), tuple(resolution))
        self.cache = self.frames.setdefault(key, {})
        result = super()._get_views(
            sampled_idx, num_views_to_sample, resolution
        )
        self.cache.update(zip(self.missing, result, strict=True))
        # Upstream adds and mutates view fields when computing geometry.
        return [copy.deepcopy(self.cache[i]) for i in self.requested]


def enable():
    name, _, count = evaluate.DATASETS["eth3d"]
    evaluate.DATASETS["eth3d"] = (name, CachedETH3D, count)


if __name__ == "__main__":
    enable()
    evaluate.main()
