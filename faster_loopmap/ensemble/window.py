"""Select a suffix of the camera predictions without using references."""

import torch

from ..inference import camera_change, camera_state

WINDOWS = ("all", "last3", "stable")


def suffix_length(encoded, size_hw, window):
    """Input begins at step 3. Include the final prediction unconditionally."""
    if window == "all":
        return len(encoded)
    if window == "last3":
        return min(3, len(encoded))
    if window != "stable":
        raise ValueError(f"Choose one of {WINDOWS}")
    if len(encoded) <= 1:
        return len(encoded)
    states = [camera_state(x.unsqueeze(0), size_hw) for x in encoded]
    changes = torch.stack(
        [
            camera_change(prev, curr)
            for prev, curr in zip(states[:-1], states[1:], strict=True)
        ]
    )
    stable = (changes < changes.new_tensor([0.15, 0.005, 0.005])).all(dim=1)
    return 1 + int(stable.flip(0).int().cumprod(0).sum().item())
