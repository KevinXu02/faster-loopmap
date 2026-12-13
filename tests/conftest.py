# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared fixtures: a tiny random LoopMap."""

from __future__ import annotations

import pytest
import torch
from torch import nn

TINY_MODEL_CONFIG = dict(
    patch_size=16,
    embed_dim=64,
    depth=4,
    num_heads=4,
    register_attention_block_indices=[1],
    cached_layer_indices=(0, 1, 2, 3),
)


def make_tiny_model(seed: int = 0) -> nn.Module:
    """A random LoopMap small enough for CPU that decodes valid cameras."""
    from loopmap.models import LoopMap

    torch.manual_seed(seed)
    model = LoopMap(**TINY_MODEL_CONFIG)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".gamma"):
                parameter.fill_(0.1)
        model.token_fusion.weight.add_(
            0.05 * torch.randn_like(model.token_fusion.weight)
        )
        camera_output = [
            module
            for module in model.camera_head.modules()
            if isinstance(module, nn.Linear)
        ][-1]
        camera_output.bias[3] += 1.0
        camera_output.bias[7:9] += 1.0
    return model.eval()


@pytest.fixture
def tiny_model() -> nn.Module:
    return make_tiny_model()
