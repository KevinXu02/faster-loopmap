"""The accelerated LoopMapper and its official single-sequence API."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence

import torch
from loopmap import AdaptiveStoppingConfig, LoopMap, LoopResult, LoopState
from loopmap import LoopMapper as BaseMapper
from loopmap.inference import StoppingOptions, _stopping_config, _validate_images
from loopmap.models.adaptive_stopping import latent_stopping_signal
from torch import Tensor

from .cameras import decode, may_exit


def _supported(model, device):
    if (
        device.type != "cuda"
        or torch.version.cuda is None
        or type(model) is not LoopMap
        or model.training
        or model.memory_efficient_inference is not None
        or model.sequence_parallel_inference is not None
        or (model.patch_size, model.embed_dim, model.patch_token_start)
        != (16, 1024, 17)
        or model.camera_token.dtype != torch.float32
        or model.aggregator.depth != 24
        or model.aggregator.cached_layer_indices != {4, 11, 17, 23}
        or tuple(
            i
            for i, kind in enumerate(model.aggregator.inter_frame_attention_types)
            if kind == "register"
        )
        != (2, 6, 9, 14, 20)
        or model.aggregator.frame_blocks[0].attn.num_heads != 16
        or torch.cuda.get_device_capability(device)[0] < 8
        or not hasattr(torch.backends.cuda, "is_flash_attention_available")
        or not torch.backends.cuda.is_flash_attention_available()
        or not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        return False
    try:
        import triton
    except ImportError:
        return False
    return "do_not_specialize_on_alignment" in inspect.signature(triton.jit).parameters


class LoopMapper(BaseMapper):
    """Accelerate the standard checkpoint. Preserve upstream advanced modes."""

    @torch.inference_mode()
    def loop(
        self,
        images: Tensor | None = None,
        *,
        max_steps: int | None = None,
        decode_steps: Sequence[int] | None = None,
        adaptive_stopping: StoppingOptions | None = None,
        resume: LoopState | None = None,
        return_state: bool = False,
        sequence_parallel: bool = False,
    ) -> LoopResult:
        """Run adaptive refinement, or exactly max_steps with adaptive_stopping=False."""
        if (
            resume is None
            and not return_state
            and not sequence_parallel
            and not decode_steps
            and _supported(self.model, self.device)
        ):
            config = _stopping_config(adaptive_stopping, max_steps)
            images = _validate_images(images)
            if (
                config.max_steps >= 3
                and config.patience == 1
                and config.cutoff in (0, AdaptiveStoppingConfig().cutoff)
                and len(images) > 1
                and images.dtype == torch.float32
            ):
                return self._reconstruct(images, config)

        return super().loop(
            images,
            max_steps=max_steps,
            decode_steps=decode_steps,
            adaptive_stopping=adaptive_stopping,
            resume=resume,
            return_state=return_state,
            sequence_parallel=sequence_parallel,
        )

    def _reconstruct(self, images, config):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from .attention import aggregate, sparse_attention

        model = self.model
        batch = images.to(self.device, non_blocking=True).unsqueeze(0)
        size = batch.shape[-2:]
        grid = tuple(d // model.patch_size for d in size)
        start = model.patch_token_start
        sparse = sparse_attention(len(images), start, grid)
        backends = [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        signals, cameras = [], []
        stopped = False
        latent = None
        with (
            torch.cuda.device(batch.device),
            sdpa_kernel(backends),
            torch.autocast("cuda", enabled=False),
        ):
            original = model.initialize_latent_state(batch).original_tokens
            rope = model.aggregator.patch_rope(grid, batch.device)
            for step in range(1, config.max_steps + 1):
                # A stop decision reserves the next iteration for full attention.
                final = stopped or step == config.max_steps
                tokens = (
                    original
                    if latent is None
                    else model._fuse_tokens(original.float(), latent.float())
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    outputs = aggregate(
                        model.aggregator,
                        tokens,
                        rope,
                        None if step == 1 or final else sparse,
                        final=final,
                    )
                del tokens
                updated = outputs[-1][..., model.embed_dim :]
                if latent is not None:
                    signal = latent_stopping_signal(latent, updated, start).item()
                    if not math.isfinite(signal):
                        raise ValueError("Nonfinite latent residual")
                    signals.append(signal)
                if final:
                    del latent, updated
                    last, depth = model.decode_refinement(batch, outputs, start)
                    cameras.append(last)
                    del outputs
                    result = decode(cameras, depth, step)
                    return LoopResult({step: result}, step, stopped, step, signals)

                latent = updated
                if step >= 3:
                    cameras.append(model.camera_head(outputs, patch_token_start=start))
                del outputs
                if config.cutoff > 0 and signals:
                    stopped = signals[-1] < config.cutoff or may_exit(
                        cameras, size, signals
                    )
