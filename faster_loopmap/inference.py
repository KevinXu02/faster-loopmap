"""Single-GPU camera stopping on top of the official Balanced schedule."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence

import torch
from loopmap import (
    AcceleratedInference,
    AccelerateOptions,
    AdaptiveStoppingConfig,
    LoopMap,
    LoopResult,
    LoopState,
    MemoryOptions,
)
from loopmap import (
    LoopMapper as BaseMapper,
)
from loopmap.inference import StoppingOptions, _stopping_config, _validate_images
from loopmap.models.accelerated.schedule import default_memory_for_accelerated
from loopmap.models.adaptive_stopping import latent_stopping_signal
from torch import Tensor

from .cameras import decode, may_exit


def _supported(model, device):
    """Leave custom schedules and incompatible checkpoints to upstream."""
    acc = getattr(model, "accelerated_inference", None)
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and type(model) is LoopMap
        and not model.training
        and model.sequence_parallel_inference is None
        and acc == AcceleratedInference.from_preset("balanced")
        and model.memory_efficient_inference == default_memory_for_accelerated(acc)
        and (model.patch_size, model.embed_dim, model.patch_token_start)
        == (16, 1024, 17)
        and model.aggregator.depth == 24
        and model.aggregator.cached_layer_indices == {4, 11, 17, 23}
        and tuple(
            i
            for i, kind in enumerate(model.aggregator.inter_frame_attention_types)
            if kind == "register"
        )
        == (2, 6, 9, 14, 20)
        and model.aggregator.frame_blocks[0].attn.num_heads == 16
    )


def _can_sample():
    import triton

    return (
        hasattr(torch.backends.cuda, "is_flash_attention_available")
        and torch.backends.cuda.is_flash_attention_available()
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
        and "do_not_specialize_on_alignment" in inspect.signature(triton.jit).parameters
    )


def _sample_middle(views, tokens_per_view, dense_token_threshold):
    return views > 24 and views * tokens_per_view <= dense_token_threshold


def _skip_clustering(views, tokens_per_view, dense_token_threshold):
    # Keep the native sparse schedule below the long-sequence evaluation range.
    return views >= 100 and views * tokens_per_view > dense_token_threshold


class LoopMapper(BaseMapper):
    """Use camera stability and selective sampling with Balanced inference."""

    @torch.inference_mode()
    def loop(
        self,
        images: Tensor | None = None,
        *,
        max_steps: int | None = None,
        decode_steps: Sequence[int] | None = None,
        adaptive_stopping: StoppingOptions | None = None,
        accelerate: AccelerateOptions | None = None,
        memory_efficient: MemoryOptions | None = None,
        resume: LoopState | None = None,
        return_state: bool = False,
        sequence_parallel: bool = False,
    ) -> LoopResult:
        """Preserve upstream overrides, intermediate decoding and continuation."""
        if (
            resume is None
            and not return_state
            and not sequence_parallel
            and not decode_steps
            and accelerate is None
            and memory_efficient is None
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
                with (
                    torch.cuda.device(self.device),
                    torch.autocast("cuda", enabled=False),
                ):
                    return self._reconstruct(images, config)

        return super().loop(
            images,
            max_steps=max_steps,
            decode_steps=decode_steps,
            adaptive_stopping=adaptive_stopping,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            resume=resume,
            return_state=return_state,
            sequence_parallel=sequence_parallel,
        )

    def _reconstruct(self, images, config):
        model = self.model
        x = images.to(self.device, non_blocking=True).unsqueeze(0)
        size = x.shape[-2:]
        replay = model.initialize_latent_state(x)
        start = model.patch_token_start
        route = (
            len(images),
            replay.original_tokens.shape[2],
            model.accelerated_inference.dense_token_threshold,
        )
        middle = _sample_middle(*route)
        skip = _skip_clustering(*route)
        sampled = None
        if (middle or skip) and _can_sample():
            from .attention import sampled_refinement

            sampled = sampled_refinement(
                model, replay.original_tokens, size, x.device, skip_clustering=skip
            )
        reserve_final = sampled is not None and middle

        latent = None
        signals, cameras = [], []
        stopped = False
        for step in range(1, config.max_steps + 1):
            final = stopped or step == config.max_steps
            # Dense middle iterations only retain camera tokens. Long sequences
            # can decode depth immediately on the iteration that triggers a stop.
            middle_step = reserve_final and not final and step > 1
            retain = "camera" if step >= 3 else "none"
            if final or (config.cutoff > 0 and step > 1 and not middle_step):
                retain = "dense"
            if sampled is not None and (skip or middle_step):
                outputs, update = sampled(latent, retain)
            else:
                outputs, _, update = model.refine_latent_once(
                    x, replay, latent, retained_outputs=retain
                )
            if latent is not None:
                signal = latent_stopping_signal(
                    latent, update, start, compute_device=x.device, accelerated=True
                ).item()
                if not math.isfinite(signal):
                    raise ValueError("Nonfinite latent residual")
                signals.append(signal)
            latent = update
            if step >= 3 or final:
                cameras.append(model.camera_head(outputs, patch_token_start=start))
            if config.cutoff and not final and signals:
                stopped = signals[-1] < config.cutoff or may_exit(
                    cameras, size, signals
                )
            if final or (stopped and not reserve_final):
                if not cameras:  # Latent stop at iteration two.
                    cameras.append(model.camera_head(outputs, patch_token_start=start))
                depth = model.dense_head(
                    outputs, images=x, patch_token_start=start
                ).squeeze(-1)
                del outputs, latent, update, replay, sampled, x
                scene = decode(cameras, depth, step)
                return LoopResult({step: scene}, step, stopped, step, signals)
            del outputs
