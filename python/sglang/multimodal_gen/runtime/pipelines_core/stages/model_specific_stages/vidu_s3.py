# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 conditioning, backbone and refine/decode stages."""

from __future__ import annotations

import os
from dataclasses import replace
import time
from functools import cached_property

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.cache.conditioning import (
    cached_encoder_call,
    cached_vae_call,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_replica_group,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    LocalAttention,
    apply_attention_backend_override,
    prepare_attention_backend_override,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)

from sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader import (
    realtime_pipeline_enabled,
    realtime_pipeline_lag,
)

from .vidu_s3_media import (
    _AUDIO_SAMPLE_RATE,
    VIDU_REALTIME_CHUNK_FRAMES,
    VIDU_REALTIME_FLUSH_CONDITION,
    VIDU_REALTIME_PCM_CONDITION,
    ViduS3RealtimeState,
    _avatar_reference_image,
    _build_avatar_audio,
    _portrait,
    _read_avatar_waveform,
    _reference_image,
    _video,
    audio_condition,
    pcm_waveform,
    silent_head,
)


def _cpu_encoder_slots() -> int:
    """CPU encoders that fit this worker's CPUs at its intra-op thread count.

    Source stages run on the main rank only, so the other ranks leave their
    CPUs idle meanwhile.
    """
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    return max(1, cpus // torch.get_num_threads())


class _ViduS3SourceStage(PipelineStage):
    component_names = ()

    def __init__(self, modules):
        super().__init__()
        self.modules = modules

    @property
    def parallelism_type(self):
        return StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name), name, start_at_stage_entry=False
            )
            for name in self.component_names
            if self.modules.get(name) is not None
        ]


class ViduS3TextEncodingStage(_ViduS3SourceStage):
    component_names = ("text_encoder",)

    def __init__(self, modules, fold):
        super().__init__(modules)
        self.fold = fold

    @property
    def parallelism_type(self):
        if self.fold:
            return StageParallelismType.REPLICATED
        return super().parallelism_type

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None:
            return self._forward_realtime(batch, server_args)
        segments = batch.extra.pop("vidu_caption_segments")
        prompts = [s.prompt for s in segments]
        batch.prompt_embeds, batch.prompt_attention_mask = self._encode(prompts)
        batch.extra["caption_intervals"] = [(s.start, s.end) for s in segments]
        return batch

    def _forward_realtime(self, batch, server_args):
        # A live prompt holds until the client replaces it; encode only changes.
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        caption = batch.prompt
        if isinstance(caption, list):
            caption = caption[0]
        changed = caption != state.caption
        if changed:
            embeds, masks = self._encode([caption])
            state.caption, state.prompt_embeds, state.prompt_mask = (
                caption,
                embeds,
                masks,
            )
        batch.prompt_embeds, batch.prompt_attention_mask = (
            state.prompt_embeds,
            state.prompt_mask,
        )
        batch.extra["vidu_prompt_changed"] = changed
        batch.extra["caption_intervals"] = [(0.0, float("inf"))]
        return batch

    def _encode(self, prompts):
        encoder = self.modules["text_encoder"]

        def encode_prompts():
            with self.use_declared_component(
                component_name="text_encoder", module=encoder
            ):
                tokens = self.modules["tokenizer"](
                    prompts,
                    padding=len(prompts) > 1,
                    truncation=True,
                    max_length=4096,
                    return_tensors="pt",
                )
                device = encoder.get_input_embeddings().weight.device
                lengths = tokens.attention_mask.sum(1).tolist()
                mask = tokens.attention_mask
                hidden = encoder(**tokens.to(device)).last_hidden_state.cpu()
            return (
                [hidden[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)],
                [mask[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)],
            )

        result = cached_encoder_call(
            encoder,
            (tuple(prompts),),
            {},
            encode_prompts,
            group=get_replica_group() if self.fold else None,
            namespace=self,
        )
        self.finish_unused_declared_component(
            component_name="text_encoder", module=encoder
        )
        return result


class ViduS3AudioEncodingStage(_ViduS3SourceStage):
    component_names = ("audio_vae", "audio_encoder")

    @property
    def parallelism_type(self):
        # Every rank holds the audio encoders and computes the same features,
        # which avoids pickling the request to the other ranks each chunk.
        return StageParallelismType.REPLICATED

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None:
            return self._forward_realtime(batch)
        duration = (batch.num_frames - 1) / 24
        wave = _read_avatar_waveform(
            batch.audio_path, round(duration * _AUDIO_SAMPLE_RATE)
        )
        audio_vae = self.modules["audio_vae"]
        speech = self.modules["audio_encoder"]
        with (
            self.use_declared_component(component_name="audio_vae", module=audio_vae),
            self.use_declared_component(component_name="audio_encoder", module=speech),
        ):

            def encode():
                return _build_avatar_audio(
                    wave,
                    duration,
                    audio_vae,
                    speech,
                    torch.device("cpu"),
                    max_workers=_cpu_encoder_slots(),
                )

            # The consumed features depend on both encoders. The epoch also
            # invalidates speech-only weight updates for this DAC-owned entry.
            speech_weight = next(speech.parameters())
            audio_features = cached_encoder_call(
                audio_vae,
                (
                    wave,
                    duration,
                    torch.get_num_threads(),
                    speech_weight.dtype,
                    conditioning_weights_epoch(),
                ),
                {},
                encode,
                namespace=speech,
                cross_request=(
                    not speech.training
                    and server_args.explicit_residency_mode("audio_vae") is None
                    and server_args.explicit_residency_mode("audio_encoder") is None
                ),
            )
        batch.extra["audio_ref"], batch.extra["speech_cond"] = audio_features.split(
            (64, 768), dim=1
        )
        batch.extra["soundtrack"] = F.pad(wave[0], (2000, 0))
        return batch

    def _forward_realtime(self, batch):
        if batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION) or (
            realtime_pipeline_enabled() and get_replica_group().rank_in_group != 0
        ):
            # Pipeline rank 1 receives the DAC tokens with each window.
            return batch
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        pcm = batch.condition_inputs.get(VIDU_REALTIME_PCM_CONDITION)
        if not isinstance(pcm, (bytes, bytearray)):
            raise ValueError("Vidu S3 realtime chunks need 0.5 s of PCM audio")
        wave = pcm_waveform(bytes(pcm))
        dac, speech = self.modules["audio_vae"], self.modules["audio_encoder"]
        with (
            self.use_declared_component(component_name="audio_vae", module=dac),
            self.use_declared_component(component_name="audio_encoder", module=speech),
        ):
            if batch.block_idx == 0:
                # The session opens on the portrait with a silent head.
                silence = silent_head()
                head = audio_condition(dac, speech, silence, None)
                batch.extra["head_audio_ref"], batch.extra["head_speech_cond"] = head
                state.previous_wave = silence
            audio_ref, speech_cond = audio_condition(
                dac, speech, wave, state.previous_wave
            )
        state.previous_wave = wave
        batch.extra["audio_ref"], batch.extra["speech_cond"] = audio_ref, speech_cond
        return batch


class ViduS3MediaStage(_ViduS3SourceStage):
    @property
    def parallelism_type(self):
        # Decoding is deterministic CPU work. Each rank decodes its own copy
        # instead of receiving the float32 clip (~300 MB at 720p) pickled
        # over the CPU group, which took longer than the decode itself.
        return StageParallelismType.REPLICATED

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None:
            return self._forward_realtime(batch)
        size = None
        if batch.width is not None and batch.height is not None:
            size = (batch.width // 2, batch.height // 2)
        if batch.audio_path:
            path = (
                batch.image_path[0]
                if isinstance(batch.image_path, list)
                else batch.image_path
            )
            src, reference = _portrait(path, size)
            refs = [reference]
            frames = batch.num_frames
            paths = dict.fromkeys(
                p
                for _, images in batch.extra.get("avatar_reference_changes", ())
                for p in images
            )
            batch.extra["avatar_reference_pixels"] = {
                p: _avatar_reference_image(p) for p in paths
            }
        else:
            limit = (
                batch.num_frames
                if "num_frames" in batch.extra.get("explicit_fields", ())
                else None
            )
            path = batch.video_path
            if isinstance(path, list):
                path = path[0]
            # The CPU resize took ~0.35 s of the ~0.75 s stage; the GPU one
            # rounds differently, so quality="exact" keeps the CPU resize. Pro
            # keeps it at every level: its MoE routing turns that rounding into
            # a different sample (25 dB on the Editing example, 35 dB on Mini).
            device = get_local_torch_device()
            src, frames = _video(
                path,
                size,
                limit,
                source_size=batch.extra.get("vidu_source_size"),
                device=(
                    device
                    if device.type == "cuda"
                    and quality_allows(batch.quality, "lossless")
                    and (server_args.model_variant or "").endswith("-mini")
                    else None
                ),
            )
            refs = [_reference_image(path) for path in batch.reference_images]
        batch.extra.update(source=src, references=refs, valid_frames=frames)
        batch.height, batch.width = src.size(-2) * 2, src.size(-1) * 2
        return batch

    def _forward_realtime(self, batch):
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        if batch.block_idx == 0:
            size = None
            if batch.width is not None and batch.height is not None:
                size = (batch.width // 2, batch.height // 2)
            path = batch.image_path
            if isinstance(path, list):
                path = path[0]
            src, reference = _portrait(path, size)
            h, w = src.shape[-2:]
            batch.extra.update(source=src, references=[reference])
            state.height, state.width = 2 * h, 2 * w
        batch.height, batch.width = state.height, state.width
        # The first window adds the portrait frame to the chunk's 12 frames.
        batch.extra["valid_frames"] = VIDU_REALTIME_CHUNK_FRAMES + (
            batch.block_idx == 0
        )
        return batch


class ViduS3VisualEncodingStage(PipelineStage):
    def __init__(self, vae, avatar):
        super().__init__()
        self.vae, self.avatar = vae, avatar

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "vae",
                start_at_stage_entry=False,
            )
        ]

    def _encode(self, pixels, *, image):
        def compute():
            with self.use_declared_component(component_name="vae", module=self.vae):
                return self.vae.encode(pixels, image=image)

        cache_inputs = (pixels, image)
        if pixels.is_contiguous(memory_format=torch.channels_last_3d):
            # Hash the interleaved RGB storage directly. Keep the encoder's
            # original strides in the key and pass its original view to the VAE.
            cache_inputs = (pixels.permute(0, 2, 3, 4, 1), pixels.stride(), image)
        return cached_vae_call(
            self.vae,
            "vidu_s3_encode",
            cache_inputs,
            compute,
            group=get_replica_group(),
        )

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None and batch.block_idx != 0:
            batch.extra["reference_latents"] = []
            return batch
        batch.latents = self._encode(batch.extra.pop("source"), image=self.avatar)
        batch.extra["reference_latents"] = [
            self._encode(ref, image=True) for ref in batch.extra.pop("references")
        ]
        if self.avatar:
            batch.extra["avatar_reference_latents"] = {
                path: self._encode(pixels, image=True)
                for path, pixels in batch.extra.pop(
                    "avatar_reference_pixels", {}
                ).items()
            }
        self.finish_unused_declared_component(component_name="vae", module=self.vae)
        return batch


class _ViduS3DenoisingStage(PipelineStage):
    attention_component: str

    @cached_property
    def _automatic_fa4_layers(self) -> tuple[LocalAttention, ...]:
        if (
            not current_platform.is_cuda()
            or current_platform.get_device_capability() != (10, 3)
        ):
            return ()
        args = self.server_args
        backend, _ = args.resolve_component_attention_backend(self.attention_component)
        if (
            args.attention_backend
            or backend
            or args.resolve_component_backend_by_role(self.attention_component)
        ):
            return ()
        return tuple(
            layer for layer in self.model.modules() if isinstance(layer, LocalAttention)
        )

    def _set_quality(self, quality: str) -> None:
        if not isinstance(self.model, torch.nn.Module):
            return
        # A B300 exact request uses the original SDPA implementation. The rolling
        # CUDA graphs already keep separate runners for each request quality.
        layers = self._automatic_fa4_layers
        target = (
            AttentionBackendEnum.FA
            if quality_allows(quality, "lossless")
            else AttentionBackendEnum.TORCH_SDPA
        )
        if layers and layers[0].backend != target:
            for layer in layers:
                prepare_attention_backend_override(layer, target)
            for layer in layers:
                apply_attention_backend_override(layer, target)
            self.log_debug("Selected %s attention for %s quality", target.name, quality)
        toggle_quality_fusions([self.model], quality)


class ViduS3BackboneStage(_ViduS3DenoisingStage):
    attention_component = "transformer"

    def __init__(self, model, avatar):
        super().__init__()
        self.model, self.avatar = model, avatar

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "transformer",
                allow_prefetch=False,
                release_after_use=True,
            )
        ]

    def _forward_realtime(self, batch):
        # One live chunk: the first also prefills the portrait with a silent
        # head. The backbone keeps its caches until the session is released.
        extra = batch.extra
        _prof = os.environ.get("VIDU_PROF_CHUNK")
        if _prof and batch.block_idx == int(_prof):
            from torch.profiler import ProfilerActivity, profile

            torch.cuda.synchronize()
            ViduS3BackboneStage._profiler = profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], with_stack=bool(os.environ.get("VIDU_PROF_STACK")))
            ViduS3BackboneStage._profiler.__enter__()
        if _prof and batch.block_idx == int(_prof) + 1 and getattr(ViduS3BackboneStage, "_profiler", None):
            torch.cuda.synchronize()
            ViduS3BackboneStage._profiler.__exit__(None, None, None)
            ViduS3BackboneStage._profiler.export_chrome_trace(
                "/data/wenhao/vidu/prof/chunk_r%d.json" % get_replica_group().rank_in_group
            )
            ViduS3BackboneStage._profiler = None
        if batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION) or (
            realtime_pipeline_enabled() and get_replica_group().rank_in_group != 0
        ):
            for key in ("speech_cond", "head_audio_ref", "head_speech_cond"):
                extra.pop(key, None)
            extra["windows"] = None
            return batch
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        first = batch.block_idx == 0
        base = ViduS3AvatarBackboneRequest(
            resolution=(batch.height // 2, batch.width // 2), seed=seed
        )
        changed = extra.pop("vidu_prompt_changed", first)
        outputs = []
        with self.use_declared_component(
            component_name="transformer", module=self.model
        ):
            if first:
                self.model.reset()
                prefill = replace(
                    base,
                    mode="prefill",
                    cond_video_latent=batch.latents,
                    audio_ref=extra.pop("head_audio_ref"),
                    speech_cond=extra.pop("head_speech_cond"),
                    prompt=batch.prompt_embeds[0],
                    prompt_mask=batch.prompt_attention_mask[0],
                )
                with set_forward_context(0, None, batch, quality=batch.quality):
                    outputs.append(self.model.infer(prefill))
            supply = changed and not first
            decode = replace(
                base,
                audio_ref=extra["audio_ref"],
                speech_cond=extra.pop("speech_cond"),
                prompt=batch.prompt_embeds[0] if supply else None,
                prompt_mask=batch.prompt_attention_mask[0] if supply else None,
            )
            with set_forward_context(
                batch.block_idx + 1, None, batch, quality=batch.quality
            ):
                outputs.append(
                    self.model.infer(
                        decode, on_step=lambda: self.check_cancelled(batch)
                    )
                )
        extra["windows"] = [torch.cat(outputs, dim=2)]
        return batch

    def forward(self, batch, server_args):
        self._set_quality(batch.quality)
        if getattr(batch, "session", None) is not None and self.avatar:
            return self._forward_realtime(batch)
        extra = batch.extra
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        # Avatar reference sets switch at their start times (body seconds).
        changes = iter(extra.pop("avatar_reference_changes", ()))
        change = next(changes, None)
        reference_latents = extra.pop("avatar_reference_latents", {})
        if self.avatar:
            duration = (extra["valid_frames"] - 1) / 24
            req = ViduS3AvatarBackboneRequest(
                resolution=(batch.height // 2, batch.width // 2),
                duration=duration,
                seed=seed,
                cond_video_latent=batch.latents,
                cache_references=True,
                audio_ref=extra["audio_ref"],
                speech_cond=extra.pop("speech_cond"),
            )
            chunks = 1 + round(duration * 2)
        else:
            req = ViduS3EditingBackboneRequest(
                source_latent=batch.latents,
                reference_latents=tuple(extra.pop("reference_latents"))
                or (batch.latents[:, :, :1],),
                seed=seed,
            )
            chunks = batch.latents.size(2)
        outputs = []
        intervals = extra["caption_intervals"]
        last = None
        idx = 0
        with self.use_declared_component(
            component_name="transformer", module=self.model
        ):
            self.model.reset()
            try:
                for i in range(chunks):
                    self.check_cancelled(batch)
                    t = max(0, i - 1) * 0.5 if self.avatar else 0
                    while idx + 1 < len(intervals) and intervals[idx + 1][0] <= t:
                        idx += 1
                    if not intervals[idx][0] <= t < intervals[idx][1]:
                        raise ValueError(f"Prompt timeline does not cover {t} seconds")
                    while change is not None and change[0] <= t:
                        req = replace(
                            req,
                            references=tuple(reference_latents[p] for p in change[1]),
                        )
                        change = next(changes, None)
                    supply = not self.avatar or idx != last
                    r = replace(
                        req,
                        mode="decode" if i else "prefill",
                        prompt=batch.prompt_embeds[idx] if supply else None,
                        prompt_mask=(
                            batch.prompt_attention_mask[idx] if supply else None
                        ),
                    )
                    with set_forward_context(i, None, batch, quality=batch.quality):
                        outputs.append(
                            self.model.infer(
                                r, on_step=lambda: self.check_cancelled(batch)
                            )
                        )
                    last = idx
            finally:
                self.model.reset()
        extra["windows"] = (
            [torch.cat(outputs[:2], dim=2), *outputs[2:]] if self.avatar else outputs
        )
        return batch


_FRAME_DTYPES = [torch.float32, torch.bfloat16, torch.float16]


class ViduS3RefineDecodeStage(_ViduS3DenoisingStage):
    attention_component = "transformer_2"

    def __init__(self, model, vae, avatar):
        super().__init__()
        self.model, self.vae, self.avatar = model, vae, avatar

    def component_uses(self, server_args, stage_name=None):
        stage = self._component_stage_name(stage_name)
        return [
            ComponentUse(stage, "transformer_2", allow_prefetch=False),
            ComponentUse(stage, "vae"),
        ]

    def _forward_realtime_pipelined(self, batch, marked_video):
        """Rank 1 refines window k-1 while rank 0 runs backbone k.

        Rank 0 sends each LR window and its DAC tokens to rank 1. By default
        rank 1 also decodes and returns frames; with VIDU_RT_DECODE_RANK0=1 it
        returns the HR latent and rank 0 decodes, which balances the two GPUs.
        Transfers are asynchronous and each result is collected one chunk after
        it was refined, so a window is emitted two chunks late and two
        trailing flush chunks emit the last windows.
        """
        group = get_replica_group()
        rank, ranks, comm = group.rank_in_group, group.ranks, group.device_group
        extra = batch.extra
        flush = bool(batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION))
        device = get_local_torch_device()
        decode_rank0 = realtime_pipeline_lag() == 2
        fast = quality_allows(batch.quality, "lossless")
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        height, width = batch.height, batch.width

        def result_shape(first):
            # What rank 1 returns for one window: HR latent or RGB frames.
            if decode_rank0:
                return (1, 48, 4 if first else 3, height // 16, width // 16)
            return (1, 3, 13 if first else 12, height, width)

        if rank == 0:
            if batch.block_idx == 0:
                self._pipeline0 = {"incoming": [], "outgoing": [], "sent": 0}
                if decode_rank0:
                    self.vae.reset_decode_state()
            state = self._pipeline0
            for work, _ in state["outgoing"]:
                work.wait()
            state["outgoing"] = []
            if not flush:
                (window,) = extra.pop("windows")
                window = window.float().contiguous()
                audio_ref = extra["audio_ref"].to(device, torch.float32).contiguous()
                for value in (window, audio_ref):
                    state["outgoing"].append((dist.isend(value, ranks[1], group=comm), value))
                state["sent"] += 1
            frames = torch.empty((1, 3, 0, height, width), dtype=torch.float32, device=device)
            # A transfer posted last chunk carries rank 1's previous result.
            ready = None
            if state["incoming"]:
                work, value = state["incoming"].pop(0)
                work.wait()
                ready = value
            if ready is not None:
                frames = (
                    marked_video(self.vae.decode_chunk(ready, fast=fast))
                    if decode_rank0
                    else ready
                )
            # Expect rank 1's result for the window it refines this chunk.
            received = state["sent"] - (0 if flush else 1)
            expected = state.setdefault("expected", 0)
            if expected < received:
                value = torch.empty(result_shape(expected == 0), dtype=torch.float32, device=device)
                state["incoming"].append((dist.irecv(value, ranks[1], group=comm), value))
                state["expected"] = expected + 1
            batch.num_frames = frames.size(2)
            return OutputBatch(output=frames, fps=24, metrics=batch.metrics)

        extra.pop("windows", None)
        with self.use_declared_component(
            component_name="transformer_2", module=self.model
        ):
            manager = self._component_residency_manager
            if manager is not None and not decode_rank0:
                manager.ensure_ready(
                    self._declared_component_use(component_name="vae"), module=self.vae
                )
            if batch.block_idx == 0:
                self.model.reset()
                self.vae.reset_decode_state()
                self._pipeline = {
                    "reference": extra.pop("reference_latents")[0].to(device),
                    "start": 0,
                    "incoming": None,
                    "outgoing": [],
                }
            state = self._pipeline
            for work, _ in state["outgoing"]:
                work.wait()
            state["outgoing"] = []
            if state["incoming"] is not None:
                works, window, audio_ref, block = state["incoming"]
                for work in works:
                    work.wait()
                req = ViduS3AvatarRefinerRequest(
                    window, audio_ref, state["reference"], state["start"], seed
                )
                if os.environ.get("VIDU_RT_FAKE_REFINE"):
                    # Benchmark only: emulate refiners on other GPUs.
                    first = state["start"] == 0
                    result = torch.zeros(
                        (1, 48, 4 if first else 3, height // 16, width // 16),
                        dtype=torch.float32,
                        device=device,
                    )
                else:
                    with set_forward_context(block, None, batch, quality=batch.quality):
                        result = self.model.infer(req)
                if not decode_rank0:
                    result = marked_video(self.vae.decode_chunk(result, fast=fast))
                result = result.float().contiguous()
                state["outgoing"].append((dist.isend(result, ranks[0], group=comm), result))
                state["start"] += window.size(2)
            state["incoming"] = None
            if not flush:
                window = torch.empty(
                    (1, 48, 4 if batch.block_idx == 0 else 3, height // 32, width // 32),
                    dtype=torch.float32,
                    device=device,
                )
                audio_ref = torch.empty((1, 64, 25), dtype=torch.float32, device=device)
                works = [dist.irecv(v, ranks[0], group=comm) for v in (window, audio_ref)]
                state["incoming"] = (works, window, audio_ref, batch.block_idx)
        batch.num_frames = 0
        return OutputBatch(output=None, fps=24, metrics=batch.metrics)

    def _forward_realtime(self, batch, marked_video):
        # Refine and decode one live window; the refiner and the causal VAE
        # decoder keep their state until the session is released.
        if realtime_pipeline_enabled():
            return self._forward_realtime_pipelined(batch, marked_video)
        if os.environ.get("VIDU_RT_FAKE_REFINE"):
            # Benchmark only: measure the backbone side with refiners elsewhere.
            batch.extra.pop("windows")
            count = VIDU_REALTIME_CHUNK_FRAMES + (batch.block_idx == 0)
            frames = torch.zeros(
                (1, 3, count, batch.height, batch.width),
                dtype=torch.float32,
                device=get_local_torch_device(),
            )
            batch.num_frames = count
            return OutputBatch(output=frames, fps=24, metrics=batch.metrics)
        extra = batch.extra
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        (window,) = extra.pop("windows")
        output_rank = get_replica_group().rank_in_group == 0
        with self.use_declared_component(
            component_name="transformer_2", module=self.model
        ):
            manager = self._component_residency_manager
            if manager is not None:
                manager.ensure_ready(
                    self._declared_component_use(component_name="vae"), module=self.vae
                )
            if batch.block_idx == 0:
                self.model.reset()
                self.vae.reset_decode_state()
                state.reference_latent = extra.pop("reference_latents")[0].cpu()
                state.latent_start = 0
            req = ViduS3AvatarRefinerRequest(
                window,
                extra["audio_ref"],
                state.reference_latent.to(window.device),
                state.latent_start,
                seed,
            )
            _tm = os.environ.get("VIDU_TIMING")
            if _tm:
                torch.cuda.synchronize(); _t0 = time.perf_counter()
            with set_forward_context(
                batch.block_idx, None, batch, quality=batch.quality
            ):
                z = self.model.infer(req)
            if _tm:
                torch.cuda.synchronize(); _t1 = time.perf_counter()
            frames = self.vae.decode_chunk(
                z, fast=quality_allows(batch.quality, "lossless")
            )
            if _tm:
                torch.cuda.synchronize(); _t2 = time.perf_counter()
            state.latent_start += window.size(2)
        batch.num_frames = frames.size(2)
        _out = marked_video(frames) if output_rank else None
        if _tm:
            torch.cuda.synchronize(); _t3 = time.perf_counter()
            print("VIDU_TIMING t0 %.3f end %.3f refine %.1f decode %.1f mark %.1f ms" % (_t0 % 1000, _t3 % 1000, (_t1-_t0)*1e3, (_t2-_t1)*1e3, (_t3-_t2)*1e3), flush=True)
        return OutputBatch(
            # The raw-frame transport converts to RGB24 on this device, so
            # only uint8 frames cross to the host.
            output=_out,
            fps=24,
            metrics=batch.metrics,
        )

    def forward(self, batch, server_args):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
            EncodeWhileDecoding,
            output_rank_saved,
            output_rank_video_path,
        )

        from .vidu_s3_media import marked_video

        self._set_quality(batch.quality)
        if getattr(batch, "session", None) is not None and self.avatar:
            return self._forward_realtime(batch, marked_video)
        extra = batch.extra
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        windows = extra.pop("windows")
        reference = extra.pop("reference_latents")[0] if self.avatar else None
        output_rank = get_replica_group().rank_in_group == 0
        batch.num_frames = extra["valid_frames"]
        path = output_rank_video_path(batch, server_args, 1)
        audio = extra.get("soundtrack")
        writer = (
            EncodeWhileDecoding(
                path,
                batch,
                audio=audio,
                audio_sample_rate=48000 if self.avatar else None,
            )
            if path and output_rank
            else None
        )
        output = None
        replay_latents = []
        paths = None
        remaining = batch.num_frames
        fast_decode = quality_allows(batch.quality, "lossless")

        def emit_frames(frames, encoder):
            nonlocal output, remaining
            if not output_rank or not remaining:
                return
            run = marked_video(frames[:, :, :remaining])
            if encoder is not None:
                encoder(run)
            else:
                if output is None:
                    shape = (*run.shape[:2], batch.num_frames, *run.shape[3:])
                    output = torch.empty(shape, dtype=run.dtype, device="cpu")
                output.narrow(2, batch.num_frames - remaining, run.size(2)).copy_(run)
            remaining -= run.size(2)

        start = 0
        with self.use_declared_component(
            component_name="transformer_2", module=self.model
        ):
            manager = self._component_residency_manager
            if manager is not None:
                manager.ensure_ready(
                    self._declared_component_use(component_name="vae"), module=self.vae
                )
            self.model.reset()
            self.vae.reset_decode_state()
            try:
                for i, lr in enumerate(windows):
                    self.check_cancelled(batch)
                    if self.avatar:
                        a = 8 + 25 * i
                        req = ViduS3AvatarRefinerRequest(
                            lr,
                            extra["audio_ref"][..., a : a + 25],
                            reference,
                            start,
                            seed,
                        )
                    else:
                        req = ViduS3EditingRefinerRequest(lr, reference, start, seed)
                    with set_forward_context(i, None, batch, quality=batch.quality):
                        z = self.model.infer(req)
                    frames = self.vae.decode_chunk(z, fast=fast_decode)
                    if i + 1 < len(windows):
                        reference = self.vae.encode(frames[:, :, -1:], image=True)
                    if path:
                        replay_latents.append(z.cpu())
                    emit_frames(frames, writer)
                    start += lr.size(2)
                if writer is not None:
                    paths = writer.finish()
                if path and not output_rank_saved(paths is not None):
                    # All decode ranks replay the causal VAE if the MP4 encoder failed.
                    self.vae.reset_decode_state()
                    remaining = batch.num_frames
                    for latent in replay_latents:
                        self.check_cancelled(batch)
                        frames = self.vae.decode_chunk(
                            latent.to(windows[0].device), fast=fast_decode
                        )
                        emit_frames(frames, None)
            except BaseException:
                if writer is not None:
                    writer.abort()
                raise
            finally:
                self.vae.reset_decode_state()
                self.model.reset()
        return OutputBatch(
            output=(
                output[:, :, : batch.num_frames - remaining]
                if output is not None
                else None
            ),
            output_file_paths=paths,
            audio=extra["soundtrack"][None] if self.avatar else None,
            audio_sample_rate=48000 if self.avatar else None,
            fps=24,
            metrics=batch.metrics,
        )
