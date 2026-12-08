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
    pipeline_host_group,
    realtime_pipeline_enabled,
    refiner_context_parallel,
    realtime_pipeline_lag,
    realtime_pipeline_layout,
    refiner_only,
    remote_refiner_url,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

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
            not _on_backbone_rank()
        ):
            # Refiner ranks receive the DAC tokens with each window.
            return batch
        if refiner_only():
            window, audio_ref = _unpack_window_payload(
                bytes(batch.condition_inputs.get(VIDU_REALTIME_PCM_CONDITION))
            )
            batch.extra["rt_window"], batch.extra["audio_ref"] = window, audio_ref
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


_REFINE_STAGE = [None]


class _HostRecv:
    """A host-memory receive; wait() lands it in its device tensor."""

    def __init__(self, work, cpu, device_value):
        self.work, self.cpu, self.device_value = work, cpu, device_value

    def wait(self):
        if self.work is not None:
            self.work.wait()
            if self.device_value is not None:
                self.device_value.copy_(self.cpu)
            self.work = None
        return True


def _offline_layout(batch):
    """(windows, LR frames of window j, decoded frames of window j) offline."""
    if batch.audio_path:
        windows = round((batch.extra["valid_frames"] - 1) / 12)
        return windows, lambda j: 4 if j == 0 else 3, lambda j: 13 if j == 0 else 12
    windows = batch.latents.size(2)
    return windows, lambda j: 1, lambda j: 1 if j == 0 else 4


def _offline_exchange(batch, j, window=None, frames=None):
    """One batched point-to-point exchange of the offline pipeline.

    Exchange j moves window j from rank 0 to rank 1 and the frames of window
    j - 1 back; a final exchange (j == windows) moves only the last frames.
    Both ranks issue the same exchanges in the same order, each as one NCCL
    group, so neither direction blocks the other. Returns rank 0's received
    frames slot (work, tensor) or None.
    """
    group = get_replica_group()
    device = get_local_torch_device()
    peer = group.ranks[1 - group.rank_in_group]
    windows, _, decoded = _offline_layout(batch)
    ops, slot = [], None
    if group.rank_in_group == 0:
        if window is not None:
            ops.append(dist.P2POp(dist.isend, window, peer, group=group.device_group))
        if j >= 1:
            buffer = torch.empty(
                (1, 3, decoded(j - 1), batch.height, batch.width),
                dtype=torch.float32,
                device=device,
            )
            ops.append(dist.P2POp(dist.irecv, buffer, peer, group=group.device_group))
            slot = [None, buffer]
    else:
        if j < windows:
            ops.append(dist.P2POp(dist.irecv, window, peer, group=group.device_group))
        if frames is not None:
            ops.append(dist.P2POp(dist.isend, frames, peer, group=group.device_group))
    works = dist.batch_isend_irecv(ops) if ops else []
    work = works[-1] if works else None
    if slot is not None:
        slot[0] = work
    return (work, window, frames, slot)


def _offline_pipeline() -> bool:
    """Offline Avatar on two GPUs: rank 0 backbone, rank 1 refiner and decoder."""
    return realtime_pipeline_layout() == ((0,), (1,), 1)


def _on_backbone_rank() -> bool:
    layout = realtime_pipeline_layout()
    return layout is None or get_replica_group().rank_in_group in layout[0]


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
                os.environ.get("VIDU_PROF_DIR", "/root/vidu/prof") + "/chunk_r%d.json" % get_replica_group().rank_in_group
            )
            ViduS3BackboneStage._profiler = None
        if batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION) or (
            not _on_backbone_rank()
        ):
            for key in ("speech_cond", "head_audio_ref", "head_speech_cond"):
                extra.pop(key, None)
            extra["windows"] = None
            return batch
        if refiner_only():
            extra["windows"] = [extra.pop("rt_window").to(get_local_torch_device())]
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
                        decode,
                        # The cancel check is a collective over every rank;
                        # the pipeline's refiner ranks skip the backbone.
                        on_step=None
                        if realtime_pipeline_enabled()
                        else lambda: self.check_cancelled(batch),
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
        pipelined = _offline_pipeline()
        if pipelined and not _on_backbone_rank():
            _REFINE_STAGE[0]._refine_offline_rank1(batch)
            for key in ("speech_cond", "avatar_reference_changes", "avatar_reference_latents"):
                extra.pop(key, None)
            extra["windows"] = None
            return batch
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
        sent = []
        intervals = extra["caption_intervals"]
        last = None
        idx = 0
        with self.use_declared_component(
            component_name="transformer", module=self.model
        ):
            self.model.reset()
            try:
                for i in range(chunks):
                    # The pipelined ranks run different loops: no per-chunk
                    # collective cancellation checks there.
                    if not pipelined:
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
                                r,
                                on_step=None
                                if pipelined
                                else lambda: self.check_cancelled(batch),
                            )
                        )
                    if pipelined and (i >= 1 or not self.avatar):
                        # Avatar's first window joins the head and the first chunk.
                        window = (
                            torch.cat(outputs[:2], dim=2)
                            if self.avatar and i == 1
                            else outputs[i]
                        )
                        sent.append(
                            _offline_exchange(
                                batch,
                                i - 1 if self.avatar else i,
                                window.float().contiguous(),
                            )
                        )
                    last = idx
            finally:
                self.model.reset()
        extra["windows"] = (
            [torch.cat(outputs[:2], dim=2), *outputs[2:]] if self.avatar else outputs
        )
        if pipelined:
            extra["windows"] = None
            extra["pipeline_sent"] = sent
        return batch


_FRAME_DTYPES = [torch.float32, torch.bfloat16, torch.float16]



# ---------------------------------------------------------------------------
# Split realtime serving: a backbone server and a refiner server, each with
# its own GPUs and process group, as in the reference engine. The backbone
# server's rank 0 streams each window (with its DAC tokens) to a refiner-only
# server's realtime session and returns the frames it gets back, a fixed
# number of chunks later. Nothing crosses between the two NCCL worlds.
# ---------------------------------------------------------------------------

_PAYLOAD_MAGIC = 0x56445333  # "VDS3"


def _pack_window_payload(window: torch.Tensor, audio_ref: torch.Tensor) -> bytes:
    import numpy as np

    _, _, frames, h, w = window.shape
    header = np.array([_PAYLOAD_MAGIC, frames, h, w], dtype="<i4").tobytes()
    body = window.float().contiguous().cpu().numpy().astype("<f4").tobytes()
    audio = audio_ref.float().contiguous().cpu().numpy().astype("<f4").tobytes()
    payload = header + body + audio
    size = int(os.environ.get("VIDU_RT_REMOTE_PAYLOAD_BYTES", len(payload)))
    if len(payload) > size:
        raise ValueError(f"window payload {len(payload)} B exceeds {size} B")
    return payload.ljust(size, b"\0")


def _unpack_window_payload(payload: bytes):
    import numpy as np

    magic, frames, h, w = np.frombuffer(payload[:16], dtype="<i4").tolist()
    if magic != _PAYLOAD_MAGIC:
        raise ValueError("Vidu S3 refiner payload has a bad header")
    n = 48 * frames * h * w
    window = torch.from_numpy(
        np.frombuffer(payload[16 : 16 + 4 * n], dtype="<f4").copy()
    ).view(1, 48, frames, h, w)
    audio = torch.from_numpy(
        np.frombuffer(payload[16 + 4 * n : 16 + 4 * n + 4 * 64 * 25], dtype="<f4").copy()
    ).view(1, 64, 25)
    return window, audio


class _RemoteRefiner:
    """Websocket client of a refiner-only server, run on its own event loop."""

    def __init__(self, url: str):
        import asyncio
        import threading

        self.url = url
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="vidu-remote").start()
        self.ws = None
        self.frames = None

    def _run(self, coro):
        import asyncio

        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def start(self, init: dict):
        import queue

        self.frames = queue.Queue()
        self._run(self._start(init, self.frames)).result()

    async def _start(self, init, frames):
        import asyncio

        import msgspec
        import websockets

        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        self.ws = await websockets.connect(self.url, max_size=1 << 31)
        await self.ws.send(msgspec.msgpack.encode(init))
        asyncio.ensure_future(self._read(self.ws, frames))

    async def _read(self, ws, frames):
        import msgspec
        import websockets

        pending, parts = None, []
        try:
            while True:
                msg = await ws.recv()
                header = payload = None
                if pending is not None and isinstance(msg, (bytes, bytearray)):
                    try:
                        decoded = msgspec.msgpack.decode(msg)
                    except Exception:
                        decoded = None
                    if isinstance(decoded, dict):
                        msg_dict = decoded
                    else:
                        header, payload, pending = pending, bytes(msg), None
                        msg_dict = None
                else:
                    msg_dict = msgspec.msgpack.decode(msg)
                if header is None:
                    if not isinstance(msg_dict, dict):
                        continue
                    kind = msg_dict.get("type")
                    if kind == "frame_batch_header":
                        pending = msg_dict
                        continue
                    if kind == "error":
                        frames.put(RuntimeError(str(msg_dict.get("content"))))
                        return
                    if kind != "frame_batch":
                        continue
                    header, payload = msg_dict, msg_dict["payload"]
                parts.append(payload)
                if header.get("is_final_frame_batch", True):
                    frames.put((header["width"], header["height"], b"".join(parts)))
                    parts = []
        except websockets.ConnectionClosed:
            pass
        except Exception as exc:  # surface reader failures to the caller
            frames.put(exc)

    def send(self, payload: bytes, index: int):
        import msgspec

        message = msgspec.msgpack.encode(
            {"type": "event", "kind": "audio", "payload": {"pcm": payload}, "event_id": index}
        )
        self._run(self.ws.send(message))

    def end(self):
        import msgspec

        if self.ws is not None:
            self._run(self.ws.send(msgspec.msgpack.encode({"type": "event", "kind": "end"})))

    def next_frames(self, timeout: float = 120.0) -> torch.Tensor:
        import numpy as np

        item = self.frames.get(timeout=timeout)
        if isinstance(item, BaseException):
            raise RuntimeError("Vidu S3 remote refiner failed") from item
        width, height, raw = item
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
        # Already RGB24: the output path passes uint8 frames through unchanged.
        return torch.from_numpy(pixels.copy()).permute(3, 0, 1, 2)[None]


class ViduS3RefineDecodeStage(_ViduS3DenoisingStage):
    attention_component = "transformer_2"

    def __init__(self, model, vae, avatar):
        super().__init__()
        self.model, self.vae, self.avatar = model, vae, avatar
        _REFINE_STAGE[0] = self

    def component_uses(self, server_args, stage_name=None):
        stage = self._component_stage_name(stage_name)
        return [
            ComponentUse(stage, "transformer_2", allow_prefetch=False),
            ComponentUse(stage, "vae"),
        ]

    # ------------------------------------------------------------------
    # Decoupled realtime pipeline (VIDU_RT_DECOUPLE=1)
    #
    # As in the reference engine, the refiner ranks run their own loop: a
    # worker thread on each refiner rank, on its own CUDA stream, refines
    # every window context-parallel over the refiner group, and the decode
    # rank (the refiner leader) decodes it and returns the frames. Rank 0
    # only exchanges host-memory messages with the leader on a dedicated gloo
    # group, so the backbone ranks never wait on refiner GPU work, and the
    # refiner ranks' main threads do no GPU work per chunk.
    # ------------------------------------------------------------------

    @staticmethod
    def _decoupled_tag(session, index, kind):
        return (session << 24) + (index << 4) + kind

    def _decoupled_send_end(self, state):
        from sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader import (
            pipeline_host_group,
        )

        group = get_replica_group()
        _, _, leader = realtime_pipeline_layout()
        header = torch.tensor([0, state["windows"], 0, 0], dtype=torch.int64)
        work = dist.isend(
            header,
            group.ranks[leader],
            group=pipeline_host_group(),
            tag=self._decoupled_tag(state["session"], state["windows"], 0),
        )
        state["outgoing"].append((work, header))
        state["ended"] = True

    def _forward_realtime_remote(self, batch):
        """Backbone server side of split realtime serving (rank 0 only)."""
        group = get_replica_group()
        extra = batch.extra
        flush = bool(batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION))
        height, width = batch.height, batch.width
        chunk = batch.block_idx
        empty = torch.empty((1, 3, 0, height, width), dtype=torch.uint8)
        if group.rank_in_group != 0:
            extra.pop("windows", None)
            batch.num_frames = 0
            return OutputBatch(output=None, fps=24, metrics=batch.metrics)
        remote = getattr(self, "_remote", None)
        if remote is None:
            remote = self._remote = _RemoteRefiner(remote_refiner_url())
        if chunk == 0:
            path = batch.image_path[0] if isinstance(batch.image_path, list) else batch.image_path
            with open(path, "rb") as f:
                portrait = f.read()
            seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
            init = {
                "type": "init",
                "prompt": batch.prompt if isinstance(batch.prompt, str) else str(batch.prompt),
                "first_frame": portrait,
                "seed": int(seed),
                "realtime_output_format": "raw",
            }
            if batch.quality:
                init["quality"] = batch.quality
            remote.start(init)
            self._remote_sent = 0
            self._remote_ended = False
        if not flush:
            (window,) = extra.pop("windows")
            if os.environ.get("VIDU_HASH_WINDOWS"):
                import hashlib

                print("VIDU_WINDOW", chunk, hashlib.md5(window.float().cpu().numpy().tobytes()).hexdigest()[:12], flush=True)
            remote.send(_pack_window_payload(window, extra["audio_ref"]), chunk)
            self._remote_sent += 1
        else:
            extra.pop("windows", None)
            if not self._remote_ended:
                remote.end()
                self._remote_ended = True
        output = empty
        if chunk - realtime_pipeline_lag() >= 0 and chunk - realtime_pipeline_lag() < self._remote_sent:
            output = remote.next_frames()
        batch.num_frames = output.size(2)
        return OutputBatch(output=output, fps=24, metrics=batch.metrics)

    def _forward_realtime_decoupled(self, batch, marked_video):
        import queue
        import threading

        from sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader import (
            pipeline_host_group,
        )

        _, refiners, leader = realtime_pipeline_layout()
        group = get_replica_group()
        rank, ranks = group.rank_in_group, group.ranks
        extra = batch.extra
        flush = bool(batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION))
        device = get_local_torch_device()
        height, width = batch.height, batch.width
        chunk = batch.block_idx
        lr = (48, height // 32, width // 32)
        if chunk == 0:
            self._pipeline_session = getattr(self, "_pipeline_session", -1) + 1
        session = self._pipeline_session % 64
        empty = OutputBatch(output=None, fps=24, metrics=batch.metrics)
        batch.num_frames = 0

        if rank in refiners:
            extra.pop("windows", None)
            if chunk == 0:
                if getattr(self, "_worker_queue", None) is None:
                    self._worker_queue = queue.Queue()
                    self._marked_video = marked_video
                    threading.Thread(
                        target=self._decoupled_worker, daemon=True, name="vidu-refiner"
                    ).start()
                self._worker_queue.put(
                    dict(
                        session=session,
                        reference=extra.pop("reference_latents")[0],
                        seed=batch.seed[0] if isinstance(batch.seed, list) else batch.seed,
                        batch=batch,
                        quality=batch.quality,
                        fast=quality_allows(batch.quality, "lossless"),
                        height=height,
                        width=width,
                    )
                )
            return empty
        if rank != 0:
            extra.pop("windows", None)
            return empty

        if chunk == 0:
            previous = getattr(self, "_decoupled", None)
            if previous is not None and not previous["ended"]:
                self._decoupled_send_end(previous)
            self._decoupled = dict(
                session=session,
                windows=0,
                previous=None,
                frames={},
                outgoing=[] if previous is None else previous["outgoing"],
                ended=False,
            )
        state = self._decoupled
        state["outgoing"] = [
            item for item in state["outgoing"] if not item[0].is_completed()
        ]
        host = pipeline_host_group()
        tag = self._decoupled_tag
        if not flush:
            (window,) = extra.pop("windows")
            window = window.float()
            if os.environ.get("VIDU_HASH_WINDOWS"):
                import hashlib

                print("VIDU_WINDOW", chunk, hashlib.md5(window.cpu().numpy().tobytes()).hexdigest()[:12], flush=True)
            audio_ref = extra["audio_ref"].to(device, torch.float32)
            context = torch.zeros((1, 48, 1, *lr[1:]), device=device)
            tail = torch.zeros((1, 64, 2), device=device)
            if state["previous"] is not None:
                context = state["previous"][0][:, :, -1:]
                tail = state["previous"][1][..., -2:]
            state["previous"] = (window, audio_ref)
            j = state["windows"]
            state["windows"] += 1
            header = torch.tensor([1, j, window.size(2), 0], dtype=torch.int64)
            for k, value in enumerate((header, window, audio_ref, context, tail)):
                cpu = value.detach().contiguous().cpu()
                work = dist.isend(cpu, ranks[leader], group=host, tag=tag(session, j, k))
                state["outgoing"].append((work, cpu))
            frames = torch.empty((1, 3, 13 if j == 0 else 12, height, width), dtype=torch.float32)
            work = dist.irecv(frames, ranks[leader], group=host, tag=tag(session, j, 8))
            state["frames"][j] = (work, frames)
        else:
            extra.pop("windows", None)
            if not state["ended"]:
                self._decoupled_send_end(state)
        output = torch.empty((1, 3, 0, height, width), dtype=torch.float32)
        j = chunk - realtime_pipeline_lag()
        if j in state["frames"]:
            work, frames = state["frames"].pop(j)
            work.wait()
            output = frames
        batch.num_frames = output.size(2)
        return OutputBatch(output=output, fps=24, metrics=batch.metrics)

    def _decoupled_worker(self):
        from sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader import (
            _pipeline_groups,
            pipeline_host_group,
        )

        _, refiners, leader = realtime_pipeline_layout()
        group = get_replica_group()
        rank, ranks = group.rank_in_group, group.ranks
        device = get_local_torch_device()
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device)
        refiner_group = _pipeline_groups()[3]
        host = pipeline_host_group()
        tag = self._decoupled_tag
        is_leader = rank == leader
        import queue
        import threading

        outbox = queue.Queue(maxsize=4)

        def sender():
            torch.cuda.set_device(device)
            while True:
                ready, frames, frames_tag = outbox.get()
                ready.synchronize()
                dist.send(frames.cpu(), ranks[0], group=host, tag=frames_tag)

        if is_leader:
            threading.Thread(target=sender, daemon=True, name="vidu-frames").start()
        while True:
            params = self._worker_queue.get()
            session = params["session"]
            lr = (48, params["height"] // 32, params["width"] // 32)
            try:
                with torch.cuda.stream(stream), torch.inference_mode():
                    self.model.reset()
                    if is_leader:
                        self.vae.reset_decode_state()
                    reference = params["reference"].to(device)
                    j = 0
                    while True:
                        header = torch.zeros(4, dtype=torch.int64)
                        if is_leader:
                            dist.recv(header, ranks[0], group=host, tag=tag(session, j, 0))
                        header_gpu = header.to(device)
                        dist.broadcast(header_gpu, ranks[leader], group=refiner_group)
                        kind, index, lr_frames, _ = header_gpu.cpu().tolist()
                        if kind == 0:
                            break
                        shapes = (
                            (1, 48, lr_frames, *lr[1:]),
                            (1, 64, 25),
                            (1, 48, 1, *lr[1:]),
                            (1, 64, 2),
                        )
                        values = []
                        for k, shape in enumerate(shapes, 1):
                            if is_leader:
                                cpu = torch.empty(shape, dtype=torch.float32)
                                dist.recv(cpu, ranks[0], group=host, tag=tag(session, j, k))
                                value = cpu.to(device)
                            else:
                                value = torch.empty(shape, dtype=torch.float32, device=device)
                            dist.broadcast(value, ranks[leader], group=refiner_group)
                            values.append(value)
                        window, audio_ref, context, tail = values
                        self.model.reset()
                        if j > 0:
                            self.model.previous_lr = context
                            self.model.dac_tail = tail.to(self.model.dtype)
                            self.model.next_start = 1 + 3 * j
                        req = ViduS3AvatarRefinerRequest(
                            window, audio_ref, reference, self.model.next_start, params["seed"]
                        )
                        with set_forward_context(j, None, params["batch"], quality=params["quality"]):
                            z = self.model.infer(req).float()
                        if is_leader:
                            frames = self._marked_video(
                                self.vae.decode_chunk(z, fast=params["fast"])
                            ).float().contiguous()
                            ready = torch.cuda.Event()
                            ready.record(stream)
                            # A sender thread copies and ships the frames, so
                            # the next window's refine starts right away.
                            outbox.put((ready, frames, tag(session, j, 8)))
                        j += 1
            except Exception:  # keep the worker alive for the next session
                logger.exception("Vidu S3 decoupled refiner worker failed")

    def _forward_realtime_pipelined(self, batch, marked_video):
        """One chunk of the stage pipeline (see realtime_pipeline_layout).

        Window j is computed by the backbone in chunk j and sent to refiner
        rank refiners[j % R] with the LR frame and DAC tail it continues from.
        That rank refines it in chunk j + 1 and sends the HR latent to the
        decode rank, which decodes windows in order in chunk j + 2 and sends
        the frames to rank 0; rank 0 emits them in chunk j + 3 (j + 2 when it
        decodes itself). All transfers are asynchronous, so a refiner may take
        longer than one chunk while the others proceed. Trailing flush chunks
        drain the windows still in flight.
        """
        backbone_ranks, refiners, decoder = realtime_pipeline_layout()
        group = get_replica_group()
        rank, ranks, comm = group.rank_in_group, group.ranks, group.device_group
        extra = batch.extra
        flush = bool(batch.condition_inputs.get(VIDU_REALTIME_FLUSH_CONDITION))
        device = get_local_torch_device()
        fast = quality_allows(batch.quality, "lossless")
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        height, width = batch.height, batch.width
        chunk = batch.block_idx
        hr = (48, height // 16, width // 16)
        lr = (48, height // 32, width // 32)

        rcp = refiner_context_parallel()
        relay = (
            rcp and os.environ.get("VIDU_RT_HOST_P2P") == "1" and decoder in refiners
        )

        def owner(j):
            return refiners[j % len(refiners)]

        ops, slots = [], []
        host = os.environ.get("VIDU_RT_HOST_P2P") == "1"
        counters = {}

        def tag(peer):
            # Both ends of a pair post its messages in the same order per chunk.
            k = counters.get(peer, 0)
            counters[peer] = k + 1
            # Sessions take turns in the tag space, so a message left over
            # from an earlier session never matches this one.
            return ((self._pipeline_session % 64) << 25) + chunk * 16 + k

        def isend(value, dst):
            value = value.contiguous()
            if host:
                # Through host memory on the CPU group: a transfer waiting on
                # a busy peer never blocks a GPU stream.
                cpu = value.detach().cpu()
                work = dist.isend(cpu, ranks[dst], group=pipeline_host_group(), tag=tag((dst, "send")))
                state["outgoing"].append([work, cpu])
                return
            ops.append(dist.P2POp(dist.isend, value, ranks[dst], group=comm))
            slot = [None, value]
            slots.append(slot)
            state["outgoing"].append(slot)

        def irecv(shape, src, keep_cpu=False):
            if host:
                cpu = torch.empty(shape, dtype=torch.float32)
                work = dist.irecv(cpu, ranks[src], group=pipeline_host_group(), tag=tag((src, "recv")))
                if keep_cpu:
                    # Output frames leave through the host anyway.
                    return [_HostRecv(work, cpu, None), cpu]
                value = torch.empty(shape, dtype=torch.float32, device=device)
                return [_HostRecv(work, cpu, value), value]
            value = torch.empty(shape, dtype=torch.float32, device=device)
            ops.append(dist.P2POp(dist.irecv, value, ranks[src], group=comm))
            slot = [None, value]
            slots.append(slot)
            return slot

        if chunk == 0:
            self._pipeline_session = getattr(self, "_pipeline_session", -1) + 1
            self._pipeline = {
                "outgoing": [],
                "windows": 0,
                "inbox": {},
                "latents": {},
                "frames": {},
                "previous": None,
            }
            if rank in refiners:
                self.model.reset()
                self._pipeline["reference"] = extra.pop("reference_latents")[0].to(
                    device
                )
            if rank == decoder:
                self.vae.reset_decode_state()
        state = self._pipeline
        for work, _ in state["outgoing"]:
            work.wait()
        state["outgoing"] = []
        windows_before = state["windows"]
        if not flush:
            state["windows"] += 1
        output = torch.empty((1, 3, 0, height, width), dtype=torch.float32, device=device)

        # Rank 0 sends window `chunk` with the context its refiner continues from.
        if rank == 0 and not flush:
            (window,) = extra.pop("windows")
            window = window.float()
            if os.environ.get("VIDU_HASH_WINDOWS"):
                import hashlib

                print("VIDU_WINDOW", chunk, hashlib.md5(window.cpu().numpy().tobytes()).hexdigest()[:12], flush=True)
            audio_ref = extra["audio_ref"].to(device, torch.float32)
            previous = state["previous"]
            context = torch.zeros((1, 48, 1, *lr[1:]), device=device)
            tail = torch.zeros((1, 64, 2), device=device)
            if previous is not None:
                context, tail = previous[0][:, :, -1:], previous[1][..., -2:]
            state["previous"] = (window, audio_ref)
            for dst in (decoder,) if relay else refiners if rcp else (owner(chunk),):
                for value in (window, audio_ref, context, tail):
                    isend(value, dst)
        else:
            extra.pop("windows", None)

        # The decode rank decodes window chunk-2 first, then hands it on.
        if rank == decoder and 0 <= chunk - 2 < windows_before:
            j = chunk - 2
            if j in state["latents"]:
                z = state["latents"].pop(j)
            else:
                work, z = state["inbox"].pop(("z", j))
                work.wait()
            frames = marked_video(self.vae.decode_chunk(z, fast=fast)).float()
            if decoder == 0:
                output = frames
            else:
                isend(frames, 0)

        # A refiner refines the window it received last chunk.
        if rank in refiners and ("w", chunk - 1) in state["inbox"]:
            j = chunk - 1
            received = state["inbox"].pop(("w", j))
            if relay:
                from sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader import (
                    _pipeline_groups,
                )

                refiner_group = _pipeline_groups()[3]
                if rank == decoder:
                    for work, _ in received:
                        work.wait()
                    values = [value for _, value in received]
                else:
                    values = [
                        torch.empty(shape, dtype=torch.float32, device=device)
                        for shape in received
                    ]
                for value in values:
                    dist.broadcast(value, ranks[decoder], group=refiner_group)
                received = [(None, value) for value in values]
            for work, _ in received:
                if work is None:
                    continue
                work.wait()
            window, audio_ref, context, tail = (value for _, value in received)
            self.model.reset()
            if j > 0:
                self.model.previous_lr = context
                self.model.dac_tail = tail.to(self.model.dtype)
                self.model.next_start = 1 + 3 * j
            req = ViduS3AvatarRefinerRequest(
                window, audio_ref, state["reference"], self.model.next_start, seed
            )
            if os.environ.get("VIDU_RT_FAKE_REFINE"):
                # Benchmark only: emulate refiners on other GPUs.
                z = torch.zeros((1, *hr[:1], window.size(2), *hr[1:]), device=device)
            else:
                with set_forward_context(j, None, batch, quality=batch.quality):
                    z = self.model.infer(req).float()
            if rank == decoder:
                state["latents"][j] = z
            elif not rcp:
                isend(z, decoder)

        # Post this chunk's receives.
        if rank in refiners and not flush and (rcp or owner(chunk) == rank):
            first = chunk == 0
            shapes = (
                (1, 48, 4 if first else 3, *lr[1:]),
                (1, 64, 25),
                (1, 48, 1, *lr[1:]),
                (1, 64, 2),
            )
            state["inbox"][("w", chunk)] = (
                list(shapes)
                if relay and rank != decoder
                else [irecv(shape, 0) for shape in shapes]
            )
        j = chunk - 1
        if rank == decoder and 0 <= j < state["windows"] and owner(j) != decoder and not rcp:
            first = j == 0
            state["inbox"][("z", j)] = irecv((1, 48, 4 if first else 3, *hr[1:]), owner(j))
        j = chunk - 2
        if rank == 0 and decoder != 0 and 0 <= j < windows_before:
            state["frames"][j] = irecv(
                (1, 3, 13 if j == 0 else 12, height, width), decoder, keep_cpu=True
            )
        if ops:
            works = dist.batch_isend_irecv(ops)
            # NCCL coalesces the group into one work; waiting on it covers all.
            if len(works) != len(ops):
                works = [works[-1]] * len(ops)
            for slot, work in zip(slots, works):
                slot[0] = work
        # Rank 0 emits the frames posted last chunk.
        if rank == 0 and decoder != 0 and (chunk - 3) in state["frames"]:
            work, frames = state["frames"].pop(chunk - 3)
            work.wait()
            output = frames
        batch.num_frames = output.size(2)
        return OutputBatch(
            output=output if rank == 0 else None, fps=24, metrics=batch.metrics
        )

    def _refine_offline_rank1(self, batch):
        """Offline pipeline, rank 1: refine and decode each window as it arrives.

        Runs inside the backbone stage, concurrently with rank 0's backbone;
        exchange j hands back the frames of window j - 1.
        """
        from .vidu_s3_media import marked_video

        extra = batch.extra
        device = get_local_torch_device()
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        windows, lr_frames, _ = _offline_layout(batch)
        reference = extra["reference_latents"][0] if self.avatar else None
        fast = quality_allows(batch.quality, "lossless")
        self._set_quality(batch.quality)
        exchanges, frames = [], None
        self.model.reset()
        self.vae.reset_decode_state()
        start = 0
        try:
            for i in range(windows):
                lr = torch.empty(
                    (1, 48, lr_frames(i), batch.height // 32, batch.width // 32),
                    dtype=torch.float32,
                    device=device,
                )
                exchange = _offline_exchange(batch, i, window=lr, frames=frames)
                exchanges.append(exchange)
                exchange[0].wait()
                if self.avatar:
                    a = 8 + 25 * i
                    req = ViduS3AvatarRefinerRequest(
                        lr, extra["audio_ref"][..., a : a + 25], reference, start, seed
                    )
                else:
                    req = ViduS3EditingRefinerRequest(lr, reference, start, seed)
                with set_forward_context(i, None, batch, quality=batch.quality):
                    z = self.model.infer(req)
                decoded = self.vae.decode_chunk(z, fast=fast)
                if i + 1 < windows:
                    reference = self.vae.encode(decoded[:, :, -1:], image=True)
                frames = marked_video(decoded).float().contiguous()
                start += lr.size(2)
        finally:
            self.vae.reset_decode_state()
            self.model.reset()
        extra["pipeline_sent"] = exchanges
        extra["pipeline_last_frames"] = frames

    def _forward_offline_pipelined(self, batch, server_args):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
            EncodeWhileDecoding,
            output_rank_video_path,
        )

        extra = batch.extra
        group = get_replica_group()
        exchanges = extra.pop("pipeline_sent", [])
        windows, _, _ = _offline_layout(batch)
        # The final exchange moves the last window's frames.
        final = _offline_exchange(
            batch, windows, frames=extra.pop("pipeline_last_frames", None)
        )
        if group.rank_in_group != 0:
            for work, *_ in (*exchanges, final):
                if work is not None:
                    work.wait()
            return OutputBatch(output=None, fps=24, metrics=batch.metrics)
        batch.num_frames = extra["valid_frames"]
        path = output_rank_video_path(batch, server_args, 1)
        writer = (
            EncodeWhileDecoding(
                path,
                batch,
                audio=extra.get("soundtrack"),
                audio_sample_rate=48000 if self.avatar else None,
            )
            if path
            else None
        )
        runs, paths = [], None
        remaining = batch.num_frames
        try:
            for _, _, _, slot in (*exchanges, final):
                if slot is None:
                    continue
                slot[0].wait()
                # Editing pads the source to whole VAE groups: drop the extra frames.
                run = slot[1][:, :, :remaining]
                remaining -= run.size(2)
                if not run.size(2):
                    continue
                if writer is not None:
                    writer(run)
                else:
                    runs.append(run.cpu())
            if writer is not None:
                paths = writer.finish()
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        return OutputBatch(
            output=torch.cat(runs, dim=2) if runs else None,
            output_file_paths=paths,
            audio=extra["soundtrack"][None] if self.avatar else None,
            audio_sample_rate=48000 if self.avatar else None,
            fps=24,
            metrics=batch.metrics,
        )

    def _forward_realtime(self, batch, marked_video):
        # Refine and decode one live window; the refiner and the causal VAE
        # decoder keep their state until the session is released.
        if remote_refiner_url():
            return self._forward_realtime_remote(batch)
        if realtime_pipeline_enabled():
            if os.environ.get("VIDU_RT_DECOUPLE") == "1":
                return self._forward_realtime_decoupled(batch, marked_video)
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
        if _offline_pipeline():
            return self._forward_offline_pipelined(batch, server_args)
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
