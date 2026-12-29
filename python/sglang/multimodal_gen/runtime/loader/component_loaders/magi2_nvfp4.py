# SPDX-License-Identifier: Apache-2.0
"""Load the Comfy NVFP4 layout used by mesmertech/MAGI-2-NVFP4."""

from __future__ import annotations

import json
from contextlib import ExitStack

import torch
from safetensors import safe_open


def _untile(scales: torch.Tensor, k: int) -> torch.Tensor:
    # cuBLAS scale tiles store 128 rows x 4 blocks in [32, 4, 4] order.
    return (
        scales.view(torch.uint8)
        .reshape(-1, k // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(scales.shape)
    )


def _group_gate_up(x: torch.Tensor) -> torch.Tensor:
    # Checkpoint [all gate | all up] -> CuTe [64 up | 64 gate] per tile.
    gate, up = x.chunk(2, dim=1)
    return torch.stack(
        (up.unflatten(1, (-1, 64)), gate.unflatten(1, (-1, 64))), dim=2
    ).reshape_as(x)


def _repack(q: torch.Tensor, scales: torch.Tensor, *, gate_up: bool):
    e, m, half_k = q.shape
    # Comfy puts the even value in the high nibble. FlashInfer uses the low one.
    q = (q << 4) | (q >> 4)
    sf = scales.view(torch.uint8)
    if gate_up:
        q = _group_gate_up(q)
        rows = _group_gate_up(_untile(sf, half_k * 2))
        sf = rows.reshape(-1, 4, 32, half_k // 32, 4).permute(0, 3, 2, 1, 4)
    return q, sf.reshape(e * m, half_k // 8)


def _decode_dense(
    dest: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, alpha: torch.Tensor
):
    k = dest.shape[1]
    pos = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    lut = torch.tensor(pos + [-x for x in pos], device=dest.device, dtype=torch.float32)
    # Bound intermediate indices even for the 98,304-row gate/up projection.
    for start in range(0, len(dest), 1024):
        sl = slice(start, start + 1024)
        codes = torch.stack((q[sl] >> 4, q[sl] & 15), dim=-1).reshape(-1, 16)
        sf = _untile(scales[sl], k).view(torch.float8_e4m3fn).float()
        values = lut[codes.long()] * (sf.reshape(-1, 1) * alpha)
        dest[sl].copy_(values.reshape(-1, k))


class Magi2Nvfp4Checkpoint:
    def __init__(self, files, shard, device):
        self.files = files.copy()
        self.stack = ExitStack()
        self.handles = {}
        self.rows = slice(*shard.row_range) if shard.row_range else slice(None)
        self.total = shard.num_heads * shard.num_experts
        self.device = device

    def _read(self, key, *, shape, dtype, sharded=False):
        if key not in self.files:
            raise ValueError(f"Missing MAGI-2 NVFP4 tensor {key}")
        path = self.files.pop(key)
        if path not in self.handles:
            self.handles[path] = self.stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
        src = self.handles[path].get_slice(key)
        scalar = not shape and src.get_shape() in ([], [1])
        if (not scalar and src.get_shape() != list(shape)) or src.get_dtype() != dtype:
            raise ValueError(
                f"{key}: expected {shape} {dtype}, got {src.get_shape()} {src.get_dtype()}"
            )
        if scalar:
            return self.handles[path].get_tensor(key).reshape(()).to(self.device)
        return src[self.rows if sharded else slice(None)].to(self.device)

    def _projection(self, name, m, k, *, expert):
        if m % 128 or k % 64:
            raise ValueError(f"{name}: NVFP4 requires 128-row and 64-column alignment")
        key = name + ".comfy_quant"
        if key not in self.files:
            raise ValueError(f"Missing MAGI-2 NVFP4 metadata {key}")
        with safe_open(self.files.pop(key), framework="pt", device="cpu") as f:
            metadata = f.get_tensor(key)
            if (
                metadata.dtype != torch.uint8
                or metadata.ndim != 1
                or metadata.numel() > 4096
            ):
                raise ValueError(f"Invalid MAGI-2 NVFP4 metadata {key}")
            cfg = json.loads(bytes(metadata.tolist()))
        count = self.total if expert else 1
        if cfg.get("format") != "nvfp4" or cfg.get("num_experts", count) != count:
            raise ValueError(f"Invalid NVFP4 format or expert count for {name}")
        batch = (count,) if expert else ()
        q = self._read(
            name + ".weight", shape=(*batch, m, k // 2), dtype="U8", sharded=expert
        )
        sf = self._read(
            name + ".weight_scale",
            shape=(*batch, m, k // 16),
            dtype="F8_E4M3",
            sharded=expert,
        )
        alpha = self._read(
            name + ".weight_scale_2", shape=batch, dtype="F32", sharded=expert
        )
        if not (torch.isfinite(alpha) & (alpha > 0)).all():
            raise ValueError(f"{name}: invalid NVFP4 global scale")
        return q, sf, alpha

    def _experts(self, prefix, experts):
        i, d = experts.intermediate_size, experts.head_dim
        packed = []
        for suffix, m, k in (("W_gate_up", 2 * i, d), ("W_down", d, i)):
            q, sf, alpha = self._projection(prefix + suffix, m, k, expert=True)
            packed.extend((*_repack(q, sf, gate_up=suffix == "W_gate_up"), alpha))
        return tuple(packed)

    @torch.no_grad()
    def load(self, model, tier, checkpoint_key):
        # Keep zero-length parameters for the same released-weight contract as BF16 loading.
        for idx in model.config.moe_layers:
            model.blocks[idx].mlp.moe_mlp.experts._maybe_release_bf16_weights(True)
        model.to_empty(device=self.device)
        model.post_load_weights()
        with self.stack:
            for target, dest in model.state_dict().items():
                if ".moe_mlp.experts." in target:
                    continue
                key = checkpoint_key(target)
                prefix = key.removesuffix(".weight")
                if key.endswith(".weight") and prefix + ".comfy_quant" in self.files:
                    if dest.ndim != 2 or dest.dtype != torch.bfloat16:
                        raise ValueError(f"Unsupported packed MAGI-2 projection {key}")
                    _decode_dense(
                        dest, *self._projection(prefix, *dest.shape, expert=False)
                    )
                else:
                    router = ".moe_mlp.router." in key
                    shape = (self.total, *dest.shape[1:]) if router else dest.shape
                    dtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[dest.dtype]
                    dest.copy_(
                        self._read(key, shape=shape, dtype=dtype, sharded=router)
                    )
            for idx, block in enumerate(model.blocks):
                packed = None
                if idx in model.config.moe_layers:
                    packed = self._experts(
                        f"block.layers.{idx}.mlp.moe_mlp.", block.mlp.moe_mlp.experts
                    )
                model.apply_tier_to_block(idx, tier, nvfp4_weights=packed)
            if self.files:
                raise ValueError(
                    f"Unexpected MAGI-2 NVFP4 tensors: {sorted(self.files)[:4]}"
                )
        return model.eval().requires_grad_(False)
