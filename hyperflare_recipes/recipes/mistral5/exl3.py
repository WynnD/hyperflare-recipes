# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 EXL3 MUL1 checkpoint byte estimation and metadata helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

from hyperflare_recipes.components.exl3 import (
    EXL3_MUL1_SENTINEL,
    EXL3EmbeddingWeight,
    EXL3RoutedExpertsWeight,
    EXL3TrellisWeight,
    PreparedEXL3Embedding,
    PreparedEXL3RoutedExperts,
    TrellisProjection,
    exl3_bits_from_trellis,
    is_exl3_quantization,
    release_exl3_session_state,
    validate_mul1_sentinel,
)

_SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class Mistral5EXL3Bytes:
    """Resident device byte breakdown parsed or estimated from a HF NemoChonk EXL3 checkpoint."""

    backbone_bytes: int
    draft_bytes: int
    vision_bytes: int
    total_stored_bytes: int

    @property
    def device_bytes(self) -> int:
        return self.backbone_bytes + self.draft_bytes


def _estimate_vision_bytes_from_config(raw_config: Mapping[str, Any]) -> int | None:
    vision = raw_config.get("vision_config")
    text = raw_config.get("text_config")
    if not isinstance(vision, Mapping):
        return None
    v_layers = vision.get("num_hidden_layers")
    v_hidden = vision.get("hidden_size")
    v_inter = vision.get("intermediate_size")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (v_layers, v_hidden, v_inter)):
        return None
    quant = raw_config.get("quantization_config")
    bits = 6.0
    if isinstance(quant, Mapping):
        raw_bits = quant.get("vision_bits", quant.get("bits", 6.0))
        if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool) and raw_bits > 0:
            bits = float(raw_bits)
    # Pixtral block: 4 * H^2 (Q/K/V/O) + 3 * H * I (SwiGLU W1/W2/W3), plus patch conv and VLM adapter.
    block_params = 4 * v_hidden * v_hidden + 3 * v_hidden * v_inter
    text_hidden = text.get("hidden_size", 3072) if isinstance(text, Mapping) else 3072
    if not isinstance(text_hidden, int) or isinstance(text_hidden, bool) or text_hidden <= 0:
        text_hidden = 3072
    merge = raw_config.get("spatial_merge_size", 2)
    if not isinstance(merge, int) or isinstance(merge, bool) or merge <= 0:
        merge = 2
    adapter_params = (merge * merge * v_hidden) * text_hidden + text_hidden * text_hidden
    total_params = v_layers * block_params + adapter_params
    return int(round(total_params * (bits / 8.0) * 1.05))


def _estimate_draft_bytes_from_config(raw_config: Mapping[str, Any]) -> int | None:
    text = raw_config.get("text_config", raw_config)
    if not isinstance(text, Mapping):
        return None
    mtp_layers = text.get("mtp_num_hidden_layers")
    if not isinstance(mtp_layers, int) or isinstance(mtp_layers, bool) or mtp_layers <= 0:
        return 0
    hidden = text.get("hidden_size")
    num_experts = text.get("moe_num_experts")
    latent = text.get("moe_expert_latent_dim")
    expert_hidden = text.get("moe_expert_hidden_dim")
    if not all(
        isinstance(v, int) and not isinstance(v, bool) and v > 0
        for v in (hidden, num_experts, latent, expert_hidden)
    ):
        return None
    quant = raw_config.get("quantization_config")
    bits = 2.0
    if isinstance(quant, Mapping):
        raw_bits = quant.get("mtp_bits", quant.get("bits", 2.0))
        if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool) and raw_bits > 0:
            bits = float(raw_bits)
    # Routed experts (2 * E * latent * expert_hidden) + dense attention/shared/fc projections.
    routed_params = 2 * num_experts * latent * expert_hidden
    shared_hidden = text.get("intermediate_size", 4 * hidden)
    if not isinstance(shared_hidden, int) or isinstance(shared_hidden, bool) or shared_hidden <= 0:
        shared_hidden = 4 * hidden
    dense_params = 2 * hidden * hidden + 2 * hidden * shared_hidden + 2 * hidden * latent
    return int(round(mtp_layers * (routed_params + dense_params) * (bits / 8.0) * 1.03))


def estimate_mistral5_exl3_bytes(
    snapshot_dir: Path,
    *,
    raw_config: Mapping[str, Any] | None = None,
) -> Mistral5EXL3Bytes:
    """Compute exact or metadata-only byte breakdown for a HF NemoChonk EXL3 checkpoint.

    When all referenced safetensors shards exist under ``snapshot_dir``, parses
    exact tensor byte counts from each shard header. During metadata-only Hub
    resolution (where only ``config.json`` and ``model.safetensors.index.json``
    are present), falls back to ``metadata.total_size`` combined with
    ``weight_map`` prefixes and ``config.json`` geometry without requiring shard
    files on disk.
    """
    index_path = snapshot_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"{snapshot_dir}: missing model.safetensors.index.json for EXL3 checkpoint")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index, Mapping):
        raise ValueError(f"{snapshot_dir}: model.safetensors.index.json must contain a JSON object")
    weight_map = index.get("weight_map")
    shards = sorted(set(weight_map.values())) if isinstance(weight_map, Mapping) and weight_map else []

    if shards and all((snapshot_dir / shard).is_file() for shard in shards):
        backbone_bytes = 0
        draft_bytes = 0
        vision_bytes = 0
        total_stored = 0
        for shard in shards:
            shard_path = snapshot_dir / shard
            with shard_path.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hdr_len))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                itemsize = _SAFETENSORS_DTYPE_SIZES.get(meta["dtype"], 2)
                numel = 1
                for d in meta["shape"]:
                    numel *= int(d)
                nbytes = numel * itemsize
                total_stored += nbytes
                if name.endswith(".mul1"):
                    continue
                if name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
                    vision_bytes += nbytes
                elif name.startswith("mtp."):
                    draft_bytes += nbytes
                else:
                    backbone_bytes += nbytes
        return Mistral5EXL3Bytes(
            backbone_bytes=backbone_bytes,
            draft_bytes=draft_bytes,
            vision_bytes=vision_bytes,
            total_stored_bytes=total_stored,
        )

    # Metadata-only fallback (e.g. uncached Hugging Face Hub resolution before shards are fetched).
    meta = index.get("metadata")
    total_size = meta.get("total_size") if isinstance(meta, Mapping) else None
    if not isinstance(total_size, int) or isinstance(total_size, bool) or total_size <= 0:
        raise ValueError(
            f"{snapshot_dir}: safetensors shards are not locally present and "
            "model.safetensors.index.json lacks a valid metadata.total_size"
        )
    if raw_config is None:
        config_path = snapshot_dir / "config.json"
        if config_path.is_file():
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                raw_config = loaded

    if isinstance(weight_map, Mapping) and weight_map:
        has_mtp = any(isinstance(k, str) and k.startswith("mtp.") for k in weight_map)
        has_vision = any(
            isinstance(k, str) and k.startswith(("model.vision_tower.", "model.multi_modal_projector."))
            for k in weight_map
        )
    elif raw_config is not None:
        text = raw_config.get("text_config", raw_config)
        has_mtp = isinstance(text, Mapping) and bool(text.get("mtp_num_hidden_layers"))
        has_vision = raw_config.get("vision_config") is not None
    else:
        has_mtp = False
        has_vision = False

    vision_bytes = 0
    if has_vision:
        est_vision = None if raw_config is None else _estimate_vision_bytes_from_config(raw_config)
        vision_bytes = est_vision if est_vision is not None else min(total_size // 10, 1_350_000_000)

    draft_bytes = 0
    if has_mtp:
        est_draft = None if raw_config is None else _estimate_draft_bytes_from_config(raw_config)
        draft_bytes = est_draft if est_draft is not None else max(1, total_size // 28)

    if vision_bytes + draft_bytes > total_size:
        vision_bytes = min(vision_bytes, total_size)
        draft_bytes = min(draft_bytes, total_size - vision_bytes)
    backbone_bytes = total_size - vision_bytes - draft_bytes
    return Mistral5EXL3Bytes(
        backbone_bytes=backbone_bytes,
        draft_bytes=draft_bytes,
        vision_bytes=vision_bytes,
        total_stored_bytes=total_size,
    )


__all__ = [
    "EXL3_MUL1_SENTINEL",
    "EXL3EmbeddingWeight",
    "EXL3RoutedExpertsWeight",
    "EXL3TrellisWeight",
    "Mistral5EXL3Bytes",
    "PreparedEXL3Embedding",
    "PreparedEXL3RoutedExperts",
    "TrellisProjection",
    "estimate_mistral5_exl3_bytes",
    "exl3_bits_from_trellis",
    "is_exl3_quantization",
    "release_exl3_session_state",
    "validate_mul1_sentinel",
]
