# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer EXL3 MUL1 checkpoint byte estimation and metadata helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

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

_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)


@dataclass(frozen=True)
class MuseGlimmerEXL3Bytes:
    """Resident device byte breakdown parsed or estimated from a HF Muse Glimmer EXL3 checkpoint."""

    backbone_bytes: int
    vision_bytes: int
    total_stored_bytes: int

    @property
    def device_bytes(self) -> int:
        return self.backbone_bytes


def _estimate_vision_bytes_from_config(raw_config: Mapping[str, Any]) -> int | None:
    vision = raw_config.get("vision_config")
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
        raw_bits = quant.get("vision_bits", 6.0)
        if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool) and raw_bits > 0:
            bits = float(raw_bits)
    block_params = 4 * v_hidden * v_hidden + 2 * v_hidden * v_inter
    text = raw_config.get("text_config")
    text_hidden = text.get("hidden_size") if isinstance(text, Mapping) else None
    if not isinstance(text_hidden, int) or isinstance(text_hidden, bool) or text_hidden <= 0:
        text_hidden = 6656
    adapter_params = 4 * v_hidden * 4096 + 4096 * 4096 + 4096 * text_hidden
    total_params = v_layers * block_params + adapter_params
    return int(round(total_params * (bits / 8.0) * 1.05))


def estimate_muse_glimmer_exl3_bytes(
    snapshot_dir: Path,
    *,
    raw_config: Mapping[str, Any] | None = None,
) -> MuseGlimmerEXL3Bytes:
    """Compute exact or metadata-only byte breakdown for a HF Muse Glimmer EXL3 checkpoint.

    When all referenced safetensors shards exist under ``snapshot_dir``, parses exact
    tensor byte counts from each shard header. For a single-file checkpoint without an
    index, scans ``model.safetensors``. During metadata-only Hub resolution, falls back
    to ``metadata.total_size`` combined with ``weight_map`` prefixes and ``config.json``
    geometry without requiring shard files on disk.
    """
    index_path = snapshot_dir / "model.safetensors.index.json"
    weight_map = None
    index = None
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(index, Mapping):
            raise ValueError(f"{snapshot_dir}: model.safetensors.index.json must contain a JSON object")
        raw_weight_map = index.get("weight_map")
        weight_map = raw_weight_map if isinstance(raw_weight_map, Mapping) and raw_weight_map else None
        shards = sorted(set(weight_map.values())) if weight_map is not None else []
    else:
        single_file = snapshot_dir / "model.safetensors"
        if not single_file.is_file():
            raise ValueError(
                f"{snapshot_dir}: missing model.safetensors.index.json and model.safetensors "
                "for EXL3 checkpoint"
            )
        shards = ["model.safetensors"]

    if shards and all((snapshot_dir / shard).is_file() for shard in shards):
        backbone_bytes = 0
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
                if name.startswith(_VISION_PREFIXES):
                    vision_bytes += nbytes
                else:
                    backbone_bytes += nbytes
        return MuseGlimmerEXL3Bytes(
            backbone_bytes=backbone_bytes,
            vision_bytes=vision_bytes,
            total_stored_bytes=total_stored,
        )

    if index is None:
        raise ValueError(
            f"{snapshot_dir}: model.safetensors is not a readable safetensors checkpoint "
            "and no model.safetensors.index.json metadata is available"
        )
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

    has_vision = False
    if weight_map is not None:
        has_vision = any(
            isinstance(k, str) and k.startswith(_VISION_PREFIXES)
            for k in weight_map
        )
    if not has_vision and raw_config is not None:
        has_vision = raw_config.get("vision_config") is not None

    vision_bytes = 0
    if has_vision:
        est_vision = None if raw_config is None else _estimate_vision_bytes_from_config(raw_config)
        vision_bytes = est_vision if est_vision is not None else min(total_size // 10, 1_350_000_000)
        vision_bytes = min(vision_bytes, total_size)
    backbone_bytes = total_size - vision_bytes
    return MuseGlimmerEXL3Bytes(
        backbone_bytes=backbone_bytes,
        vision_bytes=vision_bytes,
        total_stored_bytes=total_size,
    )


__all__ = [
    "MuseGlimmerEXL3Bytes",
    "estimate_muse_glimmer_exl3_bytes",
]
