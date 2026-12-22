# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen3.8-Flash-Next Ampere SM86 EXL3 (1/1.5/2 bpw + CPU vision + host PLE)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.exl3 import EXL3_EXPERT_BITS, _normalize_exl3_bits
from hyperflare_recipes.recipes.qwen38.exl3 import (
    estimate_qwen38_exl3_bytes,
    validate_qwen38_exl3_config,
)


def test_exl3_expert_bits_includes_1bit_mul1() -> None:
    assert 1 in EXL3_EXPERT_BITS
    assert _normalize_exl3_bits(1, allowed=EXL3_EXPERT_BITS) == 1
    assert _normalize_exl3_bits(1.5, allowed=EXL3_EXPERT_BITS) == 1.5
    assert _normalize_exl3_bits(2, allowed=EXL3_EXPERT_BITS) == 2


def test_estimate_qwen38_exl3_bytes_asymmetric_1bit_and_cpu_vision(tmp_path: Path) -> None:
    cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {"quant_method": "exl3", "bits": 1.29},
        "vision_config": {"depth": 27, "hidden_size": 1152},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    validate_qwen38_exl3_config(cfg)

    # 1-bit gate/up (16*1=16), 1.5-bit down (16*1.5=24), 4-bit embed, 6-bit CPU vision, 1.5-bit MTP
    tensors = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis": torch.zeros((16, 4, 16), dtype=torch.int16),
        "model.language_model.layers.0.mlp.experts.0.up_proj.trellis": torch.zeros((16, 4, 16), dtype=torch.int16),
        "model.language_model.layers.0.mlp.experts.0.down_proj.trellis": torch.zeros((4, 16, 24), dtype=torch.int16),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.mul1": torch.tensor([1], dtype=torch.uint8),
        "model.language_model.embed_tokens.trellis": torch.zeros((64, 32), dtype=torch.int16),
        "model.visual.blocks.0.attn.qkv.trellis": torch.zeros((8, 8, 96), dtype=torch.int16),
        "mtp.layers.0.mlp.experts.0.down_proj.trellis": torch.zeros((4, 16, 24), dtype=torch.int16),
    }
    save_file(tensors, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "ngram_embedding.safetensors").write_bytes(b"\x00" * 4096)
    wmap = {k: "model-00001-of-00001.safetensors" for k in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

    est = estimate_qwen38_exl3_bytes(tmp_path, stream_embed=True, vision_on_cpu=True)
    assert est.vision_bytes == 8 * 8 * 96 * 2
    assert est.ple_bytes == 4096
    assert est.embed_bytes == 64 * 32 * 2
    assert est.draft_bytes == 4 * 16 * 24 * 2
    assert est.backbone_bytes == (16 * 4 * 16 + 16 * 4 * 16 + 4 * 16 * 24) * 2
    # CPU vision, streamed embed, and host PLE are excluded from GPU device_bytes
    assert est.device_bytes == est.backbone_bytes + est.draft_bytes
    assert est.host_bytes == est.ple_bytes + est.embed_bytes + est.vision_bytes


def test_validate_qwen38_exl3_rejects_non_exl3() -> None:
    with pytest.raises(ValueError, match="exl3"):
        validate_qwen38_exl3_config(
            {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {"quant_method": "nvfp4"}}
        )
