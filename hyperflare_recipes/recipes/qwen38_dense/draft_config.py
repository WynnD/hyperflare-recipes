# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pinned DFlash2 and MMFlash DFlash draft checkpoints and feature geometry for Qwen dense models."""

from __future__ import annotations

import json
from pathlib import Path

from hyperflare_recipes.components.dflash import DFlashConfig
from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

REPOSITORY = "incoai/Qwen3.8-27B-DFlash2"
REVISION = "015e795645c74b1a0eeef3b570031fb62e769bc5"
PROFILE = dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=5,
    num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=248320,
    max_position_embeddings=262144, num_target_layers=64, rms_norm_eps=1e-6, sliding_window=2048,
    rope_parameters=dict(rope_type="default", rope_theta=10000000),
    dflash_config=dict(block_size=8, conv_kernel_size=2, conv_group_size=16, selector_rank=256,
        selector_top_k=16, mask_token_id=248070, target_layer_ids=[5, 19, 33, 47, 61]))

MMFLASH_9B_REPOSITORY = "FSCCS/Qwen3.5-9B-MMFlash"
MMFLASH_9B_REVISION = "d41c2801c3dde5656f266f8c25489698f975cbbd"
MMFLASH_9B_PROFILE = dict(
    hidden_size=4096,
    intermediate_size=12288,
    num_hidden_layers=5,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=248320,
    draft_vocab_size=248320,
    max_position_embeddings=262144,
    num_target_layers=32,
    rms_norm_eps=1e-6,
    block_size=16,
    use_sliding_window=False,
    sliding_window=None,
    rope_parameters=dict(rope_type="default", rope_theta=10000000),
    dflash_config=dict(mask_token_id=248070, target_layer_ids=[1, 8, 15, 22, 29]),
)

MMFLASH_4B_REPOSITORY = "FSCCS/Qwen3.5-4B-MMFlash"
MMFLASH_4B_REVISION = "9998e9e6b796048adf7ace9c614f474ed3f69dbb"
MMFLASH_4B_PROFILE = dict(
    hidden_size=2560,
    intermediate_size=9728,
    num_hidden_layers=5,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=248320,
    draft_vocab_size=248320,
    max_position_embeddings=262144,
    num_target_layers=32,
    rms_norm_eps=1e-6,
    block_size=16,
    use_sliding_window=False,
    sliding_window=None,
    rope_parameters=dict(rope_type="default", rope_theta=10000000),
    dflash_config=dict(mask_token_id=248070, target_layer_ids=[1, 8, 15, 22, 29]),
)

_PINNED_SOURCES = {
    (5120, 64, 4, 256, 16, 48): (REPOSITORY, REVISION),
    (4096, 32, 4, 256, 16, 32): (MMFLASH_9B_REPOSITORY, MMFLASH_9B_REVISION),
    (2560, 32, 4, 256, 16, 32): (MMFLASH_4B_REPOSITORY, MMFLASH_4B_REVISION),
}


def draft_source(geometry: tuple[int, int, int, int, int, int] | None) -> tuple[str, str]:
    """Return the pinned Hugging Face (repository, revision) for a Qwen dense text geometry."""
    if geometry in _PINNED_SOURCES:
        return _PINNED_SOURCES[geometry]
    return REPOSITORY, REVISION


def from_dict(text: dict, target, *, expected: dict | None = None):
    if text.get("architectures") == ["DFlashDraftModel"]:
        return DFlashConfig.from_dict(
            text,
            target_hidden=target.hidden,
            target_vocabulary=target.vocabulary,
            target_layers=len(target.layers),
            expected=expected,
        )
    return DFlash2Config.from_dict(
        text,
        target_hidden=target.hidden,
        target_vocabulary=target.vocabulary,
        target_layers=len(target.layers),
        expected=PROFILE if expected is None else expected,
    )


def load(snapshot: str | Path, target, *, expected: dict | None = None):
    raw = json.loads((Path(snapshot) / "config.json").read_text())
    return from_dict(raw, target, expected=expected)
