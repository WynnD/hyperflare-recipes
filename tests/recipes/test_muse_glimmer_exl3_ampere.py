# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for Muse Glimmer EXL3 MUL1 checkpoints on Ampere."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.exl3 import (
    EXL3_MUL1_SENTINEL,
    EXL3EmbeddingWeight,
    EXL3TrellisWeight,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.parameters import NativeDenseActivationsParameters
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_recipes.recipes.muse_glimmer.decoder import _mlp_activation_mode
from hyperflare_recipes.recipes.muse_glimmer.exl3 import (
    MuseGlimmerEXL3Bytes,
    estimate_muse_glimmer_exl3_bytes,
)
from hyperflare_recipes.recipes.muse_glimmer.recipe import (
    RECIPE,
    MuseGlimmerExl3Checkpoint,
    MuseGlimmerParameters,
    _DRAFT_BYTES,
    _is_exl3_checkpoint,
)
from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader, LayerWeights, ModelWeights
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope


def _sample_config(*, quantization: str = "exl3", codebook: str | None = "mul1") -> dict:
    text: dict = {
        "model_type": "muse_glimmer_text",
        "hidden_activation": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 52,
        "vocab_size": 202048,
        "sliding_window": 2048,
        "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
        "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "eos_token_id": 200001,
        "max_position_embeddings": 1048576,
    }
    raw: dict = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": text,
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 16,
            "num_hidden_layers": 50,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "hidden_act": "gelu",
            "layer_types": (["window_attention"] * 3 + ["full_attention"]) * 12 + ["window_attention"] * 2,
            "layer_norm_eps": 1e-5,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
    }
    if quantization == "exl3":
        quant = {"quant_method": "exl3", "bits": 4.0, "head_bits": 8, "vision_bits": 6}
        if codebook is not None:
            quant["codebook"] = codebook
        raw["quantization_config"] = quant
    else:
        layers: dict[str, dict] = {
            "model.language_model.embed_tokens": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        }
        for layer in range(text["num_hidden_layers"]):
            base = f"model.language_model.layers.{layer}"
            for name in ("q", "k", "v", "gate", "o"):
                layers[f"{base}.self_attn.{name}_proj"] = {
                    "quant_algo": "W4A16_NVFP4", "group_size": 16
                }
            for name in ("gate", "up", "down"):
                layers[f"{base}.mlp.{name}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": layers,
        }
    return raw


def _write_safetensors_header(path: Path, tensors: dict[str, tuple[str, list[int]]], *, payload: bool = True) -> None:
    header: dict[str, dict] = {}
    offset = 0
    sizes = {"I16": 2, "I32": 4, "F16": 2, "BF16": 2, "F32": 4, "U8": 1}
    for name, (dtype, shape) in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * sizes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    data = b"\x00" * offset if payload else b""
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data)


def _write_index(directory: Path, *, total_size: int | None, weight_map: dict[str, str]) -> None:
    index: dict = {"weight_map": weight_map}
    if total_size is not None:
        index["metadata"] = {"total_size": total_size}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def _write_exl3_checkpoint(
    directory: Path,
    *,
    backbone_bytes: int | None = None,
    vision_bytes: int | None = None,
    total_size: int | None = None,
    raw: dict | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config = _sample_config() if raw is None else raw
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if backbone_bytes is not None and vision_bytes is not None:
        _write_safetensors_header(
            directory / "shard-0.safetensors",
            {
                "model.language_model.embed_tokens.weight": ("U8", [backbone_bytes]),
                "model.vision_tower.layers.0.attn.q_proj.bias": ("U8", [vision_bytes]),
            },
            payload=False,
        )
        _write_index(
            directory,
            total_size=total_size,
            weight_map={
                "model.language_model.embed_tokens.weight": "shard-0.safetensors",
                "model.vision_tower.layers.0.attn.q_proj.bias": "shard-0.safetensors",
            },
        )
        return
    _write_index(
        directory,
        total_size=total_size,
        weight_map={
            "model.language_model.embed_tokens.weight": "shard-0.safetensors",
            "model.vision_tower.layers.0.attn.q_proj.trellis": "shard-0.safetensors",
        },
    )


def _gpu(index: int, *, capability: tuple[int, int], total_gib: int = 24, free_gib: float = 23.5):
    total = total_gib << 30
    return planning.Gpu(
        index=index,
        name=f"Synthetic SM{capability[0]}{capability[1]}",
        uuid=f"GPU-{index}",
        total_bytes=total,
        free_bytes=int(free_gib * (1 << 30)),
        capability=capability,
    )


def _tiny_config(*, hidden: int = 64, intermediate: int = 128, vocab: int = 4) -> ModelConfig:
    text = {
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": hidden // 2,
        "num_hidden_layers": 1,
        "layer_types": ["sliding_attention"],
        "layer_rope_theta": [500000.0],
        "sliding_window": 2048,
        "vocab_size": vocab,
    }
    return ModelConfig(text=text, quantization={"quant_method": "exl3", "codebook": "mul1"}, is_exl3=True)


def _trellis_shape(in_features: int, out_features: int, bits: int | float) -> tuple[int, int, int]:
    return (in_features // 16, out_features // 16, int(round(bits * 16)))


def _add_exl3_weight(
    sources: dict[str, torch.Tensor],
    prefix: str,
    in_features: int,
    out_features: int,
    bits: int | float,
    *,
    mul1: int = EXL3_MUL1_SENTINEL,
    random_values: bool = False,
) -> None:
    shape = _trellis_shape(in_features, out_features, bits)
    if random_values:
        sources[f"{prefix}.trellis"] = torch.zeros(shape, dtype=torch.int16)
        sources[f"{prefix}.suh"] = torch.ones((in_features,), dtype=torch.float16)
        sources[f"{prefix}.svh"] = torch.ones((out_features,), dtype=torch.float16)
    else:
        sources[f"{prefix}.trellis"] = torch.zeros(shape, dtype=torch.int16)
        sources[f"{prefix}.suh"] = torch.ones((in_features,), dtype=torch.float16)
        sources[f"{prefix}.svh"] = torch.ones((out_features,), dtype=torch.float16)
    sources[f"{prefix}.mul1"] = torch.tensor(mul1, dtype=torch.int64).to(torch.int32)


def _exl3_loader(sources: dict[str, torch.Tensor]) -> GlimmerLoader:
    loader = object.__new__(GlimmerLoader)
    loader.device = torch.device("cpu")
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._display = None

    def _copy(destination, source, *, numeric=True):
        del numeric
        destination.copy_(source)

    loader._copy = _copy
    return loader


def test_model_config_accepts_mul1_exl3_and_preserves_nvfp4_partition():
    raw = _sample_config()
    cfg = ModelConfig.from_dict(raw)
    assert cfg.is_exl3 is True
    assert cfg.vision is None
    assert cfg.quantization["quant_method"] == "exl3"
    shard = TensorParallelShard(0, 1)
    assert cfg.vocabulary_partition(shard) == (0, 202048, 202112)

    bad = _sample_config(codebook="mcg")
    with pytest.raises(ValueError, match="Muse-Glimmer EXL3 requires MUL1 codebook"):
        ModelConfig.from_dict(bad)

    nvfp4 = ModelConfig.from_dict(_sample_config(quantization="nvfp4"))
    assert nvfp4.is_exl3 is False
    assert nvfp4.vocabulary_partition(shard) == (0, 202048, 202048)


def test_estimate_muse_glimmer_exl3_bytes_local_and_single_file(tmp_path):
    directory = tmp_path / "local_exl3"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(_sample_config()), encoding="utf-8")
    _write_safetensors_header(
        directory / "model-00001-of-00001.safetensors",
        {
            "model.language_model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.self_attn.q_proj.trellis": ("I16", [2, 2, 32]),
            "model.language_model.layers.0.self_attn.q_proj.mul1": ("I32", []),
            "model.vision_tower.layers.0.attn.q_proj.trellis": ("I16", [1, 2, 32]),
            "model.vision_tower.layers.0.attn.q_proj.mul1": ("I32", []),
            "model.vision_adapter.fc1.weight": ("BF16", [4, 4]),
            "model.vision_projection.weight": ("BF16", [4, 4]),
        },
    )
    _write_index(
        directory,
        total_size=999_999,
        weight_map={
            "model.language_model.embed_tokens.weight": "model-00001-of-00001.safetensors",
            "model.language_model.layers.0.self_attn.q_proj.trellis": "model-00001-of-00001.safetensors",
            "model.language_model.layers.0.self_attn.q_proj.mul1": "model-00001-of-00001.safetensors",
            "model.vision_tower.layers.0.attn.q_proj.trellis": "model-00001-of-00001.safetensors",
            "model.vision_tower.layers.0.attn.q_proj.mul1": "model-00001-of-00001.safetensors",
            "model.vision_adapter.fc1.weight": "model-00001-of-00001.safetensors",
            "model.vision_projection.weight": "model-00001-of-00001.safetensors",
        },
    )
    est = estimate_muse_glimmer_exl3_bytes(directory)
    assert isinstance(est, MuseGlimmerEXL3Bytes)
    assert est.backbone_bytes == 16 * 16 * 2 + 2 * 2 * 32 * 2
    assert est.vision_bytes == 1 * 2 * 32 * 2 + 4 * 4 * 2 + 4 * 4 * 2
    assert est.total_stored_bytes == est.backbone_bytes + est.vision_bytes + 8
    assert est.device_bytes == est.backbone_bytes

    single = tmp_path / "single_exl3"
    single.mkdir()
    (single / "config.json").write_text(json.dumps(_sample_config()), encoding="utf-8")
    _write_safetensors_header(
        single / "model.safetensors",
        {
            "model.language_model.embed_tokens.weight": ("BF16", [8, 8]),
            "model.vision_projection.weight": ("BF16", [4, 4]),
        },
    )
    est_single = estimate_muse_glimmer_exl3_bytes(single)
    assert est_single.backbone_bytes == 8 * 8 * 2
    assert est_single.vision_bytes == 4 * 4 * 2
    assert est_single.total_stored_bytes == est_single.backbone_bytes + est_single.vision_bytes


def test_estimate_muse_glimmer_exl3_bytes_metadata_only(tmp_path):
    raw = _sample_config()
    total_size = 18_083_511_872
    directory = tmp_path / "hub_metadata_only"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    _write_index(
        directory,
        total_size=total_size,
        weight_map={
            "model.language_model.embed_tokens.weight": "model-00001-of-00003.safetensors",
            "model.vision_tower.layers.0.attn.q_proj.trellis": "model-00003-of-00003.safetensors",
        },
    )
    expected_vision = int(round(
        (50 * (4 * 1536 * 1536 + 2 * 1536 * 8960) + 4 * 1536 * 4096 + 4096 * 4096 + 4096 * 6656)
        * (6.0 / 8.0) * 1.05
    ))
    est = estimate_muse_glimmer_exl3_bytes(directory, raw_config=raw)
    assert est.total_stored_bytes == total_size
    assert est.vision_bytes == expected_vision
    assert est.backbone_bytes == total_size - expected_vision
    assert est.device_bytes == est.backbone_bytes

    # A weight map without vision prefixes still detects vision_config from config.json.
    no_vision_map = tmp_path / "hub_config_vision"
    no_vision_map.mkdir()
    (no_vision_map / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    _write_index(
        no_vision_map,
        total_size=total_size,
        weight_map={"model.language_model.embed_tokens.weight": "model-00001-of-00003.safetensors"},
    )
    est_vision = estimate_muse_glimmer_exl3_bytes(no_vision_map, raw_config=raw)
    assert est_vision.vision_bytes == expected_vision

    missing = tmp_path / "missing_total_size"
    missing.mkdir()
    _write_index(
        missing,
        total_size=None,
        weight_map={"model.language_model.embed_tokens.weight": "model-00001-of-00003.safetensors"},
    )
    with pytest.raises(ValueError, match="metadata.total_size"):
        estimate_muse_glimmer_exl3_bytes(missing)


def test_exl3_resolve_inspect_and_planning_fit_on_ampere(tmp_path):
    directory = tmp_path / "muse-glimmer-exl3"
    _write_exl3_checkpoint(
        directory,
        backbone_bytes=16_633_000_000,
        vision_bytes=1_450_511_872,
        total_size=18_083_511_872,
    )
    model = resolve(str(directory))
    assert model.recipe is RECIPE
    checkpoint = model.checkpoint
    assert isinstance(checkpoint, MuseGlimmerExl3Checkpoint)
    assert _is_exl3_checkpoint(checkpoint)
    assert checkpoint.stored_bytes == 18_083_511_872
    assert checkpoint.device_bytes == 16_633_000_000 + _DRAFT_BYTES
    assert checkpoint.draft_bytes == _DRAFT_BYTES
    assert checkpoint.expansion_bytes == 0
    assert tuple(checkpoint.ranks) == (1,)
    assert tuple(checkpoint.plain_ranks) == (1,)
    assert checkpoint.ranks[1].vision_bytes == 0
    assert checkpoint.plain_ranks[1].vision_bytes == 0
    assert RECIPE.checkpoint_tensor_parallel(checkpoint) == (1,)
    assert RECIPE.preparation_capabilities == (*planning.SUPPORTED_CAPABILITIES, (8, 0), (8, 6))

    sm86 = (_gpu(0, capability=(8, 6)),)
    sm80 = (_gpu(0, capability=(8, 0), total_gib=80, free_gib=79.5),)
    sm120 = (_gpu(0, capability=(12, 0), total_gib=96, free_gib=95.5),)
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=sm86,
    )
    resolved_params = RECIPE.parameters.resolve(SimpleNamespace(), None, "muse-glimmer-exl3", ctx)
    assert isinstance(resolved_params, MuseGlimmerParameters)
    assert resolved_params.vision is not None
    assert resolved_params.vision.language_model_only is True
    assert resolved_params.vision.image_concurrency is None
    manifest = resolved_params.manifest_parameters(ctx)
    assert ("language_model_only", ParameterScope.COMBINE, True) in manifest

    with pytest.raises(UsageError, match="EXL3 Muse-Glimmer checkpoints are language-model-only"):
        RECIPE.parameters.resolve(
            SimpleNamespace(image_concurrency=2), None, "muse-glimmer-exl3", ctx
        )
    with pytest.raises(UsageError, match="EXL3 Muse-Glimmer checkpoints are language-model-only"):
        RECIPE.parameters.resolve(
            SimpleNamespace(image_concurrency=None, _explicit_flags={"image_concurrency": "--image-concurrency"}),
            None,
            "muse-glimmer-exl3",
            ctx,
        )

    plain_params = replace(resolved_params, speculation=None)
    plain_plan = planning.fit(RECIPE, checkpoint, sm86, parameters=plain_params)
    assert plain_plan.fits
    assert plain_plan.headroom_bytes == (384 << 20)
    assert plain_plan.tokens > 100_000
    assert plain_plan.weights_bytes == 16_633_000_000

    dflash_plan = planning.fit(RECIPE, checkpoint, sm86, parameters=resolved_params)
    assert dflash_plan.fits
    assert dflash_plan.headroom_bytes == (384 << 20)
    assert dflash_plan.tokens > 100_000
    assert dflash_plan.weights_bytes == 16_633_000_000 + _DRAFT_BYTES

    sm80_plan = planning.fit(RECIPE, checkpoint, sm80, parameters=plain_params)
    assert sm80_plan.fits
    assert sm80_plan.headroom_bytes == planning.HEADROOM_BYTES

    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive
    from hyperflare_recipes.recipes import ResolvedModel

    configuration = Configuration(tmp_path / "config.toml", {}, exists=True)
    derived = derive(
        configuration,
        ResolvedModel(RECIPE, checkpoint),
        Host(sm86, None),
        gpus="0",
        parameters=plain_params,
    )
    assert derived.fits
    assert derived.headroom_bytes == (384 << 20)

    # Native dense activations are rejected on EXL3 checkpoints on every architecture.
    native = replace(
        resolved_params,
        native_dense_activations=NativeDenseActivationsParameters(enabled=True),
    )
    for gpus in (sm86, sm80, sm120):
        native_ctx = replace(ctx, root=native, gpus=gpus)
        with pytest.raises(UsageError, match="not supported for Muse-Glimmer EXL3"):
            native.validate(native_ctx)

    # NVFP4 checkpoints reject native dense activations on Ampere too.
    nvfp4_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=sm86,
    )
    nvfp4_native = replace(
        RECIPE.parameters,
        speculation=None,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
        native_dense_activations=NativeDenseActivationsParameters(enabled=True),
    )
    with pytest.raises(UsageError, match="not supported on Ampere"):
        nvfp4_native.validate(replace(nvfp4_ctx, root=nvfp4_native))

    # NVFP4 language-model-only without speculation is admitted on SM86.
    nvfp4_params = replace(
        RECIPE.parameters,
        speculation=None,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    nvfp4_plan = planning.fit(RECIPE, RECIPE.checkpoints[0], sm86, parameters=nvfp4_params)
    assert nvfp4_plan.fits

    # EXL3 checkpoints reject TP > 1 explicitly.
    with pytest.raises(UsageError, match="require TP=1"):
        resolved_params.validate(replace(ctx, world_size=2, gpus=sm86 * 2))
    with pytest.raises(UsageError, match="require TP=1"):
        planning.plan(
            RECIPE,
            checkpoint,
            (_gpu(0, capability=(8, 6)), _gpu(1, capability=(8, 6))),
            selected=(0, 1),
            parameters=resolved_params,
        )


def test_mlp_activation_mode_dispatch(monkeypatch):
    device = torch.device("cuda")
    for capability, expected in (
        ((8, 6), "a16"),
        ((8, 0), "a16"),
        ((12, 0), "quantized"),
        ((12, 1), "quantized"),
    ):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _device, cap=capability: cap
        )
        assert _mlp_activation_mode(device) == expected
    assert _mlp_activation_mode(torch.device("cpu")) == "quantized"


def test_glimmer_loader_exl3_linear_validation_and_mixed_bits():
    tiny = _tiny_config()
    hidden, q_dim, kv_dim, intermediate = 64, 64, 32, 128
    sources: dict[str, torch.Tensor] = {}
    for prefix, in_f, out_f, bits in (
        ("a", hidden, 16, 3.5),
        ("b", hidden, 32, 4),
        ("c", hidden, 48, 5),
        ("d", hidden, 64, 6),
    ):
        _add_exl3_weight(sources, prefix, in_f, out_f, bits)
    _add_exl3_weight(sources, "lm_head", hidden, 64, 8)
    loader = _exl3_loader(sources)

    head = loader.load_exl3_linear("lm_head", expected_in=hidden, expected_out=64)
    assert isinstance(head, EXL3TrellisWeight)
    assert head.bits == 8
    assert head.in_features == hidden and head.out_features == 64

    grouped = loader.load_exl3_linear_group(
        ("a", "b", "c", "d"),
        expected_in=hidden,
        expected_outs=(16, 32, 48, 64),
    )
    assert isinstance(grouped, GroupedLinearWeights)
    assert grouped is not None
    assert grouped.widths == (16, 32, 48, 64)
    assert [part.bits for part in grouped.parts] == [3.5, 4, 5, 6]

    with pytest.raises(ValueError, match="expected in_features"):
        loader.load_exl3_linear("b", expected_in=hidden + 16, expected_out=32)
    with pytest.raises(ValueError, match="expected out_features"):
        loader.load_exl3_linear("d", expected_in=hidden, expected_out=32)

    bad_sources = dict(sources)
    _add_exl3_weight(bad_sources, "bad", hidden, 32, 4, mul1=0x12345678)
    bad_loader = _exl3_loader(bad_sources)
    with pytest.raises(ValueError, match="bad.mul1: expected EXL3 MUL1 sentinel"):
        bad_loader.load_exl3_linear("bad", expected_in=hidden, expected_out=32)

    wrong_shape = dict(sources)
    wrong_shape["c.suh"] = torch.ones((hidden + 16,), dtype=torch.float16)
    wrong_loader = _exl3_loader(wrong_shape)
    with pytest.raises(ValueError, match="c.suh: expected 1D float16"):
        wrong_loader.load_exl3_linear("c", expected_in=hidden, expected_out=48)

    layer_sources: dict[str, torch.Tensor] = {}
    base = "model.language_model.layers.0"
    for suffix, in_f, out_f, bits in (
        ("self_attn.q_proj", hidden, q_dim, 6),
        ("self_attn.k_proj", hidden, kv_dim, 5),
        ("self_attn.v_proj", hidden, kv_dim, 5),
        ("self_attn.gate_proj", hidden, q_dim, 6),
        ("self_attn.o_proj", q_dim, hidden, 4),
        ("mlp.gate_proj", hidden, intermediate, 3.5),
        ("mlp.up_proj", hidden, intermediate, 3.5),
        ("mlp.down_proj", intermediate, hidden, 4),
    ):
        _add_exl3_weight(layer_sources, f"{base}.{suffix}", in_f, out_f, bits)
    for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
        layer_sources[f"{base}.{name}_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
    layer_loader = _exl3_loader(layer_sources)

    seen_norms: list[tuple[str, ...]] = []

    def _load_tensors(names, *, extents=None, temporary=False):
        del extents, temporary
        seen_norms.append(tuple(names))
        return tuple(torch.ones((hidden,), dtype=torch.bfloat16) for _ in names)

    layer_loader.load_tensors = _load_tensors
    layer = layer_loader.load_exl3_layer(0, tiny)
    assert isinstance(layer, LayerWeights)
    assert layer.qkv.widths == (q_dim, kv_dim, kv_dim, q_dim)
    assert [part.bits for part in layer.qkv.parts] == [6, 5, 5, 6]
    assert layer.output.in_features == q_dim and layer.output.out_features == hidden
    assert layer.mlp_gate_up.widths == (intermediate, intermediate)
    assert layer.mlp_down.in_features == intermediate and layer.mlp_down.out_features == hidden
    assert seen_norms == [tuple(
        f"{base}.{name}_layernorm.weight"
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
    )]


def test_glimmer_loader_exl3_embedding_and_head(tmp_path):
    tiny = _tiny_config()
    loader = object.__new__(GlimmerLoader)
    loader.device = torch.device("cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._display = None

    def _copy(destination, source, *, numeric=True):
        del numeric
        destination.copy_(source)

    loader._copy = _copy
    bf16_source = torch.arange(4 * 64, dtype=torch.float32).to(torch.bfloat16).reshape(4, 64)
    loader._sources = {"model.language_model.embed_tokens.weight": bf16_source}
    loader.load_tensor = lambda name, *, dtype=None, extent=None, temporary=False: (
        bf16_source if name == "model.language_model.embed_tokens.weight" else torch.ones((64,), dtype=torch.bfloat16)
    )
    embedding = loader.load_exl3_embedding(tiny)
    assert torch.equal(embedding, bf16_source)

    wrong_loader = _exl3_loader({})
    wrong_loader._sources = {"model.language_model.embed_tokens.weight": torch.zeros((4, 32), dtype=torch.bfloat16)}
    wrong_loader.load_tensor = lambda name, *, dtype=None, extent=None, temporary=False: torch.zeros(
        (4, 32), dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="expected BF16"):
        wrong_loader.load_exl3_embedding(tiny)

    hidden_embed = 256
    row_config = _tiny_config(hidden=hidden_embed)
    row_sources = {
        "model.language_model.embed_tokens.trellis": torch.zeros((4, 65), dtype=torch.int16),
        "model.language_model.embed_tokens.signs": torch.ones((1, 256), dtype=torch.float16),
        "model.language_model.embed_tokens.mul1": torch.tensor(
            EXL3_MUL1_SENTINEL, dtype=torch.int64
        ).to(torch.int32),
    }
    row_loader = _exl3_loader(row_sources)
    quantized = row_loader.load_exl3_embedding(row_config)
    assert isinstance(quantized, EXL3EmbeddingWeight)
    assert tuple(quantized.trellis.shape) == (4, 65)
    assert tuple(quantized.signs.shape) == (1, 256)
    assert quantized.words_per_group == 65
    assert quantized.hidden_size == hidden_embed

    bad_mul1 = dict(row_sources)
    bad_mul1["model.language_model.embed_tokens.mul1"] = torch.tensor(0x12345678, dtype=torch.int32)
    with pytest.raises(ValueError, match="embed_tokens.mul1: expected EXL3 MUL1 sentinel"):
        _exl3_loader(bad_mul1).load_exl3_embedding(row_config)
    with pytest.raises(ValueError, match="requires matching"):
        _exl3_loader(
            {"model.language_model.embed_tokens.trellis": row_sources["model.language_model.embed_tokens.trellis"]}
        ).load_exl3_embedding(row_config)
    bad_signs = dict(row_sources)
    bad_signs["model.language_model.embed_tokens.signs"] = torch.ones((1, 128), dtype=torch.float16)
    with pytest.raises(ValueError, match="expected shape"):
        _exl3_loader(bad_signs).load_exl3_embedding(row_config)
    with pytest.raises(ValueError, match="missing BF16 weight or EXL3 trellis embedding"):
        _exl3_loader({}).load_exl3_embedding(tiny)

    head_sources: dict[str, torch.Tensor] = {}
    _add_exl3_weight(head_sources, "lm_head", 64, 64, 8)
    head_loader = _exl3_loader(head_sources)
    head = head_loader.load_exl3_head(tiny, 64)
    assert isinstance(head, EXL3TrellisWeight)
    assert head.bits == 8 and head.out_features == 64

    bf16_head_loader = _exl3_loader({})
    bf16_head = torch.arange(4 * 64, dtype=torch.float32).to(torch.bfloat16).reshape(4, 64)
    bf16_head_loader._sources = {"lm_head.weight": bf16_head}
    seen_temporary: list[bool] = []

    def _load_head_tensor(name, *, dtype=None, extent=None, temporary=False):
        del name, dtype, extent
        seen_temporary.append(temporary)
        return bf16_head

    bf16_head_loader.load_tensor = _load_head_tensor
    padded = bf16_head_loader.load_exl3_head(tiny, 8)
    assert tuple(padded.shape) == (8, 64)
    assert torch.equal(padded[:4], bf16_head)
    assert bool((padded[4:] == 0).all())
    assert seen_temporary == [True]

    no_head = _exl3_loader({})
    with pytest.raises(ValueError, match="lm_head: missing EXL3 trellis or BF16 weight"):
        no_head.load_exl3_head(tiny, 64)

    bad_head = _exl3_loader({})
    bad_head._sources = {"lm_head.weight": torch.zeros((4, 32), dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="lm_head.weight: expected BF16"):
        bad_head.load_exl3_head(tiny, 4)


def test_model_weights_load_rejects_exl3_tp_and_vision(tmp_path):
    directory = tmp_path / "muse-glimmer-exl3"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(_sample_config()), encoding="utf-8")
    manifest = SimpleNamespace(metadata_path=directory)
    with pytest.raises(ValueError, match="TP=1 only"):
        ModelWeights.load(manifest, torch.device("cpu"), shard=TensorParallelShard(0, 2))
    with pytest.raises(ValueError, match="language-model-only"):
        ModelWeights.load(manifest, torch.device("cpu"), shard=TensorParallelShard(0, 1), vision=True)
