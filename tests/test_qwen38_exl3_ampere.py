# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Qwen3.8-Flash-Next Ampere SM86 EXL3 MUL1 preparation."""

from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ignition.declaration import Checkpoint
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components.exl3 import (
    EXL3_EXPERT_BITS,
    EXL3_MUL1_SENTINEL,
    EXL3SwiGLURoutedExpertsWeight,
    EXL3TrellisWeight,
    PreparedEXL3SwiGLURoutedExperts,
    _normalize_exl3_bits,
)
from hyperflare_recipes.components.gated_delta import GDNScratch, PreparedGDN
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.recipes.qwen38.checkpoint import (
    CheckpointError,
    _validate_config_and_quantization,
    _validate_exl3_tensors,
    is_exl3_checkpoint,
)
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import (
    PLE_PREFIX,
    TEXT_GEOMETRY,
    TEXT_PREFIX,
)
from hyperflare_recipes.recipes.qwen38.exl3 import (
    estimate_qwen38_exl3_bytes,
    validate_qwen38_exl3_config,
)
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.ple import PLETable, _ple_is_exl3
from hyperflare_recipes.recipes.qwen38.recipe import (
    RECIPE,
    Qwen38Checkpoint,
    inspect_replacement,
)


def _synthetic_exl3_config() -> dict:
    text = dict(TEXT_GEOMETRY)
    text.pop("ple_embedding_dtype", None)
    text["layer_types"] = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(QWEN38_GEOMETRY.num_hidden_layers)
    ]
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    }
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": text,
        "vision_config": dict(QWEN38_GEOMETRY.vision_geometry),
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 1.29},
    }


def _write_synthetic_exl3_snapshot(
    directory: Path, *, total_size: int = 21_000_000_000, with_mtp: bool = False
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    cfg = _synthetic_exl3_config()
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    weight_map = {
        f"{TEXT_PREFIX}.embed_tokens.trellis": "model-00001-of-00001.safetensors",
        f"{TEXT_PREFIX}.embed_tokens.signs": "model-00001-of-00001.safetensors",
    }
    if with_mtp:
        weight_map["mtp.layers.0.mlp.experts.0.gate_proj.trellis"] = "model-00001-of-00001.safetensors"
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (directory / "ngram_embedding.safetensors").write_bytes(b"\x00" * 4096)
    return cfg


def _gpus(count: int, gib: int, capability: tuple[int, int] = (8, 6)) -> tuple[Gpu, ...]:
    total = gib << 30
    return tuple(
        Gpu(i, f"Synthetic SM{capability[0]}{capability[1]}", f"GPU-{i}", total, total, capability)
        for i in range(count)
    )


def _trellis_weight() -> EXL3TrellisWeight:
    return EXL3TrellisWeight(
        trellis=torch.zeros((2, 2, 16), dtype=torch.int16),
        suh=torch.ones((32,), dtype=torch.float16),
        svh=torch.ones((32,), dtype=torch.float16),
        bits=1,
        in_features=32,
        out_features=32,
    )


def test_exl3_expert_bits_includes_1bit_mul1() -> None:
    assert 1 in EXL3_EXPERT_BITS
    assert _normalize_exl3_bits(1, allowed=EXL3_EXPERT_BITS) == 1
    assert _normalize_exl3_bits(1.5, allowed=EXL3_EXPERT_BITS) == 1.5
    assert _normalize_exl3_bits(2, allowed=EXL3_EXPERT_BITS) == 2


def test_exl3_swiglu_routed_experts_weight_container_contract() -> None:
    expected_fields = (
        "gate_trellis", "gate_suh", "gate_svh",
        "up_trellis", "up_suh", "up_svh",
        "down_trellis", "down_suh", "down_svh",
        "gate_bits", "up_bits", "down_bits",
        "num_experts", "hidden_size", "intermediate_size", "codebook",
    )
    assert tuple(field.name for field in fields(EXL3SwiGLURoutedExpertsWeight)) == expected_fields
    assert hasattr(PreparedEXL3SwiGLURoutedExperts, "__call__")
    assert hasattr(PreparedEXL3SwiGLURoutedExperts, "functional")
    weight = EXL3SwiGLURoutedExpertsWeight(
        gate_trellis=torch.zeros((1, 1, 1, 16), dtype=torch.int16),
        gate_suh=torch.ones((1, 16), dtype=torch.float16),
        gate_svh=torch.ones((1, 16), dtype=torch.float16),
        up_trellis=torch.zeros((1, 1, 1, 24), dtype=torch.int16),
        up_suh=torch.ones((1, 16), dtype=torch.float16),
        up_svh=torch.ones((1, 16), dtype=torch.float16),
        down_trellis=torch.zeros((1, 1, 1, 32), dtype=torch.int16),
        down_suh=torch.ones((1, 16), dtype=torch.float16),
        down_svh=torch.ones((1, 16), dtype=torch.float16),
        gate_bits=1,
        up_bits=1.5,
        down_bits=2,
        num_experts=1,
        hidden_size=16,
        intermediate_size=16,
    )
    assert weight.device == weight.gate_trellis.device
    assert weight.codebook == "mul1"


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
    with pytest.raises(ValueError, match="mul1"):
        validate_qwen38_exl3_config(
            {
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "quantization_config": {"quant_method": "exl3", "codebook": "mcg"},
            }
        )


def test_exl3_checkpoint_config_and_tensor_validation() -> None:
    cfg = _synthetic_exl3_config()
    assert is_exl3_checkpoint(cfg)
    geometry, quantization = _validate_config_and_quantization(cfg)
    assert geometry is QWEN38_GEOMETRY
    assert quantization == {"__exl3__": {"quant_algo": "EXL3", "codebook": "mul1"}}

    # ple_embedding_dtype is omitted in HF EXL3 configs and vision_config is optional.
    no_vision = dict(cfg)
    no_vision.pop("vision_config")
    _validate_config_and_quantization(no_vision)
    bad_codebook = dict(cfg)
    bad_codebook["quantization_config"] = {**cfg["quantization_config"], "codebook": "mcg"}
    with pytest.raises(CheckpointError, match="mul1"):
        _validate_config_and_quantization(bad_codebook)

    tensors = {
        f"{TEXT_PREFIX}.embed_tokens.trellis": SimpleNamespace(dtype="I16", shape=(10, 65)),
        f"{TEXT_PREFIX}.embed_tokens.signs": SimpleNamespace(dtype="F16", shape=(1, 256)),
        "lm_head.trellis": SimpleNamespace(dtype="I16", shape=(2, 3, 32)),
        "lm_head.suh": SimpleNamespace(dtype="F16", shape=(32,)),
        "lm_head.svh": SimpleNamespace(dtype="F16", shape=(48,)),
        "lm_head.mul1": SimpleNamespace(dtype="I32", shape=(1,)),
        f"{PLE_PREFIX}.ngram_embedding.head_bias": SimpleNamespace(dtype="F16", shape=(16, 160)),
    }
    for shard in range(QWEN38_GEOMETRY.ple_table_planes):
        tensors[f"{PLE_PREFIX}.ngram_embedding.shard_{shard}.trellis"] = SimpleNamespace(
            dtype="I16", shape=(2, 41)
        )
    for layer in range(QWEN38_GEOMETRY.num_hidden_layers):
        for expert in range(QWEN38_GEOMETRY.num_experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                tensors[f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{expert}.{projection}.trellis"] = SimpleNamespace(
                    dtype="I16", shape=(2, 2, 16)
                )
    _validate_exl3_tensors(tensors, QWEN38_GEOMETRY, require_ngram=True)
    del tensors[f"{TEXT_PREFIX}.layers.0.mlp.experts.0.gate_proj.trellis"]
    with pytest.raises(CheckpointError, match="missing required EXL3 tensor"):
        _validate_exl3_tensors(tensors, QWEN38_GEOMETRY, require_ngram=True)


def test_inspect_replacement_synthetic_exl3_checkpoint(tmp_path: Path) -> None:
    cfg = _write_synthetic_exl3_snapshot(tmp_path)
    replacement = RECIPE.checkpoints[0]
    inspected = inspect_replacement(tmp_path, replacement)
    assert isinstance(inspected, Qwen38Checkpoint)
    assert inspected.is_exl3 is True
    estimate = estimate_qwen38_exl3_bytes(
        tmp_path, raw_config=cfg, stream_embed=False, vision_on_cpu=True
    )
    assert inspected.device_bytes == estimate.backbone_bytes + estimate.embed_bytes
    assert inspected.device_bytes == 21_000_000_000 - 350_000_000
    assert inspected.draft_bytes == estimate.draft_bytes == 0
    assert inspected.stored_bytes == estimate.total_stored_bytes == 21_000_000_000 + 4096
    assert inspected.expansion_bytes == 0
    assert inspected.scale_compressed_device_bytes == {}


def test_qwen38_exl3_parameters_validate_resolve_headroom_and_rejections(tmp_path: Path) -> None:
    cfg = _write_synthetic_exl3_snapshot(tmp_path)
    checkpoint = inspect_replacement(tmp_path, RECIPE.checkpoints[0])
    assert isinstance(checkpoint, Qwen38Checkpoint) and checkpoint.is_exl3

    gpus = _gpus(1, 24)
    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=gpus,
    )
    resolved = RECIPE.parameters.resolve(SimpleNamespace(), None, "qwen38-exl3", context)
    assert resolved.vision is not None
    assert resolved.vision.language_model_only is True
    assert resolved.vision.image_concurrency is None
    assert resolved.speculation is None
    resolved.validate(replace(context, root=resolved))

    with pytest.raises(UsageError, match="vision|image-concurrency"):
        RECIPE.parameters.resolve(SimpleNamespace(image_concurrency=2), None, "qwen38-exl3", context)

    with pytest.raises(UsageError, match="TP=1"):
        resolved.validate(replace(context, world_size=2, gpus=_gpus(2, 24), root=resolved))

    flag_cases = (
        ("tiered_moe_offload", replace(RECIPE.parameters.tiered_moe_offload, enabled=True), "--enable-offload"),
        ("online_mxfp8", replace(RECIPE.parameters.online_mxfp8, enabled=True), "--online-mxfp8"),
        ("force_moe_decode_a16", True, "--force-moe-decode-a16"),
        ("force_dense_a16", True, "--force-dense-a16"),
        (
            "expert_scale_compression",
            replace(RECIPE.parameters.expert_scale_compression, encoding="csf"),
            "--expert-scale-compression",
        ),
        ("target_head_quantization", "mxfp8", "--target-head-quantization"),
        (
            "draft_quantization",
            replace(RECIPE.parameters.draft_quantization, draft_head_quantization="nvfp4"),
            "--draft-head-quantization",
        ),
        ("mtp_expert_quantization", "nvfp4", "--mtp-expert-quantization"),
    )
    for field, value, flag in flag_cases:
        bad = replace(resolved, **{field: value})
        with pytest.raises(UsageError, match=flag):
            bad.validate(replace(context, root=bad))

    # Low-VRAM TP1 EXL3 is capped at 384 MiB headroom; larger GPUs and non-EXL3 keep the request.
    assert RECIPE.parameters.adjust_headroom_bytes(2 << 30, context) == 384 << 20
    large = replace(context, gpus=_gpus(1, 40))
    assert RECIPE.parameters.adjust_headroom_bytes(2 << 30, large) == 2 << 30
    plain = replace(context, checkpoint=RECIPE.checkpoints[0])
    assert RECIPE.parameters.adjust_headroom_bytes(2 << 30, plain) == 2 << 30

    # EXL3 device_bytes already excludes host vision and PLE tables; do not subtract vision twice.
    weights = 5_000_000_000
    plain_context = replace(context, checkpoint=RECIPE.checkpoints[0], root=resolved)
    assert (
        resolved.adjust_weights_bytes(weights, replace(context, root=resolved))
        > resolved.adjust_weights_bytes(weights, plain_context)
    )


def test_ple_exl3_detection_and_export_metadata() -> None:
    exl3_manifest = SimpleNamespace(
        tensors={f"{PLE_PREFIX}.ngram_embedding.shard_0.trellis": object()}
    )
    nvfp4_manifest = SimpleNamespace(
        tensors={f"{PLE_PREFIX}.ngram_embedding.shard_0.weight": object()}
    )
    assert _ple_is_exl3(exl3_manifest) is True
    assert _ple_is_exl3(nvfp4_manifest) is False

    caps = SimpleNamespace(
        quant_mode="exl3_ngram_4bit",
        head_count=16,
        head_dim=160,
        embedding_dim=2560,
        tp_size=1,
        eos_token_id=248044,
    )
    geometry = SimpleNamespace(
        padded_vocab_size=320_001_536,
        multipliers=[11, 13, 17],
        prime_sizes=[2] * 16,
        table_offsets=[0] * 16,
    )
    layout = SimpleNamespace(caps=caps, geometry=geometry, weight_shape=(16, 41))
    sources = (
        tuple(
            SimpleNamespace(path="ngram_embedding.safetensors", offset=index * 82, nbytes=82)
            for index in range(QWEN38_GEOMETRY.ple_table_planes)
        ),
    )
    table = PLETable(
        config={"ngram_size": 3, "heads_per_ngram": 8, "vocab_size": 248320},
        layout=layout,
        geometry=None,
        scale=torch.zeros((16, 160), dtype=torch.float16),
        weights=torch.zeros((1, 82), dtype=torch.uint8),
        scales=None,
        hashes=torch.zeros((1,), dtype=torch.int64),
        mailbox=None,
        ready=None,
        sources=sources,
        global_scale=0.0,
    )
    metadata = table.export_metadata()
    exported = metadata["tables"][0]
    assert metadata["pad_token_id"] == 248044
    assert exported["encoding"] == "EXL3_NGRAM_4BIT"
    assert exported["scale_block"] == 0
    assert exported["global_scale"] == 0.0
    assert exported["scale_buffer"] == ""
    assert exported["weight_buffer"] == "ple_weights"
    assert "weights" in exported and "scales" not in exported
    assert exported["rows"] == 320_001_536
    assert exported["embedding_width"] == 160
    assert len(exported["weights"]) == QWEN38_GEOMETRY.ple_table_planes


def test_prepared_attention_dispatches_exl3_and_grouped_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    import hyperflare_recipes.recipes.qwen38.attention as attention_mod

    class DummyPlan:
        def request(self, **kwargs):
            return kwargs

        def scratch_specs(self):
            return ()

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=0)

    class DummySession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(attention_mod, "declare", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_mod.qsa, "Caps", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(attention_mod.qsa, "invocation_from_tensors", lambda *args, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(attention_mod.qsa, "plan", lambda *args, **kwargs: DummyPlan())
    monkeypatch.setattr(attention_mod.paged_kv_write, "Caps", lambda **kwargs: kwargs)
    monkeypatch.setattr(attention_mod.paged_kv_write, "plan", lambda *args, **kwargs: DummyPlan())
    monkeypatch.setattr(attention_mod.qsa_fixtures, "input_factory", lambda *args, **kwargs: (lambda: None))

    captured: list[object] = []

    def fake_prepare(source, weight, output, **kwargs):
        captured.append((weight, kwargs))
        return SimpleNamespace(weight=weight, output=output, plan=SimpleNamespace(handle=1))

    monkeypatch.setattr(attention_mod, "prepare_projection", fake_prepare)

    device = torch.device("cpu")
    source = torch.zeros((16, 2560), dtype=torch.bfloat16)
    scratch = attention_mod.QSAScratch.allocate(16, device)
    state = attention_mod.QSAState.allocate(pages=1, slots=1, device=device)
    metadata = attention_mod.QSAMetadata.allocate(tokens=16, batch=1, context=128, device=device)
    rotary = attention_mod.RotaryTables(
        torch.ones(128, 32), torch.zeros(128, 32), torch.zeros(32, dtype=torch.int64)
    )
    module = SimpleNamespace(
        config=SimpleNamespace(rms_norm_eps=1e-6),
        q_norm=Qwen4ExpTextRMSNorm(256, eps=1e-6),
        k_norm=Qwen4ExpTextRMSNorm(256, eps=1e-6),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.zeros(128)),
            k_layernorm=SimpleNamespace(weight=torch.zeros(128)),
        ),
    )
    trellis = _trellis_weight()
    qkv = GroupedLinearWeights(parts=(trellis, trellis), widths=(32, 32))
    weights = {
        "qkv_proj": qkv,
        "o_proj": trellis,
        "indexer.index_qk_proj": trellis,
    }
    attention_mod.PreparedAttention(
        module,
        weights,
        source,
        scratch,
        state,
        metadata,
        rotary,
        session=DummySession(),
        name="qsa",
        workspace=ScratchArena("cpu"),
        max_cache_pages=1,
    )
    assert len(captured) == 3
    assert captured[0][0] is qkv
    assert captured[1][0] is trellis
    assert captured[2][0] is trellis
    assert all(kwargs["name"].startswith("qsa.") for _, kwargs in captured)


def test_prepared_gdn_dispatches_exl3_and_grouped_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperflare_recipes.components import gated_delta, sm103

    class FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        @property
        def is_cuda(self) -> bool:
            return True

    def as_fake_cuda(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.as_subclass(FakeCudaTensor)

    tokens = 4
    key_heads, value_heads = 1, 2
    conv_dim = (2 * key_heads + value_heads) * 128
    module = SimpleNamespace(
        num_k_heads=key_heads,
        num_v_heads=value_heads,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv_kernel_size=4,
        hidden_size=32,
        activation="silu",
        conv1d=SimpleNamespace(weight=as_fake_cuda(torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16)), bias=None),
        A_log=as_fake_cuda(torch.zeros((value_heads,), dtype=torch.float32)),
        dt_bias=as_fake_cuda(torch.zeros((value_heads,), dtype=torch.bfloat16)),
        norm=SimpleNamespace(weight=as_fake_cuda(torch.ones((128,), dtype=torch.bfloat16)), eps=1e-6, activation="silu"),
    )
    source = as_fake_cuda(torch.zeros((tokens, module.hidden_size), dtype=torch.bfloat16))
    raw_scratch = GDNScratch.allocate(
        tokens, torch.device("cpu"), key_heads=key_heads, value_heads=value_heads, hidden_size=module.hidden_size
    )
    scratch = GDNScratch(*(as_fake_cuda(getattr(raw_scratch, field.name)) for field in fields(raw_scratch)))
    state = SimpleNamespace(
        convolution=torch.zeros((1, conv_dim, 3), dtype=torch.bfloat16),
        recurrent=torch.zeros((1, value_heads, 128, 128), dtype=torch.float32),
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.arange(tokens + 1, dtype=torch.int32),
        state_indices=torch.zeros((tokens, 1), dtype=torch.int32),
        num_tokens=torch.zeros((), dtype=torch.int32),
        num_seqs=torch.zeros((), dtype=torch.int32),
    )
    captured: list[tuple[object, str]] = []

    def fake_prepare(inputs, weight, output, **kwargs):
        captured.append((weight, kwargs["name"]))
        return SimpleNamespace(weight=weight, output=output, plan=SimpleNamespace(handle=1))

    trellis = _trellis_weight()
    qkvz = GroupedLinearWeights(parts=(trellis, trellis), widths=(32, 32))
    ba = GroupedLinearWeights(parts=(trellis, trellis), widths=(32, 32))
    projections = {"in_proj_qkvz": qkvz, "in_proj_ba": ba, "out_proj": trellis}
    arena = ScratchArena("cpu")
    with monkeypatch.context() as mp:
        mp.setattr(gated_delta, "prepare_projection", fake_prepare)
        mp.setattr(sm103, "is_sm103", lambda *args, **kwargs: False)
        gated_delta.PreparedGDN(
            module,
            projections,
            source,
            scratch,
            state,
            metadata,
            mode="decode",
            session=SimpleNamespace(),
            name="gdn",
            workspace=arena,
            projection_workspace=arena,
            partitions=SimpleNamespace(parts=()),
        )
    assert [name for _, name in captured] == [
        "gdn.in_proj_qkvz",
        "gdn.in_proj_ba",
        "gdn.out_proj",
    ]
    assert captured[0][0] is qkvz
    assert captured[1][0] is ba
    assert captured[2][0] is trellis


def test_exl3_qwen38_plans_on_single_24gib_rtx_3090(tmp_path: Path) -> None:
    from dataclasses import replace
    from ignition.planning import Gpu, plan
    from hyperflare_recipes.recipes.qwen38.recipe import RECIPE, inspect_replacement

    cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        },
        "vision_config": {"depth": 27},
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 1.29},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    # Metadata-only index representing a ~21.0 GiB backbone + 0.5 GiB MTP + 0.35 GiB vision EXL3 checkpoint
    index = {
        "metadata": {"total_size": 21_500_000_000 + 350_000_000 + 500_000_000},
        "weight_map": {
            "model.language_model.embed_tokens.trellis": "model-00001-of-00001.safetensors",
            "mtp.layers.0.mlp.experts.0.gate_proj.trellis": "model-00001-of-00001.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    ckpt = inspect_replacement(tmp_path, RECIPE.checkpoints[0])
    assert ckpt is not None and ckpt.is_exl3
    assert ckpt.plain_ranks is not None and 1 in ckpt.plain_ranks
    gpu = Gpu(
        index=0,
        uuid="GPU-0",
        name="NVIDIA GeForce RTX 3090",
        total_bytes=24 * (1024**3),
        free_bytes=int(23.5 * (1024**3)),
        capability=(8, 6),
    )
    params = replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=1024,
        speculation=None,
        vision=replace(RECIPE.parameters.vision, language_model_only=True, image_concurrency=None),
    )
    planned = plan(RECIPE, checkpoint=ckpt, gpus=(gpu,), parameters=params)
    assert planned.world_size == 1
    assert planned.image_concurrency == 0
    assert planned.pages >= 512
