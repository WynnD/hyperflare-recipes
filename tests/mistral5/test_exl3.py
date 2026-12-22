# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for Mistral 5 EXL3 MUL1 checkpoints and shared EXL3 components."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import json
import struct
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.exl3 import (
    EXL3_MUL1_SENTINEL,
    EXL3EmbeddingWeight,
    EXL3RoutedExpertsWeight,
    EXL3TrellisWeight,
    PreparedEXL3Embedding,
    PreparedEXL3RoutedExperts,
    TrellisProjection,
    _EXL3MoEStreamPool,
    _TrellisStreamPool,
    _session_state,
    exl3_bits_from_trellis,
    is_exl3_quantization,
    release_exl3_session_state,
    validate_mul1_sentinel,
)
from hyperflare_recipes.components.fp8_indexer import uses_software_fp8
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.exl3 import estimate_mistral5_exl3_bytes
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    DraftQuantizationParameters,
    GDPQuantizationParameters,
    Mistral5Exl3Checkpoint,
    Mistral5Parameters,
    _inspect_exl3_replacement,
    _is_exl3_checkpoint,
)
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def _sample_hf_nemochonk_config(*, quant_method: str | None = "exl3", include_mtp: bool = True) -> dict:
    text: dict = {
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "rms_norm_eps": 1e-5,
        "vocab_size": 262144,
        "tie_word_embeddings": False,
        "max_position_embeddings": 1048576,
        "hybrid_layer_pattern": "M-M*E",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp_n_qk_heads": 24,
        "gdp_n_v_heads": 24,
        "gdp_qk_head_dim": 128,
        "gdp_v_head_dim": 64,
        "gdp_conv_kernel_size": 4,
        "gdp_num_householder": 3,
        "dsa_topk": 2048,
        "dsa_n_heads": 4,
        "dsa_head_dim": 128,
        "dsa_norm_eps": 1e-6,
        "moe_num_experts": 512,
        "moe_num_experts_per_tok": 10,
        "moe_routed_scale": 3.16,
        "moe_expert_hidden_dim": 4096,
        "moe_num_shared_experts": 1,
        "moe_expert_latent_dim": 768,
        "moe_expert_latent_rms_norm": True,
        "moe_shortcut_pos1": True,
        "moe_router_bias_space": "score",
        "wide_residual_num_streams": 3,
        "wide_residual_max_forget": 0.1,
    }
    if include_mtp:
        text.update(
            {
                "mtp_num_hidden_layers": 1,
                "mtp_depth": 3,
                "mtp_norm_strategy": "megatron",
                "mtp_is_moe": True,
                "mtp_shortcut_moe": True,
                "mtp_dsa_topk": 2048,
                "mtp_dsa_n_heads": 4,
                "mtp_dsa_head_dim": 128,
                "mtp_dsa_norm_eps": 1e-6,
            }
        )
    raw: dict = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "spatial_merge_size": 2,
        "text_config": text,
        "vision_config": {
            "num_hidden_layers": 30,
            "hidden_size": 2048,
            "intermediate_size": 6144,
        },
    }
    if quant_method is not None:
        raw["quantization_config"] = {
            "quant_method": quant_method,
            "codebook": "mul1",
            "bits": 1.78,
            "mtp_bits": 2,
            "vision_bits": 6,
        }
    return raw


def _write_safetensors_header(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, dict] = {}
    offset = 0
    sizes = {"I16": 2, "I32": 4, "F16": 2, "BF16": 2, "F32": 4}
    for name, (dtype, shape) in tensors.items():
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * sizes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * offset)


def _gpu(index: int, *, capability: tuple[int, int], gib: int = 24) -> planning.Gpu:
    total = gib << 30
    return planning.Gpu(
        index=index,
        name=f"Synthetic SM{capability[0]}{capability[1]}",
        uuid=f"GPU-{index}",
        total_bytes=total,
        free_bytes=total - (512 << 20),
        capability=capability,
    )


def test_exl3_bitrate_and_sentinel_validation():
    assert exl3_bits_from_trellis((4, 8, 24)) == 1.5
    assert exl3_bits_from_trellis((4, 8, 32)) == 2
    assert exl3_bits_from_trellis((4, 8, 40)) == 2.5
    assert exl3_bits_from_trellis((4, 8, 64)) == 4
    with pytest.raises(ValueError, match="expected 3D EXL3 trellis shape"):
        exl3_bits_from_trellis((4, 32))
    with pytest.raises(ValueError, match="unsupported EXL3 MUL1 bitrate"):
        exl3_bits_from_trellis((4, 8, 128))

    validate_mul1_sentinel(EXL3_MUL1_SENTINEL, name="unsigned")
    validate_mul1_sentinel(-2082680531, name="signed_i32")
    validate_mul1_sentinel(torch.tensor(-2082680531, dtype=torch.int32), name="tensor_i32")
    with pytest.raises(ValueError, match="expected EXL3 MUL1 sentinel"):
        validate_mul1_sentinel(0xDEADBEEF, name="wrong")
    with pytest.raises(TypeError, match="invalid .mul1 sentinel type"):
        validate_mul1_sentinel(True, name="bool")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected scalar .mul1 sentinel"):
        validate_mul1_sentinel(torch.zeros((2,), dtype=torch.int32), name="vec")

    assert is_exl3_quantization({"quant_method": "exl3"})
    assert is_exl3_quantization(MappingProxyType({"quant_method": "EXL3"}))
    assert not is_exl3_quantization({"quant_method": "fp8"})
    assert not is_exl3_quantization(None)


def test_from_hf_dict_parses_and_enforces_validation_parity():
    raw = _sample_hf_nemochonk_config()
    raw["text_config"]["num_hidden_layers"] = 5
    raw["text_config"]["moe_use_load_balancing_bias"] = False
    raw["text_config"]["rope_theta"] = 500_000.0
    raw["text_config"]["gdp_decay_lower_bound"] = 0.01
    cfg = Mistral5Config.from_hf_dict(raw)
    assert cfg.is_hf_exl3 is True
    assert cfg.dsa.fp8_kv_cache is True
    assert cfg.mtp is not None and cfg.mtp.dsa is not None and cfg.mtp.dsa.fp8_kv_cache is False
    assert cfg.vision is None
    assert cfg.n_layers == 5 and len(cfg.blocks) == 3
    assert cfg.moe.use_load_balancing_bias is False
    assert cfg.rope_theta == 500_000.0
    assert cfg.gdp.decay_lower_bound == pytest.approx(0.01)

    for field, value, match in (
        ("num_hidden_layers", 4, "disagrees with num_hidden_layers=4"),
        ("num_hidden_layers", True, "positive integer num_hidden_layers"),
        ("tie_word_embeddings", True, "tied_embeddings=True is not supported"),
        ("ffn_type", "swiglu", "Unsupported Mistral 5 ffn_type"),
        ("moe_router_bias_space", "invalid", "Unsupported Mistral 5 MoE router_bias_space"),
        ("moe_renorm_strategy", "SOFTMAX", "Unsupported Mistral 5 MoE renorm_strategy"),
        ("moe_use_load_balancing_bias", "yes", "requires boolean moe_use_load_balancing_bias"),
        ("moe_num_experts_per_tok", 513, "exceeds num_experts"),
        ("gdp_n_v_heads", 12, "equal QK and V heads"),
        ("gdp_output_gate", "silu", "Unsupported Mistral 5 GDP output_gate"),
        ("gdp_decay_activation", "exp", "Unsupported Mistral 5 GDP decay activation"),
        ("gdp_decay_lower_bound", True, "requires numeric gdp_decay_lower_bound"),
        ("dsa_sharing", "shared", "Unsupported Mistral 5 HF dsa_sharing"),
        ("wide_residual_wide_embedding", True, "wide_embedding=True is not supported"),
        ("rope_theta", True, "requires numeric rope_theta"),
        ("mtp_norm_strategy", "custom", "Unsupported Mistral 5 MTP norm_strategy"),
        ("mtp_is_moe", False, "EXL3 MTP requires mtp_is_moe=True"),
        ("mtp_dsa_topk", True, "positive integer mtp_dsa_topk"),
        ("mtp_dsa_n_heads", 0, "positive integer mtp_dsa_n_heads"),
        ("mtp_dsa_head_dim", -1, "positive integer mtp_dsa_head_dim"),
        ("mtp_dsa_norm_eps", False, "requires numeric mtp_dsa_norm_eps"),
        ("num_key_value_heads", 2, "requires n_kv_heads=1"),
    ):
        bad = _sample_hf_nemochonk_config()
        bad["text_config"][field] = value
        with pytest.raises(ValueError, match=match):
            Mistral5Config.from_hf_dict(bad)


def test_estimate_mistral5_exl3_bytes_local_and_metadata_only(tmp_path):
    # 1. Local shards present: exact header scan skipping .mul1 sentinels.
    local_dir = tmp_path / "local_exl3"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps(_sample_hf_nemochonk_config()), encoding="utf-8")
    _write_safetensors_header(
        local_dir / "model-00001-of-00001.safetensors",
        {
            "model.language_model.embed_tokens.trellis": ("I16", [16, 65]),
            "lm_head.trellis": ("I16", [4, 4, 32]),
            "lm_head.mul1": ("I32", []),
            "mtp.fc.trellis": ("I16", [4, 4, 32]),
            "mtp.fc.mul1": ("I32", []),
            "model.vision_tower.patch.weight": ("BF16", [8, 8]),
        },
    )
    (local_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 999_999},
                "weight_map": {
                    "model.language_model.embed_tokens.trellis": "model-00001-of-00001.safetensors",
                    "lm_head.trellis": "model-00001-of-00001.safetensors",
                    "lm_head.mul1": "model-00001-of-00001.safetensors",
                    "mtp.fc.trellis": "model-00001-of-00001.safetensors",
                    "mtp.fc.mul1": "model-00001-of-00001.safetensors",
                    "model.vision_tower.patch.weight": "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    est = estimate_mistral5_exl3_bytes(local_dir)
    assert est.backbone_bytes == 16 * 65 * 2 + 4 * 4 * 32 * 2
    assert est.draft_bytes == 4 * 4 * 32 * 2
    assert est.vision_bytes == 8 * 8 * 2
    assert est.total_stored_bytes == est.backbone_bytes + est.draft_bytes + est.vision_bytes + 8
    assert est.device_bytes == est.backbone_bytes + est.draft_bytes

    # 2. Metadata-only Hub resolution: no .safetensors files on disk.
    hub_dir = tmp_path / "hub_metadata_only"
    hub_dir.mkdir()
    raw = _sample_hf_nemochonk_config()
    (hub_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    total_size = 24_118_073_878
    (hub_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_size},
                "weight_map": {
                    "model.language_model.embed_tokens.trellis": "model-00001-of-00004.safetensors",
                    "mtp.fc.trellis": "model-00004-of-00004.safetensors",
                    "model.vision_tower.patch.weight": "model-00004-of-00004.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    est_hub = estimate_mistral5_exl3_bytes(hub_dir, raw_config=raw)
    assert est_hub.total_stored_bytes == total_size
    assert est_hub.vision_bytes > 0
    assert est_hub.draft_bytes > 0
    assert est_hub.backbone_bytes > 0
    assert est_hub.backbone_bytes + est_hub.draft_bytes + est_hub.vision_bytes == total_size
    assert 0 <= est_hub.draft_bytes <= est_hub.device_bytes <= est_hub.total_stored_bytes


def test_exl3_replacement_resolution_vision_downgrade_and_flag_rejection(tmp_path):
    ckpt_dir = tmp_path / "nemochonk-exl3"
    ckpt_dir.mkdir()
    raw = _sample_hf_nemochonk_config()
    (ckpt_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 24_118_073_878},
                "weight_map": {
                    "model.language_model.embed_tokens.trellis": "shard-0.safetensors",
                    "mtp.fc.trellis": "shard-0.safetensors",
                    "model.vision_tower.patch.weight": "shard-0.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    model = resolve(str(ckpt_dir))
    assert model.recipe is RECIPE
    assert isinstance(model.checkpoint, Mistral5Exl3Checkpoint)
    assert _is_exl3_checkpoint(model.checkpoint)
    assert model.recipe.checkpoint_tensor_parallel(model.checkpoint) == (1, 2, 4)
    # Vision is disabled for EXL3 until multimodal vision loading lands (#605).
    for tp in (1, 2, 4):
        assert model.checkpoint.ranks[tp].vision_bytes == 0
        assert model.checkpoint.ranks[tp].vision_slot_bytes == 0
        assert model.checkpoint.plain_ranks[tp].vision_bytes == 0
        assert model.checkpoint.ranks[tp].page_tokens == (None if tp == 1 else 64 * tp)
        assert model.checkpoint.plain_ranks[tp].page_tokens == (None if tp == 1 else 64 * tp)
    assert model.checkpoint.ranks[1].graph_bytes == (640 << 20)
    assert model.checkpoint.ranks[2].graph_bytes == (2 << 30)
    assert model.checkpoint.ranks[4].graph_bytes == (2 << 30)

    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=model.checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=(_gpu(0, capability=(8, 6), gib=24),),
    )
    resolved_params = RECIPE.parameters.resolve(SimpleNamespace(), None, "nemochonk-exl3", ctx)
    assert resolved_params.vision is not None and resolved_params.vision.language_model_only is True
    assert resolved_params.vision.image_concurrency is None

    with pytest.raises(UsageError, match="vision tower is not present"):
        RECIPE.parameters.resolve(
            SimpleNamespace(image_concurrency=2),
            None,
            "nemochonk-exl3",
            ctx,
        )

    # Unsupported EXL3 flags fail closed in validate() and do not alter adjust_weights_bytes().
    base_weights = RECIPE.weights_bytes(model.checkpoint, 1, RECIPE.parameters)
    bad_gdp = replace(
        RECIPE.parameters,
        gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
    )
    with pytest.raises(UsageError, match="--gdp-quantization is not supported for Mistral 5 EXL3"):
        bad_gdp.validate(replace(ctx, root=bad_gdp))
    assert RECIPE.weights_bytes(model.checkpoint, 1, bad_gdp) == base_weights

    bad_draft = replace(
        RECIPE.parameters,
        draft_quantization=DraftQuantizationParameters(
            draft_head_quantization="nvfp4",
            draft_head_choices=("nvfp4", "mxfp8"),
        ),
    )
    with pytest.raises(UsageError, match="--draft-head-quantization is not supported for Mistral 5 EXL3"):
        bad_draft.validate(replace(ctx, root=bad_draft))
    assert RECIPE.weights_bytes(model.checkpoint, 1, bad_draft) == base_weights

    bad_offload = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    with pytest.raises(UsageError, match="--enable-offload is not supported for Mistral 5 EXL3"):
        bad_offload.validate(replace(ctx, root=bad_offload))
    assert RECIPE.weights_bytes(model.checkpoint, 1, bad_offload) == base_weights

    # Non-EXL3 HF checkpoint must not receive Mistral5Exl3Checkpoint or 384 MiB headroom cap.
    plain_dir = tmp_path / "nemochonk-plain"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(
        json.dumps(_sample_hf_nemochonk_config(quant_method=None)), encoding="utf-8"
    )
    (plain_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 58 << 30}}), encoding="utf-8"
    )
    plain_model = resolve(str(plain_dir))
    assert not _is_exl3_checkpoint(plain_model.checkpoint)
    assert _inspect_exl3_replacement(plain_dir, plain_model.checkpoint) is None

    exl3_headroom = RECIPE.parameters.adjust_headroom_bytes(2 << 30, ctx)
    plain_ctx = replace(ctx, checkpoint=plain_model.checkpoint)
    plain_headroom = RECIPE.parameters.adjust_headroom_bytes(2 << 30, plain_ctx)
    assert exl3_headroom == (384 << 20)
    assert plain_headroom == (2 << 30)


def test_ampere_admission_rejects_mxfp4_and_allows_exl3(tmp_path):
    sm86 = (_gpu(0, capability=(8, 6), gib=24),)
    sm80 = (_gpu(0, capability=(8, 0), gib=80),)

    # Official MXFP4 checkpoints must fail closed on Ampere GPUs (including heterogeneous sets).
    hetero = (_gpu(0, capability=(8, 6), gib=24), _gpu(1, capability=(12, 0), gib=96))
    for alias in ("nemochonk-nano", "mistral5", "nemochonk-flash", "mistral5-flash"):
        ckpt = resolve(alias).checkpoint
        for gpus in (sm86, sm80, hetero):
            ctx = ParameterContext(
                recipe=RECIPE,
                checkpoint=ckpt,
                root=RECIPE.parameters,
                defaults=RECIPE.parameters,
                world_size=len(gpus),
                gpus=gpus,
            )
            with pytest.raises(UsageError, match="only supported for EXL3 checkpoints"):
                RECIPE.parameters.validate(ctx)
            with pytest.raises(UsageError, match="only supported for EXL3 checkpoints"):
                RECIPE.parameters.filter_world_sizes((len(gpus),), ctx)

    # EXL3 checkpoint is permitted on SM80/SM86 (and plans cleanly when ignition supports SM80/SM86).
    ckpt_dir = tmp_path / "exl3-plan"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(_sample_hf_nemochonk_config()), encoding="utf-8")
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 21 << 30},
                "weight_map": {
                    "model.language_model.embed_tokens.trellis": "s0.safetensors",
                    "mtp.fc.trellis": "s0.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    exl3_model = resolve(str(ckpt_dir))
    exl3_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=exl3_model.checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=sm86,
    )
    RECIPE.parameters.validate(exl3_ctx)
    assert RECIPE.parameters.filter_world_sizes((1,), exl3_ctx) == (1,)
    if (8, 6) in planning.ENGINE_CAPABILITIES:
        exl3_params = replace(RECIPE.parameters, max_concurrency=2, prefill_chunk=1024)
        plan = planning.plan(RECIPE, exl3_model.checkpoint, sm86, parameters=exl3_params)
        assert plan.world_size == 1


def test_session_scoped_stream_locks_disjoint_and_released_on_teardown():
    class _FakeSession:
        pass

    s1 = _FakeSession()
    s2 = _FakeSession()
    ws_main = object()
    ws_moe = object()
    dev = torch.device("cpu")

    state1 = _session_state(s1)
    locks_main = state1.stream_locks(dev, ws_main)
    locks_moe = state1.stream_locks(dev, ws_moe)
    locks_none = state1.stream_locks(dev, None)
    assert locks_main is state1.stream_locks(dev, ws_main)
    assert locks_main is not locks_moe
    assert locks_main is not locks_none
    assert locks_moe is not locks_none
    assert locks_main.data_ptr() != locks_moe.data_ptr()

    # Different sessions do not share lock buffers or helper dictionaries.
    state2 = _session_state(s2)
    assert state2.stream_locks(dev, ws_main) is not locks_main

    release_exl3_session_state(s1)
    # After release, requesting state creates a fresh empty state rather than returning old buffers.
    assert _session_state(s1).stream_locks(dev, ws_main) is not locks_main
    release_exl3_session_state(s1)
    release_exl3_session_state(s2)


def test_moe_stream_pool_sizes_c_tmp_for_prefill4096(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=82),
    )
    locks = torch.zeros((16,), dtype=torch.int32)
    pool = _EXL3MoEStreamPool(torch.device("cpu"), locks=locks)

    blocks_1024 = pool.reserve(tk=1024 * 10, hidden=768, inter=4096, num_experts=512, moe_block_size=16)
    pool.ensure_allocated()
    assert blocks_1024 * 16 == 17936
    assert pool.c_tmp is not None and pool.c_tmp.numel() > 0

    blocks_4096 = pool.reserve(tk=4096 * 10, hidden=768, inter=4096, num_experts=512, moe_block_size=16)
    pool.ensure_allocated()
    assert blocks_4096 * 16 == 48656
    assert pool.packed_route_indices is not None and pool.packed_route_indices.numel() >= 48656
    assert pool.block_expert_ids is not None and pool.block_expert_ids.numel() >= blocks_4096
    assert pool.c_tmp is not None and pool.c_tmp.numel() > 0


def test_trellis_projection_staging_predicate_and_dtype_contract(monkeypatch):
    class _FakeSession:
        pass

    @dataclass(frozen=True)
    class _FakePreparedWeight:
        workspace: torch.Tensor
        global_scale: torch.Tensor

    class _FakePlan:
        def request(self, **_kwargs):
            return object()

    captured_runs: list[dict] = []
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=82),
    )
    import b12x.gemm.trellis_linear as tl_mod
    import hyperflare_recipes.components.exl3 as exl3_mod

    monkeypatch.setattr(
        tl_mod,
        "prepare_weight",
        lambda *_a, **_kw: _FakePreparedWeight(
            workspace=torch.zeros((4,), dtype=torch.int32),
            global_scale=torch.ones((1,), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(tl_mod, "query_from_weight", lambda *_a, **_kw: object())
    monkeypatch.setattr(tl_mod, "plan", lambda *_a, **_kw: _FakePlan())
    monkeypatch.setattr(
        tl_mod,
        "run",
        lambda x, *, output, **_kw: (captured_runs.append({"in_dtype": x.dtype, "out_dtype": output.dtype}), output)[1],
    )
    monkeypatch.setattr(exl3_mod, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(exl3_mod, "register_finalizer", lambda *_a, **_kw: None)
    import sys

    hadamard_mod = SimpleNamespace(had_r_128=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, "b12x._lib.hadamard", hadamard_mod)

    session = _FakeSession()
    weight = EXL3TrellisWeight(
        trellis=torch.zeros((2, 2, 32), dtype=torch.int16),
        suh=torch.ones((32,), dtype=torch.float16),
        svh=torch.ones((32,), dtype=torch.float16),
        bits=2,
        in_features=32,
        out_features=32,
    )
    # FP16 source with contiguous BF16 output must reserve FP16 staging (unified predicate),
    # and calling before explicit _finalize() must finalize cleanly rather than asserting.
    src = torch.zeros((4, 32), dtype=torch.float16)
    out = torch.zeros((4, 32), dtype=torch.bfloat16)
    proj = TrellisProjection(src, weight, out, session=session, name="test.fp16_to_bf16")
    assert proj._needs_staging is True
    assert proj._pool.rotated_f16 is None
    res = proj(src)
    assert res is out
    assert proj._staging is not None and proj._staging.dtype == torch.float16
    assert captured_runs[-1] == {"in_dtype": torch.float16, "out_dtype": torch.float16}

    # Runtime shape/dtype mismatches must fail closed rather than overrunning pool views.
    with pytest.raises(ValueError, match="expects torch.float16 \\(4, 32\\) source"):
        proj(torch.zeros((5, 32), dtype=torch.float16))
    with pytest.raises(ValueError, match="expects torch.float16 \\(4, 32\\) source"):
        proj(torch.zeros((4, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="expects torch.bfloat16 \\(4, 32\\) output"):
        proj(src, output=torch.zeros((5, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="expects torch.bfloat16 \\(4, 32\\) output"):
        proj(src, output=torch.zeros((4, 32), dtype=torch.float16))
    release_exl3_session_state(session)


def test_prepared_exl3_embedding_dispatches_num_rows_dynamically(monkeypatch):
    class _FakeSession:
        pass

    import hyperflare_recipes.components.exl3 as exl3_mod

    compiled_flags: list[bool] = []
    launched: list[tuple[bool, object, torch.Tensor]] = []

    def _fake_prepare(_kernel, _args, _grid, **opts):
        flag = bool(opts["HAS_NUM_ROWS"])
        compiled_flags.append(flag)
        return SimpleNamespace(compiled=f"compiled_{flag}")

    def _fake_launch(_kernel, compiled, args, _grid, **opts):
        launched.append((bool(opts["HAS_NUM_ROWS"]), compiled, args[3]))

    monkeypatch.setattr(exl3_mod, "prepare_triton", _fake_prepare)
    monkeypatch.setattr(exl3_mod, "launch_triton", _fake_launch)

    session = _FakeSession()
    weight = EXL3EmbeddingWeight(
        trellis=torch.zeros((16, 65), dtype=torch.int16),
        signs=torch.ones((1, 256), dtype=torch.float16),
        vocab_size=16,
        hidden_size=256,
    )
    ids = torch.zeros((4,), dtype=torch.int64)
    out = torch.zeros((4, 256), dtype=torch.bfloat16)
    live = torch.tensor([2], dtype=torch.int32)

    emb = PreparedEXL3Embedding(weight, ids, out, session=session, name="embed", num_rows=live)
    assert compiled_flags == [False, True]

    # Bound call with num_rows uses HAS_NUM_ROWS=True and live tensor.
    emb()
    assert launched[-1][0] is True and launched[-1][1] == "compiled_True" and launched[-1][2] is live

    # functional(dynamic_inputs=True) clears num_rows -> calling without num_rows uses HAS_NUM_ROWS=False.
    emb.functional(session=session, dynamic_inputs=True)
    emb(ids)
    assert launched[-1][0] is False and launched[-1][1] == "compiled_False"

    # Passing num_rows at runtime uses HAS_NUM_ROWS=True and the supplied tensor.
    emb(ids, num_rows=live)
    assert launched[-1][0] is True and launched[-1][1] == "compiled_True" and launched[-1][2] is live
    release_exl3_session_state(session)


def test_shared_component_dispatch_and_no_reverse_recipe_imports():
    weight = EXL3TrellisWeight(
        trellis=torch.zeros((2, 2, 32), dtype=torch.int16),
        suh=torch.ones((32,), dtype=torch.float16),
        svh=torch.ones((32,), dtype=torch.float16),
        bits=2,
        in_features=32,
        out_features=32,
    )
    src = torch.zeros((4, 32), dtype=torch.bfloat16)
    out = torch.zeros((4, 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a blockscaled QuantizedProjection"):
        prepare_projection(src, weight, out, session=object(), name="p", workspace=None, source_activation="silu")
    with pytest.raises(ValueError, match="bias is not supported"):
        prepare_projection(src, weight, out, session=object(), name="p", workspace=None, bias=torch.zeros(32))
    with pytest.raises(ValueError, match="encoded requires a blockscaled QuantizedProjection"):
        prepare_projection(src, weight, out, session=object(), name="p", workspace=None, encoded=object())
    with pytest.raises(ValueError, match="plan_override is not supported for EXL3TrellisWeight"):
        PreparedVocabularyProjection(
            src,
            weight,
            out,
            out,
            runtime=None,
            session=object(),
            coordinator=None,
            name="lm_head",
            plan_override=object(),
        )
    assert uses_software_fp8(torch.device("cpu")) is False

    # Enforce Principle 3 layering via AST import-graph inspection: shared components
    # never import from recipes/ and never import private _glm_pool_kernels symbols.
    root = Path(__file__).resolve().parents[2]
    for rel in (
        "hyperflare_recipes/components/exl3.py",
        "hyperflare_recipes/components/embedding.py",
        "hyperflare_recipes/components/linear.py",
        "hyperflare_recipes/components/vocabulary.py",
        "hyperflare_recipes/components/fp8_indexer.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("hyperflare_recipes.recipes"), (
                        f"reverse import {alias.name!r} in {rel}"
                    )
                    assert "_glm_pool_kernels" not in alias.name, (
                        f"private b12x import {alias.name!r} in {rel}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("hyperflare_recipes.recipes"), (
                    f"reverse import from {module!r} in {rel}"
                )
                assert "_glm_pool_kernels" not in module, f"private b12x import from {module!r} in {rel}"
                for alias in node.names:
                    assert alias.name != "_glm_pool_kernels", f"private b12x import {alias.name!r} in {rel}"


def test_load_exl3_routed_experts_rejects_empty_ids_and_validates_all_sentinels():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader

    raw = _sample_hf_nemochonk_config()
    raw["text_config"]["moe_num_experts"] = 2
    raw["text_config"]["moe_num_experts_per_tok"] = 1
    raw["text_config"]["moe_expert_latent_dim"] = 16
    raw["text_config"]["moe_expert_hidden_dim"] = 32
    cfg = Mistral5Config.from_hf_dict(raw)

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(rank=0, world_size=1)
    loader.device = torch.device("cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._display = None

    def _make_sources(bad_expert1: bool) -> dict[str, torch.Tensor]:
        src: dict[str, torch.Tensor] = {}
        good_mul1 = torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64).to(torch.int32)
        bad_mul1 = torch.tensor(0x12345678, dtype=torch.int32)
        for e in (0, 1):
            p = f"layer.experts.{e}"
            src[f"{p}.w1.trellis"] = torch.zeros((1, 2, 32), dtype=torch.int16)
            src[f"{p}.w1.suh"] = torch.ones((16,), dtype=torch.float16)
            src[f"{p}.w1.svh"] = torch.ones((32,), dtype=torch.float16)
            src[f"{p}.w1.mul1"] = bad_mul1 if (bad_expert1 and e == 1) else good_mul1
            src[f"{p}.w2.trellis"] = torch.zeros((2, 1, 32), dtype=torch.int16)
            src[f"{p}.w2.suh"] = torch.ones((32,), dtype=torch.float16)
            src[f"{p}.w2.svh"] = torch.ones((16,), dtype=torch.float16)
            src[f"{p}.w2.mul1"] = good_mul1
        return src

    def _fake_copy(dst, src, *, numeric=True):
        del numeric
        dst.copy_(src)

    loader._copy = _fake_copy
    loader._sources = _make_sources(bad_expert1=False)
    with pytest.raises(ValueError, match="at least one expert id"):
        loader.load_exl3_routed_experts("layer", expert_ids=(), temporary=True)

    loaded = loader.load_exl3_routed_experts("layer", expert_ids=(0, 1), temporary=True)
    assert loaded.num_experts == 2 and loaded.w1_bits == 2 and loaded.w2_bits == 2

    loader._sources = _make_sources(bad_expert1=True)
    with pytest.raises(ValueError, match="layer.experts.1.w1.mul1: expected EXL3 MUL1 sentinel"):
        loader.load_exl3_routed_experts("layer", expert_ids=(0, 1), temporary=True)


def test_prepared_exl3_routed_experts_deferred_allocation_staleness_and_validation(monkeypatch):
    import sys

    class _FakeSession:
        pass

    import hyperflare_recipes.components.exl3 as exl3_mod

    finalizers: list = []
    monkeypatch.setattr(exl3_mod, "register_finalizer", lambda _sess, cb: finalizers.append(cb))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=82, shared_memory_per_block_optin=101_376, major=8),
    )

    small_m_runs: list[int] = []
    fake_small_m = SimpleNamespace(
        choose_moe_small_m_schedule=lambda **_kw: (2, 2, 1),
        compile_moe_small_m_w1_bridge=lambda *_a, **_kw: "w1_compiled",
        compile_moe_small_m_w2_reduce=lambda *_a, **_kw: "w2_compiled",
        get_moe_small_m_counters=lambda dev, _scratch, min_slots: torch.zeros(
            (max(1024, int(min_slots)),), dtype=torch.int32, device=dev
        ),
        run_moe_small_m=lambda **kw: (small_m_runs.append(int(kw["hidden"].shape[0])), kw["output"])[1],
    )
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.exl3_small_m_moe", fake_small_m)

    compile_calls: list[int] = []
    warm_calls: list[str] = []
    fake_kernel = SimpleNamespace(
        blocks_per_sm=2,
        tile_n=64,
        compiled=lambda *args: warm_calls.append("gemm"),
    )
    fake_gemm_launch = SimpleNamespace(
        _compile_w4a16_gemm_launch=lambda **kw: (
            compile_calls.append(int(kw["size_m"])),
            SimpleNamespace(kernel=fake_kernel, c_tmp=kw["c_tmp"]),
        )[1]
    )
    fake_exec = SimpleNamespace(
        pack_topk_routes_by_expert=lambda *_a, **_kw: warm_calls.append("pack")
    )
    fake_had = SimpleNamespace(
        had_r_128_expert_pre=lambda *_a, **_kw: warm_calls.append("pre"),
        had_r_128_expert_clamped_relu2_bridge=lambda *_a, **_kw: warm_calls.append("bridge"),
        had_r_128_expert_post_reduce=lambda *_a, **_kw: warm_calls.append("post"),
    )
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.w4a16.kernel.gemm_launch", fake_gemm_launch)
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.w4a16.kernel.execution", fake_exec)
    monkeypatch.setitem(sys.modules, "b12x._lib.hadamard", fake_had)
    fake_cute = SimpleNamespace(AddressSpace=SimpleNamespace(gmem="gmem"))
    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(Float16="f16", cute=fake_cute))
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "b12x._lib.utils.device", SimpleNamespace(current_cuda_stream=lambda: 0))
    monkeypatch.setitem(sys.modules, "b12x._lib.utils.pointers", SimpleNamespace(make_ptr=lambda *_a, **_kw: 0))

    session = _FakeSession()
    ws = object()
    weights = EXL3RoutedExpertsWeight(
        w1_trellis=torch.zeros((4, 8, 8, 32), dtype=torch.int16),
        w1_suh=torch.ones((4, 128), dtype=torch.float16),
        w1_svh=torch.ones((4, 128), dtype=torch.float16),
        w2_trellis=torch.zeros((4, 8, 8, 32), dtype=torch.int16),
        w2_suh=torch.ones((4, 128), dtype=torch.float16),
        w2_svh=torch.ones((4, 128), dtype=torch.float16),
        w1_bits=2,
        w2_bits=2,
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
    )

    # Ascending batch capacities across both small-M (1, 4) and W4A16 (16) must NOT allocate
    # pool tensors or compile W4A16 kernels inside __init__.
    ops: list[PreparedEXL3RoutedExperts] = []
    for tokens in (1, 4, 16):
        h = torch.zeros((tokens, 128), dtype=torch.bfloat16)
        ids = torch.zeros((tokens, 2), dtype=torch.int32)
        wts = torch.ones((tokens, 2), dtype=torch.float32)
        out = torch.zeros((tokens, 128), dtype=torch.bfloat16)
        op = PreparedEXL3RoutedExperts(h, weights, ids, wts, out, session=session, name=f"moe_{tokens}", workspace=ws)
        ops.append(op)
        assert op._pool.c_tmp is None
        assert op._pool.pre_in is None
        assert op._pool.w2_in is None
    assert compile_calls == []
    assert warm_calls == []

    # Finalizers allocate the shared pool once at the max watermark (tokens=16 -> tk=32) and prepare W4A16 once.
    for cb in finalizers:
        cb()
    pool = ops[0]._pool
    assert pool.c_tmp is not None and pool.pre_in is not None and pool.pre_in.numel() == 32 * 128
    assert compile_calls == [32, 32]
    assert warm_calls == ["pack", "pre", "bridge", "post"]

    # Small-M call validates runtime shapes/dtypes and succeeds on valid inputs.
    sm_op = ops[1]
    assert sm_op._use_small_m is True
    assert sm_op._views_stale() is False
    res_sm = sm_op()
    assert res_sm is sm_op.output and small_m_runs == [4]
    with pytest.raises(ValueError, match="expects torch.bfloat16 \\(4, 128\\) hidden"):
        sm_op(hidden=torch.zeros((5, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="expects torch.int32 \\(4, 2\\) topk_ids"):
        sm_op(topk_ids=torch.zeros((4, 3), dtype=torch.int32))
    with pytest.raises(ValueError, match="expects torch.float32 \\(4, 2\\) topk_weights"):
        sm_op(topk_weights=torch.ones((4, 2), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="expects torch.bfloat16 \\(4, 128\\) output"):
        sm_op(output=torch.zeros((4, 128), dtype=torch.float16))

    # W4A16 staleness check must catch reallocations of non-pre_in buffers (e.g. w1_out, packed_route_indices, expert_counts).
    w4_op = ops[2]
    assert w4_op._use_small_m is False
    assert w4_op._views_stale() is False
    for attr in ("w1_out", "w2_in", "packed_route_indices", "block_expert_ids", "expert_counts", "expert_offsets", "ones_w"):
        orig = getattr(pool, attr)
        setattr(pool, attr, torch.empty_like(orig))
        assert w4_op._views_stale() is True, f"missed stale view for pool.{attr}"
        w4_op._finalize()
        assert w4_op._views_stale() is False

    # W4A16 call validates runtime inputs and runs cleanly.
    res_w4 = w4_op()
    assert res_w4 is w4_op.output
    with pytest.raises(ValueError, match="expects torch.bfloat16 \\(16, 128\\) hidden"):
        w4_op(hidden=torch.zeros((17, 128), dtype=torch.bfloat16))
    release_exl3_session_state(session)


def test_exl3_weight_loader_direct_caller_fail_closed_guards():
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader, Mistral5Weights

    cfg = Mistral5Config.from_hf_dict(_sample_hf_nemochonk_config())
    manifest = SimpleNamespace(config=cfg)

    with pytest.raises(ValueError, match="draft_head_quantization is not supported for Mistral 5 EXL3"):
        Mistral5Weights.load(manifest, "cpu", draft_head_quantization="nvfp4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gdp_quantization is not supported for Mistral 5 EXL3"):
        Mistral5Weights.load(manifest, "cpu", gdp_quantization="mxfp8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tiered_packer is not supported for Mistral 5 EXL3"):
        Mistral5Weights.load(manifest, "cpu", tiered_packer=object())  # type: ignore[arg-type]

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    with pytest.raises(ValueError, match="gdp_quantization is not supported for Mistral 5 EXL3"):
        loader.load_block(0, gdp_quantization="mxfp8")
    with pytest.raises(ValueError, match="tiered_packer is not supported for Mistral 5 EXL3"):
        loader.load_block(0, tiered_packer=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tiered_packer is not supported for Mistral 5 EXL3"):
        loader.load_mtp(0, tiered_packer=object())  # type: ignore[arg-type]

    assert cfg.mtp is not None
    loader.config = replace(cfg, mtp=replace(cfg.mtp, is_moe=False))
    with pytest.raises(ValueError, match="EXL3 MTP loader requires mtp.is_moe=True"):
        loader.load_mtp(0)


def test_exl3_validate_shard_enforces_128_alignment():
    from hyperflare_recipes.components.parallel import TensorParallelShard

    cfg = Mistral5Config.from_hf_dict(_sample_hf_nemochonk_config())
    for tp in (1, 2, 4):
        cfg.validate_shard(TensorParallelShard(rank=0, world_size=tp))

    # NemoChonk Nano has gdp.output_dim = 24 * 64 = 1536; 1536 / 8 = 192 is not 128-aligned.
    with pytest.raises(ValueError, match="128-aligned shards across TP=8"):
        cfg.validate_shard(TensorParallelShard(rank=0, world_size=8))


def test_exl3_tp2_tp4_weight_sharding_exact_partition():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.weights import (
        GDPWeights,
        LatentMoEWeights,
        Mistral5WeightLoader,
        SparseMQAWeights,
        UngatedMLPWeights,
    )

    raw = _sample_hf_nemochonk_config()
    text = raw["text_config"]
    text.update(
        {
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "gdp_n_qk_heads": 8,
            "gdp_n_v_heads": 8,
            "gdp_qk_head_dim": 64,
            "gdp_v_head_dim": 64,
            "gdp_num_householder": 2,
            "gdp_conv_kernel_size": 4,
            "moe_num_experts": 2,
            "moe_num_experts_per_tok": 1,
            "moe_expert_latent_dim": 128,
            "moe_expert_hidden_dim": 512,
            "moe_num_shared_experts": 1,
            "dsa_n_heads": 2,
            "dsa_head_dim": 64,
            "mtp_dsa_n_heads": 2,
            "mtp_dsa_head_dim": 64,
            "hybrid_layer_pattern": "M-*E",
            "num_hidden_layers": 4,
        }
    )
    raw["hidden_size"] = 256
    raw["vocab_size"] = 512
    raw["num_hidden_layers"] = 4
    cfg = Mistral5Config.from_hf_dict(raw)

    mul1 = torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64).to(torch.int32)
    sources: dict[str, torch.Tensor] = {}
    rng = torch.Generator().manual_seed(2026)

    def _add_exl3(prefix: str, in_dim: int, out_dim: int, bits: int = 2) -> None:
        tile_w = 16 * bits
        sources[f"{prefix}.trellis"] = torch.randint(
            -32768, 32767, (in_dim // 16, out_dim // 16, tile_w), dtype=torch.int16, generator=rng
        )
        sources[f"{prefix}.suh"] = torch.randn((in_dim,), generator=rng).to(torch.float16)
        sources[f"{prefix}.svh"] = torch.randn((out_dim,), generator=rng).to(torch.float16)
        sources[f"{prefix}.mul1"] = mul1

    def _add_wide_res(prefix: str, branch: str) -> None:
        conn = f"{prefix}.{branch}_connection"
        sources[f"{conn}.reader.read_logit"] = torch.randn((3,), generator=rng)
        sources[f"{conn}.writer.write_logit"] = torch.randn((3,), generator=rng)
        sources[f"{conn}.writer.retention_logit"] = torch.randn((3,), generator=rng)

    def _add_sparse_mqa(prefix: str) -> None:
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        _add_exl3(f"{prefix}.q_proj", cfg.dim, q_dim)
        _add_exl3(f"{prefix}.k_proj", cfg.dim, kv_dim)
        _add_exl3(f"{prefix}.v_proj", cfg.dim, kv_dim)
        _add_exl3(f"{prefix}.o_proj", q_dim, cfg.dim)
        sources[f"{prefix}.indexer_q_input_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
        sources[f"{prefix}.indexer_q_input_norm.bias"] = torch.zeros((cfg.dim,), dtype=torch.bfloat16)
        sources[f"{prefix}.indexer_k_norm.weight"] = torch.ones((cfg.dsa.head_dim,), dtype=torch.bfloat16)
        sources[f"{prefix}.indexer_k_norm.bias"] = torch.zeros((cfg.dsa.head_dim,), dtype=torch.bfloat16)
        sources[f"{prefix}.indexer_wq_b.weight"] = torch.randn(
            (cfg.dsa.n_heads * cfg.dsa.head_dim, cfg.dim), generator=rng
        ).to(torch.bfloat16)
        sources[f"{prefix}.indexer_wk.weight"] = torch.randn((cfg.dsa.head_dim, cfg.dim), generator=rng).to(
            torch.bfloat16
        )
        sources[f"{prefix}.indexer_weights_proj.weight"] = torch.randn(
            (cfg.dsa.n_heads, cfg.dim), generator=rng
        ).to(torch.bfloat16)

    def _add_latent_moe(prefix: str, *, with_wide: bool) -> None:
        if with_wide:
            sources[f"{prefix}.shortcut_moe_reader.read_logit"] = torch.randn((3,), generator=rng)
        sources[f"{prefix}.shortcut_moe_pre_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
        sources[f"{prefix}.gate.weight"] = torch.randn((cfg.moe.num_experts, cfg.dim), generator=rng).to(
            torch.bfloat16
        )
        sources[f"{prefix}.router_biases"] = torch.zeros((cfg.moe.num_experts,), dtype=torch.float32)
        _add_exl3(f"{prefix}.routed_expert_down_proj", cfg.dim, cfg.moe.expert_latent_dim)
        sources[f"{prefix}.routed_expert_norm.weight"] = torch.ones(
            (cfg.moe.expert_latent_dim,), dtype=torch.bfloat16
        )
        _add_exl3(f"{prefix}.routed_expert_up_proj", cfg.moe.expert_latent_dim, cfg.dim)
        _add_exl3(f"{prefix}.shared_w1", cfg.dim, cfg.moe.shared_intermediate_dim)
        _add_exl3(f"{prefix}.shared_w2", cfg.moe.shared_intermediate_dim, cfg.dim)
        for e in range(cfg.moe.num_experts):
            _add_exl3(f"{prefix}.experts.{e}.w1", cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim)
            _add_exl3(f"{prefix}.experts.{e}.w2", cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim)

    _add_exl3("lm_head", cfg.dim, cfg.vocab_size, bits=4)

    # Layer 0: GDP + dense FFN
    b0 = "model.language_model.layers.0"
    sources[f"{b0}.attention_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_wide_res(b0, "attention")
    _add_exl3(f"{b0}.mixer.q_proj", cfg.dim, cfg.gdp.q_dim)
    _add_exl3(f"{b0}.mixer.k_proj", cfg.dim, cfg.gdp.k_dim)
    _add_exl3(f"{b0}.mixer.v_proj", cfg.dim, cfg.gdp.v_dim)
    _add_exl3(f"{b0}.mixer.o_gate_proj", cfg.dim, cfg.gdp.output_dim)
    _add_exl3(f"{b0}.mixer.o_proj", cfg.gdp.output_dim, cfg.dim)
    sources[f"{b0}.mixer.decay_proj.weight"] = torch.randn((cfg.gdp.decay_dim, cfg.dim), generator=rng).to(
        torch.float16
    )
    sources[f"{b0}.mixer.beta_proj.weight"] = torch.randn((cfg.gdp.beta_dim, cfg.dim), generator=rng).to(
        torch.float16
    )
    sources[f"{b0}.mixer.conv1d.weight"] = torch.randn(
        (cfg.gdp.conv_dim, 1, cfg.gdp.conv_kernel_size), generator=rng
    ).to(torch.float16)
    sources[f"{b0}.mixer.A_log"] = torch.randn((cfg.gdp.n_v_heads,), generator=rng)
    sources[f"{b0}.mixer.dt_bias"] = torch.randn((cfg.gdp.n_v_heads,), generator=rng)
    sources[f"{b0}.mixer.o_norm.weight"] = torch.randn((cfg.gdp.output_dim,), generator=rng).to(torch.bfloat16)
    sources[f"{b0}.ffn_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_wide_res(b0, "ffn")
    _add_exl3(f"{b0}.ffn.w1", cfg.dim, cfg.hidden_dim)
    _add_exl3(f"{b0}.ffn.w2", cfg.hidden_dim, cfg.dim)

    # Layer 1: Sparse MQA + Shortcut Latent MoE
    b1 = "model.language_model.layers.1"
    sources[f"{b1}.attention_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_wide_res(b1, "attention")
    _add_sparse_mqa(f"{b1}.mixer")
    sources[f"{b1}.ffn_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_wide_res(b1, "ffn")
    _add_latent_moe(f"{b1}.ffn", with_wide=True)

    # MTP layer 0
    sources["mtp.pre_fc_norm_embedding.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    sources["mtp.pre_fc_norm_hidden.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_exl3("mtp.fc", 2 * cfg.dim, cfg.dim)
    sources["mtp.norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    sources["mtp.layers.0.attention_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_sparse_mqa("mtp.layers.0.mixer")
    sources["mtp.layers.0.ffn_norm.weight"] = torch.ones((cfg.dim,), dtype=torch.bfloat16)
    _add_latent_moe("mtp.layers.0.ffn", with_wide=False)

    def _make_loader(rank: int, world: int) -> Mistral5WeightLoader:
        shard = TensorParallelShard(rank=rank, world_size=world)
        cfg.validate_shard(shard)
        loader = object.__new__(Mistral5WeightLoader)
        loader.config = cfg
        loader.shard = shard
        loader.device = torch.device("cpu")
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._display = None
        loader._overlay_keys = set()
        loader._overlay_storage_ptrs = set()
        loader._overlay_copied_bytes = 0
        loader._sources = sources

        def _fake_copy(dst, src, *, numeric=True):
            del numeric
            dst.copy_(src)

        loader._copy = _fake_copy
        return loader

    # Non-128-aligned EXL3 linear slice must fail closed.
    loader_tp1 = _make_loader(0, 1)
    with pytest.raises(ValueError, match="aligned, nonempty"):
        loader_tp1.load_exl3_linear("lm_head", rows=(0, 64), temporary=True)
    with pytest.raises(ValueError, match="aligned, nonempty"):
        loader_tp1.load_exl3_linear("mtp.fc", columns=(0, 64), temporary=True)

    full_lm = loader_tp1.load_lm_head(temporary=True)
    full_b0 = loader_tp1.load_block(0, temporary=True)
    full_b1 = loader_tp1.load_block(1, temporary=True)
    full_mtp = loader_tp1.load_mtp(0, temporary=True)
    assert isinstance(full_b0.mixer, GDPWeights) and isinstance(full_b0.ffn, UngatedMLPWeights)
    assert isinstance(full_b1.mixer, SparseMQAWeights) and isinstance(full_b1.ffn, LatentMoEWeights)

    for world in (2, 4):
        loaders = [_make_loader(r, world) for r in range(world)]
        sh_lm = [ld.load_lm_head(temporary=True) for ld in loaders]
        assert all(w.out_features == cfg.vocab_size // world and w.in_features == cfg.dim for w in sh_lm)
        assert torch.equal(torch.cat([w.trellis for w in sh_lm], dim=1), full_lm.trellis)
        assert torch.equal(torch.cat([w.svh for w in sh_lm], dim=0), full_lm.svh)
        assert all(torch.equal(w.suh, full_lm.suh) for w in sh_lm)

        # Block 0: GDP + dense FFN
        sh_b0 = [ld.load_block(0, temporary=True) for ld in loaders]
        mixers0 = [b.mixer for b in sh_b0]
        assert all(isinstance(m, GDPWeights) for m in mixers0)
        assert all(m.local_heads == cfg.gdp.n_v_heads // world for m in mixers0)
        for part_idx in range(4):
            assert torch.equal(
                torch.cat([m.wqkv_gate.parts[part_idx].trellis for m in mixers0], dim=1),
                full_b0.mixer.wqkv_gate.parts[part_idx].trellis,
            )
            assert torch.equal(
                torch.cat([m.wqkv_gate.parts[part_idx].svh for m in mixers0], dim=0),
                full_b0.mixer.wqkv_gate.parts[part_idx].svh,
            )
        assert torch.equal(torch.cat([m.wo.trellis for m in mixers0], dim=0), full_b0.mixer.wo.trellis)
        assert torch.equal(torch.cat([m.wo.suh for m in mixers0], dim=0), full_b0.mixer.wo.suh)
        assert torch.equal(torch.cat([m.A_log for m in mixers0], dim=0), full_b0.mixer.A_log)
        assert torch.equal(torch.cat([m.dt_bias for m in mixers0], dim=0), full_b0.mixer.dt_bias)
        assert torch.equal(torch.cat([m.o_norm for m in mixers0], dim=0), full_b0.mixer.o_norm)
        # Reconstruct concatenated [q | k | v] conv1d across ranks.
        q_loc = cfg.gdp.q_dim // world
        k_loc = cfg.gdp.k_dim // world
        conv_q = torch.cat([m.conv1d[:q_loc] for m in mixers0], dim=0)
        conv_k = torch.cat([m.conv1d[q_loc : q_loc + k_loc] for m in mixers0], dim=0)
        conv_v = torch.cat([m.conv1d[q_loc + k_loc :] for m in mixers0], dim=0)
        assert torch.equal(torch.cat((conv_q, conv_k, conv_v), dim=0), full_b0.mixer.conv1d)
        # Reconstruct [decay | beta] across ranks.
        h_loc = cfg.gdp.n_v_heads // world
        dec_cat = torch.cat([m.w_decay_beta[:h_loc] for m in mixers0], dim=0)
        beta_cat = torch.cat([m.w_decay_beta[h_loc:] for m in mixers0], dim=0)
        assert torch.equal(torch.cat((dec_cat, beta_cat), dim=0), full_b0.mixer.w_decay_beta)

        ffns0 = [b.ffn for b in sh_b0]
        assert torch.equal(torch.cat([f.w1.trellis for f in ffns0], dim=1), full_b0.ffn.w1.trellis)
        assert torch.equal(torch.cat([f.w2.trellis for f in ffns0], dim=0), full_b0.ffn.w2.trellis)

        # Block 1: Sparse MQA + Latent MoE
        sh_b1 = [ld.load_block(1, temporary=True) for ld in loaders]
        mixers1 = [b.mixer for b in sh_b1]
        assert all(isinstance(m, SparseMQAWeights) and m.local_q_heads == cfg.n_heads // world for m in mixers1)
        assert torch.equal(
            torch.cat([m.qkv_proj.parts[0].trellis for m in mixers1], dim=1),
            full_b1.mixer.qkv_proj.parts[0].trellis,
        )
        assert all(torch.equal(m.qkv_proj.parts[1].trellis, full_b1.mixer.qkv_proj.parts[1].trellis) for m in mixers1)
        assert all(torch.equal(m.qkv_proj.parts[2].trellis, full_b1.mixer.qkv_proj.parts[2].trellis) for m in mixers1)
        assert torch.equal(torch.cat([m.wo.trellis for m in mixers1], dim=0), full_b1.mixer.wo.trellis)

        moes1 = [b.ffn for b in sh_b1]
        assert all(m.experts.intermediate_size == cfg.moe.expert_hidden_dim // world for m in moes1)
        assert torch.equal(
            torch.cat([m.experts.w1_trellis for m in moes1], dim=2), full_b1.ffn.experts.w1_trellis
        )
        assert torch.equal(torch.cat([m.experts.w1_svh for m in moes1], dim=1), full_b1.ffn.experts.w1_svh)
        assert torch.equal(
            torch.cat([m.experts.w2_trellis for m in moes1], dim=1), full_b1.ffn.experts.w2_trellis
        )
        assert torch.equal(torch.cat([m.experts.w2_suh for m in moes1], dim=1), full_b1.ffn.experts.w2_suh)
        assert torch.equal(
            torch.cat([m.shared_experts.w1.trellis for m in moes1], dim=1),
            full_b1.ffn.shared_experts.w1.trellis,
        )
        assert torch.equal(
            torch.cat([m.shared_experts.w2.trellis for m in moes1], dim=0),
            full_b1.ffn.shared_experts.w2.trellis,
        )

        # MTP: mtp.fc column-sharded, attention & MoE sharded identically
        sh_mtp = [ld.load_mtp(0, temporary=True) for ld in loaders]
        assert all(m.linear.in_features == (2 * cfg.dim) // world and m.linear.out_features == cfg.dim for m in sh_mtp)
        assert torch.equal(torch.cat([m.linear.trellis for m in sh_mtp], dim=0), full_mtp.linear.trellis)
        assert torch.equal(torch.cat([m.linear.suh for m in sh_mtp], dim=0), full_mtp.linear.suh)
        assert all(torch.equal(m.linear.svh, full_mtp.linear.svh) for m in sh_mtp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_exl3_tp2_tp4_cuda_numerical_parity():
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.exl3 import (
        PreparedEXL3RoutedExperts,
        TrellisProjection,
        release_exl3_session_state,
    )
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader

    device = torch.device("cuda", 0)
    raw = _sample_hf_nemochonk_config()
    text = raw["text_config"]
    text.update(
        {
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 512,
            "moe_num_experts": 2,
            "moe_num_experts_per_tok": 2,
            "moe_expert_latent_dim": 128,
            "moe_expert_hidden_dim": 512,
            "moe_num_shared_experts": 1,
        }
    )
    cfg = Mistral5Config.from_hf_dict(raw)

    rng = torch.Generator(device="cpu").manual_seed(4242)
    mul1 = torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64).to(torch.int32)
    sources: dict[str, torch.Tensor] = {}

    def _add_exl3(prefix: str, in_dim: int, out_dim: int, bits: int = 2) -> None:
        sources[f"{prefix}.trellis"] = torch.randint(
            -32768, 32767, (in_dim // 16, out_dim // 16, 16 * bits), dtype=torch.int16, generator=rng
        )
        # Keep suh/svh bounded near +/- 0.125 so random trellis products stay well inside FP16 range.
        sources[f"{prefix}.suh"] = (
            torch.randint(0, 2, (in_dim,), generator=rng).float() * 2.0 - 1.0
        ).to(torch.float16) * 0.25
        sources[f"{prefix}.svh"] = (
            torch.randint(0, 2, (out_dim,), generator=rng).float() * 2.0 - 1.0
        ).to(torch.float16) * 0.25
        sources[f"{prefix}.mul1"] = mul1

    _add_exl3("col_proj", 256, 512, bits=4)
    _add_exl3("row_proj", 512, 256, bits=2)
    for e in range(2):
        _add_exl3(f"moe.experts.{e}.w1", 128, 512, bits=2)
        _add_exl3(f"moe.experts.{e}.w2", 512, 128, bits=2)

    def _make_loader(rank: int, world: int) -> Mistral5WeightLoader:
        loader = object.__new__(Mistral5WeightLoader)
        loader.config = cfg
        loader.shard = TensorParallelShard(rank=rank, world_size=world)
        loader.device = device
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._display = None
        loader._overlay_keys = set()
        loader._overlay_storage_ptrs = set()
        loader._overlay_copied_bytes = 0
        loader._sources = sources

        def _copy_to_gpu(dst, src, *, numeric=True):
            del numeric
            dst.copy_(src.to(device))

        loader._copy = _copy_to_gpu
        return loader

    def _run_linear(weight, x_in: torch.Tensor) -> torch.Tensor:
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            try:
                x_buf = x_in.clone()
                out_buf = torch.empty((x_in.shape[0], weight.out_features), dtype=torch.bfloat16, device=device)
                proj = TrellisProjection(x_buf, weight, out_buf, session=session, name="proj")
                x_buf.copy_(x_in)
                res = proj(x_buf).clone()
                torch.cuda.synchronize(device)
                return res
            finally:
                release_exl3_session_state(session)

    def _run_moe(weight, x_in: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            try:
                x_buf = x_in.clone()
                ids_buf = topk_ids.clone()
                w_buf = topk_w.clone()
                out_buf = torch.empty((x_in.shape[0], weight.hidden_size), dtype=torch.bfloat16, device=device)
                op = PreparedEXL3RoutedExperts(
                    x_buf, weight, ids_buf, w_buf, out_buf, session=session, name="moe"
                )
                x_buf.copy_(x_in)
                ids_buf.copy_(topk_ids)
                w_buf.copy_(topk_w)
                res = op().clone()
                torch.cuda.synchronize(device)
                return res
            finally:
                release_exl3_session_state(session)

    ld1 = _make_loader(0, 1)
    w_col_full = ld1.load_exl3_linear("col_proj", temporary=True)
    w_row_full = ld1.load_exl3_linear("row_proj", temporary=True)
    w_moe_full = ld1.load_exl3_routed_experts("moe", expert_ids=(0, 1), temporary=True)

    for tokens in (1, 16):
        x256 = torch.randn((tokens, 256), generator=rng).to(device=device, dtype=torch.bfloat16) * 0.5
        x512 = torch.randn((tokens, 512), generator=rng).to(device=device, dtype=torch.bfloat16) * 0.5
        x128 = torch.randn((tokens, 128), generator=rng).to(device=device, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.tensor([[0, 1]] * tokens, dtype=torch.int32, device=device)
        topk_w = torch.tensor([[0.6, 0.4]] * tokens, dtype=torch.float32, device=device)

        ref_col = _run_linear(w_col_full, x256)
        ref_row = _run_linear(w_row_full, x512)
        ref_moe = _run_moe(w_moe_full, x128, topk_ids, topk_w)

        for world in (2, 4):
            loaders = [_make_loader(r, world) for r in range(world)]
            step = 512 // world

            # Column-parallel: output shards concatenate to full TP=1 output.
            col_parts = [
                _run_linear(
                    ld.load_exl3_linear("col_proj", rows=(r * step, (r + 1) * step), temporary=True),
                    x256,
                )
                for r, ld in enumerate(loaders)
            ]
            got_col = torch.cat(col_parts, dim=1)
            torch.testing.assert_close(got_col.float(), ref_col.float(), atol=2e-2, rtol=2e-2)

            # Row-parallel: partial outputs sum (all-reduce) to full TP=1 output.
            row_parts = [
                _run_linear(
                    ld.load_exl3_linear("row_proj", columns=(r * step, (r + 1) * step), temporary=True),
                    x512[:, r * step : (r + 1) * step].contiguous(),
                ).float()
                for r, ld in enumerate(loaders)
            ]
            got_row = sum(row_parts)
            torch.testing.assert_close(got_row, ref_row.float(), atol=5e-2, rtol=2e-2)

            # Routed EXL3 MoE: sharded intermediate_size sums (all-reduce) to full TP=1 output.
            moe_parts = [
                _run_moe(
                    ld.load_exl3_routed_experts("moe", expert_ids=(0, 1), temporary=True),
                    x128,
                    topk_ids,
                    topk_w,
                ).float()
                for ld in loaders
            ]
            got_moe = sum(moe_parts)
            torch.testing.assert_close(got_moe, ref_moe.float(), atol=5e-2, rtol=2e-2)
