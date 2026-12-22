# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ampere (SM80/SM86) admission, W4A16 lowering, and live CUDA smoke tests for qwen38."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import VisionParameters
from ignition.planning import SUPPORTED_CAPABILITIES

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
)
from hyperflare_recipes.recipes.qwen38.decoder import ModelWeights
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.mtp_weights import MTPWeightLoader
from hyperflare_recipes.recipes.qwen38.ple import _supports_fused_ple_triton
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE as QWEN38_RECIPE,
)
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader


def _gpus(count: int, gib: int, capability: tuple[int, int]) -> tuple[planning.Gpu, ...]:
    total = gib << 30
    return tuple(
        planning.Gpu(i, f"Synthetic SM{capability[0]}{capability[1]}", f"GPU-{i}", total, total, capability)
        for i in range(count)
    )


def test_qwen38_and_qwen4_35b_declare_ampere_preparation_capabilities() -> None:
    expected = (*SUPPORTED_CAPABILITIES, (8, 0), (8, 6))
    assert QWEN38_RECIPE.preparation_capabilities == expected
    assert QWEN4_35B_RECIPE.preparation_capabilities == expected


@pytest.mark.parametrize("capability", [(8, 0), (8, 6)])
@pytest.mark.parametrize(
    ("recipe", "world_size", "gib"),
    [
        (QWEN38_RECIPE, 4, 40),
        (QWEN38_RECIPE, 2, 80),
        (QWEN4_35B_RECIPE, 2, 24),
        (QWEN4_35B_RECIPE, 4, 24),
    ],
)
def test_qwen38_planning_admits_ampere_tp_topologies(
    capability: tuple[int, int],
    recipe,
    world_size: int,
    gib: int,
) -> None:
    checkpoint = recipe.checkpoints[0]
    params = replace(
        recipe.parameters,
        max_concurrency=4,
        vision=VisionParameters(language_model_only=True, separable_encoder=True),
    )
    gpus = _gpus(world_size, gib, capability)
    plan = planning.plan(
        recipe,
        checkpoint,
        gpus,
        selected=tuple(range(world_size)),
        parameters=params,
        reserve_bytes=0,
    )
    assert plan.world_size == world_size
    assert plan.pages > 0


@pytest.mark.parametrize("capability", [(8, 0), (8, 6)])
@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("native_dense_activations", NativeDenseActivationsParameters(enabled=True), "--native-dense-activations"),
        ("force_moe_decode_a16", True, "--force-moe-decode-a16"),
        ("force_dense_a16", True, "--force-dense-a16"),
        ("expert_scale_compression", ExpertScaleCompressionParameters(encoding="csf"), "--expert-scale-compression"),
        ("tiered_moe_offload", replace(QWEN38_RECIPE.parameters.tiered_moe_offload, enabled=True), "--enable-offload"),
    ],
)
def test_qwen38_rejects_sm120_only_options_on_ampere(
    capability: tuple[int, int],
    field: str,
    value,
    match: str,
) -> None:
    checkpoint = QWEN38_RECIPE.checkpoints[0]
    params = replace(
        QWEN38_RECIPE.parameters,
        max_concurrency=4,
        vision=VisionParameters(language_model_only=True, separable_encoder=True),
        **{field: value},
    )
    with pytest.raises(UsageError, match=match):
        planning.plan(
            QWEN38_RECIPE,
            checkpoint,
            _gpus(4, 24, capability),
            selected=(0, 1, 2, 3),
            parameters=params,
            reserve_bytes=0,
        )


@pytest.mark.parametrize(
    ("capability", "fmt", "expected_mode"),
    [
        ((8, 0), "nvfp4", "a16"),
        ((8, 6), "nvfp4", "a16"),
        ((8, 6), "nvfp4_csf", "a16"),
        ((8, 6), "mxfp4", "a16"),
        ((12, 0), "nvfp4", "a4"),
        ((12, 0), "nvfp4_csf", "a4"),
    ],
)
def test_qwen38_load_experts_lowers_to_w4a16_on_ampere(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    fmt: str,
    expected_mode: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
    monkeypatch.setattr(
        "ignition.preparation.quantization.expert_format",
        lambda _q, _p: (fmt, "a4"),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38.weights._expert_scale_vectors",
        lambda *_a, **_kw: (torch.ones(1), torch.ones(1), torch.ones(1), torch.ones(1)),
    )

    captured: dict[str, object] = {}
    loader = object.__new__(QwenWeightLoader)
    loader.device = torch.device("cuda", 0)
    loader.geometry = QWEN38_GEOMETRY
    loader.shard = TensorParallelShard(0, 4)
    loader.quantization = {}
    loader._sources = {}
    loader.force_moe_decode_a16 = False
    loader.moe_prefill_activation = None
    loader.expert_scale_compression = None
    loader._require_open = lambda: None
    loader.load_fp4_experts = lambda *args, **kwargs: captured.update(kwargs) or "fp4_prepared"
    loader.load_nvfp4_experts = lambda *args, **kwargs: captured.update(kwargs) or "csf_prepared"

    result = loader.load_experts(0, expert_ids=(0,))
    assert result == ("csf_prepared" if fmt == "nvfp4_csf" else "fp4_prepared")
    assert captured["activation_mode"] == expected_mode
    assert "a4_prefill" not in captured


@pytest.mark.parametrize(
    ("capability", "expected_mode"),
    [((8, 0), "a16"), ((8, 6), "a16"), ((12, 0), "a4")],
)
def test_qwen38_mtp_load_experts_lowers_to_w4a16_on_ampere(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected_mode: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
    monkeypatch.setattr(
        "ignition.preparation.quantization.expert_format",
        lambda _q, _p: ("nvfp4", "a4"),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38.mtp_weights._expert_scale_vectors",
        lambda *_a, **_kw: (torch.ones(1), torch.ones(1), torch.ones(1), torch.ones(1)),
    )

    captured: dict[str, object] = {}
    loader = object.__new__(MTPWeightLoader)
    loader.device = torch.device("cuda", 0)
    loader.geometry = QWEN38_GEOMETRY
    loader.shard = TensorParallelShard(0, 4)
    loader.quantization = {}
    loader._sources = {}
    loader.expert_quantization = None
    loader._require_open = lambda: None
    loader.load_fp4_experts = lambda *args, **kwargs: captured.update(kwargs) or "mtp_prepared"

    result = loader.load_experts(expert_ids=(0,))
    assert result == "mtp_prepared"
    assert captured["activation_mode"] == expected_mode


def test_qwen38_decoder_capability_gate_admits_ampere_and_rejects_sm75(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = SimpleNamespace(tensors={})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5))
    with pytest.raises(ValueError, match="Ampere"):
        ModelWeights.load(manifest, torch.device("cuda", 0))

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 6))
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.qwen38.decoder.device_memory_info",
        lambda _dev: (0, 0),
    )
    with pytest.raises(MemoryError):
        ModelWeights.load(manifest, torch.device("cuda", 0))


def test_qwen38_ampere_core_ops_live_cuda() -> None:
    """Exercise Qwen3.8 W4A16 NVFP4 MoE, PLE FP8 lookup, and fused-PLE gate on live CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    if cap[0] < 8:
        pytest.skip("requires SM80+")

    if cap in ((8, 0), (8, 6)):
        assert not _supports_fused_ple_triton(
            "prefill", device, 4, allow_fused_triton=True, hidden_size=2560
        )

    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe
    from b12x.sequence import ple_embedding
    from b12x.testing.reference.helpers import make_tp_moe_fp4_binding

    torch.manual_seed(20261222)
    # 1. Qwen3.8 routed NVFP4 experts lowered to W4A16 (matches load_experts on Ampere).
    e_cnt, hidden, inter, tokens, topk = 4, 256, 256, 4, 2
    x = (torch.randn(tokens, hidden, device=device) * 0.25).to(torch.bfloat16)
    w13 = torch.randint(0, 256, (e_cnt, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e_cnt, hidden, inter // 2), dtype=torch.uint8, device=device)
    w13_sf = (torch.rand(e_cnt, 2 * inter, hidden // 16, device=device) * 0.25 + 0.03125).to(
        torch.float8_e4m3fn
    )
    w2_sf = (torch.rand(e_cnt, hidden, inter // 16, device=device) * 0.25 + 0.03125).to(
        torch.float8_e4m3fn
    )
    w13_gs = (torch.rand(e_cnt, device=device) * 0.1 + 0.05).float()
    w2_gs = (torch.rand(e_cnt, device=device) * 0.1 + 0.05).float()

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MODELOPT_NVFP4,
            w13_layout=fused_moe.W13Layout.W13,
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A16,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=e_cnt, hidden_size=hidden, intermediate_size=inter
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=swizzle_block_scale(w13_sf),
            w2_block_scales=swizzle_block_scale(w2_sf),
            w13_global_scales=w13_gs.clone(),
            w2_global_scales=w2_gs.clone(),
        ),
    )
    topk_ids = torch.randint(0, e_cnt, (tokens, topk), dtype=torch.int32, device=device)
    topk_weights = torch.softmax(torch.randn(tokens, topk, device=device), dim=-1)
    out = torch.empty_like(x)
    with make_tp_moe_fp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        quant_mode="w4a16",
    ) as binding:
        moe_out = fused_moe.run(binding=binding).clone()
        torch.cuda.synchronize()
    assert torch.isfinite(moe_out).all()
    assert int(torch.count_nonzero(moe_out).item()) > 0

    # 2. Qwen3.8 PLE FP8 table lookup (uses software E4M3FN decoder on SM80/SM86).
    from b12x.preparation import PreparationSession, PreparedCall

    ple_caps = ple_embedding.Caps(
        device=device,
        max_tokens=8,
        max_seqs=2,
        vocab_size=128,
        eos_token_id=127,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=7,
        embedding_dim=128,
        tp_size=1,
        tp_rank=0,
        table_alignment=8,
        quant_mode="fp8_e4m3_per_tensor",
        table_memory="device",
    )
    geom = ple_embedding.compute_geometry(
        ple_caps,
        prime_sizes=torch.tensor([7, 11, 13, 17], dtype=torch.int64),
        table_offsets=torch.tensor([0, 7, 18, 31], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )
    layout = ple_embedding.storage_layout(ple_caps, geometry=geom)
    weight = (torch.randn(layout.weight_shape, device=device) * 0.5).to(torch.float8_e4m3fn).contiguous()
    weight_scale = torch.tensor([0.25], dtype=torch.bfloat16, device=device)
    tensors = {
        "weight": weight,
        "weight_scale": weight_scale,
        "weight_scale_2": None,
        "token_ids": torch.arange(8, dtype=torch.int64, device=device).add_(5),
        "query_start_loc": torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
        "committed_history": torch.tensor([[127, 127], [3, 9]], dtype=torch.int64, device=device),
        "num_seqs": torch.tensor([2], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([8], dtype=torch.int32, device=device),
        "out": torch.zeros(layout.output_shape, dtype=layout.output_dtype, device=device),
    }
    inv = ple_embedding.invocation_from_tensors(**tensors)
    ple_plan = ple_embedding.plan(ple_caps, geometry=geom, invocation=inv)

    def _prepare_ple(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        binding = state.bind(**tensors, scratch=scratch)
        return PreparedCall(run=lambda: state.run(binding))

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        req = ple_plan.request(name="qwen38-ampere-ple", prepare_call=_prepare_ple)
        with sess.prepare((req,)):
            state = ple_plan.prepared.state
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            ple_binding = state.bind(**tensors, scratch=scratch)
            state.run(ple_binding)
            torch.cuda.synchronize()
    assert torch.isfinite(tensors["out"]).all()
    assert int(torch.count_nonzero(tensors["out"]).item()) > 0
