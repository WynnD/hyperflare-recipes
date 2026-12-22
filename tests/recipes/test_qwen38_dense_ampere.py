# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ampere (SM80/SM86) admission, guards, and layer smoke tests for qwen38_dense."""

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

from hyperflare_recipes.parameters import NativeDenseActivationsParameters
from hyperflare_recipes.recipes.qwen38_dense.decoder import (
    _attention_query_dtype,
    _uses_fused_swiglu,
)
from hyperflare_recipes.recipes.qwen38_dense.recipe import (
    QWEN35_08B_RECIPE,
    QWEN35_DENSE_RECIPE,
    RECIPE as QWEN38_DENSE_RECIPE,
)
from hyperflare_recipes.recipes.qwen38_dense.vision_state import vision_math_mode


def _gpu(gib: int, capability: tuple[int, int]) -> planning.Gpu:
    total = gib << 30
    return planning.Gpu(0, f"Synthetic SM{capability[0]}{capability[1]}", "GPU-0", total, total, capability)


def _lookup(alias: str):
    for recipe in (QWEN38_DENSE_RECIPE, QWEN35_DENSE_RECIPE, QWEN35_08B_RECIPE):
        for checkpoint in recipe.checkpoints:
            if checkpoint.alias == alias:
                return recipe, checkpoint
    raise KeyError(alias)


def test_qwen_dense_recipes_declare_ampere_preparation_capabilities() -> None:
    expected = (*SUPPORTED_CAPABILITIES, (8, 0), (8, 6))
    for recipe in (QWEN38_DENSE_RECIPE, QWEN35_DENSE_RECIPE, QWEN35_08B_RECIPE):
        assert recipe.preparation_capabilities == expected


@pytest.mark.parametrize("capability", [(8, 0), (8, 6)])
@pytest.mark.parametrize(
    ("alias", "gib", "language_model_only"),
    [
        ("qwen3.5-0.8b", 24, False),
        ("qwen3.5-2b", 24, False),
        ("qwen3.5-4b", 24, False),
        ("qwen3.5-9b", 24, True),
        ("qwen3.8-27b", 80, False),
    ],
)
def test_qwen_dense_planning_admits_ampere_gpus(
    capability: tuple[int, int],
    alias: str,
    gib: int,
    language_model_only: bool,
) -> None:
    recipe, checkpoint = _lookup(alias)
    vision = (
        VisionParameters(language_model_only=True, separable_encoder=True)
        if language_model_only
        else recipe.parameters.vision
    )
    params = replace(recipe.parameters, max_concurrency=4, vision=vision)
    plan = planning.plan(
        recipe,
        checkpoint,
        (_gpu(gib, capability),),
        selected=(0,),
        parameters=params,
        reserve_bytes=0,
    )
    assert plan.world_size == 1
    assert plan.pages > 0


@pytest.mark.parametrize("capability", [(8, 0), (8, 6)])
def test_qwen_dense_rejects_native_dense_activations_on_ampere(
    capability: tuple[int, int],
) -> None:
    recipe, checkpoint = _lookup("qwen3.5-4b")
    params = replace(
        recipe.parameters,
        max_concurrency=4,
        native_dense_activations=NativeDenseActivationsParameters(enabled=True),
    )
    with pytest.raises(UsageError, match="--native-dense-activations"):
        planning.plan(
            recipe,
            checkpoint,
            (_gpu(24, capability),),
            selected=(0,),
            parameters=params,
            reserve_bytes=0,
        )


def test_qwen_dense_allows_native_dense_activations_on_sm120() -> None:
    recipe, checkpoint = _lookup("qwen3.5-4b")
    params = replace(
        recipe.parameters,
        max_concurrency=4,
        native_dense_activations=NativeDenseActivationsParameters(enabled=True),
    )
    plan = planning.plan(
        recipe,
        checkpoint,
        (_gpu(48, (12, 0)),),
        selected=(0,),
        parameters=params,
        reserve_bytes=0,
    )
    assert plan.world_size == 1


@pytest.mark.parametrize(
    ("capability", "expected_fused_swiglu", "expected_query_dtype", "expected_vision_mode"),
    [
        ((8, 0), False, torch.bfloat16, "torch_flash"),
        ((8, 6), False, torch.bfloat16, "torch_flash"),
        ((12, 0), True, torch.float8_e4m3fn, "torch_flash"),
        ((12, 1), True, torch.float8_e4m3fn, "flash"),
    ],
)
def test_qwen_dense_capability_dispatches(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected_fused_swiglu: bool,
    expected_query_dtype: torch.dtype,
    expected_vision_mode: str,
) -> None:
    from b12x.gemm.blockscaled import NVFP4LinearWeight

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
    fake_device = torch.device("cuda", 0)
    fake_weight = object.__new__(NVFP4LinearWeight)
    assert _uses_fused_swiglu(torch.nn.SiLU(), fake_weight, fake_device) is expected_fused_swiglu

    source = SimpleNamespace(shape=(256, 5120), device=fake_device)
    metadata = SimpleNamespace(page_table=SimpleNamespace(shape=(1, 16)))
    assert _attention_query_dtype(source, metadata, "prefill", 256) is expected_query_dtype
    assert vision_math_mode(fake_device) == expected_vision_mode


def test_qwen_dense_core_ops_live_cuda() -> None:
    """Exercise qwen38_dense RMSNorm, GroupedMLP, HeadGate, and vision_math_mode on live CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip("requires SM80+")

    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.head_gate import PreparedHeadGate
    from hyperflare_recipes.recipes.qwen38_dense.decoder import GroupedMLP, RMSNorm

    torch.manual_seed(20261222)
    tokens, hidden, inter = 8, 256, 512
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    norm_out = torch.empty_like(x)
    norm_mod = SimpleNamespace(
        weight=torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.1,
        eps=1e-6,
    )
    gate_up_w = torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
    down_w = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.05
    gate_up_buf = torch.empty((tokens, 2 * inter), dtype=torch.bfloat16, device=device)
    inter_buf = torch.empty((tokens, inter), dtype=torch.bfloat16, device=device)
    mlp_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    gate_vals = torch.randn((tokens, hidden, 1), dtype=torch.bfloat16, device=device) * 0.25
    gate_vals_orig = gate_vals.clone()
    gate_logits = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        rms = RMSNorm(norm_mod, x, norm_out, session=session, name="test.rms")
        mlp = GroupedMLP(
            SimpleNamespace(act_fn=torch.nn.SiLU()),
            norm_out,
            gate_up_w,
            down_w,
            gate_up_buf,
            inter_buf,
            mlp_out,
            session=session,
            name="test.mlp",
            workspace=None,
        )
        head_gate = PreparedHeadGate(
            gate_vals, gate_logits, session=session, name="test.head_gate"
        ).functional(session=session)

        y_norm = rms(x)
        y_mlp = mlp(y_norm)
        y_gate = head_gate(gate_vals_orig.clone(), gate_logits)
        torch.cuda.synchronize()

    ref_norm = (
        x.float()
        * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        * (1.0 + norm_mod.weight.float())
    )
    ref_gu = ref_norm.bfloat16().float() @ gate_up_w.float().T
    g_ref, u_ref = ref_gu.chunk(2, dim=-1)
    ref_mlp = (F.silu(g_ref) * u_ref) @ down_w.float().T
    ref_gate = gate_vals_orig.float() * torch.sigmoid(gate_logits.float()).unsqueeze(-1)

    torch.testing.assert_close(y_norm.float(), ref_norm, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y_mlp.float(), ref_mlp, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(y_gate.float(), ref_gate, rtol=2e-2, atol=2e-2)

    cap = torch.cuda.get_device_capability(device)
    if cap in ((8, 0), (8, 6), (12, 0)):
        assert vision_math_mode(device) == "torch_flash"
