# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU wiring and contract tests for SM120 b12x PDL fusion wave components."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x.gemm import blockscaled
from b12x.preparation import device as b12x_device
from b12x.preparation.types import DeviceIdentity
from b12x.quantization import mxfp8, nvfp4
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.dense_epilogues import (
    NVFP4_FUSED_ACT_MIN_AUTO_ROWS,
    SWIGLU_QUANT_MIN_AUTO_ROWS,
    PreparedFusedActDown,
    supports_fused_act_mxfp8_down,
    supports_fused_act_nvfp4_down,
)
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.mhc import (
    PreparedMHCCombineNormMXFP8,
    supports_combine_norm_mxfp8,
)
from hyperflare_recipes.components.mlp import PreparedMLP, PreparedUngatedMLP
from hyperflare_recipes.components.moe import (
    PreparedMoeCombineNorm,
    supports_fused_moe_combine_norm,
)
from hyperflare_recipes.components.paged_attention import (
    PreparedFusedRoPENVFP4KVWriter,
    supports_fused_rope_nvfp4_kv_write,
)
from hyperflare_recipes.components.weights import MLPWeights


class _DummySession(RecordedPreparationSession):
    def __init__(self, *, native_dense_activations: bool = False):
        self.native_dense_activations = native_dense_activations
        self.requests = []
        self.finalizers = []

    def declare(self, requests, *, coordinator=None):
        del coordinator
        self.requests.extend(requests)

    def prepare(self, requests):
        self.requests.extend(requests)

    def register_finalizer(self, callback, **_kwargs):
        self.finalizers.append(callback)


def _fake_sm120_device(_device=None):
    return b12x_device.DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=188,
            product_name="RTX PRO 6000",
        ),
    )


def _cpu_nvfp4_weight(
    out_features: int,
    in_features: int,
    *,
    with_act_scale: bool = True,
    global_scale_kind: str = "reciprocal",
) -> blockscaled.NVFP4LinearWeight:
    values = torch.zeros((out_features, in_features // 2), dtype=torch.uint8)
    scale_shape = nvfp4.fused_act_nvfp4_scale_shape(
        out_features, in_features, scale_layout="swizzled_128x4"
    )
    scale_bytes = torch.full(scale_shape, 0x38, dtype=torch.uint8)
    scale_mma = as_grouped_scale_view(
        scale_bytes.reshape(1, -1), out_features, in_features
    )
    global_scale = torch.ones((1,), dtype=torch.float32)
    act_scale = torch.ones((1,), dtype=torch.float32) if with_act_scale else None
    return blockscaled.NVFP4LinearWeight(
        values=values,
        scale_mma=scale_mma,
        global_scale=global_scale,
        global_scale_kind=global_scale_kind,
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=act_scale,
    )


def _cpu_mxfp8_weight(
    out_features: int,
    in_features: int,
) -> blockscaled.MXFP8LinearWeight:
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
        out_features, in_features
    )
    values = torch.zeros(val_shape, dtype=torch.float8_e4m3fn)
    scale_rows = torch.full(row_shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    scale_mma = (
        torch.full(mma_shape, 127, dtype=torch.uint8)
        .view(torch.float8_e8m0fnu)
        .permute(3, 4, 1, 5, 2, 0)
    )
    packed = mxfp8.MXFP8Rows(
        values=values,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
    )
    return blockscaled.MXFP8LinearWeight(
        weight=packed,
        in_features=in_features,
        out_features=out_features,
        padded_in_features=in_features,
    )


def test_support_predicates_geometry_and_mode_gating() -> None:
    assert supports_fused_rope_nvfp4_kv_write(
        num_q_heads=32, num_kv_heads=8, head_dim=128, rope_dim=128, page_size=64
    )
    assert not supports_fused_rope_nvfp4_kv_write(
        num_q_heads=32, num_kv_heads=8, head_dim=512, rope_dim=128, page_size=64
    )
    assert not supports_fused_rope_nvfp4_kv_write(
        num_q_heads=32, num_kv_heads=8, head_dim=128, rope_dim=128, page_size=8
    )

    assert supports_fused_moe_combine_norm(hidden_size=4096, top_k=8, norm_dtype="fp32")
    assert supports_fused_moe_combine_norm(hidden_size=4096, top_k=8, norm_dtype=None)
    assert not supports_fused_moe_combine_norm(hidden_size=4096, top_k=1, norm_dtype="fp32")
    assert not supports_fused_moe_combine_norm(hidden_size=4096, top_k=32, norm_dtype="fp32")
    assert not supports_fused_moe_combine_norm(hidden_size=4096, top_k=8, norm_dtype="bf16")

    assert supports_combine_norm_mxfp8(hidden_size=4096)
    assert not supports_combine_norm_mxfp8(hidden_size=100)

    w_nvfp4 = _cpu_nvfp4_weight(512, 1024, with_act_scale=True)
    w_nvfp4_no_scale = _cpu_nvfp4_weight(512, 1024, with_act_scale=False)
    inter_small = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS - 1, 1024), dtype=torch.bfloat16)
    out_small = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS - 1, 512), dtype=torch.bfloat16)
    inter_large = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS, 1024), dtype=torch.bfloat16)
    out_large = torch.empty((NVFP4_FUSED_ACT_MIN_AUTO_ROWS, 512), dtype=torch.bfloat16)

    assert not supports_fused_act_nvfp4_down(
        inter_small, w_nvfp4, out_small, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_nvfp4_down(
        inter_large, w_nvfp4, out_large, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_nvfp4_down(
        inter_small, w_nvfp4, out_small, activation="silu_and_mul", activation_mode="quantized", down_bias=None
    )
    native_session = SimpleNamespace(native_dense_activations=True)
    assert supports_fused_act_nvfp4_down(
        inter_small,
        w_nvfp4,
        out_small,
        activation="relu2",
        activation_mode="auto",
        down_bias=None,
        session=native_session,
    )
    assert not supports_fused_act_nvfp4_down(
        inter_large, w_nvfp4, out_large, activation="silu_and_mul", activation_mode="a16", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_large, w_nvfp4_no_scale, out_large, activation="silu_and_mul", activation_mode="auto", down_bias=None
    )
    assert not supports_fused_act_nvfp4_down(
        inter_large,
        w_nvfp4,
        out_large,
        activation="silu_and_mul",
        activation_mode="auto",
        down_bias=None,
        round_silu=False,
    )
    assert not supports_fused_act_nvfp4_down(
        inter_large,
        w_nvfp4,
        out_large,
        activation="swigluoai",
        activation_mode="auto",
        down_bias=None,
        clamp_after_silu=True,
    )

    w_mxfp8 = _cpu_mxfp8_weight(512, 1024)
    inter_mx_small = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS - 1, 1024), dtype=torch.bfloat16)
    out_mx_small = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS - 1, 512), dtype=torch.bfloat16)
    inter_mx_large = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS, 1024), dtype=torch.bfloat16)
    out_mx_large = torch.empty((SWIGLU_QUANT_MIN_AUTO_ROWS, 512), dtype=torch.bfloat16)
    assert not supports_fused_act_mxfp8_down(
        inter_mx_small, w_mxfp8, out_mx_small, activation="relu2", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_mxfp8_down(
        inter_mx_large, w_mxfp8, out_mx_large, activation="relu2", activation_mode="auto", down_bias=None
    )
    assert supports_fused_act_mxfp8_down(
        inter_mx_small, w_mxfp8, out_mx_small, activation="relu2", activation_mode="quantized", down_bias=None
    )
    assert not supports_fused_act_mxfp8_down(
        inter_mx_large, w_mxfp8, out_mx_large, activation="relu2", activation_mode="a16", down_bias=None
    )


def test_prepared_mlp_and_ungated_mlp_select_fused_act_down() -> None:
    hidden, inter = 512, 1024
    w_gu_nvfp4 = _cpu_nvfp4_weight(2 * inter, hidden)
    w_down_nvfp4 = _cpu_nvfp4_weight(hidden, inter)
    w_up_mxfp8 = _cpu_mxfp8_weight(inter, hidden)
    w_down_mxfp8 = _cpu_mxfp8_weight(hidden, inter)
    w_up_nvfp4 = _cpu_nvfp4_weight(inter, hidden)

    session = _DummySession()

    # 1) PreparedMLP NVFP4 large M -> selects PreparedFusedActDown (w31)
    m_large = 128
    mlp_nvfp4 = PreparedMLP(
        torch.empty((m_large, hidden), dtype=torch.bfloat16),
        MLPWeights(w_gu_nvfp4, w_down_nvfp4),
        torch.empty((m_large, 2 * inter), dtype=torch.bfloat16),
        torch.empty((m_large, inter), dtype=torch.bfloat16),
        torch.empty((m_large, hidden), dtype=torch.bfloat16),
        session=session,
        name="mlp_nvfp4_large",
        workspace=None,
        activation_mode="auto",
    )
    assert isinstance(mlp_nvfp4.fused_act_down, PreparedFusedActDown)
    assert mlp_nvfp4.down_projection is mlp_nvfp4.fused_act_down
    assert mlp_nvfp4.activation_plan is None
    assert mlp_nvfp4.fused_act_down.recipe == "nvfp4"
    assert mlp_nvfp4.fused_act_down.activation == "silu_and_mul"
    assert mlp_nvfp4.fused_act_down.act_plan.query.w13_layout == "w31"

    # 2) PreparedMLP NVFP4 small M auto -> falls back to unfused path (preserves A16 TC-GEMV)
    m_small = 16
    mlp_nvfp4_small = PreparedMLP(
        torch.empty((m_small, hidden), dtype=torch.bfloat16),
        MLPWeights(w_gu_nvfp4, w_down_nvfp4),
        torch.empty((m_small, 2 * inter), dtype=torch.bfloat16),
        torch.empty((m_small, inter), dtype=torch.bfloat16),
        torch.empty((m_small, hidden), dtype=torch.bfloat16),
        session=session,
        name="mlp_nvfp4_small",
        workspace=None,
        activation_mode="auto",
    )
    assert mlp_nvfp4_small.fused_act_down is None
    assert mlp_nvfp4_small.activation_plan is not None

    # 3) PreparedUngatedMLP relu2 NVFP4 -> selects PreparedFusedActDown
    ungated_nvfp4 = PreparedUngatedMLP(
        torch.empty((m_large, hidden), dtype=torch.bfloat16),
        w_up_nvfp4,
        w_down_nvfp4,
        torch.empty((m_large, inter), dtype=torch.bfloat16),
        torch.empty((m_large, inter), dtype=torch.bfloat16),
        torch.empty((m_large, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="ungated_nvfp4",
        workspace=None,
        activation_mode="auto",
    )
    assert isinstance(ungated_nvfp4.fused_act_down, PreparedFusedActDown)
    assert ungated_nvfp4.activation_plan is None
    assert ungated_nvfp4.fused_act_down.recipe == "nvfp4"
    assert ungated_nvfp4.fused_act_down.activation == "relu2"

    # 4) PreparedUngatedMLP relu2 MXFP8 -> selects PreparedFusedActDown (w13)
    ungated_mxfp8 = PreparedUngatedMLP(
        torch.empty((m_large, hidden), dtype=torch.bfloat16),
        w_up_mxfp8,
        w_down_mxfp8,
        torch.empty((m_large, inter), dtype=torch.bfloat16),
        torch.empty((m_large, inter), dtype=torch.bfloat16),
        torch.empty((m_large, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="ungated_mxfp8",
        workspace=None,
        activation_mode="auto",
    )
    assert isinstance(ungated_mxfp8.fused_act_down, PreparedFusedActDown)
    assert ungated_mxfp8.activation_plan is None
    assert ungated_mxfp8.fused_act_down.recipe == "mxfp8"
    assert ungated_mxfp8.fused_act_down.act_plan.query.w13_layout == "w13"


def test_prepared_rope_kv_moe_combine_mhc_declarations() -> None:
    session = _DummySession()

    # 1) PreparedFusedRoPENVFP4KVWriter
    m, hq, hkv, d, p = 8, 16, 4, 128, 64
    writer = PreparedFusedRoPENVFP4KVWriter(
        torch.empty((m, hq, d), dtype=torch.bfloat16),
        torch.empty((m, hkv, d), dtype=torch.bfloat16),
        torch.empty((m, hkv, d), dtype=torch.bfloat16),
        torch.empty((m, hq, d), dtype=torch.bfloat16),
        torch.empty((4, p, hkv, d // 2), dtype=torch.uint8),
        torch.empty((4, p, hkv, d // 2), dtype=torch.uint8),
        torch.empty((4, p, hkv, d // 16), dtype=torch.uint8),
        torch.empty((4, p, hkv, d // 16), dtype=torch.uint8),
        torch.empty((m,), dtype=torch.int64),
        torch.empty((m,), dtype=torch.int64),
        torch.empty((d // 2,), dtype=torch.float32),
        session=session,
        name="rope_nvfp4_kv",
        q_norm_weight=torch.empty((d,), dtype=torch.bfloat16),
        k_norm_weight=torch.empty((d,), dtype=torch.bfloat16),
    )
    assert writer.plan.component_id == "attention.fused_rope_nvfp4_kv"
    assert len(tuple(writer.plan.contract.iterate(writer.plan.contract.configure(writer.plan.query, device=None)))) == 1
    fn_writer = writer.functional()
    assert fn_writer.plan is writer.plan

    # 2) PreparedMoeCombineNorm
    h, top_k = 1024, 8
    moe_cn = PreparedMoeCombineNorm(
        torch.empty((m * top_k, h), dtype=torch.bfloat16),
        torch.empty((m, top_k), dtype=torch.int32),
        torch.empty((m, top_k), dtype=torch.float32),
        torch.empty((m, h), dtype=torch.bfloat16),
        session=session,
        name="moe_combine_norm",
        shared_expert=torch.empty((m, h), dtype=torch.bfloat16),
        residual=torch.empty((m, h), dtype=torch.bfloat16),
        norm_weight=torch.empty((h,), dtype=torch.bfloat16),
    )
    assert moe_cn.plan.component_id == "moe.combine_norm"
    assert len(tuple(moe_cn.plan.contract.iterate(moe_cn.plan.contract.configure(moe_cn.plan.query, device=None)))) == 1
    moe_cn.functional()
    assert moe_cn.output is None

    # 3) PreparedMHCCombineNormMXFP8
    mhc_cn = PreparedMHCCombineNormMXFP8(
        torch.empty((m, 4, h), dtype=torch.bfloat16),
        torch.empty((h,), dtype=torch.bfloat16),
        session=session,
        name="mhc_combine_norm_mxfp8",
        pre_mix=torch.empty((m, 4), dtype=torch.float32),
        emit_norm_bf16=True,
    )
    assert mhc_cn.plan.component_id == "norm.mhc_combine_norm_mxfp8"
    assert len(tuple(mhc_cn.plan.contract.iterate(mhc_cn.plan.contract.configure(mhc_cn.plan.query, device=None)))) == 1
    mhc_cn.functional()
    assert mhc_cn._bound_outputs is None


def test_concurrent_shared_expert_accepts_fused_act_down_wiring(monkeypatch) -> None:
    monkeypatch.setattr(b12x_device, "detect_device", _fake_sm120_device)
    hidden, inter, m = 512, 1024, 16
    w_up_nvfp4 = _cpu_nvfp4_weight(inter, hidden)
    w_down_nvfp4 = _cpu_nvfp4_weight(hidden, inter)
    w_up_mxfp8 = _cpu_mxfp8_weight(inter, hidden)
    w_down_mxfp8 = _cpu_mxfp8_weight(hidden, inter)

    class _FakeArena(ScratchArena):
        def __init__(self):
            super().__init__(torch.device("cpu"), overlap=True)
            self.registered = []

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=0x1234)

        def register_parallel(self, a, b):
            self.registered.append((a, b))
            super().register_parallel(a, b)

    arena = _FakeArena()
    session = _DummySession()

    mlp_nvfp4 = PreparedUngatedMLP(
        torch.empty((m, hidden), dtype=torch.bfloat16),
        w_up_nvfp4,
        w_down_nvfp4,
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="shared_nvfp4",
        workspace=arena,
        activation_mode="quantized",
    )
    cse_nvfp4 = ConcurrentSharedExpert(
        mlp_nvfp4,
        parallel_plans=(mlp_nvfp4.up_projection.plan,),
        session=session,
        workspace=arena,
    )
    assert cse_nvfp4.scale_kinds[1] == 4
    assert cse_nvfp4.quantizers[1] == mlp_nvfp4.fused_act_down.act_plan.handle
    assert cse_nvfp4.plans[-1] == 0

    mlp_mxfp8 = PreparedUngatedMLP(
        torch.empty((m, hidden), dtype=torch.bfloat16),
        w_up_mxfp8,
        w_down_mxfp8,
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session,
        name="shared_mxfp8",
        workspace=arena,
        activation_mode="quantized",
    )
    cse_mxfp8 = ConcurrentSharedExpert(
        mlp_mxfp8,
        parallel_plans=(mlp_mxfp8.up_projection.plan,),
        session=session,
        workspace=arena,
    )
    assert cse_mxfp8.scale_kinds[1] == 5
    assert cse_mxfp8.quantizers[1] == mlp_mxfp8.fused_act_down.act_plan.handle
    assert cse_mxfp8.plans[-1] == 0

    # Exercise bound finalization under the RecordedPreparationSession trim/freeze lifecycle:
    # bound bases stay disjoint from arena.tensor so ConcurrentSharedExpert cannot alias
    # main-stream scratch and trimming to plan scratch cannot fail.
    required = max(
        max(req.plan.memory_requirements().scratch_nbytes for req in session.requests),
        arena.parallel_nbytes(lambda plan: plan.memory_requirements().scratch_nbytes),
    )
    arena.reserve(required)
    arena.trim(required)
    arena.freeze()
    arena.finalize()
    for cse, mlp in ((cse_nvfp4, mlp_nvfp4), (cse_mxfp8, mlp_mxfp8)):
        assert len(cse.bound_encoded) == 2
        assert cse.bound_encoded == list(mlp.fused_act_down.encoded_bases)
        assert cse.streamk_offset == 0
        assert cse.streamk_nbytes == 0
        for base in cse.bound_encoded:
            assert base.untyped_storage().data_ptr() != arena.tensor.untyped_storage().data_ptr()

    # Exercise functional finalization with PreparedFusedActDown.
    arena_fn = _FakeArena()
    session_fn = _DummySession()
    mlp_fn = PreparedUngatedMLP(
        torch.empty((m, hidden), dtype=torch.bfloat16),
        w_up_nvfp4,
        w_down_nvfp4,
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, inter), dtype=torch.bfloat16),
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="relu2",
        session=session_fn,
        name="shared_nvfp4_fn",
        workspace=arena_fn,
        activation_mode="quantized",
    )
    cse_fn = ConcurrentSharedExpert(
        mlp_fn,
        parallel_plans=(mlp_fn.up_projection.plan,),
        session=session_fn,
        workspace=arena_fn,
    ).functional(session=session_fn)
    required_fn = max(
        max(req.plan.memory_requirements().scratch_nbytes for req in session_fn.requests),
        arena_fn.parallel_nbytes(lambda plan: plan.memory_requirements().scratch_nbytes),
    )
    arena_fn.reserve(required_fn)
    arena_fn.trim(required_fn)
    arena_fn.freeze()
    arena_fn.finalize()
    assert cse_fn.outputs is None
    assert cse_fn.scale_kinds[1] == 4
    assert cse_fn.quantizers[1] == mlp_fn.fused_act_down.act_plan.handle
    assert cse_fn.encoding_offsets == [0, 0, 2]
    assert len(cse_fn.encoded_layouts) == 2
    assert cse_fn.streamk_offset == 0
    assert cse_fn.streamk_nbytes == 0


def test_prepared_fused_act_down_prepare_gemm_preserves_arena_envelope() -> None:
    hidden, inter, m = 512, 1024, 128
    w_down_nvfp4 = _cpu_nvfp4_weight(hidden, inter)
    arena = ScratchArena(torch.device("cpu"), overlap=False)
    session = _DummySession()
    proj = PreparedFusedActDown(
        torch.empty((m, 2 * inter), dtype=torch.bfloat16),
        w_down_nvfp4,
        torch.empty((m, hidden), dtype=torch.bfloat16),
        activation="silu_and_mul",
        session=session,
        name="fused_act_envelope",
        workspace=arena,
    )
    gemm_request = next(req for req in session.requests if req.name == "fused_act_envelope")
    arena.reserve(max(arena.nbytes, 4096))
    reserved_before = arena.nbytes

    call_zero = gemm_request.prepare_call(SimpleNamespace(required_workspace=0, run=lambda *a: None))
    assert arena.nbytes == reserved_before
    assert call_zero.owners == (arena,)
    assert call_zero.priming_owners == ()

    call_sk = gemm_request.prepare_call(SimpleNamespace(required_workspace=4096, run=lambda *a: None))
    assert arena.nbytes == reserved_before
    assert call_sk.owners == (arena,)
    assert len(call_sk.priming_owners) == 2
    for base in call_sk.priming_owners:
        assert base.untyped_storage().data_ptr() != arena.tensor.untyped_storage().data_ptr()
    assert proj.encoded_bases is not None
