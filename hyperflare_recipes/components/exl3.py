# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable ExLlamaV3 (MUL1) utilities, weights, and CUDA-graph-safe prepared operators.

Provides shared EXL3 MUL1 validation helpers and composable operators backed by
``b12x`` W4A16 ``trellis_t256`` kernels and CuTe DSL Hadamard-128 transforms:

- ``EXL3TrellisWeight`` / ``TrellisProjection``: dense EXL3 linear projections.
- ``EXL3EmbeddingWeight`` / ``PreparedEXL3Embedding``: 4-bit row-table EXL3
  embedding lookup with fused 256-point FWHT and sign vectors.
- ``EXL3RoutedExpertsWeight`` / ``PreparedEXL3RoutedExperts``: routed EXL3 MoE
  execution using either the Ampere/Ada 2-kernel fused small-M path or the
  W4A16 trellis GEMM + Hadamard-128 pipeline.
- ``EXL3SwiGLURoutedExpertsWeight`` / ``PreparedEXL3SwiGLURoutedExperts``:
  SwiGLU routed EXL3 MoE execution with the same small-M and W4A16 pipelines.

Scratch pools and split-K barrier lock buffers are scoped to ``PreparationSession``
and partitioned by ``(device, workspace)`` so concurrent streams never alias
mutable barrier counters and session teardown releases all GPU scratch buffers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
import numbers
from typing import Any
import weakref

import torch
import triton
import triton.language as tl

from b12x.preparation import PreparationSession, PreparedCall
from hyperflare_recipes.components.weights import retained_storage_context
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare, register_finalizer

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_EXPERT_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
_LOCK_ELEMENTS = 262_144


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return isinstance(quant, Mapping) and str(quant.get("quant_method", "")).strip().lower() == "exl3"


def _normalize_exl3_bits(
    bits: object, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> int | float:
    """Validate and canonicalize an EXL3 bitrate (integer rates as ``int``, half-bit rates as ``float``)."""
    if isinstance(bits, bool):
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
    if isinstance(bits, numbers.Integral):
        canonical: int | float = int(bits)
    elif isinstance(bits, numbers.Real):
        value = float(bits)
        if not math.isfinite(value):
            raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
        doubled = value * 2.0
        if not doubled.is_integer():
            raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
        half = int(doubled)
        if value != half / 2.0:
            raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    else:
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}")
    return canonical


def _exl3_half_bits(
    bits: int | float, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> int:
    """Return ``2 * bits`` as an exact integer (e.g. ``2.5 -> 5``, ``3 -> 6``)."""
    canonical = _normalize_exl3_bits(bits, allowed=allowed)
    return canonical * 2 if type(canonical) is int else int(canonical * 2)


def _exl3_bits_from_tile_i16(
    tile_i16: int,
    *,
    allowed: tuple[int | float, ...],
    name: str = "EXL3 trellis",
) -> int | float:
    """Decode and validate canonical EXL3 bitrate from a tile's int16 width (``8 * half_bits``)."""
    if isinstance(tile_i16, bool) or tile_i16 <= 0 or tile_i16 % 8 != 0:
        raise ValueError(
            f"{name}: invalid tile width {tile_i16}; expected a positive multiple of 8"
        )
    half_bits = tile_i16 // 8
    canonical: int | float = half_bits // 2 if half_bits % 2 == 0 else half_bits / 2.0
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"{name}: unsupported EXL3 MUL1 bitrate K{canonical} (tile width {tile_i16}); "
            f"expected one of {allowed}"
        )
    return canonical


def exl3_bits_from_trellis(
    trellis: torch.Tensor | tuple[int, ...],
    *,
    name: str = "trellis",
    allowed: tuple[int | float, ...] = EXL3_EXPERT_BITS,
) -> int | float:
    """Decode canonical EXL3 bitrate from a ``[K//16, N//16, 16*bits]`` int16 trellis shape."""
    shape = tuple(trellis.shape) if isinstance(trellis, torch.Tensor) else tuple(trellis)
    if len(shape) != 3 or shape[2] <= 0 or shape[2] % 8 != 0:
        raise ValueError(f"{name}: expected 3D EXL3 trellis shape [K//16, N//16, 8*2*bits], got {shape}")
    return _exl3_bits_from_tile_i16(int(shape[2]), allowed=allowed, name=name)


def validate_mul1_sentinel(value: torch.Tensor | int, *, name: str = "mul1") -> None:
    """Reject any EXL3 tensor or integer whose codebook sentinel does not equal MUL1 ``0x83DCD12D``."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{name}: expected scalar .mul1 sentinel, got shape {tuple(value.shape)}"
            )
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise TypeError(
                f"{name}: expected int32/uint32 .mul1 sentinel, got {value.dtype}"
            )
        raw = int(value.item())
    elif isinstance(value, int) and not isinstance(value, bool):
        raw = int(value)
    else:
        raise TypeError(f"{name}: invalid .mul1 sentinel type {type(value).__name__}")
    masked = raw & 0xFFFFFFFF
    if masked != EXL3_MUL1_SENTINEL:
        raise ValueError(
            f"{name}: expected EXL3 MUL1 sentinel {EXL3_MUL1_SENTINEL:#010x}, "
            f"got {masked:#010x}"
        )


# ---------------------------------------------------------------------------
# Session-scoped device helpers and per-stream/workspace scratch pools
# ---------------------------------------------------------------------------


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    if device.type == "cuda":
        return int(torch.cuda.current_device())
    return -1


class _TrellisStreamPool:
    """Fixed-address shared scratch and disjoint split-K locks for dense EXL3 projections on one stream."""

    def __init__(self, device: torch.device, *, locks: torch.Tensor) -> None:
        self.device = device
        self.locks = locks
        self._sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self._c_tmp_elems = self._required_c_tmp_elements(size_n=262_144, route_slots=64)
        with retained_storage_context():
            self.c_tmp = torch.empty((self._c_tmp_elems,), dtype=torch.float32, device=device)
        self._in_elems = 0
        self._out_elems = 0
        self._staging_elems_by_dtype: dict[torch.dtype, int] = {}
        self.rotated_f16: torch.Tensor | None = None
        self.gemm_output: torch.Tensor | None = None
        self.staging_by_dtype: dict[torch.dtype, torch.Tensor] = {}

    def _required_c_tmp_elements(self, *, size_n: int, route_slots: int) -> int:
        from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements

        return int(
            packed_gemm_scratch_elements(
                size_n=size_n,
                route_slots=route_slots,
                moe_block_size=64,
                sms=self._sms,
                weight_layout="trellis_t256",
            )
        )

    def reserve(
        self,
        in_elems: int,
        out_elems: int,
        staging_elems: int = 0,
        *,
        staging_dtype: torch.dtype = torch.bfloat16,
        size_n: int = 0,
        route_slots: int = 0,
    ) -> None:
        if in_elems > self._in_elems:
            self._in_elems = in_elems
        if out_elems > self._out_elems:
            self._out_elems = out_elems
        if staging_elems > 0:
            prev = self._staging_elems_by_dtype.get(staging_dtype, 0)
            if staging_elems > prev:
                self._staging_elems_by_dtype[staging_dtype] = staging_elems
        if size_n > 0 and route_slots > 0:
            needed = self._required_c_tmp_elements(size_n=size_n, route_slots=route_slots)
            if needed > self._c_tmp_elems:
                self._c_tmp_elems = needed
                with retained_storage_context():
                    self.c_tmp = torch.empty((self._c_tmp_elems,), dtype=torch.float32, device=self.device)

    def staging_for(self, dtype: torch.dtype) -> torch.Tensor | None:
        return self.staging_by_dtype.get(dtype)

    def ensure_allocated(self) -> None:
        with retained_storage_context():
            if self._in_elems > 0 and (self.rotated_f16 is None or self.rotated_f16.numel() < self._in_elems):
                self.rotated_f16 = torch.empty((self._in_elems,), dtype=torch.float16, device=self.device)
            if self._out_elems > 0 and (self.gemm_output is None or self.gemm_output.numel() < self._out_elems):
                self.gemm_output = torch.empty((self._out_elems,), dtype=torch.float16, device=self.device)
            for dtype, elems in self._staging_elems_by_dtype.items():
                buf = self.staging_by_dtype.get(dtype)
                if elems > 0 and (buf is None or buf.numel() < elems):
                    self.staging_by_dtype[dtype] = torch.empty((elems,), dtype=dtype, device=self.device)


class _EXL3MoEStreamPool:
    """Fixed-address shared scratch and disjoint split-K locks for EXL3 routed MoE layers on one stream."""

    def __init__(self, device: torch.device, *, locks: torch.Tensor) -> None:
        self.device = device
        self.locks = locks
        self._sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self._max_c_tmp_elems = 0
        self.c_tmp: torch.Tensor | None = None
        self._max_tk = 0
        self._max_in_elems = 0
        self._max_inter_elems = 0
        self._max_experts = 0
        self._max_packed_slots = 0
        self._max_blocks = 0
        self.pre_in: torch.Tensor | None = None
        self.w1_out: torch.Tensor | None = None
        self.up_out: torch.Tensor | None = None
        self.w2_in: torch.Tensor | None = None
        self.w2_out: torch.Tensor | None = None
        self.ones_w: torch.Tensor | None = None
        self.packed_route_indices: torch.Tensor | None = None
        self.block_expert_ids: torch.Tensor | None = None
        self.packed_route_count: torch.Tensor | None = None
        self.expert_offsets: torch.Tensor | None = None
        self.expert_counts: torch.Tensor | None = None

    def reserve(
        self,
        *,
        tk: int,
        hidden: int,
        inter: int,
        num_experts: int,
        moe_block_size: int,
        small_m_c_tmp_elems: int = 0,
    ) -> int:
        from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements

        # Worst-case route blocks for pack_topk_routes_by_expert:
        # at most min(num_experts, tk) + tk // moe_block_size blocks, padded safely.
        max_blocks = ((tk + num_experts * (moe_block_size - 1)) // moe_block_size) + 1
        max_blocks = max(max_blocks, 16)
        packed_slots = max_blocks * moe_block_size
        gemm_c_tmp = int(
            packed_gemm_scratch_elements(
                size_n=max(hidden, inter),
                route_slots=packed_slots,
                moe_block_size=moe_block_size,
                sms=self._sms,
                weight_layout="trellis_t256",
            )
        )
        self._max_c_tmp_elems = max(self._max_c_tmp_elems, gemm_c_tmp, int(small_m_c_tmp_elems))
        self._max_tk = max(self._max_tk, tk)
        self._max_in_elems = max(self._max_in_elems, tk * hidden)
        self._max_inter_elems = max(self._max_inter_elems, tk * inter)
        self._max_experts = max(self._max_experts, num_experts)
        self._max_packed_slots = max(self._max_packed_slots, packed_slots)
        self._max_blocks = max(self._max_blocks, max_blocks)
        return max_blocks

    def ensure_allocated(self) -> None:
        with retained_storage_context():
            if self._max_c_tmp_elems > 0 and (
                self.c_tmp is None or self.c_tmp.numel() < self._max_c_tmp_elems
            ):
                self.c_tmp = torch.empty((self._max_c_tmp_elems,), dtype=torch.float32, device=self.device)
            if self._max_in_elems > 0 and (self.pre_in is None or self.pre_in.numel() < self._max_in_elems):
                self.pre_in = torch.empty((self._max_in_elems,), dtype=torch.float16, device=self.device)
                self.w2_out = torch.empty((self._max_in_elems,), dtype=torch.float16, device=self.device)
            if self._max_inter_elems > 0 and (self.w1_out is None or self.w1_out.numel() < self._max_inter_elems):
                self.w1_out = torch.empty((self._max_inter_elems,), dtype=torch.float16, device=self.device)
                self.w2_in = torch.empty((self._max_inter_elems,), dtype=torch.float16, device=self.device)
            if self._max_inter_elems > 0 and (
                self.up_out is None or self.up_out.numel() < self._max_inter_elems
            ):
                self.up_out = torch.empty((self._max_inter_elems,), dtype=torch.float16, device=self.device)
            if self._max_tk > 0 and (self.ones_w is None or self.ones_w.numel() < self._max_tk):
                self.ones_w = torch.ones((self._max_tk,), dtype=torch.float32, device=self.device)
            if self._max_packed_slots > 0 and (
                self.packed_route_indices is None or self.packed_route_indices.numel() < self._max_packed_slots
            ):
                self.packed_route_indices = torch.empty((self._max_packed_slots,), dtype=torch.int32, device=self.device)
            if self._max_blocks > 0 and (
                self.block_expert_ids is None or self.block_expert_ids.numel() < self._max_blocks
            ):
                self.block_expert_ids = torch.empty((self._max_blocks,), dtype=torch.int32, device=self.device)
            if self.packed_route_count is None:
                self.packed_route_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
            if self._max_experts > 0 and (
                self.expert_counts is None or self.expert_counts.numel() < self._max_experts
            ):
                self.expert_counts = torch.empty((self._max_experts,), dtype=torch.int32, device=self.device)
                self.expert_offsets = torch.empty((self._max_experts + 1,), dtype=torch.int32, device=self.device)


class _EXL3SessionState:
    """Session-owned EXL3 helpers, per-stream split-K lock buffers, and scratch pools.

    Retains strong references to keyed ``workspace`` objects for the lifetime of the
    ``PreparationSession`` so Python GC cannot recycle an ``id(workspace)`` address
    into another stream's pool. Dropping the session or calling ``release()`` frees
    all Python references cleanly.
    """

    def __init__(self) -> None:
        self._device_shared: dict[int, dict[str, torch.Tensor]] = {}
        self._workspaces: dict[int, object] = {}
        self._stream_locks: dict[tuple[int, int], torch.Tensor] = {}
        self._trellis_pools: dict[tuple[int, int], _TrellisStreamPool] = {}
        self._moe_pools: dict[tuple[int, int], _EXL3MoEStreamPool] = {}
        self._prepared_weights: dict[tuple[int, int], Any] = {}
        self._weight_refs: dict[int, object] = {}

    def _workspace_key(self, workspace: object | None) -> int:
        if workspace is None:
            return 0
        key = id(workspace)
        self._workspaces[key] = workspace
        return key

    def device_shared(self, device: torch.device) -> dict[str, torch.Tensor]:
        idx = _device_index(device)
        state = self._device_shared.get(idx)
        if state is None:
            with retained_storage_context():
                state = {
                    "mul1": torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64, device=device).to(torch.int32),
                    "dummy_scale": torch.zeros((16,), dtype=torch.int32, device=device),
                    "dummy_scale_u8": torch.zeros((4,), dtype=torch.uint8, device=device),
                    "dummy_global_1": torch.ones((1,), dtype=torch.float32, device=device),
                }
            self._device_shared[idx] = state
        return state

    def device_global_ones(self, device: torch.device, num_experts: int) -> torch.Tensor:
        state = self.device_shared(device)
        key = f"dummy_global_{num_experts}"
        tensor = state.get(key)
        if tensor is None:
            with retained_storage_context():
                tensor = torch.ones((num_experts,), dtype=torch.float32, device=device)
            state[key] = tensor
        return tensor

    def stream_locks(self, device: torch.device, workspace: object | None) -> torch.Tensor:
        """Return a split-K barrier lock buffer disjoint across ``(device, workspace)`` streams."""
        key = (_device_index(device), self._workspace_key(workspace))
        locks = self._stream_locks.get(key)
        if locks is None:
            with retained_storage_context():
                locks = torch.zeros((_LOCK_ELEMENTS,), dtype=torch.int32, device=device)
            self._stream_locks[key] = locks
        return locks

    def trellis_pool(self, device: torch.device, workspace: object | None) -> _TrellisStreamPool:
        ws_key = self._workspace_key(workspace)
        key = (_device_index(device), ws_key)
        pool = self._trellis_pools.get(key)
        if pool is None:
            locks = self.stream_locks(device, workspace)
            pool = _TrellisStreamPool(device, locks=locks)
            self._trellis_pools[key] = pool
        return pool

    def moe_pool(self, device: torch.device, workspace: object | None) -> _EXL3MoEStreamPool:
        ws_key = self._workspace_key(workspace)
        key = (_device_index(device), ws_key)
        pool = self._moe_pools.get(key)
        if pool is None:
            locks = self.stream_locks(device, workspace)
            pool = _EXL3MoEStreamPool(device, locks=locks)
            self._moe_pools[key] = pool
        return pool

    def prepared_trellis_weight(self, weight: EXL3TrellisWeight, *, locks: torch.Tensor):
        """Return a zero-copy ``PreparedTrellis256DenseWeight`` bound to ``locks`` without mutating shared state."""
        w_key = id(weight)
        self._weight_refs[w_key] = weight
        base_key = (_device_index(weight.device), w_key)
        base_pw = self._prepared_weights.get(base_key)
        if base_pw is None:
            from b12x.gemm import trellis_linear

            shared = self.device_shared(weight.device)
            with retained_storage_context():
                pw = trellis_linear.prepare_weight(
                    weight.trellis,
                    weight.suh,
                    weight.svh,
                    mul1=shared["mul1"],
                    codebook=weight.codebook,
                    params_dtype=torch.float16,
                    dummy_scale=shared["dummy_scale_u8"],
                )
            base_pw = replace(pw, workspace=locks, global_scale=shared["dummy_global_1"])
            self._prepared_weights[base_key] = base_pw
            return base_pw
        if base_pw.workspace is locks:
            return base_pw
        return replace(base_pw, workspace=locks)

    def release(self) -> None:
        self._device_shared.clear()
        self._workspaces.clear()
        self._stream_locks.clear()
        self._trellis_pools.clear()
        self._moe_pools.clear()
        self._prepared_weights.clear()
        self._weight_refs.clear()


_SESSION_STATES: weakref.WeakKeyDictionary[object, _EXL3SessionState] = weakref.WeakKeyDictionary()


def _session_state(session: object) -> _EXL3SessionState:
    state = _SESSION_STATES.get(session)
    if state is None:
        state = _EXL3SessionState()
        _SESSION_STATES[session] = state
    return state


def release_exl3_session_state(session: object | None) -> None:
    """Release all EXL3 scratch pools and helper references associated with ``session``."""
    if session is None:
        return
    try:
        state = _SESSION_STATES.pop(session, None)
    except TypeError:
        return
    if state is not None:
        state.release()


# ---------------------------------------------------------------------------
# 1. Dense EXL3 Trellis Weight + Projection
# ---------------------------------------------------------------------------


@weight_container(("trellis", "suh", "svh"))
@dataclass(frozen=True)
class EXL3TrellisWeight:
    """Resident EXL3 MUL1 dense linear weight (zero-copy wrapper around checkpoint tensors)."""

    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    bits: int | float
    in_features: int
    out_features: int
    codebook: str = "mul1"

    @property
    def device(self) -> torch.device:
        return self.trellis.device

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    def prepared(self, *, session: PreparationSession, locks: torch.Tensor):
        """Return a ``PreparedTrellis256DenseWeight`` bound to the caller's stream ``locks`` buffer."""
        return _session_state(session).prepared_trellis_weight(self, locks=locks)


class TrellisProjection:
    """Prepared CUDA-graph-safe dense EXL3 MUL1 projection via ``b12x.gemm.trellis_linear``."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: EXL3TrellisWeight,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        activation_mode: str = "auto",
    ) -> None:
        del activation_mode
        if source.ndim != 2 or output.ndim != 2:
            raise ValueError(f"{name}: TrellisProjection requires 2D source and output tensors")
        if source.shape[1] != weight.in_features or output.shape != (source.shape[0], weight.out_features):
            raise ValueError(
                f"{name}: shape mismatch source={tuple(source.shape)} weight={(weight.out_features, weight.in_features)} "
                f"output={tuple(output.shape)}"
            )
        if source.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"{name}: TrellisProjection expects BF16 or FP16 source, got {source.dtype}")

        self.name = name
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.in_features = int(weight.in_features)
        self.out_features = int(weight.out_features)
        self.source_dtype = source.dtype
        self.output_dtype = output.dtype
        self.weight = weight
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._needs_staging = (not output.is_contiguous()) or (output.dtype != self.source_dtype)

        from b12x.gemm import trellis_linear
        from b12x._lib.hadamard import had_r_128

        state = _session_state(session)
        self._pool = state.trellis_pool(self.device, workspace)
        in_elems = self.tokens * self.in_features
        out_elems = self.tokens * self.out_features
        staging_elems = out_elems if self._needs_staging else 0
        self._pool.reserve(
            in_elems,
            out_elems,
            staging_elems,
            staging_dtype=self.source_dtype,
            size_n=self.out_features,
            route_slots=max(64, self.tokens),
        )

        pw = weight.prepared(session=session, locks=self._pool.locks)
        query = trellis_linear.query_from_weight(
            pw,
            max_rows=self.tokens,
            input_dtype=source.dtype,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=had_r_128,
            gemm_output_provided=True,
            input_f16_provided=False,
            rotated_f16_provided=True,
            output_f16_provided=False,
        )
        self.plan = trellis_linear.plan(
            query,
            weight=pw,
            c_tmp=self._pool.c_tmp,
            hadamard_128=had_r_128,
        )

        self._input_f16: torch.Tensor | None = None
        self._rotated_f16: torch.Tensor | None = None
        self._gemm_output: torch.Tensor | None = None
        self._output_f16: torch.Tensor | None = None
        self._staging: torch.Tensor | None = None

        def _make_call(plan_state, *, random_input: bool):
            self._pool.ensure_allocated()
            self._bind_views()
            prime_out = self._staging if self._needs_staging else output
            if random_input:
                source.normal_(0.0, 0.2)
                return PreparedCall(
                    run=lambda: plan_state.run(
                        source,
                        output=prime_out,
                        gemm_output=self._gemm_output,
                        input_f16=self._input_f16,
                        rotated_f16=self._rotated_f16,
                        output_f16=self._output_f16,
                    ),
                    produce=lambda: None,
                    output=prime_out,
                )
            source.zero_()
            prime_x = source
            return PreparedCall(
                run=lambda: plan_state.run(
                    prime_x,
                    output=prime_out,
                    gemm_output=self._gemm_output,
                    input_f16=self._input_f16,
                    rotated_f16=self._rotated_f16,
                    output_f16=self._output_f16,
                ),
                output=prime_out,
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda st: _make_call(st, random_input=False),
                    benchmark_call=lambda st: _make_call(st, random_input=True),
                ),
            ),
        )
        register_finalizer(session, self._finalize)

    def _bind_views(self) -> None:
        t, k, n = self.tokens, self.in_features, self.out_features
        assert self._pool.rotated_f16 is not None and self._pool.gemm_output is not None
        self._input_f16 = None
        self._rotated_f16 = self._pool.rotated_f16[: t * k].view(t, k)
        self._gemm_output = self._pool.gemm_output[: t * n].view(t, n)
        self._output_f16 = None
        if self._needs_staging:
            staging_buf = self._pool.staging_for(self.source_dtype)
            assert staging_buf is not None
            self._staging = staging_buf[: t * n].view(t, n)
        else:
            self._staging = None

    def _views_stale(self) -> bool:
        if self._rotated_f16 is None or self._pool.rotated_f16 is None:
            return True
        if self._gemm_output is None or self._pool.gemm_output is None:
            return True
        if self._rotated_f16.untyped_storage().data_ptr() != self._pool.rotated_f16.untyped_storage().data_ptr():
            return True
        if self._gemm_output.untyped_storage().data_ptr() != self._pool.gemm_output.untyped_storage().data_ptr():
            return True
        if self._needs_staging:
            staging_buf = self._pool.staging_for(self.source_dtype)
            if self._staging is None or staging_buf is None:
                return True
            if self._staging.untyped_storage().data_ptr() != staging_buf.untyped_storage().data_ptr():
                return True
        return False

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_views()

    def functional(self, *, session: PreparationSession, release_weight: bool = False) -> TrellisProjection:
        del session, release_weight
        if self.output is not None:
            self._output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None, *, weight=None) -> torch.Tensor:
        del weight
        from b12x.gemm import trellis_linear

        if (
            source.ndim != 2
            or tuple(source.shape) != (self.tokens, self.in_features)
            or source.dtype != self.source_dtype
            or source.device != self.device
        ):
            raise ValueError(
                f"{self.name}: TrellisProjection expects {self.source_dtype} "
                f"{(self.tokens, self.in_features)} source on {self.device}, "
                f"got {source.dtype} {tuple(source.shape)} on {source.device}"
            )

        if self._views_stale():
            self._finalize()

        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = torch.empty_strided(shape, stride, dtype=dtype, device=self.device) if output is None else output
        else:
            dst = self.output if output is None else output

        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.out_features)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: TrellisProjection expects {self.output_dtype} "
                f"{(self.tokens, self.out_features)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if not source.is_contiguous():
            source = source.contiguous()

        needs_copy = (not dst.is_contiguous()) or (dst.dtype != self.source_dtype)
        if needs_copy:
            if self._staging is None:
                raise ValueError(
                    "TrellisProjection received a non-contiguous or dtype-mismatched output without "
                    "pre-reserved staging storage"
                )
            trellis_linear.run(
                source,
                plan=self.plan,
                output=self._staging,
                gemm_output=self._gemm_output,
                input_f16=self._input_f16,
                rotated_f16=self._rotated_f16,
                output_f16=self._output_f16,
            )
            dst.copy_(self._staging)
        else:
            trellis_linear.run(
                source,
                plan=self.plan,
                output=dst,
                gemm_output=self._gemm_output,
                input_f16=self._input_f16,
                rotated_f16=self._rotated_f16,
                output_f16=self._output_f16,
            )
        return dst


# ---------------------------------------------------------------------------
# 2. EXL3 4-bit Row-Table Embedding Weight + Prepared Lookup
# ---------------------------------------------------------------------------


@triton.jit
def _fwht256_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x3 = tl.reshape(x, (GROUPS, 2, STRIDE))
    x3 = tl.trans(x3, 0, 2, 1)
    a, b = tl.split(x3)
    x3 = tl.join(a + b, a - b)
    x3 = tl.trans(x3, 0, 2, 1)
    return tl.reshape(x3, (256,))


@triton.jit
def _exl3_embed_k4_kernel(
    trellis_ptr,
    signs_ptr,
    token_ids_ptr,
    num_rows_ptr,
    out_ptr,
    trellis_row_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    HIDDEN: tl.constexpr,
    GROUPS: tl.constexpr,
    WORDS_PER_GROUP: tl.constexpr,
    HAS_NUM_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    i = tl.arange(0, 256)
    out_col = g * 256 + i
    out_mask = out_col < HIDDEN

    if HAS_NUM_ROWS:
        live = tl.load(num_rows_ptr).to(tl.int64)
        if row >= live:
            tl.store(out_ptr + row * out_row_stride + out_col, tl.zeros((256,), dtype=tl.bfloat16), mask=out_mask)
            return

    tok = tl.load(token_ids_ptr + row).to(tl.int64)
    if tok < 0:
        tl.store(out_ptr + row * out_row_stride + out_col, tl.zeros((256,), dtype=tl.bfloat16), mask=out_mask)
        return

    grp_base = tok * trellis_row_stride + g * WORDS_PER_GROUP
    scale_i16 = tl.load(trellis_ptr + grp_base)
    scale = scale_i16.to(tl.float16, bitcast=True).to(tl.float32)

    state = tl.zeros((256,), dtype=tl.uint32)
    for j in tl.static_range(4):
        pos = (i - j) & 255
        w_idx = (pos >> 2) + 1
        w = tl.load(trellis_ptr + grp_base + w_idx).to(tl.uint16, bitcast=True).to(tl.uint32)
        sym = (w >> ((pos & 3) * 4)) & 15
        state = state | (sym << (j * 4))

    prod = state * tl.full((256,), 0x83DCD12D, dtype=tl.uint32)
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (1024 + bsum).to(tl.float32)
    val_f16 = (h * 0.00676727294921875 + (-10.3828125)).to(tl.float16)
    x = val_f16.to(tl.float32) * scale

    x = _fwht256_stage(x, 128, 1)
    x = _fwht256_stage(x, 64, 2)
    x = _fwht256_stage(x, 32, 4)
    x = _fwht256_stage(x, 16, 8)
    x = _fwht256_stage(x, 8, 16)
    x = _fwht256_stage(x, 4, 32)
    x = _fwht256_stage(x, 2, 64)
    x = _fwht256_stage(x, 1, 128)
    x = x * 0.0625

    sign = tl.load(signs_ptr + g * 256 + i).to(tl.float32)
    y = (x * sign).to(tl.bfloat16)
    tl.store(out_ptr + row * out_row_stride + out_col, y, mask=out_mask)


@weight_container(("trellis", "signs"))
@dataclass(frozen=True)
class EXL3EmbeddingWeight:
    """Resident EXL3 4-bit row-table embedding weight (``trellis [V, G*65] I16``, ``signs [G, 256] F16``)."""

    trellis: torch.Tensor
    signs: torch.Tensor
    vocab_size: int
    hidden_size: int
    words_per_group: int = 65

    @property
    def device(self) -> torch.device:
        return self.trellis.device

    @property
    def shape(self) -> tuple[int, int]:
        return (self.vocab_size, self.hidden_size)


class PreparedEXL3Embedding:
    """Prepared CUDA-graph-safe EXL3 embedding lookup matching ``PreparedEmbedding``'s interface.

    Compiles both ``HAS_NUM_ROWS=False`` and ``HAS_NUM_ROWS=True`` specializations
    at preparation time and dispatches on ``num_rows is not None`` at call time so
    both bound and ``functional(dynamic_inputs=True)`` callers preserve exact
    ``num_rows`` semantics.
    """

    def __init__(
        self,
        weight: EXL3EmbeddingWeight,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        num_rows: torch.Tensor | None = None,
    ) -> None:
        del name
        if output.ndim != 2 or output.shape[1] != weight.hidden_size or output.dtype != torch.bfloat16:
            raise ValueError(
                f"PreparedEXL3Embedding requires BF16 [rows, {weight.hidden_size}] output, got {output.dtype} {tuple(output.shape)}"
            )
        self.weight = weight
        self.ids = ids
        self.output: torch.Tensor | None = output
        self.num_rows = num_rows
        self.output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._dummy_num_rows = _session_state(session).device_shared(weight.device)["dummy_scale"][:1]
        rows = int(output.shape[0])
        groups = int(weight.signs.shape[0])
        self._grid = (rows, groups, 1)
        self._base_options = dict(
            trellis_row_stride=int(weight.trellis.stride(0)),
            out_row_stride=int(output.stride(0)),
            HIDDEN=int(weight.hidden_size),
            GROUPS=groups,
            WORDS_PER_GROUP=int(weight.words_per_group),
            num_warps=4,
        )
        nr_probe = self._dummy_num_rows if num_rows is None else num_rows
        self._compiled_no_num_rows = prepare_triton(
            _exl3_embed_k4_kernel,
            (weight.trellis, weight.signs, ids, nr_probe, output),
            self._grid,
            HAS_NUM_ROWS=False,
            **self._base_options,
        ).compiled
        self._compiled_with_num_rows = prepare_triton(
            _exl3_embed_k4_kernel,
            (weight.trellis, weight.signs, ids, nr_probe, output),
            self._grid,
            HAS_NUM_ROWS=True,
            **self._base_options,
        ).compiled

    def functional(self, *, session: PreparationSession, dynamic_inputs: bool = False) -> PreparedEXL3Embedding:
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        if dynamic_inputs:
            self.ids = self.num_rows = None
        return self

    def __call__(
        self,
        ids: torch.Tensor | None = None,
        *,
        token_ids: torch.Tensor | None = None,
        num_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_ids is not None:
            if ids is not None:
                raise ValueError("embedding token IDs must be supplied once")
            ids = token_ids
        ids = self.ids if ids is None else ids
        assert ids is not None
        effective_num_rows = self.num_rows if num_rows is None else num_rows
        output = self.output
        if output is None:
            assert self.output_layout is not None
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=ids.device)
        has_num_rows = effective_num_rows is not None
        compiled = self._compiled_with_num_rows if has_num_rows else self._compiled_no_num_rows
        nr_arg = effective_num_rows if has_num_rows else self._dummy_num_rows
        launch_triton(
            _exl3_embed_k4_kernel,
            compiled,
            (self.weight.trellis, self.weight.signs, ids, nr_arg, output),
            self._grid,
            HAS_NUM_ROWS=has_num_rows,
            **self._base_options,
        )
        return output


# ---------------------------------------------------------------------------
# 3. EXL3 Routed MoE Experts Weight + Prepared Pipeline
# ---------------------------------------------------------------------------


@weight_container(("w1_trellis", "w1_suh", "w1_svh", "w2_trellis", "w2_suh", "w2_svh"))
@dataclass(frozen=True)
class EXL3RoutedExpertsWeight:
    """Resident stacked EXL3 MUL1 routed expert weights for ungated clamped-ReLU^2 MoE."""

    w1_trellis: torch.Tensor  # [E, H//16, I//16, 16*w1_bits] int16
    w1_suh: torch.Tensor      # [E, H] float16
    w1_svh: torch.Tensor      # [E, I] float16
    w2_trellis: torch.Tensor  # [E, I//16, H//16, 16*w2_bits] int16
    w2_suh: torch.Tensor      # [E, I] float16
    w2_svh: torch.Tensor      # [E, H] float16
    w1_bits: int | float
    w2_bits: int | float
    num_experts: int
    hidden_size: int
    intermediate_size: int
    clamp_scale: float = 16.0
    codebook: str = "mul1"

    @property
    def device(self) -> torch.device:
        return self.w1_trellis.device


@weight_container((
    "gate_trellis", "gate_suh", "gate_svh",
    "up_trellis", "up_suh", "up_svh",
    "down_trellis", "down_suh", "down_svh",
))
@dataclass(frozen=True)
class EXL3SwiGLURoutedExpertsWeight:
    """Resident stacked EXL3 MUL1 SwiGLU routed expert weights."""

    gate_trellis: torch.Tensor  # [E, H//16, I//16, 16*gate_bits] int16
    gate_suh: torch.Tensor      # [E, H] float16
    gate_svh: torch.Tensor      # [E, I] float16
    up_trellis: torch.Tensor    # [E, H//16, I//16, 16*up_bits] int16
    up_suh: torch.Tensor        # [E, H] float16
    up_svh: torch.Tensor        # [E, I] float16
    down_trellis: torch.Tensor  # [E, I//16, H//16, 16*down_bits] int16
    down_suh: torch.Tensor      # [E, I] float16
    down_svh: torch.Tensor      # [E, H] float16
    gate_bits: int | float
    up_bits: int | float
    down_bits: int | float
    num_experts: int
    hidden_size: int
    intermediate_size: int
    codebook: str = "mul1"

    @property
    def device(self) -> torch.device:
        return self.gate_trellis.device


class PreparedEXL3RoutedExperts:
    """Prepared CUDA-graph-safe EXL3 routed MoE pipeline.

    On ``compute_capability < (9, 0)`` with ``tokens <= 8``, dispatches to the
    2-kernel fused ``b12x`` ``exl3_small_m_moe`` path. Otherwise executes:
      1. ``pack_topk_routes_by_expert`` on ``topk_ids.reshape(T*K, 1)``
      2. ``had_r_128_expert_pre`` (gather latent * w1_suh[e] -> H128 -> FP16)
      3. W1 ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      4. ``had_r_128_expert_clamped_relu2_bridge`` (post-W1 H128 * w1_svh -> clamped_relu2 -> * w2_suh -> pre-W2 H128)
      5. W2 ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      6. ``had_r_128_expert_post_reduce`` (post-W2 H128 * w2_svh * topk_weights, summed over k -> BF16)
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3RoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        reserve_sms: int = 0,
    ) -> None:
        if hidden.ndim != 2 or output.shape != hidden.shape or hidden.shape[1] != weights.hidden_size:
            raise ValueError(
                f"{name}: PreparedEXL3RoutedExperts requires matching 2D [T, {weights.hidden_size}] "
                f"hidden and output tensors, got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if topk_ids.ndim != 2 or topk_ids.shape[0] != hidden.shape[0] or topk_weights.shape != topk_ids.shape:
            raise ValueError(
                f"{name}: PreparedEXL3RoutedExperts requires [T, K] topk_ids and topk_weights matching "
                f"T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
            )
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
        ):
            raise ValueError(f"{name}: PreparedEXL3RoutedExperts inputs and output must share one device")

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.num_experts = int(weights.num_experts)
        self.top_k = int(topk_ids.shape[1])
        self.tk = self.tokens * self.top_k
        self.clamp_scale = float(weights.clamp_scale)
        self.hidden_dtype = hidden.dtype
        self.output_dtype = output.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._moe_block_size = 16

        props = torch.cuda.get_device_properties(self.device)
        total_sms = int(props.multi_processor_count)
        self._sms = max(1, total_sms - int(reserve_sms))
        self._max_smem = int(props.shared_memory_per_block_optin)

        state = _session_state(session)
        self._state = state
        self._pool = state.moe_pool(self.device, workspace)
        self._locks = self._pool.locks

        self._use_small_m = (
            int(props.major) < 9
            and self.tokens <= 8
            and self.hidden_size % 128 == 0
            and self.intermediate_size % 128 == 0
            and str(weights.codebook).strip().lower() == "mul1"
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and output.dtype in (torch.bfloat16, torch.float16)
        )

        self._pre_in: torch.Tensor | None = None
        self._w1_out: torch.Tensor | None = None
        self._w2_in: torch.Tensor | None = None
        self._w2_out: torch.Tensor | None = None
        self._ones_w: torch.Tensor | None = None
        self._sorted_idx: torch.Tensor | None = None
        self._expert_ids: torch.Tensor | None = None
        self._num_post: torch.Tensor | None = None
        self._expert_offsets: torch.Tensor | None = None
        self._expert_counts: torch.Tensor | None = None
        self._small_m_partials: torch.Tensor | None = None
        self._small_m_counters: torch.Tensor | None = None
        self._small_m_w1 = None
        self._small_m_w2 = None
        self._small_m_w2_sk = 1
        self._w1_launch = None
        self._w2_launch = None
        self._w1_grid_x = 0
        self._w2_grid_x = 0
        self._dummy_i32: torch.Tensor | None = None
        self._dummy_global: torch.Tensor | None = None
        self._w1_b_flat: torch.Tensor | None = None
        self._w2_b_flat: torch.Tensor | None = None

        if self._use_small_m:
            from b12x.moe._shared.kernels.exl3_small_m_moe import (
                choose_moe_small_m_schedule,
                compile_moe_small_m_w1_bridge,
                compile_moe_small_m_w2_reduce,
            )

            dev_idx = _device_index(self.device)
            in_dtype_name = "bfloat16" if hidden.dtype == torch.bfloat16 else "float16"
            out_dtype_name = "bfloat16" if output.dtype == torch.bfloat16 else "float16"
            w1_wk, w2_wk, w2_sk = choose_moe_small_m_schedule(
                tokens=self.tokens,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                sms=self._sms,
            )
            self._small_m_w2_sk = w2_sk
            small_m_partials_elems = self.tk * w2_sk * self.hidden_size + max(
                4096, self.tokens * (self.hidden_size // 128)
            )
            self._max_m_blocks = self._pool.reserve(
                tk=self.tk,
                hidden=self.hidden_size,
                inter=self.intermediate_size,
                num_experts=self.num_experts,
                moe_block_size=self._moe_block_size,
                small_m_c_tmp_elems=small_m_partials_elems,
            )
            self._small_m_w1 = compile_moe_small_m_w1_bridge(
                self.hidden_size,
                self.intermediate_size,
                self.top_k,
                weights.w1_bits,
                in_dtype_name,
                dev_idx,
                warps_k=w1_wk,
            )
            self._small_m_w2 = compile_moe_small_m_w2_reduce(
                self.intermediate_size,
                self.hidden_size,
                self.top_k,
                weights.w2_bits,
                out_dtype_name,
                dev_idx,
                warps_k=w2_wk,
                split_k=w2_sk,
            )
            register_finalizer(session, self._finalize)
            return

        self._max_m_blocks = self._pool.reserve(
            tk=self.tk,
            hidden=self.hidden_size,
            inter=self.intermediate_size,
            num_experts=self.num_experts,
            moe_block_size=self._moe_block_size,
        )
        register_finalizer(session, self._finalize)

    def _prepare_w4a16(self) -> None:
        if self._use_small_m or self._w1_launch is not None:
            return
        assert self._pool.c_tmp is not None

        from b12x.moe._shared.kernels.w4a16.kernel.gemm_launch import _compile_w4a16_gemm_launch
        from b12x.moe._shared.kernels.w4a16.kernel.execution import pack_topk_routes_by_expert
        from b12x._lib.hadamard import (
            had_r_128_expert_clamped_relu2_bridge,
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
        )

        # Compile W1 and W2 W4A16 trellis GEMM kernels once pool capacity is finalized (before session.freeze()).
        route_slots = self._max_m_blocks * self._moe_block_size
        self._w1_launch = _compile_w4a16_gemm_launch(
            size_m=self.tk,
            size_n=self.intermediate_size,
            size_k=self.hidden_size,
            num_experts=self.num_experts,
            top_k=1,
            mul_topk_weights=False,
            moe_block_size=self._moe_block_size,
            max_m_blocks=self._max_m_blocks,
            element_dtype="fp16",
            packed_route_indices=None,
            route_slots=route_slots,
            sms=self._sms,
            max_shared_mem=self._max_smem,
            device=self.device,
            c_tmp=self._pool.c_tmp,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            trellis_bits=self.weights.w1_bits,
            trellis_codebook=self.weights.codebook,
        )
        self._w2_launch = _compile_w4a16_gemm_launch(
            size_m=self.tk,
            size_n=self.hidden_size,
            size_k=self.intermediate_size,
            num_experts=self.num_experts,
            top_k=1,
            mul_topk_weights=False,
            moe_block_size=self._moe_block_size,
            max_m_blocks=self._max_m_blocks,
            element_dtype="fp16",
            packed_route_indices=None,
            route_slots=route_slots,
            sms=self._sms,
            max_shared_mem=self._max_smem,
            device=self.device,
            c_tmp=self._pool.c_tmp,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            trellis_bits=self.weights.w2_bits,
            trellis_codebook=self.weights.codebook,
        )

        self._w1_grid_x = min(
            self._sms * int(self._w1_launch.kernel.blocks_per_sm),
            max(self._max_m_blocks * (self.intermediate_size // int(self._w1_launch.kernel.tile_n)), 1),
        )
        self._w2_grid_x = min(
            self._sms * int(self._w2_launch.kernel.blocks_per_sm),
            max(self._max_m_blocks * (self.hidden_size // int(self._w2_launch.kernel.tile_n)), 1),
        )

        shared = self._state.device_shared(self.device)
        self._dummy_i32 = shared["dummy_scale"]
        self._dummy_global = self._state.device_global_ones(self.device, self.num_experts)
        self._w1_b_flat = self.weights.w1_trellis.view(torch.int32).reshape(-1)
        self._w2_b_flat = self.weights.w2_trellis.view(torch.int32).reshape(-1)

        # Pre-compile route packing and Hadamard boundary kernels before session.freeze(),
        # reusing bound caller scratch tensors when present to avoid transient allocations
        # inside CoreStorage.retained_storage().
        assert self._pre_in is not None and self._w1_out is not None and self._w2_in is not None and self._w2_out is not None
        assert self._sorted_idx is not None and self._expert_ids is not None and self._num_post is not None
        assert self._expert_offsets is not None and self._expert_counts is not None
        if self.topk_ids is not None:
            self.topk_ids.zero_()
            warm_ids = self.topk_ids
        else:
            warm_ids = torch.zeros((self.tokens, self.top_k), dtype=self.topk_ids_dtype, device=self.device)
        if self.topk_weights is not None:
            self.topk_weights.zero_()
            warm_w = self.topk_weights
        else:
            warm_w = torch.zeros((self.tokens, self.top_k), dtype=self.topk_weights_dtype, device=self.device)
        if self.hidden is not None:
            self.hidden.zero_()
            warm_x = self.hidden
        else:
            warm_x = torch.zeros((self.tokens, self.hidden_size), dtype=self.hidden_dtype, device=self.device)
        warm_out = (
            self.output
            if self.output is not None
            else torch.empty((self.tokens, self.hidden_size), dtype=self.output_dtype, device=self.device)
        )
        pack_topk_routes_by_expert(
            warm_ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
        )
        had_r_128_expert_pre(warm_x, self._pre_in, self.weights.w1_suh, warm_ids)
        had_r_128_expert_clamped_relu2_bridge(
            self._w1_out, self._w2_in, self.weights.w1_svh, self.weights.w2_suh, warm_ids, clamp_scale=self.clamp_scale
        )
        had_r_128_expert_post_reduce(self._w2_out, warm_out, self.weights.w2_svh, warm_ids, warm_w)

    def _bind_views(self) -> None:
        tk, h, inter = self.tk, self.hidden_size, self.intermediate_size
        assert self._pool.c_tmp is not None
        if self._use_small_m:
            from b12x.moe._shared.kernels.exl3_small_m_moe import get_moe_small_m_counters

            assert self._pool.w2_in is not None
            self._w2_in = self._pool.w2_in[: tk * inter].view(tk, inter)
            self._small_m_partials = self._pool.c_tmp[: tk * self._small_m_w2_sk * h].view(
                tk * self._small_m_w2_sk, h
            )
            self._small_m_counters = get_moe_small_m_counters(
                self.device,
                self._pool.c_tmp,
                self.tokens * (self.hidden_size // 128),
            )
            return
        slots = self._max_m_blocks * self._moe_block_size
        assert self._pool.pre_in is not None and self._pool.w2_out is not None
        assert self._pool.w1_out is not None and self._pool.w2_in is not None
        assert self._pool.ones_w is not None
        assert self._pool.packed_route_indices is not None and self._pool.block_expert_ids is not None
        assert self._pool.packed_route_count is not None
        assert self._pool.expert_offsets is not None and self._pool.expert_counts is not None
        self._pre_in = self._pool.pre_in[: tk * h].view(tk, h)
        self._w1_out = self._pool.w1_out[: tk * inter].view(tk, inter)
        self._w2_in = self._pool.w2_in[: tk * inter].view(tk, inter)
        self._w2_out = self._pool.w2_out[: tk * h].view(tk, h)
        self._ones_w = self._pool.ones_w[:tk].view(tk, 1)
        self._sorted_idx = self._pool.packed_route_indices[:slots]
        self._expert_ids = self._pool.block_expert_ids[: self._max_m_blocks]
        self._num_post = self._pool.packed_route_count
        self._expert_offsets = self._pool.expert_offsets[: self.num_experts + 1]
        self._expert_counts = self._pool.expert_counts[: self.num_experts]

    def _views_stale(self) -> bool:
        if self._pool.c_tmp is None:
            return True
        if self._use_small_m:
            if (
                self._w2_in is None
                or self._pool.w2_in is None
                or self._small_m_partials is None
                or self._small_m_counters is None
            ):
                return True
            if self._w2_in.untyped_storage().data_ptr() != self._pool.w2_in.untyped_storage().data_ptr():
                return True
            if self._small_m_partials.untyped_storage().data_ptr() != self._pool.c_tmp.untyped_storage().data_ptr():
                return True
            return False
        if self._w1_launch is None or self._w2_launch is None:
            return True
        pairs = (
            (self._pre_in, self._pool.pre_in),
            (self._w1_out, self._pool.w1_out),
            (self._w2_in, self._pool.w2_in),
            (self._w2_out, self._pool.w2_out),
            (self._ones_w, self._pool.ones_w),
            (self._sorted_idx, self._pool.packed_route_indices),
            (self._expert_ids, self._pool.block_expert_ids),
            (self._num_post, self._pool.packed_route_count),
            (self._expert_offsets, self._pool.expert_offsets),
            (self._expert_counts, self._pool.expert_counts),
        )
        for view, backing in pairs:
            if view is None or backing is None:
                return True
            if view.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr():
                return True
        return False

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_views()
        self._prepare_w4a16()

    def functional(self, *, session: PreparationSession) -> PreparedEXL3RoutedExperts:
        del session
        if self.output is not None:
            self._output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = torch.empty_strided(shape, stride, dtype=dtype, device=self.device) if output is None else output
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.hidden_dtype} "
                f"{(self.tokens, self.hidden_size)} hidden on {self.device}, "
                f"got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.topk_ids_dtype} "
                f"{(self.tokens, self.top_k)} topk_ids on {self.device}, "
                f"got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.topk_weights_dtype} "
                f"{(self.tokens, self.top_k)} topk_weights on {self.device}, "
                f"got {wts.dtype} {tuple(wts.shape)} on {wts.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.output_dtype} "
                f"{(self.tokens, self.hidden_size)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if self._views_stale():
            self._finalize()

        if self._use_small_m:
            from b12x.moe._shared.kernels.exl3_small_m_moe import run_moe_small_m

            assert self._w2_in is not None and self._small_m_partials is not None and self._small_m_counters is not None
            return run_moe_small_m(
                hidden=x,
                w1_suh=self.weights.w1_suh,
                w1_trellis=self.weights.w1_trellis,
                w1_svh=self.weights.w1_svh,
                w2_suh=self.weights.w2_suh,
                w2_trellis=self.weights.w2_trellis,
                w2_svh=self.weights.w2_svh,
                topk_ids=ids,
                topk_weights=wts,
                w2_in=self._w2_in,
                partials=self._small_m_partials,
                counters=self._small_m_counters,
                output=dst,
                clamp_scale=self.clamp_scale,
                w1_compiled=self._small_m_w1,
                w2_compiled=self._small_m_w2,
            )

        import cutlass
        import cutlass.cute as cute
        from b12x._lib.utils.device import current_cuda_stream
        from b12x._lib.utils.pointers import make_ptr
        from b12x._lib.hadamard import (
            had_r_128_expert_clamped_relu2_bridge,
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.execution import pack_topk_routes_by_expert

        assert self._pool.c_tmp is not None and self._w1_launch is not None and self._w2_launch is not None
        assert self._pre_in is not None and self._w1_out is not None and self._w2_in is not None and self._w2_out is not None
        assert self._sorted_idx is not None and self._expert_ids is not None and self._num_post is not None
        assert self._ones_w is not None and self._expert_offsets is not None and self._expert_counts is not None

        stream = current_cuda_stream()
        # 1. Pack (T*K, 1) routes by expert
        pack_topk_routes_by_expert(
            ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
            stream=stream,
        )
        # 2. Pre-W1 per-expert suh * H128
        had_r_128_expert_pre(x, self._pre_in, self.weights.w1_suh, ids)
        # 3. W1 EXL3 trellis GEMM (uses finalized stream-local c_tmp and disjoint stream locks)
        p_pre = make_ptr(cutlass.Float16, self._pre_in.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        p_w1_out = make_ptr(cutlass.Float16, self._w1_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        self._w1_launch.kernel.compiled(
            p_pre,
            p_pre,
            self._w1_b_flat,
            p_w1_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._w1_grid_x,
            stream,
        )
        # 4. Fused post-W1 H128 * w1_svh -> clamped_relu2 -> * w2_suh -> pre-W2 H128
        had_r_128_expert_clamped_relu2_bridge(
            self._w1_out,
            self._w2_in,
            self.weights.w1_svh,
            self.weights.w2_suh,
            ids,
            clamp_scale=self.clamp_scale,
        )
        # 5. W2 EXL3 trellis GEMM
        p_w2_in = make_ptr(cutlass.Float16, self._w2_in.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        p_w2_out = make_ptr(cutlass.Float16, self._w2_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        self._w2_launch.kernel.compiled(
            p_w2_in,
            p_w2_in,
            self._w2_b_flat,
            p_w2_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._w2_grid_x,
            stream,
        )
        # 6. Fused post-W2 H128 * w2_svh * topk_weights + sum over k -> BF16
        had_r_128_expert_post_reduce(self._w2_out, dst, self.weights.w2_svh, ids, wts)
        return dst


class PreparedEXL3SwiGLURoutedExperts:
    """Prepared CUDA-graph-safe EXL3 SwiGLU routed MoE pipeline.

    On ``compute_capability < (9, 0)`` with ``tokens <= 8``, dispatches to the
    fused ``b12x`` ``exl3_small_m_moe`` SwiGLU path. Otherwise executes:
      1. ``pack_topk_routes_by_expert`` on ``topk_ids.reshape(T*K, 1)``
      2. ``had_r_128_expert_pre`` (gather hidden * gate_suh -> H128 -> FP16)
      3. Gate ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      4. ``had_r_128_expert_pre`` (gather hidden * up_suh -> H128 -> FP16)
      5. Up ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      6. ``had_r_128_expert_swiglu_bridge`` (post-gate/up H128 -> SiLU(gate) * up -> * down_suh -> pre-down H128)
      7. Down ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      8. ``had_r_128_expert_post_reduce`` (post-down H128 * down_svh * topk_weights, summed over k -> output)
    """

    _moe_block_size = 16

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3SwiGLURoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        reserve_sms: int = 0,
    ) -> None:
        if hidden.ndim != 2 or output.shape != hidden.shape or hidden.shape[1] != weights.hidden_size:
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts requires matching 2D [{weights.hidden_size}] "
                f"hidden and output tensors, got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if topk_ids.ndim != 2 or topk_ids.shape[0] != hidden.shape[0] or topk_weights.shape != topk_ids.shape:
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts requires [T, K] topk_ids and topk_weights matching "
                f"T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
            )
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
        ):
            raise ValueError(f"{name}: PreparedEXL3SwiGLURoutedExperts inputs and output must share one device")
        if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
            raise TypeError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts requires int32 topk_ids and float32 topk_weights"
            )
        if (
            weights.hidden_size <= 0
            or weights.intermediate_size <= 0
            or weights.hidden_size % 128
            or weights.intermediate_size % 128
            or weights.num_experts <= 0
        ):
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts requires positive 128-aligned expert dimensions, "
                f"got hidden={weights.hidden_size} intermediate={weights.intermediate_size} "
                f"experts={weights.num_experts}"
            )
        if str(weights.codebook).strip().lower() != "mul1":
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts supports the mul1 codebook only, "
                f"got {weights.codebook!r}"
            )

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.num_experts = int(weights.num_experts)
        self.top_k = int(topk_ids.shape[1])
        self.tk = self.tokens * self.top_k
        self.hidden_dtype = hidden.dtype
        self.output_dtype = output.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        props = torch.cuda.get_device_properties(self.device)
        total_sms = int(props.multi_processor_count)
        self._sms = max(1, total_sms - int(reserve_sms))
        self._max_smem = int(getattr(props, "shared_memory_per_block_optin", 0))

        state = _session_state(session)
        self._state = state
        self._pool = state.moe_pool(self.device, workspace)
        self._locks = self._pool.locks

        self._use_small_m = (
            int(getattr(props, "major", 0)) < 9
            and self.tokens <= 8
            and self.hidden_size % 128 == 0
            and self.intermediate_size % 128 == 0
            and str(weights.codebook).strip().lower() == "mul1"
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and output.dtype in (torch.bfloat16, torch.float16)
        )

        self._pre_in: torch.Tensor | None = None
        self._gate_out: torch.Tensor | None = None
        self._up_out: torch.Tensor | None = None
        self._down_in: torch.Tensor | None = None
        self._down_out: torch.Tensor | None = None
        self._ones_w: torch.Tensor | None = None
        self._sorted_idx: torch.Tensor | None = None
        self._expert_ids: torch.Tensor | None = None
        self._num_post: torch.Tensor | None = None
        self._expert_offsets: torch.Tensor | None = None
        self._expert_counts: torch.Tensor | None = None
        self._small_m_partials: torch.Tensor | None = None
        self._small_m_counters: torch.Tensor | None = None
        self._small_m_w13 = None
        self._small_m_w2 = None
        self._small_m_w2_sk = 1
        self._gate_launch = None
        self._up_launch = None
        self._down_launch = None
        self._gate_grid_x = 0
        self._up_grid_x = 0
        self._down_grid_x = 0
        self._dummy_i32: torch.Tensor | None = None
        self._dummy_global: torch.Tensor | None = None
        self._gate_b_flat: torch.Tensor | None = None
        self._up_b_flat: torch.Tensor | None = None
        self._down_b_flat: torch.Tensor | None = None

        if self._use_small_m:
            from b12x.moe._shared.kernels.exl3_small_m_moe import (
                choose_moe_small_m_schedule,
                prepare_exl3_small_m_swiglu_moe,
            )

            dev_idx = _device_index(self.device)
            in_dtype_name = "bfloat16" if hidden.dtype == torch.bfloat16 else "float16"
            out_dtype_name = "bfloat16" if output.dtype == torch.bfloat16 else "float16"
            w13_wk, _w2_wk, w2_sk = choose_moe_small_m_schedule(
                tokens=self.tokens,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                sms=self._sms,
            )
            self._small_m_w2_sk = w2_sk
            small_m_partials_elems = self.tk * w2_sk * self.hidden_size + max(
                4096, self.tokens * (self.hidden_size // 128)
            )
            self._max_m_blocks = self._pool.reserve(
                tk=self.tk,
                hidden=self.hidden_size,
                inter=self.intermediate_size,
                num_experts=self.num_experts,
                moe_block_size=self._moe_block_size,
                small_m_c_tmp_elems=small_m_partials_elems,
            )
            self._small_m_w13, self._small_m_w2 = prepare_exl3_small_m_swiglu_moe(
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                gate_bits=weights.gate_bits,
                up_bits=weights.up_bits,
                down_bits=weights.down_bits,
                in_dtype_name=in_dtype_name,
                out_dtype_name=out_dtype_name,
                device_ordinal=dev_idx,
                warps_k=w13_wk,
                split_k=w2_sk,
            )
            register_finalizer(session, self._finalize)
            return

        self._max_m_blocks = self._pool.reserve(
            tk=self.tk,
            hidden=self.hidden_size,
            inter=self.intermediate_size,
            num_experts=self.num_experts,
            moe_block_size=self._moe_block_size,
        )
        register_finalizer(session, self._finalize)

    def _prepare_w4a16(self) -> None:
        if self._use_small_m or self._gate_launch is not None:
            return
        assert self._pool.c_tmp is not None

        from b12x._lib.hadamard import (
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
            had_r_128_expert_swiglu_bridge,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.execution import pack_topk_routes_by_expert
        from b12x.moe._shared.kernels.w4a16.kernel.gemm_launch import _compile_w4a16_gemm_launch

        route_slots = self._max_m_blocks * self._moe_block_size
        common = dict(
            size_m=self.tk,
            num_experts=self.num_experts,
            top_k=1,
            mul_topk_weights=False,
            moe_block_size=self._moe_block_size,
            max_m_blocks=self._max_m_blocks,
            element_dtype="fp16",
            packed_route_indices=None,
            route_slots=route_slots,
            sms=self._sms,
            max_shared_mem=self._max_smem,
            device=self.device,
            c_tmp=self._pool.c_tmp,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            trellis_codebook="mul1",
        )
        self._gate_launch = _compile_w4a16_gemm_launch(
            **common,
            size_n=self.intermediate_size,
            size_k=self.hidden_size,
            trellis_bits=self.weights.gate_bits,
        )
        self._up_launch = _compile_w4a16_gemm_launch(
            **common,
            size_n=self.intermediate_size,
            size_k=self.hidden_size,
            trellis_bits=self.weights.up_bits,
        )
        self._down_launch = _compile_w4a16_gemm_launch(
            **common,
            size_n=self.hidden_size,
            size_k=self.intermediate_size,
            trellis_bits=self.weights.down_bits,
        )
        self._gate_grid_x = min(
            self._sms * int(self._gate_launch.kernel.blocks_per_sm),
            max(self._max_m_blocks * (self.intermediate_size // int(self._gate_launch.kernel.tile_n)), 1),
        )
        self._up_grid_x = min(
            self._sms * int(self._up_launch.kernel.blocks_per_sm),
            max(self._max_m_blocks * (self.intermediate_size // int(self._up_launch.kernel.tile_n)), 1),
        )
        self._down_grid_x = min(
            self._sms * int(self._down_launch.kernel.blocks_per_sm),
            max(self._max_m_blocks * (self.hidden_size // int(self._down_launch.kernel.tile_n)), 1),
        )

        shared = self._state.device_shared(self.device)
        self._dummy_i32 = shared["dummy_scale"]
        self._dummy_global = self._state.device_global_ones(self.device, self.num_experts)
        self._gate_b_flat = self.weights.gate_trellis.view(torch.int32).reshape(-1)
        self._up_b_flat = self.weights.up_trellis.view(torch.int32).reshape(-1)
        self._down_b_flat = self.weights.down_trellis.view(torch.int32).reshape(-1)

        assert self._pre_in is not None and self._gate_out is not None and self._up_out is not None
        assert self._down_in is not None and self._down_out is not None
        assert self._sorted_idx is not None and self._expert_ids is not None and self._num_post is not None
        assert self._expert_offsets is not None and self._expert_counts is not None
        if self.topk_ids is not None:
            self.topk_ids.zero_()
            warm_ids = self.topk_ids
        else:
            warm_ids = torch.zeros((self.tokens, self.top_k), dtype=self.topk_ids_dtype, device=self.device)
        if self.topk_weights is not None:
            self.topk_weights.zero_()
            warm_w = self.topk_weights
        else:
            warm_w = torch.zeros((self.tokens, self.top_k), dtype=self.topk_weights_dtype, device=self.device)
        if self.hidden is not None:
            self.hidden.zero_()
            warm_x = self.hidden
        else:
            warm_x = torch.zeros((self.tokens, self.hidden_size), dtype=self.hidden_dtype, device=self.device)
        warm_out = (
            self.output
            if self.output is not None
            else torch.empty((self.tokens, self.hidden_size), dtype=self.output_dtype, device=self.device)
        )
        self._pre_in.zero_()
        self._gate_out.zero_()
        self._up_out.zero_()
        self._down_in.zero_()
        self._down_out.zero_()
        pack_topk_routes_by_expert(
            warm_ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
        )
        had_r_128_expert_pre(warm_x, self._pre_in, self.weights.gate_suh, warm_ids)
        had_r_128_expert_pre(warm_x, self._pre_in, self.weights.up_suh, warm_ids)
        had_r_128_expert_swiglu_bridge(
            self._gate_out,
            self._up_out,
            self.weights.gate_svh,
            self.weights.up_svh,
            self.weights.down_suh,
            warm_ids,
            self._down_in,
        )
        had_r_128_expert_post_reduce(self._down_out, warm_out, self.weights.down_svh, warm_ids, warm_w)

    def _bind_views(self) -> None:
        tk, h, inter = self.tk, self.hidden_size, self.intermediate_size
        assert self._pool.c_tmp is not None
        if self._use_small_m:
            from b12x.moe._shared.kernels.exl3_small_m_moe import get_moe_small_m_counters

            assert self._pool.w2_in is not None
            self._down_in = self._pool.w2_in[: tk * inter].view(tk, inter)
            self._small_m_partials = self._pool.c_tmp[: tk * self._small_m_w2_sk * h].view(
                tk * self._small_m_w2_sk, h
            )
            self._small_m_counters = get_moe_small_m_counters(
                self.device,
                self._pool.c_tmp,
                self.tokens * (self.hidden_size // 128),
            )
            return
        slots = self._max_m_blocks * self._moe_block_size
        assert self._pool.pre_in is not None
        assert self._pool.w1_out is not None and self._pool.up_out is not None
        assert self._pool.w2_in is not None and self._pool.w2_out is not None
        assert self._pool.ones_w is not None
        assert self._pool.packed_route_indices is not None and self._pool.block_expert_ids is not None
        assert self._pool.packed_route_count is not None
        assert self._pool.expert_offsets is not None and self._pool.expert_counts is not None
        self._pre_in = self._pool.pre_in[: tk * h].view(tk, h)
        self._gate_out = self._pool.w1_out[: tk * inter].view(tk, inter)
        self._up_out = self._pool.up_out[: tk * inter].view(tk, inter)
        self._down_in = self._pool.w2_in[: tk * inter].view(tk, inter)
        self._down_out = self._pool.w2_out[: tk * h].view(tk, h)
        self._ones_w = self._pool.ones_w[:tk].view(tk, 1)
        self._sorted_idx = self._pool.packed_route_indices[:slots]
        self._expert_ids = self._pool.block_expert_ids[: self._max_m_blocks]
        self._num_post = self._pool.packed_route_count
        self._expert_offsets = self._pool.expert_offsets[: self.num_experts + 1]
        self._expert_counts = self._pool.expert_counts[: self.num_experts]

    def _views_stale(self) -> bool:
        if self._pool.c_tmp is None:
            return True
        if self._use_small_m:
            if (
                self._down_in is None
                or self._pool.w2_in is None
                or self._small_m_partials is None
                or self._small_m_counters is None
            ):
                return True
            if self._down_in.untyped_storage().data_ptr() != self._pool.w2_in.untyped_storage().data_ptr():
                return True
            if self._small_m_partials.untyped_storage().data_ptr() != self._pool.c_tmp.untyped_storage().data_ptr():
                return True
            return False
        if self._gate_launch is None or self._up_launch is None or self._down_launch is None:
            return True
        pairs = (
            (self._pre_in, self._pool.pre_in),
            (self._gate_out, self._pool.w1_out),
            (self._up_out, self._pool.up_out),
            (self._down_in, self._pool.w2_in),
            (self._down_out, self._pool.w2_out),
            (self._ones_w, self._pool.ones_w),
            (self._sorted_idx, self._pool.packed_route_indices),
            (self._expert_ids, self._pool.block_expert_ids),
            (self._num_post, self._pool.packed_route_count),
            (self._expert_offsets, self._pool.expert_offsets),
            (self._expert_counts, self._pool.expert_counts),
        )
        for view, backing in pairs:
            if view is None or backing is None:
                return True
            if view.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr():
                return True
        return False

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_views()
        self._prepare_w4a16()

    def functional(self, *, session: PreparationSession) -> PreparedEXL3SwiGLURoutedExperts:
        del session
        if self.output is not None:
            self._output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = torch.empty_strided(shape, stride, dtype=dtype, device=self.device) if output is None else output
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.hidden_dtype} "
                f"{(self.tokens, self.hidden_size)} hidden on {self.device}, "
                f"got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.topk_ids_dtype} "
                f"{(self.tokens, self.top_k)} topk_ids on {self.device}, "
                f"got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.topk_weights_dtype} "
                f"{(self.tokens, self.top_k)} topk_weights on {self.device}, "
                f"got {wts.dtype} {tuple(wts.shape)} on {wts.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.output_dtype} "
                f"{(self.tokens, self.hidden_size)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if self._views_stale():
            self._finalize()

        # Padded rows beyond num_valid_tokens carry expert id -1 and weight 0.0
        # from PreparedRouter; keep -1 intact for pack_topk_routes_by_expert so
        # W4A16 GEMMs skip padded routes, while clamping ids >= 0 for sign/trellis
        # gather kernels to prevent negative-index OOB reads.
        safe_ids = ids.clamp(min=0) if num_valid_tokens is not None else ids

        if self._use_small_m:
            from b12x.moe._shared.kernels.exl3_small_m_moe import run_exl3_small_m_swiglu_moe

            assert self._down_in is not None and self._small_m_partials is not None and self._small_m_counters is not None
            return run_exl3_small_m_swiglu_moe(
                hidden=x,
                w_gate_suh=self.weights.gate_suh,
                w_gate_trellis=self.weights.gate_trellis,
                w_gate_svh=self.weights.gate_svh,
                w_up_suh=self.weights.up_suh,
                w_up_trellis=self.weights.up_trellis,
                w_up_svh=self.weights.up_svh,
                w_down_suh=self.weights.down_suh,
                w_down_trellis=self.weights.down_trellis,
                w_down_svh=self.weights.down_svh,
                topk_ids=safe_ids,
                topk_weights=wts,
                w2_in=self._down_in,
                partials=self._small_m_partials,
                counters=self._small_m_counters,
                output=dst,
                w13_compiled=self._small_m_w13,
                w2_compiled=self._small_m_w2,
            )

        import cutlass
        import cutlass.cute as cute
        from b12x._lib.hadamard import (
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
            had_r_128_expert_swiglu_bridge,
        )
        from b12x._lib.utils.device import current_cuda_stream
        from b12x._lib.utils.pointers import make_ptr
        from b12x.moe._shared.kernels.w4a16.kernel.execution import pack_topk_routes_by_expert

        assert self._pool.c_tmp is not None
        assert self._gate_launch is not None and self._up_launch is not None and self._down_launch is not None
        assert self._pre_in is not None and self._gate_out is not None and self._up_out is not None
        assert self._down_in is not None and self._down_out is not None
        assert self._sorted_idx is not None and self._expert_ids is not None and self._num_post is not None
        assert self._ones_w is not None and self._expert_offsets is not None and self._expert_counts is not None

        stream = current_cuda_stream()
        pack_topk_routes_by_expert(
            ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
            stream=stream,
        )
        p_pre = make_ptr(cutlass.Float16, self._pre_in.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        p_gate_out = make_ptr(cutlass.Float16, self._gate_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        p_up_out = make_ptr(cutlass.Float16, self._up_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        p_down_in = make_ptr(cutlass.Float16, self._down_in.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        p_down_out = make_ptr(cutlass.Float16, self._down_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

        had_r_128_expert_pre(x, self._pre_in, self.weights.gate_suh, safe_ids)
        self._gate_launch.kernel.compiled(
            p_pre,
            p_pre,
            self._gate_b_flat,
            p_gate_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._gate_grid_x,
            stream,
        )
        had_r_128_expert_pre(x, self._pre_in, self.weights.up_suh, safe_ids)
        self._up_launch.kernel.compiled(
            p_pre,
            p_pre,
            self._up_b_flat,
            p_up_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._up_grid_x,
            stream,
        )
        had_r_128_expert_swiglu_bridge(
            self._gate_out,
            self._up_out,
            self.weights.gate_svh,
            self.weights.up_svh,
            self.weights.down_suh,
            safe_ids,
            self._down_in,
        )
        self._down_launch.kernel.compiled(
            p_down_in,
            p_down_in,
            self._down_b_flat,
            p_down_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._down_grid_x,
            stream,
        )
        had_r_128_expert_post_reduce(self._down_out, dst, self.weights.down_svh, safe_ids, wts)
        return dst


__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_MUL1_SENTINEL",
    "EXL3EmbeddingWeight",
    "EXL3RoutedExpertsWeight",
    "EXL3SwiGLURoutedExpertsWeight",
    "EXL3TrellisWeight",
    "PreparedEXL3Embedding",
    "PreparedEXL3RoutedExperts",
    "PreparedEXL3SwiGLURoutedExperts",
    "TrellisProjection",
    "_exl3_bits_from_tile_i16",
    "_exl3_half_bits",
    "_normalize_exl3_bits",
    "exl3_bits_from_trellis",
    "is_exl3_quantization",
    "release_exl3_session_state",
    "validate_mul1_sentinel",
]
