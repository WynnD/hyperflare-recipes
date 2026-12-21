# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Mistral 5 persistent-storage accounting and MXFP8 scale handling."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import mxfp8_packed_bytes
from hyperflare_recipes.recipes.mistral5 import weights as weights_mod
from hyperflare_recipes.recipes.mistral5.config import GDPConfig, MoEConfig
from hyperflare_recipes.recipes.mistral5.recipe import (
    _FLASH_GDP_LAYERS,
    _FLASH_GDP_OUT_COLS,
    _FLASH_GDP_QKV_GATE_ROWS,
    _FLASH_HIDDEN_SIZE,
    _mxfp8_gdp_weight_savings,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5WeightLoader,
    RoutedMXFP4Weights,
    mxfp8_scale_exponents,
    quantize_bf16_with_qscale_to_mxfp8,
)


class _FakeCudaTensor(torch.Tensor):
    """CPU tensor subclass reporting ``is_cuda=True`` for CPU-only packer contract tests."""

    @property
    def is_cuda(self) -> bool:
        return True


class _RecordingAllocator:
    """CPU stand-in for ``persistent_empty`` that records every allocated storage block."""

    def __init__(self) -> None:
        self.allocations: list[tuple[int, tuple[int, ...], torch.dtype, int]] = []

    def __call__(self, shape, *, dtype, device) -> torch.Tensor:
        tensor = torch.empty(shape, dtype=dtype, device=device)
        storage_ptr = int(tensor.untyped_storage().data_ptr())
        self.allocations.append((storage_ptr, tuple(int(d) for d in shape), dtype, int(tensor.nbytes)))
        return tensor

    @property
    def total_bytes(self) -> int:
        return sum(nbytes for _, _, _, nbytes in self.allocations)

    def leaked_bytes(self, retained_tensors: list[torch.Tensor]) -> int:
        retained_ptrs = {int(t.untyped_storage().data_ptr()) for t in retained_tensors}
        return sum(nbytes for ptr, _, _, nbytes in self.allocations if ptr not in retained_ptrs)


@dataclass
class _StubMXFP8Rows:
    values: torch.Tensor
    scale_rows: torch.Tensor | None
    scale_mma: torch.Tensor


@dataclass
class _StubMXFP8LinearWeight:
    weight: _StubMXFP8Rows
    in_features: int
    padded_in_features: int
    out_features: int


def _stub_pack_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    recipe: str | None = None,
    allocate=None,
    k_alignment: int = 128,
    retain_scale_rows: bool = True,
) -> _StubMXFP8LinearWeight:
    """CPU mirror of ``b12x.gemm.blockscaled.pack_mxfp8_linear_weight`` ownership rules."""
    assert recipe == "mxfp8"
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    padded_in_features = ((in_features + k_alignment - 1) // k_alignment) * k_alignment
    scale_k = in_features // 32
    padded_scale_k = padded_in_features // 32
    alloc = torch.empty if allocate is None else allocate

    if allocate is not None and in_features == padded_in_features and weight.is_contiguous():
        weight_values = weight
    else:
        weight_values = alloc((out_features, padded_in_features), dtype=weight.dtype, device=weight.device)
        if in_features != padded_in_features:
            weight_values.zero_()
        weight_values[:, :in_features].copy_(weight)

    if allocate is not None and scale_k == padded_scale_k and scale.is_contiguous():
        scale_rows = scale
    else:
        sr_alloc = alloc if retain_scale_rows else torch.empty
        scale_rows = sr_alloc((out_features, padded_scale_k), dtype=torch.uint8, device=weight.device)
        if scale_k != padded_scale_k:
            scale_rows.fill_(127)
        scale_rows[:, :scale_k].copy_(scale)

    padded_rows = ((out_features + 127) // 128) * 128
    scale_mma = alloc((padded_rows, padded_scale_k), dtype=torch.uint8, device=weight.device)
    scale_mma.zero_()
    scale_mma[:out_features, :padded_scale_k].copy_(scale_rows)

    return _StubMXFP8LinearWeight(
        weight=_StubMXFP8Rows(
            values=weight_values,
            scale_rows=scale_rows.reshape(1, out_features, padded_scale_k) if retain_scale_rows else None,
            scale_mma=scale_mma,
        ),
        in_features=in_features,
        padded_in_features=padded_in_features,
        out_features=out_features,
    )


def _stub_prepare_experts_weights(*, plan, weights, allocate=None, **_kwargs):
    """CPU mirror of ``b12x`` ungated W4A8 in-place vs tail-padded repack allocation rules."""
    count = int(weights.w13.shape[0])
    local = int(weights.w13.shape[1])
    latent = int(weights.w2.shape[1])
    alloc = torch.empty if allocate is None else allocate

    def _repack_weight(src: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
        n_tiles = -(-size_n // 256)
        k_tiles = -(-size_k // 128)
        rp_shape = (n_tiles, k_tiles, 4, 8, 32, 4)
        rp_words = n_tiles * k_tiles * 4096
        has_tail = rp_words != size_n * (size_k // 8)
        if has_tail:
            out = alloc((count, rp_words), dtype=torch.int32, device=src.device)
            return out.view(count, *rp_shape)
        return src.view(torch.int32).view(count, *rp_shape)

    def _repack_scale(src: torch.Tensor, rows: int, k_dim: int) -> torch.Tensor:
        n_tiles = -(-rows // 256)
        k_tiles = -(-k_dim // 128)
        sfb_shape = (n_tiles, k_tiles, 32, 8)
        sfb_bytes = n_tiles * k_tiles * 32 * 8 * 4
        has_tail = sfb_bytes != rows * (k_dim // 32)
        if has_tail:
            out = alloc((count, sfb_bytes), dtype=torch.uint8, device=src.device)
            return out.view(torch.int32).view(count, *sfb_shape)
        return src.view(torch.int32).view(count, *sfb_shape)

    w1_fp4 = _repack_weight(weights.w13, size_n=local, size_k=latent)
    w1_blockscale = _repack_scale(weights.w13_block_scales, rows=local, k_dim=latent)
    w2_fp4 = _repack_weight(weights.w2, size_n=latent, size_k=local)
    w2_blockscale = _repack_scale(weights.w2_block_scales, rows=latent, k_dim=local)

    return SimpleNamespace(
        _impl=SimpleNamespace(
            plan=plan,
            w1_fp4=w1_fp4,
            w1_blockscale=w1_blockscale,
            w1_alphas=weights.w13_global_scales,
            w2_fp4=w2_fp4,
            w2_blockscale=w2_blockscale,
            w2_alphas=weights.w2_global_scales,
        ),
        input_ptrs={
            "w1": int(weights.w13.untyped_storage().data_ptr()),
            "s1": int(weights.w13_block_scales.untyped_storage().data_ptr()),
            "w2": int(weights.w2.untyped_storage().data_ptr()),
            "s2": int(weights.w2_block_scales.untyped_storage().data_ptr()),
            "ones": int(weights.w13_global_scales.untyped_storage().data_ptr()),
        },
    )


def _make_loader_for_moe(
    *,
    num_experts: int,
    expert_hidden_dim: int,
    expert_latent_dim: int,
    world_size: int,
    rank: int = 0,
    clamp_scale: float | None = 16.0,
) -> Mistral5WeightLoader:
    """Build a CPU ``Mistral5WeightLoader`` populated with synthetic MXFP4 routed experts."""
    moe = MoEConfig(
        num_experts=num_experts,
        num_experts_per_tok=1,
        num_expert_groups=1,
        num_expert_groups_per_tok=1,
        routed_scale=1.0,
        expert_hidden_dim=expert_hidden_dim,
        num_shared_experts=1,
        expert_latent_dim=expert_latent_dim,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        experts_fake_quant=None,
        renorm_strategy="NORMALIZED_SIGMOID",
        use_load_balancing_bias=True,
        router_bias_space="score",
        route_every_n=1,
        first_k_dense_replace=0,
    )
    cfg = SimpleNamespace(dim=256, squared_relu_tanh_clamp_scale=clamp_scale, moe=moe)

    sources: dict[str, torch.Tensor] = {}
    for e in range(num_experts):
        ep = f"layers.0.experts.{e}"
        sources[f"{ep}.w1.weight"] = torch.zeros((expert_hidden_dim, expert_latent_dim // 2), dtype=torch.uint8)
        sources[f"{ep}.w1.weight_scale"] = torch.full(
            (expert_hidden_dim, expert_latent_dim // 32), 127, dtype=torch.uint8
        )
        sources[f"{ep}.w2.weight"] = torch.zeros((expert_latent_dim, expert_hidden_dim // 2), dtype=torch.uint8)
        sources[f"{ep}.w2.weight_scale"] = torch.full(
            (expert_latent_dim, expert_hidden_dim // 32), 127, dtype=torch.uint8
        )

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(rank, world_size)
    loader.device = torch.device("cpu")
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    return loader


@pytest.mark.parametrize(
    ("label", "inter", "latent", "world_size", "expect_w1_persistent", "expect_w2_persistent"),
    [
        # Flash TP8: local=896 (896 % 256 == 128 != 0) has W1 tail; W2 (1536, 896) is 256x128 aligned.
        ("flash-tp8", 7168, 1536, 8, False, True),
        # Flash TP4: local=1792 (1792 % 256 == 0) and latent=1536 (1536 % 256 == 0) repack in place.
        ("flash-tp4", 7168, 1536, 4, True, True),
        # Nano TP1/TP2/TP4: local in {4096, 2048, 1024}, latent=768 -> both W1 and W2 repack in place.
        ("nano-tp1", 4096, 768, 1, True, True),
        ("nano-tp2", 4096, 768, 2, True, True),
        ("nano-tp4", 4096, 768, 4, True, True),
    ],
)
def test_load_routed_experts_zero_persistent_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    inter: int,
    latent: int,
    world_size: int,
    expect_w1_persistent: bool,
    expect_w2_persistent: bool,
) -> None:
    """Verify ``load_routed_experts`` avoids allocating discarded W4A8 tail inputs in persistent storage."""
    recorder = _RecordingAllocator()
    copy_calls: list[torch.Tensor] = []

    def _forbid_persistent_copy(t: torch.Tensor) -> torch.Tensor:
        copy_calls.append(t)
        raise AssertionError("load_routed_experts should allocate ones directly via persistent_empty")

    monkeypatch.setattr(weights_mod, "persistent_empty", recorder)
    monkeypatch.setattr(weights_mod, "persistent_copy", _forbid_persistent_copy)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(weights_mod, "prepare_experts_weights", _stub_prepare_experts_weights)

    loader = _make_loader_for_moe(
        num_experts=2,
        expert_hidden_dim=inter,
        expert_latent_dim=latent,
        world_size=world_size,
    )
    prepared = loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=False)

    assert not copy_calls
    persistent_ptrs = {ptr for ptr, _, _, _ in recorder.allocations}
    assert (prepared.input_ptrs["w1"] in persistent_ptrs) is expect_w1_persistent, label
    assert (prepared.input_ptrs["s1"] in persistent_ptrs) is expect_w1_persistent, label
    assert (prepared.input_ptrs["w2"] in persistent_ptrs) is expect_w2_persistent, label
    assert (prepared.input_ptrs["s2"] in persistent_ptrs) is expect_w2_persistent, label
    assert prepared.input_ptrs["ones"] in persistent_ptrs, label
    assert torch.equal(prepared._impl.w1_alphas, torch.ones((2,), dtype=torch.float32))

    retained = [
        prepared._impl.w1_fp4,
        prepared._impl.w1_blockscale,
        prepared._impl.w2_fp4,
        prepared._impl.w2_blockscale,
        prepared._impl.w1_alphas,
    ]
    assert recorder.leaked_bytes(retained) == 0, f"{label}: leaked persistent bytes"
    expected_retained_bytes = sum(t.nbytes for t in retained)
    assert recorder.total_bytes == expected_retained_bytes


def test_load_routed_experts_unprepared_and_temporary_allocations_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``prepare_b12x=False`` keeps logical buffers persistent and ``temporary=True`` uses zero persistent bytes."""
    loader = _make_loader_for_moe(
        num_experts=2,
        expert_hidden_dim=7168,
        expert_latent_dim=1536,
        world_size=8,
    )

    recorder_raw = _RecordingAllocator()
    monkeypatch.setattr(weights_mod, "persistent_empty", recorder_raw)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)
    raw = loader.load_routed_experts("layers.0", prepare_b12x=False, temporary=False)
    assert isinstance(raw, RoutedMXFP4Weights)
    retained_raw = [raw.w1_weight, raw.w1_scale, raw.w2_weight, raw.w2_scale]
    assert recorder_raw.leaked_bytes(retained_raw) == 0
    assert recorder_raw.total_bytes == sum(t.nbytes for t in retained_raw)

    recorder_temp = _RecordingAllocator()
    monkeypatch.setattr(weights_mod, "persistent_empty", recorder_temp)
    monkeypatch.setattr(weights_mod, "prepare_experts_weights", _stub_prepare_experts_weights)
    _ = loader.load_routed_experts("layers.0", prepare_b12x=True, temporary=True)
    assert recorder_temp.total_bytes == 0


@pytest.mark.parametrize(
    ("rows", "cols", "retain_scale_rows"),
    [
        (128, 256, False),
        (128, 256, True),
        (128, 160, False),
        (128, 160, True),
    ],
)
def test_quantize_bf16_with_qscale_to_mxfp8_zero_persistent_leak_cpu(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    cols: int,
    retain_scale_rows: bool,
) -> None:
    """Verify ``quantize_bf16_with_qscale_to_mxfp8`` never leaks unretained ``e8m0`` or unaligned ``qweight``."""
    import b12x.gemm.blockscaled as blockscaled_mod

    monkeypatch.setattr(blockscaled_mod, "pack_weight", _stub_pack_weight)
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)

    torch.manual_seed(0)
    weight = torch.randn((rows, cols), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    qscale = torch.full((rows, cols // 32), 0.5, dtype=torch.float32)

    recorder = _RecordingAllocator()
    packed = quantize_bf16_with_qscale_to_mxfp8(
        weight,
        qscale,
        allocate=recorder,
        retain_scale_rows=retain_scale_rows,
    )

    if retain_scale_rows:
        assert packed.weight.scale_rows is not None
        retained = [packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma]
    else:
        assert packed.weight.scale_rows is None
        retained = [packed.weight.values, packed.weight.scale_mma]

    assert recorder.leaked_bytes(retained) == 0
    assert recorder.total_bytes == sum(t.nbytes for t in retained)


def test_loaders_pass_retain_scale_rows_false_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``load_mxfp8_linear_group`` and ``load_gdp`` disable retained ``scale_rows`` on linear weights."""
    mxfp8_calls: list[dict[str, object]] = []
    gdp_calls: list[dict[str, object]] = []

    def _capture_qscale(weight, qscale, **kwargs):
        mxfp8_calls.append({"shape": tuple(weight.shape), "qscale_shape": tuple(qscale.shape), **kwargs})
        return SimpleNamespace(weight=SimpleNamespace(values=weight, scale_rows=None, scale_mma=qscale))

    def _capture_bf16_mxfp8(weight, **kwargs):
        gdp_calls.append({"shape": tuple(weight.shape), **kwargs})
        return SimpleNamespace(weight=SimpleNamespace(values=weight, scale_rows=None, scale_mma=weight))

    monkeypatch.setattr(weights_mod, "quantize_bf16_with_qscale_to_mxfp8", _capture_qscale)
    monkeypatch.setattr(weights_mod, "quantize_bf16_linear_as_mxfp8", _capture_bf16_mxfp8)
    monkeypatch.setattr(weights_mod, "persistent_empty", _RecordingAllocator())
    monkeypatch.setattr(weights_mod, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda _t: None)

    cfg = SimpleNamespace(
        dim=256,
        gdp=GDPConfig(
            n_qk_heads=4,
            n_v_heads=4,
            qk_head_dim=64,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="mamba2",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=1,
        ),
    )

    attn = "layers.0.attention"
    sources: dict[str, torch.Tensor] = {
        "proj.weight": torch.zeros((128, 256), dtype=torch.bfloat16),
        "proj.qscale_weight": torch.ones((128, 8), dtype=torch.float32),
        f"{attn}.wq.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.wk.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.wv.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.wo_gate.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.w_decay.weight": torch.zeros((4, 256), dtype=torch.bfloat16),
        f"{attn}.w_beta.weight": torch.zeros((4, 256), dtype=torch.bfloat16),
        f"{attn}.wo.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        f"{attn}.q_conv1d.weight": torch.zeros((256, 4), dtype=torch.bfloat16),
        f"{attn}.k_conv1d.weight": torch.zeros((256, 4), dtype=torch.bfloat16),
        f"{attn}.v_conv1d.weight": torch.zeros((256, 4), dtype=torch.bfloat16),
        f"{attn}.decay.A_log": torch.zeros((4,), dtype=torch.float32),
        f"{attn}.decay.dt_bias": torch.zeros((4,), dtype=torch.float32),
        f"{attn}.o_norm.weight": torch.ones((256,), dtype=torch.bfloat16),
    }

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(0, 1)
    loader.device = torch.device("cpu")
    loader.validate_scales = True
    loader._sources = sources
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._require_open = lambda: None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader.load_tensor = lambda name, extent=None, temporary=False: (
        sources[name].clone() if extent is None else sources[name][extent].clone()
    )

    loader.load_mxfp8_linear("proj", temporary=False)
    assert len(mxfp8_calls) == 1
    assert mxfp8_calls[0]["retain_scale_rows"] is False

    loader.load_gdp("layers.0", quantize_mxfp8=True, temporary=False)
    assert len(gdp_calls) == 2
    assert all(call["retain_scale_rows"] is False for call in gdp_calls)


def test_mxfp8_scale_exponents_single_sync_and_errors_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``mxfp8_scale_exponents`` uses one host-sync read when valid and preserves exact errors."""
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    sync_calls = 0

    def _counting_item(self: torch.Tensor):
        nonlocal sync_calls
        sync_calls += 1
        return orig_item(self)

    def _counting_tolist(self: torch.Tensor):
        nonlocal sync_calls
        sync_calls += 1
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _counting_tolist)

    # Full normal E8M0 exponent range [1, 254] -> exponents 2^-126 through 2^127.
    exponents = torch.arange(1, 255, dtype=torch.int32)
    valid = (exponents << 23).view(torch.float32)

    sync_calls = 0
    out = mxfp8_scale_exponents(valid, validate=True)
    assert sync_calls == 1
    assert out.dtype == torch.uint8
    assert torch.equal(out, exponents.to(torch.uint8))

    sync_calls = 0
    out_unchecked = mxfp8_scale_exponents(valid, validate=False)
    assert sync_calls == 0
    assert torch.equal(out_unchecked, exponents.to(torch.uint8))

    # Non-power-of-two, negative power-of-two, NaN, -0.0, -inf, subnormal, and mixed invalid inputs.
    for bad in (
        torch.tensor([1.0, 1.5], dtype=torch.float32),
        torch.tensor([1.0, -1.0], dtype=torch.float32),
        torch.tensor([1.0, float("nan")], dtype=torch.float32),
        torch.tensor([1.0, -0.0], dtype=torch.float32),
        torch.tensor([1.0, float("-inf")], dtype=torch.float32),
        torch.tensor([1.0, 2.0**-127], dtype=torch.float32),
        torch.tensor([1.5, 0.0], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="positive powers of two"):
            mxfp8_scale_exponents(bad, validate=True)

    # Exponent out of normal E8M0 range [1, 254]: +0.0 (exp=0) and +inf (exp=255).
    for bad_range in (
        torch.tensor([1.0, 0.0], dtype=torch.float32),
        torch.tensor([1.0, float("inf")], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match=r"normal E8M0 range \[1, 254\]"):
            mxfp8_scale_exponents(bad_range, validate=True)

    with pytest.raises(ValueError, match="Expected float32 qscale_weight"):
        mxfp8_scale_exponents(torch.ones((4,), dtype=torch.bfloat16))


def test_mxfp8_packed_bytes_and_gdp_savings_no_scale_rows_cpu() -> None:
    """Verify ``mxfp8_packed_bytes`` and ``_mxfp8_gdp_weight_savings`` reflect ``retain_scale_rows=False``."""
    rows, cols = 256, 512
    assert mxfp8_packed_bytes(rows, cols) == rows * cols + 2 * (rows * cols // 32)
    assert mxfp8_packed_bytes(rows, cols, retain_scale_rows=False) == rows * cols + (rows * cols // 32)

    assert _mxfp8_gdp_weight_savings(1) == 1_901_592_576
    assert _mxfp8_gdp_weight_savings(2) == 950_796_288
    assert _mxfp8_gdp_weight_savings(4) == 475_398_144

    flash_tp1 = _mxfp8_gdp_weight_savings(
        1,
        hidden_size=_FLASH_HIDDEN_SIZE,
        gdp_layers=_FLASH_GDP_LAYERS,
        qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
        out_cols=_FLASH_GDP_OUT_COLS,
    )
    assert flash_tp1 == 7_263_027_200
    assert _mxfp8_gdp_weight_savings(
        4,
        hidden_size=_FLASH_HIDDEN_SIZE,
        gdp_layers=_FLASH_GDP_LAYERS,
        qkv_gate_rows=_FLASH_GDP_QKV_GATE_ROWS,
        out_cols=_FLASH_GDP_OUT_COLS,
    ) == flash_tp1 // 4
