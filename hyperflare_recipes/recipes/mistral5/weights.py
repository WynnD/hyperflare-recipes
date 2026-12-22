# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming safetensors weight loader and shard planner for Mistral 5."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    GroupedLinearWeights,
    _aligned_range,
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
    transient_storage_context,
)
from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    _parse_json,
    _read_header,
    parse_safetensors_index,
)
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import DSAConfig, FusedBlockSpec, Mistral5Config
from .localspark import (
    LOCALSPARK_HEAD_DIM,
    LOCALSPARK_NUM_HEADS,
    LOCALSPARK_RANK,
    GlobalKVTapWeights,
)
from .mlp import UngatedMLPWeights

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.moe.fused_moe import PreparedExperts
    from hyperflare_recipes.components.exl3 import (
        EXL3EmbeddingWeight,
        EXL3RoutedExpertsWeight,
        EXL3TrellisWeight,
    )
    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedLayerScales,
        TieredExpertExtentPacker,
    )

_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.",
)


@dataclass(frozen=True)
class Mistral5Checkpoint(IndexedCheckpoint):
    """Indexed safetensors checkpoint metadata paired with parsed ``Mistral5Config``."""

    config: Mistral5Config
    index_filename: str | None = "consolidated.safetensors.index.json"

    @property
    def index_path(self) -> Path | None:
        if self.index_filename is not None:
            candidate = self.snapshot / self.index_filename
            if candidate.is_file():
                return candidate
        return super().index_path


def inspect_mistral5_checkpoint(snapshot: str | Path) -> Mistral5Checkpoint:
    """Inspect a consolidated Mistral 5 safetensors snapshot without initializing CUDA."""
    snapshot_path = Path(snapshot).expanduser().absolute()
    config = Mistral5Config.load(snapshot_path)

    for index_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        index_path = snapshot_path / index_name
        if index_path.is_file():
            index = _parse_json(index_path.read_bytes(), index_name)
            declared, shard_names = parse_safetensors_index(
                index,
                index_name,
                require_shards=True,
                require_positive_total_size=False,
                require_tensor_names=True,
                shard_label="indexed shard",
            )
            weight_map = index["weight_map"]
            tensors = {}
            shards = []
            for shard in shard_names:
                record, entries = _read_header(snapshot_path / shard, shard)
                for name in entries:
                    if name in tensors:
                        raise CheckpointError(f"duplicate tensor across shards: {name}")
                    if weight_map.get(name) != shard:
                        raise CheckpointError(f"index/shard mismatch for {name}: found in {shard}")
                tensors.update(entries)
                shards.append(record)
            missing = weight_map.keys() - tensors.keys()
            if missing:
                raise CheckpointError(f"indexed tensor missing from shards: {min(missing)}")
            total = sum(tensor.nbytes for tensor in tensors.values())
            if declared is not None and declared < total:
                raise CheckpointError(f"{index_name}: total_size {declared} is smaller than payload bytes {total}")
            return Mistral5Checkpoint(
                snapshot=snapshot_path,
                tensors=MappingProxyType(tensors),
                shards=tuple(shards),
                config=config,
                index_filename=index_name,
            )

    for single_name in ("consolidated.safetensors", "model.safetensors"):
        single_path = snapshot_path / single_name
        if single_path.is_file():
            shard, tensors = _read_header(single_path, single_name)
            return Mistral5Checkpoint(
                snapshot=snapshot_path,
                tensors=MappingProxyType(tensors),
                shards=(shard,),
                config=config,
                index_filename=None,
            )

    raise CheckpointError(f"{snapshot_path}: missing consolidated or model safetensors index")


def validate_checkpoint_inventory(
    manifest: Mistral5Checkpoint,
    *,
    include_mtp: bool = True,
    include_vision: bool = True,
) -> dict[str, int]:
    """Verify every checkpoint tensor matches the expected name, dtype, and shape schema."""
    if manifest.config.is_hf_exl3:
        required = (
            "model.language_model.embed_tokens.trellis",
            "model.language_model.embed_tokens.signs",
            "model.language_model.wide_residual_readout.read_logit",
            "model.language_model.norm.weight",
            "lm_head.trellis",
            "lm_head.suh",
            "lm_head.svh",
            "lm_head.mul1",
        )
        missing = [name for name in required if name not in manifest.tensors]
        if missing:
            raise CheckpointError(f"Mistral 5 HF EXL3 checkpoint missing required tensors: {missing}")
        if include_mtp and "mtp.fc.trellis" not in manifest.tensors:
            raise CheckpointError("Mistral 5 HF EXL3 checkpoint missing mtp.fc.trellis for MTP")
        backbone_n = sum(1 for k in manifest.tensors if k.startswith(("model.language_model.", "lm_head.")))
        mtp_n = sum(1 for k in manifest.tensors if k.startswith("mtp.")) if include_mtp else 0
        vision_n = (
            sum(1 for k in manifest.tensors if k.startswith(("model.vision_tower.", "model.multi_modal_projector.")))
            if include_vision
            else 0
        )
        return {"total": backbone_n + mtp_n + vision_n, "backbone": backbone_n, "mtp": mtp_n, "vision": vision_n}

    expected = manifest.config.expected_checkpoint_tensors(
        include_mtp=include_mtp, include_vision=include_vision
    )
    actual: dict[str, tuple[str, tuple[int, ...]]] = {}
    for name, meta in manifest.tensors.items():
        if not include_mtp and name.startswith("mtp_"):
            continue
        if not include_vision and name.startswith(_VISION_PREFIXES):
            continue
        actual[name] = (meta.dtype, meta.shape)

    extra = sorted(actual.keys() - expected.keys())
    missing = sorted(expected.keys() - actual.keys())
    if extra or missing:
        raise CheckpointError(
            f"Mistral 5 checkpoint tensor mismatch: extra={len(extra)} ({extra[:5]}), "
            f"missing={len(missing)} ({missing[:5]})"
        )
    mismatched: list[str] = []
    for name, exp_spec in expected.items():
        if actual[name] != exp_spec:
            mismatched.append(f"{name}: expected {exp_spec}, got {actual[name]}")
            if len(mismatched) >= 5:
                break
    if mismatched:
        raise CheckpointError("Mistral 5 tensor dtype/shape mismatch: " + "; ".join(mismatched))

    return {
        "total": len(actual),
        "backbone": len(manifest.config.expected_backbone_tensors()),
        "mtp": len(manifest.config.expected_mtp_tensors()) if include_mtp else 0,
        "vision": len(manifest.config.expected_vision_tensors()) if include_vision else 0,
    }


def mxfp8_scale_exponents(scale: torch.Tensor, *, validate: bool = True) -> torch.Tensor:
    """Convert power-of-two FP32 ``qscale_weight`` values to UE8M0 uint8 exponents."""
    if scale.dtype != torch.float32:
        raise ValueError(f"Expected float32 qscale_weight, got {scale.dtype}")
    scale_f32 = scale.contiguous()
    bits = scale_f32.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    if validate:
        if not bool(torch.all((bits & 0x807FFFFF) == 0).item()):
            raise ValueError("MXFP8 qscale_weight values must be positive powers of two")
        if not bool(torch.all((exp >= 1) & (exp <= 254)).item()):
            raise ValueError("MXFP8 qscale_weight exponent lies outside normal E8M0 range [1, 254]")
    return exp.to(torch.uint8)


def quantize_bf16_with_qscale_to_mxfp8(
    weight: torch.Tensor,
    qscale: torch.Tensor,
    *,
    allocate=None,
    retain_scale_rows: bool = True,
    validate_scales: bool = True,
) -> MXFP8LinearWeight:
    """Quantize a BF16 weight matrix with its FP32 UE8M0 ``qscale_weight`` into ``MXFP8LinearWeight``."""
    from b12x.gemm.blockscaled import pack_weight

    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError(f"Expected 2D CUDA BF16 weight, got {weight.dtype} {tuple(weight.shape)} on {weight.device}")
    if qscale.ndim != 2 or qscale.dtype != torch.float32 or qscale.device != weight.device:
        raise ValueError("Expected 2D CUDA float32 qscale_weight on the weight device")
    rows, cols = (int(d) for d in weight.shape)
    if cols % 32 != 0 or tuple(qscale.shape) != (rows, cols // 32):
        raise ValueError(
            f"Incompatible weight shape {tuple(weight.shape)} and qscale_weight shape {tuple(qscale.shape)}"
        )

    e8m0_src = mxfp8_scale_exponents(qscale, validate=validate_scales)
    scaled = (weight.view(rows, cols // 32, 32).float() / qscale.unsqueeze(-1)).reshape(rows, cols)
    finfo = torch.finfo(torch.float8_e4m3fn)
    quantized = scaled.clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)

    alloc = torch.empty if allocate is None else allocate
    if allocate is not None:
        qweight = alloc((rows, cols), dtype=torch.float8_e4m3fn, device=weight.device)
        qweight.copy_(quantized)
        e8m0 = alloc((rows, cols // 32), dtype=torch.uint8, device=weight.device)
        e8m0.copy_(e8m0_src)
    else:
        qweight = quantized.contiguous()
        e8m0 = e8m0_src.contiguous()

    packed = pack_weight(
        qweight,
        e8m0,
        recipe="mxfp8",
        allocate=allocate,
        retain_scale_rows=retain_scale_rows,
    )
    for plane in (packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma):
        if plane is not None:
            record_numeric_tensor(plane)
    return packed


@weight_container(("read_logit", "write_logit", "retention_logit"))
@dataclass(frozen=True)
class WideResidualWeights:
    """FP32 static logits for one wide-residual branch connection."""

    read_logit: torch.Tensor
    write_logit: torch.Tensor
    retention_logit: torch.Tensor


@weight_container(("wqkv_gate", "w_decay_beta", "wo", "conv1d", "A_log", "dt_bias", "o_norm"))
@dataclass(frozen=True)
class GDPWeights:
    """Rank-local weights for one Gated DeltaProduct linear-attention mixer."""

    wqkv_gate: MXFP8LinearWeight | GroupedLinearWeights | EXL3TrellisWeight | torch.Tensor
    w_decay_beta: torch.Tensor
    wo: MXFP8LinearWeight | EXL3TrellisWeight | torch.Tensor
    conv1d: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    o_norm: torch.Tensor
    q_dim: int
    k_dim: int
    v_dim: int
    output_dim: int
    local_heads: int


@weight_container(("q_input_norm_weight", "q_input_norm_bias", "wq_b", "wk_weights_proj", "k_norm_weight", "k_norm_bias"))
@dataclass(frozen=True)
class DSAIndexerWeights:
    """Replicated weights for one DSA lightning indexer."""

    q_input_norm_weight: torch.Tensor
    q_input_norm_bias: torch.Tensor
    wq_b: MXFP8LinearWeight | EXL3TrellisWeight | torch.Tensor
    wk_weights_proj: torch.Tensor
    k_norm_weight: torch.Tensor
    k_norm_bias: torch.Tensor
    head_dim: int
    n_heads: int


@weight_container(("qkv_proj", "wo", "indexer"))
@dataclass(frozen=True)
class SparseMQAWeights:
    """Rank-local weights for one Sparse MQA attention mixer with optional DSA indexer."""

    qkv_proj: MXFP8LinearWeight | GroupedLinearWeights | EXL3TrellisWeight | torch.Tensor
    wo: MXFP8LinearWeight | EXL3TrellisWeight | torch.Tensor
    indexer: DSAIndexerWeights | None
    q_size: int
    kv_size: int
    local_q_heads: int


@weight_container(("w1_weight", "w1_scale", "w2_weight", "w2_scale"))
@dataclass(frozen=True)
class RoutedMXFP4Weights:
    """Rank-local logical packed MXFP4 routed expert weights prior to b12x repacking."""

    w1_weight: torch.Tensor
    w1_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_scale: torch.Tensor


@weight_container((
    "shortcut_read_logit",
    "shortcut_norm",
    "gate",
    "router_biases",
    "routed_expert_down_proj",
    "routed_expert_norm",
    "routed_expert_up_proj",
    "experts",
    "shared_experts",
))
@dataclass(frozen=True)
class LatentMoEWeights:
    """Rank-local weights for one shortcut latent MoE block."""

    shortcut_read_logit: torch.Tensor | None
    shortcut_norm: torch.Tensor | None
    gate: torch.Tensor
    router_biases: torch.Tensor | None
    routed_expert_down_proj: MXFP8LinearWeight | EXL3TrellisWeight | torch.Tensor
    routed_expert_norm: torch.Tensor
    routed_expert_up_proj: MXFP8LinearWeight | EXL3TrellisWeight | torch.Tensor
    experts: PreparedExperts | RoutedMXFP4Weights | EXL3RoutedExpertsWeight | OffloadedLayerScales
    shared_experts: UngatedMLPWeights


@weight_container(("attention_norm", "attention_connection", "mixer", "ffn_norm", "ffn_connection", "ffn"))
@dataclass(frozen=True)
class BlockWeights:
    """Complete rank-local weights for one fused Mistral 5 decoder block."""

    spec: FusedBlockSpec
    attention_norm: torch.Tensor
    attention_connection: WideResidualWeights
    mixer: GDPWeights | SparseMQAWeights
    ffn_norm: torch.Tensor | None
    ffn_connection: WideResidualWeights | None
    ffn: UngatedMLPWeights | LatentMoEWeights | None


@weight_container((
    "norm_e",
    "norm_h",
    "linear",
    "norm",
    "attention_norm",
    "attention",
    "ffn_norm",
    "ffn",
    "draft_head",
    "global_kv_tap",
))
@dataclass(frozen=True)
class MTPWeights:
    """Complete rank-local weights for the 1-layer Mistral 5 MTP speculative drafter."""

    norm_e: torch.Tensor | None
    norm_h: torch.Tensor | None
    linear: MXFP8LinearWeight | EXL3TrellisWeight | torch.Tensor
    norm: torch.Tensor
    attention_norm: torch.Tensor
    attention: SparseMQAWeights
    ffn_norm: torch.Tensor
    ffn: LatentMoEWeights | UngatedMLPWeights
    # Optional quantized proposal vocabulary head; None reuses target BF16 lm_head.
    draft_head: object | None = None
    # Optional LocalSpark GlobalKVTap 7-tensor read-only cross-attention bridge.
    global_kv_tap: GlobalKVTapWeights | None = None


def _quantize_draft_head(
    lm_head: torch.Tensor,
    fmt: str | None,
    *,
    norm_weight: torch.Tensor | None = None,
) -> object | None:
    """Quantize a rank-local BF16 vocabulary head shard for MTP draft proposals."""
    if fmt is None:
        return None
    from hyperflare_recipes.components.vocabulary import (
        mxfp8_draft_head,
        norm_channel_importance,
        nvfp4_draft_head,
    )

    if fmt == "nvfp4":
        importance = None if norm_weight is None else norm_channel_importance(norm_weight)
        return nvfp4_draft_head(lm_head, channel_importance=importance)
    if fmt == "mxfp8":
        return mxfp8_draft_head(lm_head)
    raise ValueError(f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {fmt!r}")


class HostWeightRegion(Protocol):
    """Mapped host-memory allocation exposing paired CPU and CUDA views."""

    host_view: torch.Tensor
    device_view: torch.Tensor
    nbytes: int


HostWeightAllocator = Callable[[str, tuple[int, ...], torch.dtype], HostWeightRegion]


@dataclass(frozen=True)
class Mistral5Weights:
    """Complete rank-local text + MTP weights loaded onto one CUDA device."""

    config: Mistral5Config
    shard: TensorParallelShard
    embedding: EXL3EmbeddingWeight | torch.Tensor
    readout_logit: torch.Tensor
    norm: torch.Tensor
    lm_head: EXL3TrellisWeight | torch.Tensor
    blocks: tuple[BlockWeights, ...]
    mtp: MTPWeights | None
    allocated_bytes: int
    steering: SteeringSidecarV2 | None = None
    mapped_host_bytes: int = 0

    @classmethod
    def load(
        cls,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        include_mtp: bool = True,
        prepare_b12x_moe: bool = True,
        draft_head_quantization: str | None = None,
        gdp_quantization: str | None = None,
        steering_sidecar: str | Path | None = None,
        tiered_packer: TieredExpertExtentPacker | None = None,
        host_allocator: HostWeightAllocator | None = None,
        mtp_overlay: str | Path | None = None,
        load_mtp_indexer: bool = True,
        core_storage=None,
        progress=None,
    ) -> Mistral5Weights:
        if draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(
                f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {draft_head_quantization!r}"
            )
        if gdp_quantization not in (None, "mxfp8"):
            raise ValueError(f"gdp_quantization must be None or 'mxfp8', got {gdp_quantization!r}")
        if getattr(manifest.config, "is_hf_exl3", False):
            if draft_head_quantization is not None:
                raise ValueError("draft_head_quantization is not supported for Mistral 5 EXL3 checkpoints")
            if gdp_quantization is not None:
                raise ValueError("gdp_quantization is not supported for Mistral 5 EXL3 checkpoints")
            if tiered_packer is not None:
                raise ValueError("tiered_packer is not supported for Mistral 5 EXL3 checkpoints")
        load_mtp = bool(include_mtp and manifest.config.mtp is not None)
        if draft_head_quantization is not None and not load_mtp:
            raise ValueError("draft_head_quantization requires include_mtp=True and an MTP-enabled config")
        before = allocated_tensor_bytes(device)
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=shard,
            include_mtp=include_mtp,
            host_allocator=host_allocator,
            mtp_overlay=mtp_overlay,
            load_mtp_indexer=load_mtp_indexer,
            progress=progress,
        ) as loader:
            with transient_storage_context(core_storage):
                embedding = loader.load_embeddings()
                readout_logit, norm = loader.load_readout()
                lm_head = loader.load_lm_head()
            # Group 4 MoE blocks per transient scope to bound repacking scratch without per-block MemPool churn.
            block_groups: list[list[FusedBlockSpec]] = []
            current_group: list[FusedBlockSpec] = []
            moe_in_group = 0
            for block in manifest.config.blocks:
                current_group.append(block)
                if block.is_moe:
                    moe_in_group += 1
                    if moe_in_group >= 4:
                        block_groups.append(current_group)
                        current_group = []
                        moe_in_group = 0
            if current_group:
                block_groups.append(current_group)
            loaded_blocks: list[BlockWeights] = []
            moe_layer_idx = 0
            for block_group in block_groups:
                with transient_storage_context(core_storage):
                    for block in block_group:
                        loaded_blocks.append(
                            loader.load_block(
                                block.block_idx,
                                prepare_b12x=prepare_b12x_moe,
                                gdp_quantization=gdp_quantization,
                                tiered_packer=tiered_packer if block.is_moe else None,
                                moe_layer_idx=moe_layer_idx if block.is_moe else None,
                            )
                        )
                        if block.is_moe:
                            moe_layer_idx += 1
            blocks = tuple(loaded_blocks)
            if load_mtp:
                with transient_storage_context(core_storage):
                    mtp = loader.load_mtp(
                        0,
                        prepare_b12x=prepare_b12x_moe,
                        tiered_packer=tiered_packer if (manifest.config.mtp is not None and manifest.config.mtp.is_moe) else None,
                        moe_layer_idx=moe_layer_idx if (tiered_packer is not None and manifest.config.mtp is not None and manifest.config.mtp.is_moe) else None,
                        load_indexer=load_mtp_indexer,
                    )
                    if draft_head_quantization is not None:
                        mtp = replace(
                            mtp,
                            draft_head=_quantize_draft_head(
                                lm_head,
                                draft_head_quantization,
                                norm_weight=mtp.norm,
                            ),
                        )
            else:
                mtp = None
        steering = (
            SteeringSidecarV2.load(
                steering_sidecar,
                torch.device(device),
                hidden_size=manifest.config.dim,
                layer_count=len(manifest.config.blocks),
                label="Mistral 5",
            )
            if steering_sidecar is not None
            else None
        )
        return cls(
            config=manifest.config,
            shard=shard,
            embedding=embedding,
            readout_logit=readout_logit,
            norm=norm,
            lm_head=lm_head,
            blocks=blocks,
            mtp=mtp,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            steering=steering,
            mapped_host_bytes=loader.mapped_host_bytes,
        )


def planned_shard_shapes(
    config: Mistral5Config,
    shard: TensorParallelShard,
) -> dict[str, tuple[int, ...]]:
    """Return expected rank-local tensor shapes for dry-checking TP1/TP2/TP4 sharding."""
    config.validate_shard(shard)
    world = shard.world_size
    gdp = config.gdp
    dsa = config.dsa
    moe = config.moe

    gdp_heads = gdp.n_v_heads // world
    gdp_q = gdp_heads * gdp.qk_head_dim
    gdp_k = gdp_heads * gdp.num_householder * gdp.qk_head_dim
    gdp_v = gdp_heads * gdp.num_householder * gdp.v_head_dim
    gdp_o = gdp_heads * gdp.v_head_dim

    q_local = (config.n_heads // world) * config.head_dim
    kv_rep = config.n_kv_heads * config.head_dim
    dense_inter = config.hidden_dim // world
    shared_inter = moe.shared_intermediate_dim // world
    expert_inter = moe.expert_hidden_dim // world

    return {
        "embedding": (config.vocab_size, config.dim),
        "lm_head": (config.vocab_size // world, config.dim),
        "norm": (config.dim,),
        "readout_logit": (config.wide_residual.num_residuals,),
        "gdp.wqkv_gate": (gdp_q + gdp_k + gdp_v + gdp_o, config.dim),
        "gdp.w_decay_beta": (gdp_heads * (1 + gdp.num_householder), config.dim),
        "gdp.wo": (config.dim, gdp_o),
        "gdp.conv1d": (gdp_q + gdp_k + gdp_v, gdp.conv_kernel_size),
        "gdp.A_log": (gdp_heads,),
        "gdp.dt_bias": (gdp_heads,),
        "gdp.o_norm": (gdp_o,),
        "sparse_mqa.qkv_proj": (q_local + 2 * kv_rep, config.dim),
        "sparse_mqa.wo": (config.dim, q_local),
        "dsa.wq_b": (dsa.n_heads * dsa.head_dim, config.dim),
        "dsa.wk_weights_proj": (dsa.head_dim + dsa.n_heads, config.dim),
        "dense_ffn.w1": (dense_inter, config.dim),
        "dense_ffn.w2": (config.dim, dense_inter),
        "moe.gate": (moe.num_experts, config.dim),
        "moe.router_biases": (moe.num_experts,),
        "moe.routed_expert_down_proj": (moe.expert_latent_dim, config.dim),
        "moe.routed_expert_norm": (moe.expert_latent_dim,),
        "moe.routed_expert_up_proj": (config.dim, moe.expert_latent_dim),
        "moe.experts.w1_weight": (moe.num_experts, expert_inter, moe.expert_latent_dim // 2),
        "moe.experts.w1_scale": (moe.num_experts, expert_inter, moe.expert_latent_dim // 32),
        "moe.experts.w2_weight": (moe.num_experts, moe.expert_latent_dim, expert_inter // 2),
        "moe.experts.w2_scale": (moe.num_experts, moe.expert_latent_dim, expert_inter // 32),
        "moe.shared_experts.w1": (shared_inter, config.dim),
        "moe.shared_experts.w2": (config.dim, shared_inter),
        "mtp.linear": (config.dim, (2 * config.dim) // world),
    }


_ALLOWED_EXTRA_MTP_OVERLAY_KEYS: frozenset[str] = frozenset(
    (
        "mtp_layers.0.global_kv_tap.in_norm.weight",
        "mtp_layers.0.global_kv_tap.q_down.weight",
        "mtp_layers.0.global_kv_tap.q_norm.weight",
        "mtp_layers.0.global_kv_tap.q_up.weight",
        "mtp_layers.0.global_kv_tap.attn_sink",
        "mtp_layers.0.global_kv_tap.o_down.weight",
        "mtp_layers.0.global_kv_tap.o_up.weight",
    )
)


class Mistral5WeightLoader(DirectWeightLoader):
    """Streaming safetensors loader for Mistral 5 supporting TP1, TP2, and TP4.

    Converts BF16 + FP32 UE8M0 ``qscale_weight`` linear projections directly to
    b12x ``MXFP8LinearWeight`` on GPU during streaming loads, shards GDP by
    heads, replicates Sparse MQA KV/DSA weights while sharding Q/O, and shards
    packed MXFP4 routed experts along ``expert_hidden_dim / tp`` for
    ``b12x.moe.fused_moe`` W4A8 execution.
    """

    def __init__(
        self,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        prefixes: Sequence[str] | None = None,
        include_mtp: bool = True,
        include_vision: bool = False,
        validate_scales: bool = True,
        host_allocator: HostWeightAllocator | None = None,
        mtp_overlay: str | Path | None = None,
        load_mtp_indexer: bool = True,
        progress=None,
    ) -> None:
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.config = manifest.config
        self.shard = shard
        self.config.validate_shard(shard)
        self.include_mtp = bool(include_mtp)
        self.include_vision = bool(include_vision)
        self.validate_scales = bool(validate_scales)
        self.host_allocator: HostWeightAllocator | None = host_allocator
        self.mapped_host_bytes: int = 0
        if mtp_overlay is not None and not self.include_mtp:
            raise ValueError("mtp_overlay requires include_mtp=True")
        self.mtp_overlay = None if mtp_overlay is None else Path(mtp_overlay).expanduser().resolve()
        self.load_mtp_indexer = bool(load_mtp_indexer)
        self._overlay_keys: set[str] = set()
        self._overlay_storage_ptrs: set[int] = set()
        self._overlay_copied_bytes: int = 0

    def __enter__(self):
        super().__enter__()
        self._overlay_keys.clear()
        self._overlay_storage_ptrs.clear()
        self._overlay_copied_bytes = 0
        if self.mtp_overlay is not None:
            try:
                from safetensors import safe_open

                with safe_open(str(self.mtp_overlay), framework="pt", device="cpu") as handle:
                    overlay_keys = set(handle.keys())
                    non_mtp = sorted(k for k in overlay_keys if not k.startswith("mtp_"))
                    if non_mtp:
                        raise ValueError(
                            f"MTP overlay {self.mtp_overlay} contains non-MTP keys: {non_mtp[:5]}"
                        )
                    unknown = sorted(
                        k
                        for k in overlay_keys
                        if k not in self._sources and k not in _ALLOWED_EXTRA_MTP_OVERLAY_KEYS
                    )
                    if unknown:
                        raise ValueError(
                            f"MTP overlay {self.mtp_overlay} contains unrecognized MTP keys: {unknown[:5]}"
                        )
                    scale_suffixes = (".qscale_weight", ".weight_scale")
                    for k in sorted(overlay_keys):
                        if k.endswith(".weight"):
                            prefix = k[: -len(".weight")]
                            for suf in scale_suffixes:
                                scale_key = f"{prefix}{suf}"
                                if scale_key in self._sources and scale_key not in overlay_keys:
                                    raise ValueError(
                                        f"MTP overlay {self.mtp_overlay} overrides {k!r} without matching "
                                        f"{scale_key!r}; checkpoint block scales would be stale"
                                    )
                        else:
                            for suf in scale_suffixes:
                                if k.endswith(suf):
                                    weight_key = f"{k[: -len(suf)]}.weight"
                                    if weight_key in self._sources and weight_key not in overlay_keys:
                                        raise ValueError(
                                            f"MTP overlay {self.mtp_overlay} overrides {k!r} without matching "
                                            f"{weight_key!r}; checkpoint weights and block scales would be mismatched"
                                        )
                    for k in sorted(overlay_keys):
                        if not self.load_mtp_indexer and ".attention.indexer." in k:
                            continue
                        tensor = handle.get_tensor(k)
                        if k in self._sources:
                            base_src = self._sources[k]
                            if tuple(tensor.shape) != tuple(base_src.shape):
                                raise ValueError(
                                    f"MTP overlay {self.mtp_overlay} key {k!r} has shape {tuple(tensor.shape)}, "
                                    f"expected checkpoint shape {tuple(base_src.shape)}"
                                )
                            if tensor.dtype != base_src.dtype:
                                raise ValueError(
                                    f"MTP overlay {self.mtp_overlay} key {k!r} has dtype {tensor.dtype}, "
                                    f"expected checkpoint dtype {base_src.dtype}"
                                )
                        tensor = tensor.contiguous()
                        self._sources[k] = tensor
                        self._overlay_keys.add(k)
                        self._overlay_storage_ptrs.add(tensor.untyped_storage().data_ptr())
            except BaseException:
                self._overlay_keys.clear()
                self._overlay_storage_ptrs.clear()
                self._overlay_copied_bytes = 0
                super().__exit__(*sys.exc_info())
                raise
        return self

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            self._overlay_keys.clear()
            self._overlay_storage_ptrs.clear()
            self._overlay_copied_bytes = 0

    def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
        self._require_open()
        source = self._sources[name]
        if extent is not None:
            source = source[extent]
        empty = torch.empty if temporary else persistent_empty
        target = empty(source.shape, dtype=source.dtype if dtype is None else dtype, device=self.device)
        self._copy(target, source)
        if name not in self._overlay_keys:
            from ignition.preparation import provenance

            provenance.record(
                target,
                tensor_name=name,
                ranges=provenance.ranges_of(extent, self._sources[name].shape),
                packing=str(target.dtype).removeprefix("torch."),
            )
        return target

    def _copy(self, destination, source, *, numeric=True):
        if (
            self._overlay_keys
            and isinstance(source, torch.Tensor)
            and source.device.type == "cpu"
            and source.untyped_storage().data_ptr() in self._overlay_storage_ptrs
        ):
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(
                    f"Weight copy shape mismatch: source {tuple(source.shape)} != "
                    f"destination {tuple(destination.shape)}"
                )
            src_cpu = source if source.dtype == destination.dtype else source.to(dtype=destination.dtype)
            destination.copy_(src_cpu)
            if numeric:
                record_numeric_tensor(destination)
            self._overlay_copied_bytes += destination.numel() * destination.element_size()
            if self._display is not None:
                self._display.update(self._session.payload_bytes + self._overlay_copied_bytes)
            return
        super()._copy(destination, source, numeric=numeric)
        if self._display is not None and self._overlay_copied_bytes:
            self._display.update(self._session.payload_bytes + self._overlay_copied_bytes)

    @property
    def quantization(self) -> Mapping[str, Any]:
        return {}

    def _selected_names(self) -> set[str]:
        selected: set[str] = set()
        for name in self.manifest.tensors:
            if not self.include_mtp and (name.startswith("mtp_") or name.startswith("mtp.")):
                continue
            if not self.include_vision and (
                name.startswith(_VISION_PREFIXES)
                or name.startswith("model.vision_tower.")
                or name.startswith("model.multi_modal_projector.")
            ):
                continue
            if self.prefixes is not None and not name.startswith(self.prefixes):
                continue
            selected.add(name)
        return selected

    def _load_cast_bf16_linear_group(
        self,
        tensor_names: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Load one or more 2D FP16/BF16 linear weights, concatenating along dim 0 as BF16."""
        self._require_open()
        names = tuple(tensor_names)
        ranges = (None,) * len(names) if row_ranges is None else tuple(row_ranges)
        if not names or len(names) != len(ranges):
            raise ValueError("BF16/FP16 linear group requires matching tensor_names and row_ranges")
        parts: list[torch.Tensor] = []
        for name, row_range in zip(names, ranges, strict=True):
            src = self._sources[name]
            if src.ndim != 2 or src.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(f"{name}: expected 2D BF16/FP16 matrix, got {src.dtype} {tuple(src.shape)}")
            r0, r1 = _aligned_range(row_range, src.shape[0], 1)
            sliced = src[r0:r1]
            tmp = torch.empty(tuple(sliced.shape), dtype=src.dtype, device=self.device)
            self._copy(tmp, sliced, numeric=False)
            parts.append(tmp)
        self._session.flush()
        bf16_parts = [p.to(torch.bfloat16) if p.dtype != torch.bfloat16 else p for p in parts]
        cat = bf16_parts[0] if len(bf16_parts) == 1 else torch.cat(bf16_parts, dim=0)
        if temporary:
            return cat.contiguous()
        out = persistent_copy(cat.contiguous())
        record_numeric_tensor(out)
        return out

    def load_exl3_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ):
        """Load one EXL3 MUL1 dense linear projection (trellis, suh, svh, mul1).

        Optional ``rows`` (output-feature slice) and ``columns`` (input-feature
        slice) must be 128-aligned because EXL3 applies block-128 Hadamard
        transforms on both axes.
        """
        from hyperflare_recipes.components.exl3 import (
            EXL3TrellisWeight,
            exl3_bits_from_trellis,
            validate_mul1_sentinel,
        )

        self._require_open()
        t_src = self._sources[f"{prefix}.trellis"]
        suh_src = self._sources[f"{prefix}.suh"]
        svh_src = self._sources[f"{prefix}.svh"]
        mul1_src = self._sources[f"{prefix}.mul1"]
        if t_src.ndim != 3 or t_src.dtype != torch.int16:
            raise ValueError(f"{prefix}.trellis: expected 3D int16, got {t_src.dtype} {tuple(t_src.shape)}")
        bits = exl3_bits_from_trellis(tuple(t_src.shape), name=f"{prefix}.trellis")
        full_in = int(t_src.shape[0]) * 16
        full_out = int(t_src.shape[1]) * 16
        if tuple(suh_src.shape) != (full_in,):
            raise ValueError(f"{prefix}.suh: expected shape {(full_in,)}, got {tuple(suh_src.shape)}")
        if tuple(svh_src.shape) != (full_out,):
            raise ValueError(f"{prefix}.svh: expected shape {(full_out,)}, got {tuple(svh_src.shape)}")
        r0, r1 = _aligned_range(rows, full_out, 128) if rows is not None else (0, full_out)
        c0, c1 = _aligned_range(columns, full_in, 128) if columns is not None else (0, full_in)
        in_features = c1 - c0
        out_features = r1 - r0
        t_slice = t_src[c0 // 16 : c1 // 16, r0 // 16 : r1 // 16, :]
        suh_slice = suh_src[c0:c1]
        svh_slice = svh_src[r0:r1]
        alloc = torch.empty if temporary else persistent_empty
        trellis = alloc(tuple(t_slice.shape), dtype=torch.int16, device=self.device)
        suh = alloc((in_features,), dtype=torch.float16, device=self.device)
        svh = alloc((out_features,), dtype=torch.float16, device=self.device)
        mul1_tmp = torch.empty(tuple(mul1_src.shape), dtype=mul1_src.dtype, device=self.device)
        self._copy(trellis, t_slice, numeric=not temporary)
        self._copy(suh, suh_slice, numeric=not temporary)
        self._copy(svh, svh_slice, numeric=not temporary)
        self._copy(mul1_tmp, mul1_src, numeric=False)
        self._session.flush()
        validate_mul1_sentinel(mul1_tmp, name=f"{prefix}.mul1")
        return EXL3TrellisWeight(
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            codebook="mul1",
        )

    def load_exl3_routed_experts(
        self,
        prefix: str,
        *,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ):
        """Load stacked EXL3 MUL1 routed experts sharded along ``expert_hidden_dim / tp``."""
        from hyperflare_recipes.components.exl3 import (
            EXL3RoutedExpertsWeight,
            exl3_bits_from_trellis,
            validate_mul1_sentinel,
        )

        self._require_open()
        moe_cfg = self.config.moe
        ids = tuple(range(moe_cfg.num_experts)) if expert_ids is None else tuple(expert_ids)
        if not ids:
            raise ValueError(f"{prefix}: Mistral 5 EXL3 routed experts require at least one expert id")
        count = len(ids)
        e0 = ids[0]
        w1_t0 = self._sources[f"{prefix}.experts.{e0}.w1.trellis"]
        w2_t0 = self._sources[f"{prefix}.experts.{e0}.w2.trellis"]
        w1_bits = exl3_bits_from_trellis(tuple(w1_t0.shape), name=f"{prefix}.experts.{e0}.w1.trellis")
        w2_bits = exl3_bits_from_trellis(tuple(w2_t0.shape), name=f"{prefix}.experts.{e0}.w2.trellis")
        latent = moe_cfg.expert_latent_dim
        inter = moe_cfg.expert_hidden_dim
        if self.shard.world_size == 1:
            first, last = 0, inter
        else:
            first, last = self.shard.partition(inter, alignment=128)
        local_inter = last - first
        t_first, t_last = first // 16, last // 16
        w1_tile_width = int(w1_t0.shape[2])
        w2_tile_width = int(w2_t0.shape[2])
        if tuple(w1_t0.shape[:2]) != (latent // 16, inter // 16):
            raise ValueError(
                f"{prefix}.experts.{e0}.w1.trellis: expected leading shape {(latent // 16, inter // 16)}, "
                f"got {tuple(w1_t0.shape)}"
            )
        if tuple(w2_t0.shape[:2]) != (inter // 16, latent // 16):
            raise ValueError(
                f"{prefix}.experts.{e0}.w2.trellis: expected leading shape {(inter // 16, latent // 16)}, "
                f"got {tuple(w2_t0.shape)}"
            )

        m1_dtype = self._sources[f"{prefix}.experts.{e0}.w1.mul1"].dtype
        m2_dtype = self._sources[f"{prefix}.experts.{e0}.w2.mul1"].dtype
        m1_all = torch.empty((count,), dtype=m1_dtype, device=self.device)
        m2_all = torch.empty((count,), dtype=m2_dtype, device=self.device)

        alloc = torch.empty if temporary else persistent_empty
        w1_trellis = alloc((count, latent // 16, local_inter // 16, w1_tile_width), dtype=torch.int16, device=self.device)
        w1_suh = alloc((count, latent), dtype=torch.float16, device=self.device)
        w1_svh = alloc((count, local_inter), dtype=torch.float16, device=self.device)
        w2_trellis = alloc((count, local_inter // 16, latent // 16, w2_tile_width), dtype=torch.int16, device=self.device)
        w2_suh = alloc((count, local_inter), dtype=torch.float16, device=self.device)
        w2_svh = alloc((count, latent), dtype=torch.float16, device=self.device)

        flush_stride = 64
        for idx, expert in enumerate(ids):
            ep = f"{prefix}.experts.{expert}"
            self._copy(w1_trellis[idx], self._sources[f"{ep}.w1.trellis"][:, t_first:t_last, :], numeric=False)
            self._copy(w1_suh[idx], self._sources[f"{ep}.w1.suh"], numeric=False)
            self._copy(w1_svh[idx], self._sources[f"{ep}.w1.svh"][first:last], numeric=False)
            self._copy(m1_all[idx], self._sources[f"{ep}.w1.mul1"], numeric=False)
            self._copy(w2_trellis[idx], self._sources[f"{ep}.w2.trellis"][t_first:t_last, :, :], numeric=False)
            self._copy(w2_suh[idx], self._sources[f"{ep}.w2.suh"][first:last], numeric=False)
            self._copy(w2_svh[idx], self._sources[f"{ep}.w2.svh"], numeric=False)
            self._copy(m2_all[idx], self._sources[f"{ep}.w2.mul1"], numeric=False)
            if (idx + 1) % flush_stride == 0:
                self._session.flush()
        self._session.flush()
        for idx, expert in enumerate(ids):
            validate_mul1_sentinel(m1_all[idx], name=f"{prefix}.experts.{expert}.w1.mul1")
            validate_mul1_sentinel(m2_all[idx], name=f"{prefix}.experts.{expert}.w2.mul1")
        if not temporary:
            for t in (w1_trellis, w1_suh, w1_svh, w2_trellis, w2_suh, w2_svh):
                record_numeric_tensor(t)
        return EXL3RoutedExpertsWeight(
            w1_trellis=w1_trellis,
            w1_suh=w1_suh,
            w1_svh=w1_svh,
            w2_trellis=w2_trellis,
            w2_suh=w2_suh,
            w2_svh=w2_svh,
            w1_bits=w1_bits,
            w2_bits=w2_bits,
            num_experts=count,
            hidden_size=latent,
            intermediate_size=local_inter,
            clamp_scale=float(self.config.squared_relu_tanh_clamp_scale),
            codebook="mul1",
        )

    def _has_qscale(self, prefix: str) -> bool:
        return f"{prefix}.qscale_weight" in self._sources

    def load_bf16_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        return self.load_bf16_linear_group((prefix,), row_ranges=(rows,), column_range=columns, temporary=temporary)

    def load_bf16_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        self._require_open()
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("BF16 linear group requires matching prefixes and row_ranges")
        slices = []
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            if source.ndim != 2 or source.dtype != torch.bfloat16:
                raise ValueError(f"{prefix}.weight: expected 2D BF16 matrix, got {source.dtype} {tuple(source.shape)}")
            r0, r1 = _aligned_range(row_range, source.shape[0], 1)
            c0, c1 = _aligned_range(column_range, source.shape[1], 1)
            slices.append(source[r0:r1, c0:c1])
        cols = slices[0].shape[1]
        if any(s.shape[1] != cols for s in slices):
            raise ValueError("Fused BF16 linear group projections must share input width")
        total_rows = sum(s.shape[0] for s in slices)
        alloc = torch.empty if temporary else persistent_empty
        out = alloc((total_rows, cols), dtype=torch.bfloat16, device=self.device)
        offset = 0
        for s in slices:
            stop = offset + s.shape[0]
            self._copy(out[offset:stop], s)
            offset = stop
        self._session.flush()
        return out

    def load_mxfp8_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> MXFP8LinearWeight | torch.Tensor:
        return self.load_mxfp8_linear_group((prefix,), row_ranges=(rows,), column_range=columns, temporary=temporary)

    def load_mxfp8_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> MXFP8LinearWeight | torch.Tensor:
        """Load BF16 + FP32 ``qscale_weight`` slices and pack into one ``MXFP8LinearWeight``."""
        self._require_open()
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("MXFP8 linear group requires matching prefixes and row_ranges")
        has_scales = [self._has_qscale(p) for p in prefixes]
        if not any(has_scales):
            return self.load_bf16_linear_group(prefixes, row_ranges=ranges, column_range=column_range, temporary=temporary)
        if not all(has_scales):
            raise ValueError(f"Mixed qscale_weight presence in linear group: {prefixes}")

        w_slices = []
        s_slices = []
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            w_src = self._sources[f"{prefix}.weight"]
            s_src = self._sources[f"{prefix}.qscale_weight"]
            if w_src.ndim != 2 or w_src.dtype != torch.bfloat16:
                raise ValueError(f"{prefix}.weight: expected 2D BF16 matrix, got {w_src.dtype} {tuple(w_src.shape)}")
            n, k = (int(d) for d in w_src.shape)
            if k % 32 != 0 or s_src.ndim != 2 or s_src.dtype != torch.float32 or tuple(s_src.shape) != (n, k // 32):
                raise ValueError(f"{prefix}.qscale_weight: expected FP32 {(n, k // 32)}, got {s_src.dtype} {tuple(s_src.shape)}")
            r0, r1 = _aligned_range(row_range, n, 1)
            c0, c1 = _aligned_range(column_range, k, 32)
            w_slices.append(w_src[r0:r1, c0:c1])
            s_slices.append(s_src[r0:r1, c0 // 32 : c1 // 32])

        cols = w_slices[0].shape[1]
        if any(w.shape[1] != cols for w in w_slices):
            raise ValueError("Fused MXFP8 linear group projections must share input width")
        total_rows = sum(w.shape[0] for w in w_slices)

        # Stage BF16 + FP32 inputs temporarily on GPU, then pack into persistent MXFP8 storage.
        bf16_stage = torch.empty((total_rows, cols), dtype=torch.bfloat16, device=self.device)
        scale_stage = torch.empty((total_rows, cols // 32), dtype=torch.float32, device=self.device)
        offset = 0
        for w_part, s_part in zip(w_slices, s_slices, strict=True):
            stop = offset + w_part.shape[0]
            self._copy(bf16_stage[offset:stop], w_part, numeric=False)
            self._copy(scale_stage[offset:stop], s_part, numeric=False)
            offset = stop
        self._session.flush()
        allocate = None if temporary else persistent_empty
        return quantize_bf16_with_qscale_to_mxfp8(
            bf16_stage,
            scale_stage,
            allocate=allocate,
            retain_scale_rows=True,
            validate_scales=self.validate_scales,
        )

    def _load_fp32_vector(self, name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
        raw = self.load_tensor(name, extent=extent, temporary=True)
        vec = raw.float().contiguous()
        if temporary:
            return vec
        out = persistent_copy(vec)
        record_numeric_tensor(out)
        return out

    def load_wide_residual(
        self,
        prefix: str,
        branch: Literal["attention", "ffn"],
        *,
        temporary: bool = False,
    ) -> WideResidualWeights:
        conn = f"{prefix}.{branch}_connection"
        ret_key = (
            f"{conn}.writer.retention_logit"
            if self.config.is_hf_exl3
            else f"{conn}.writer.discount.retention_logit"
        )
        return WideResidualWeights(
            read_logit=self._load_fp32_vector(f"{conn}.reader.read_logit", temporary=temporary),
            write_logit=self._load_fp32_vector(f"{conn}.writer.write_logit", temporary=temporary),
            retention_logit=self._load_fp32_vector(ret_key, temporary=temporary),
        )

    def load_embeddings(self, *, temporary: bool = False):
        if self.config.is_hf_exl3:
            from hyperflare_recipes.components.exl3 import EXL3EmbeddingWeight

            self._require_open()
            t_src = self._sources["model.language_model.embed_tokens.trellis"]
            s_src = self._sources["model.language_model.embed_tokens.signs"]
            alloc = torch.empty if temporary else persistent_empty
            trellis = alloc(tuple(t_src.shape), dtype=torch.int16, device=self.device)
            signs = alloc(tuple(s_src.shape), dtype=torch.float16, device=self.device)
            self._copy(trellis, t_src, numeric=not temporary)
            self._copy(signs, s_src, numeric=not temporary)
            self._session.flush()
            return EXL3EmbeddingWeight(
                trellis=trellis,
                signs=signs,
                vocab_size=int(t_src.shape[0]),
                hidden_size=int(self.config.dim),
                words_per_group=int(t_src.shape[1]) // int(s_src.shape[0]),
            )
        if self.host_allocator is not None and not temporary:
            from ignition.preparation import provenance

            name = "tok_embeddings.weight"
            entry = self.manifest.tensors[name]
            shard_path = self.manifest.snapshot / entry.shard
            if shard_path.is_file():
                from safetensors import safe_open

                with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                    cpu_tensor = handle.get_tensor(name)
                region = self.host_allocator(name, tuple(cpu_tensor.shape), cpu_tensor.dtype)
                region.host_view.copy_(cpu_tensor)
                del cpu_tensor
                dest = region.device_view
                record_numeric_tensor(dest)
            else:
                self._require_open()
                source = self._sources[name]
                region = self.host_allocator(name, tuple(source.shape), source.dtype)
                dest = region.device_view
                self._copy(dest, source)
                self._session.flush()
            provenance.record(
                dest,
                tensor_name=name,
                ranges=provenance.ranges_of(None, tuple(dest.shape)),
                packing=str(dest.dtype).removeprefix("torch."),
            )
            self.mapped_host_bytes += int(region.nbytes)
            return dest
        return self.load_tensor("tok_embeddings.weight", temporary=temporary)

    def load_readout(self, *, temporary: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.is_hf_exl3:
            read_logit = self._load_fp32_vector(
                "model.language_model.wide_residual_readout.read_logit", temporary=temporary
            )
            norm = self.load_tensor("model.language_model.norm.weight", temporary=temporary)
            return read_logit, norm
        read_logit = self._load_fp32_vector("wide_residual_readout.read_logit", temporary=temporary)
        norm = self.load_tensor("norm.weight", temporary=temporary)
        return read_logit, norm

    def load_lm_head(self, *, temporary: bool = False):
        if self.config.is_hf_exl3:
            rows = (
                None
                if self.shard.world_size == 1
                else self.shard.partition(self.config.vocab_size, alignment=128)
            )
            return self.load_exl3_linear("lm_head", rows=rows, temporary=temporary)
        rows = self.shard.partition(self.config.vocab_size)
        return self.load_bf16_linear("output", rows=rows, temporary=temporary)

    def load_gdp(
        self,
        prefix: str,
        *,
        quantize_mxfp8: bool = False,
        temporary: bool = False,
    ) -> GDPWeights:
        """Load head-sharded weights for one Gated DeltaProduct layer.

        When ``quantize_mxfp8=True``, dynamically quantizes ``wqkv_gate`` and ``wo`` to
        packed MXFP8 while keeping ``w_decay_beta``, ``conv1d``, ``A_log``, ``dt_bias``,
        and ``o_norm`` in native BF16/FP32. Requires 128-aligned rank-local dimensions.
        """
        gdp = self.config.gdp
        attn = f"{prefix}.attention"
        head_range = self.shard.partition(gdp.n_v_heads)
        local_heads = head_range[1] - head_range[0]

        q_range = self.shard.partition(gdp.q_dim, alignment=gdp.qk_head_dim)
        k_range = self.shard.partition(gdp.k_dim, alignment=gdp.num_householder * gdp.qk_head_dim)
        v_range = self.shard.partition(gdp.v_dim, alignment=gdp.num_householder * gdp.v_head_dim)
        o_range = self.shard.partition(gdp.output_dim, alignment=gdp.v_head_dim)
        beta_range = self.shard.partition(gdp.beta_dim, alignment=gdp.num_householder)

        local_qkv_rows = (
            (q_range[1] - q_range[0])
            + (k_range[1] - k_range[0])
            + (v_range[1] - v_range[0])
            + (o_range[1] - o_range[0])
        )
        local_o_cols = o_range[1] - o_range[0]
        if quantize_mxfp8 and (self.config.dim % 128 != 0 or local_qkv_rows % 128 != 0 or local_o_cols % 128 != 0):
            raise ValueError(
                "GDP MXFP8 quantization requires 128-aligned per-rank dimensions "
                f"(dim={self.config.dim}, wqkv_gate_rows={local_qkv_rows}, wo_cols={local_o_cols} "
                f"at TP{self.shard.world_size})"
            )

        if quantize_mxfp8:
            alloc = None if temporary else persistent_empty
            wqkv_bf16 = self.load_bf16_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv", f"{attn}.wo_gate"),
                row_ranges=(q_range, k_range, v_range, o_range),
                temporary=True,
            )
            wqkv_gate: MXFP8LinearWeight | torch.Tensor = quantize_bf16_linear_as_mxfp8(
                wqkv_bf16, allocate=alloc, rows_per_chunk=1024
            )
            del wqkv_bf16
        else:
            wqkv_gate = self.load_bf16_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv", f"{attn}.wo_gate"),
                row_ranges=(q_range, k_range, v_range, o_range),
                temporary=temporary,
            )
        w_decay_beta = self.load_bf16_linear_group(
            (f"{attn}.w_decay", f"{attn}.w_beta"),
            row_ranges=(head_range, beta_range),
            temporary=temporary,
        )
        if quantize_mxfp8:
            alloc = None if temporary else persistent_empty
            wo_bf16 = self.load_bf16_linear(f"{attn}.wo", columns=o_range, temporary=True)
            wo: MXFP8LinearWeight | torch.Tensor = quantize_bf16_linear_as_mxfp8(wo_bf16, allocate=alloc, rows_per_chunk=1024)
            del wo_bf16
        else:
            wo = self.load_bf16_linear(f"{attn}.wo", columns=o_range, temporary=temporary)
        conv1d = self.load_bf16_linear_group(
            (f"{attn}.q_conv1d", f"{attn}.k_conv1d", f"{attn}.v_conv1d"),
            row_ranges=(q_range, k_range, v_range),
            temporary=temporary,
        )
        a_log = self._load_fp32_vector(f"{attn}.decay.A_log", extent=slice(*head_range), temporary=temporary)
        dt_bias = self._load_fp32_vector(f"{attn}.decay.dt_bias", extent=slice(*head_range), temporary=temporary)
        o_norm = self.load_tensor(f"{attn}.o_norm.weight", extent=slice(*o_range), temporary=temporary)
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=w_decay_beta,
            wo=wo,
            conv1d=conv1d,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_dim=q_range[1] - q_range[0],
            k_dim=k_range[1] - k_range[0],
            v_dim=v_range[1] - v_range[0],
            output_dim=o_range[1] - o_range[0],
            local_heads=local_heads,
        )

    def load_dsa_indexer(
        self,
        prefix: str,
        *,
        dsa: DSAConfig,
        temporary: bool = False,
    ) -> DSAIndexerWeights:
        """Load replicated DSA lightning indexer weights."""
        idx = f"{prefix}.attention.indexer"
        q_norm_w, q_norm_b, k_norm_w, k_norm_b = self.load_tensors(
            (
                f"{idx}.q_input_norm.weight",
                f"{idx}.q_input_norm.bias",
                f"{idx}.k_norm.weight",
                f"{idx}.k_norm.bias",
            ),
            temporary=temporary,
        )
        wq_b = self.load_mxfp8_linear(f"{idx}.wq_b", temporary=temporary)
        wk_weights_proj = self.load_bf16_linear_group(
            (f"{idx}.wk", f"{idx}.weights_proj"), temporary=temporary
        )
        return DSAIndexerWeights(
            q_input_norm_weight=q_norm_w,
            q_input_norm_bias=q_norm_b,
            wq_b=wq_b,
            wk_weights_proj=wk_weights_proj,
            k_norm_weight=k_norm_w,
            k_norm_bias=k_norm_b,
            head_dim=dsa.head_dim,
            n_heads=dsa.n_heads,
        )

    def load_sparse_mqa(
        self,
        prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
        temporary: bool = False,
    ) -> SparseMQAWeights:
        """Load Sparse MQA weights (Q/O sharded by ``n_heads / tp``, single KV head and DSA replicated)."""
        attn = f"{prefix}.attention"
        head_dim = self.config.head_dim
        q_range = self.shard.partition(self.config.n_heads * head_dim, alignment=head_dim)
        kv_size = self.config.n_kv_heads * head_dim
        kv_range = (0, kv_size)
        qkv_proj = self.load_mxfp8_linear_group(
            (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv"),
            row_ranges=(q_range, kv_range, kv_range),
            temporary=temporary,
        )
        wo = self.load_mxfp8_linear(f"{attn}.wo", columns=q_range, temporary=temporary)
        indexer = self.load_dsa_indexer(prefix, dsa=dsa, temporary=temporary) if has_indexer else None
        q_size = q_range[1] - q_range[0]
        return SparseMQAWeights(
            qkv_proj=qkv_proj,
            wo=wo,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=q_size // head_dim,
        )

    def load_dense_ffn(
        self,
        prefix: str,
        *,
        subpath: str = "ffn.ffn",
        intermediate_size: int | None = None,
        temporary: bool = False,
    ) -> UngatedMLPWeights:
        """Load rank-local MXFP8 or BF16 weights for a dense FFN or shared expert."""
        inter = self.config.hidden_dim if intermediate_size is None else intermediate_size
        inter_range = self.shard.partition(inter, alignment=32)
        base = f"{prefix}.{subpath}"
        w1 = self.load_mxfp8_linear(f"{base}.w1", rows=inter_range, temporary=temporary)
        w2 = self.load_mxfp8_linear(f"{base}.w2", columns=inter_range, temporary=temporary)
        return UngatedMLPWeights(w1=w1, w2=w2)

    def load_routed_experts(
        self,
        prefix: str,
        *,
        expert_ids: Sequence[int] | None = None,
        prepare_b12x: bool = True,
        temporary: bool = False,
    ) -> PreparedExperts | RoutedMXFP4Weights:
        """Load packed MXFP4 routed experts sharded along ``expert_hidden_dim / tp``."""
        self._require_open()
        moe_cfg = self.config.moe
        ids = tuple(range(moe_cfg.num_experts)) if expert_ids is None else tuple(expert_ids)
        if not ids:
            raise ValueError("expert_ids must be nonempty")
        count = len(ids)
        latent = moe_cfg.expert_latent_dim
        inter = moe_cfg.expert_hidden_dim
        first, last = self.shard.partition(inter, alignment=128)
        local = last - first

        # b12x W4A8 preparation repacks logical FP4 weights and UE8M0 scales in place,
        # so the buffers must reside in persistent storage unless the caller marks them temporary.
        alloc = torch.empty if temporary else persistent_empty
        w1 = alloc((count, local, latent // 2), dtype=torch.uint8, device=self.device)
        s1 = alloc((count, local, latent // 32), dtype=torch.uint8, device=self.device)
        w2 = alloc((count, latent, local // 2), dtype=torch.uint8, device=self.device)
        s2 = alloc((count, latent, local // 32), dtype=torch.uint8, device=self.device)

        flush_stride = 64
        for idx, expert in enumerate(ids):
            ep = f"{prefix}.experts.{expert}"
            w1_src = self._sources[f"{ep}.w1.weight"]
            s1_src = self._sources[f"{ep}.w1.weight_scale"]
            w2_src = self._sources[f"{ep}.w2.weight"]
            s2_src = self._sources[f"{ep}.w2.weight_scale"]
            if (
                w1_src.dtype != torch.uint8 or tuple(w1_src.shape) != (inter, latent // 2)
                or s1_src.dtype != torch.uint8 or tuple(s1_src.shape) != (inter, latent // 32)
                or w2_src.dtype != torch.uint8 or tuple(w2_src.shape) != (latent, inter // 2)
                or s2_src.dtype != torch.uint8 or tuple(s2_src.shape) != (latent, inter // 32)
            ):
                raise ValueError(f"{ep}: unexpected MXFP4 expert geometry or dtype")
            self._copy(w1[idx], w1_src[first:last], numeric=not prepare_b12x)
            self._copy(s1[idx], s1_src[first:last], numeric=not prepare_b12x)
            self._copy(w2[idx], w2_src[:, first // 2 : last // 2], numeric=not prepare_b12x)
            self._copy(s2[idx], s2_src[:, first // 32 : last // 32], numeric=not prepare_b12x)
            if (idx + 1) % flush_stride == 0:
                self._session.flush()
        self._session.flush()

        if not prepare_b12x:
            return RoutedMXFP4Weights(w1_weight=w1, w1_scale=s1, w2_weight=w2, w2_scale=s2)

        from b12x.moe import fused_moe as moe

        clamp_scale = self.config.squared_relu_tanh_clamp_scale
        activation = (
            moe.ActivationSpec(
                mode="a8",
                nonlinearity="clamped_relu2",
                io_dtype=torch.bfloat16,
                relu2_clamp_scale=clamp_scale,
            )
            if clamp_scale is not None
            else moe.ActivationSpec(mode="a8", nonlinearity="relu2", io_dtype=torch.bfloat16)
        )
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=activation,
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=latent, intermediate_size=local),
        )
        ones_cpu = torch.ones((count,), dtype=torch.float32, device=self.device)
        ones = ones_cpu if temporary else persistent_copy(ones_cpu)
        record_numeric_tensor(ones)
        packed = moe.PackedWeights(
            w13=w1,
            w2=w2,
            w13_block_scales=s1,
            w2_block_scales=s2,
            w13_global_scales=ones,
            w2_global_scales=ones,
        )
        return prepare_experts_weights(
            plan=plan,
            weights=packed,
            allocate=None if temporary else persistent_empty,
        )

    def load_latent_moe(
        self,
        prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
        expert_ids: Sequence[int] | None = None,
        prepare_b12x: bool = True,
        tiered_packer: TieredExpertExtentPacker | None = None,
        moe_layer_idx: int | None = None,
        temporary: bool = False,
    ) -> LatentMoEWeights:
        """Load one shortcut latent MoE layer (router, latent projs, MXFP4 experts, shared expert)."""
        shortcut_read_logit = (
            self._load_fp32_vector(f"{prefix}.shortcut_moe_reader.read_logit", temporary=temporary)
            if (with_wide_residual and with_shortcut)
            else None
        )
        shortcut_norm = (
            self.load_tensor(f"{prefix}.shortcut_moe_pre_norm.weight", temporary=temporary)
            if with_shortcut
            else None
        )
        gate = self.load_bf16_linear(f"{prefix}.gate", temporary=temporary)
        router_biases = (
            self.load_tensor(f"{prefix}.router_biases", temporary=temporary)
            if self.config.moe.use_load_balancing_bias
            else None
        )
        down_proj = self.load_bf16_linear(f"{prefix}.routed_expert_down_proj", temporary=temporary)
        latent_norm = self.load_tensor(f"{prefix}.routed_expert_norm.weight", temporary=temporary)
        up_proj = self.load_bf16_linear(f"{prefix}.routed_expert_up_proj", temporary=temporary)
        shared = self.load_dense_ffn(
            prefix,
            subpath="shared_experts",
            intermediate_size=self.config.moe.shared_intermediate_dim,
            temporary=temporary,
        )
        if tiered_packer is not None:
            if moe_layer_idx is None:
                raise ValueError("tiered_packer requires moe_layer_idx")
            if not prepare_b12x:
                raise ValueError("tiered_packer requires prepare_b12x=True")
            experts: PreparedExperts | RoutedMXFP4Weights | OffloadedLayerScales = tiered_packer.load_or_ingest(
                moe_layer_idx,
                lambda: self.load_routed_experts(
                    prefix,
                    expert_ids=expert_ids,
                    prepare_b12x=True,
                    temporary=True,
                ),
                device=self.device,
            )
        else:
            experts = self.load_routed_experts(
                prefix,
                expert_ids=expert_ids,
                prepare_b12x=prepare_b12x,
                temporary=temporary,
            )
        return LatentMoEWeights(
            shortcut_read_logit=shortcut_read_logit,
            shortcut_norm=shortcut_norm,
            gate=gate,
            router_biases=router_biases,
            routed_expert_down_proj=down_proj,
            routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj,
            experts=experts,
            shared_experts=shared,
        )

    def load_block(
        self,
        block_idx: int,
        *,
        expert_ids: Sequence[int] | None = None,
        prepare_b12x: bool = True,
        gdp_quantization: str | None = None,
        tiered_packer: TieredExpertExtentPacker | None = None,
        moe_layer_idx: int | None = None,
        temporary: bool = False,
    ) -> BlockWeights:
        """Load one complete fused decoder block (mixer + optional dense FFN or shortcut MoE)."""
        if self.config.is_hf_exl3:
            if gdp_quantization is not None:
                raise ValueError("gdp_quantization is not supported for Mistral 5 EXL3 checkpoints")
            if tiered_packer is not None:
                raise ValueError("tiered_packer is not supported for Mistral 5 EXL3 checkpoints")
            return self._load_hf_exl3_block(block_idx, expert_ids=expert_ids, temporary=temporary)
        if gdp_quantization not in (None, "mxfp8"):
            raise ValueError(f"gdp_quantization must be None or 'mxfp8', got {gdp_quantization!r}")
        spec = self.config.blocks[block_idx]
        mp = spec.mixer_prefix
        attention_norm = self.load_tensor(f"{mp}.attention_norm.weight", temporary=temporary)
        attention_conn = self.load_wide_residual(mp, "attention", temporary=temporary)
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = self.load_gdp(
                mp,
                quantize_mxfp8=(gdp_quantization == "mxfp8"),
                temporary=temporary,
            )
        else:
            mixer = self.load_sparse_mqa(
                mp, has_indexer=spec.has_indexer, dsa=self.config.dsa, temporary=temporary
            )

        ffn_norm: torch.Tensor | None = None
        ffn_conn: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            fp = spec.ffn_prefix
            assert fp is not None
            ffn_norm = self.load_tensor(f"{fp}.ffn_norm.weight", temporary=temporary)
            ffn_conn = self.load_wide_residual(fp, "ffn", temporary=temporary)
            if spec.is_dense_ffn:
                ffn = self.load_dense_ffn(fp, subpath="ffn.ffn", temporary=temporary)
            else:
                ffn = self.load_latent_moe(
                    fp,
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                    expert_ids=expert_ids,
                    prepare_b12x=prepare_b12x,
                    tiered_packer=tiered_packer,
                    moe_layer_idx=moe_layer_idx,
                    temporary=temporary,
                )
        return BlockWeights(
            spec=spec,
            attention_norm=attention_norm,
            attention_connection=attention_conn,
            mixer=mixer,
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=ffn,
        )

    def load_global_kv_tap(
        self,
        prefix: str = "mtp_layers.0.global_kv_tap",
        *,
        temporary: bool = False,
    ) -> GlobalKVTapWeights | None:
        """Load optional replicated 7-tensor LocalSpark GlobalKVTap weights when present."""
        dim = self.config.dim
        q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM
        expected_shapes = {
            f"{prefix}.in_norm.weight": (dim,),
            f"{prefix}.q_down.weight": (LOCALSPARK_RANK, dim),
            f"{prefix}.q_norm.weight": (LOCALSPARK_RANK,),
            f"{prefix}.q_up.weight": (q_dim, LOCALSPARK_RANK),
            f"{prefix}.attn_sink": (LOCALSPARK_NUM_HEADS,),
            f"{prefix}.o_down.weight": (LOCALSPARK_RANK, q_dim),
            f"{prefix}.o_up.weight": (dim, LOCALSPARK_RANK),
        }
        prefixed_keys = sorted(k for k in self._sources if k.startswith(f"{prefix}."))
        if not prefixed_keys:
            return None
        unexpected = [k for k in prefixed_keys if k not in expected_shapes]
        if unexpected:
            raise ValueError(f"Unexpected GlobalKVTap keys under {prefix!r}: {unexpected}")
        missing = [k for k in expected_shapes if k not in self._sources]
        if missing:
            raise ValueError(f"Incomplete GlobalKVTap tensor set under {prefix!r}; missing: {missing}")
        for key, exp_shape in expected_shapes.items():
            src = self._sources[key]
            actual_shape = tuple(src.shape)
            if actual_shape != exp_shape:
                raise ValueError(f"{key}: expected shape {exp_shape}, got {actual_shape}")
            if not src.is_floating_point():
                raise ValueError(f"{key}: expected floating-point tensor, got {src.dtype}")

        return GlobalKVTapWeights(
            in_norm=self.load_tensor(f"{prefix}.in_norm.weight", dtype=torch.float32, temporary=temporary),
            q_down=self.load_tensor(f"{prefix}.q_down.weight", dtype=torch.bfloat16, temporary=temporary),
            q_norm=self.load_tensor(f"{prefix}.q_norm.weight", dtype=torch.float32, temporary=temporary),
            q_up=self.load_tensor(f"{prefix}.q_up.weight", dtype=torch.bfloat16, temporary=temporary),
            attn_sink=self.load_tensor(f"{prefix}.attn_sink", dtype=torch.float32, temporary=temporary),
            o_down=self.load_tensor(f"{prefix}.o_down.weight", dtype=torch.bfloat16, temporary=temporary),
            o_up=self.load_tensor(f"{prefix}.o_up.weight", dtype=torch.bfloat16, temporary=temporary),
        )

    def _load_hf_exl3_gdp(self, mixer_prefix: str, *, temporary: bool = False) -> GDPWeights:
        gdp = self.config.gdp
        sharded = self.shard.world_size > 1
        head_range = self.shard.partition(gdp.n_v_heads)
        local_heads = head_range[1] - head_range[0]
        q_range = self.shard.partition(gdp.q_dim, alignment=max(128, gdp.qk_head_dim) if sharded else gdp.qk_head_dim)
        k_align = gdp.num_householder * gdp.qk_head_dim
        k_range = self.shard.partition(gdp.k_dim, alignment=max(128, k_align) if sharded else k_align)
        v_align = gdp.num_householder * gdp.v_head_dim
        v_range = self.shard.partition(gdp.v_dim, alignment=max(128, v_align) if sharded else v_align)
        o_range = self.shard.partition(gdp.output_dim, alignment=max(128, gdp.v_head_dim) if sharded else gdp.v_head_dim)
        beta_range = self.shard.partition(gdp.beta_dim, alignment=gdp.num_householder)

        local_q = q_range[1] - q_range[0]
        local_k = k_range[1] - k_range[0]
        local_v = v_range[1] - v_range[0]
        local_o = o_range[1] - o_range[0]

        q_w = self.load_exl3_linear(f"{mixer_prefix}.q_proj", rows=q_range if sharded else None, temporary=temporary)
        k_w = self.load_exl3_linear(f"{mixer_prefix}.k_proj", rows=k_range if sharded else None, temporary=temporary)
        v_w = self.load_exl3_linear(f"{mixer_prefix}.v_proj", rows=v_range if sharded else None, temporary=temporary)
        g_w = self.load_exl3_linear(f"{mixer_prefix}.o_gate_proj", rows=o_range if sharded else None, temporary=temporary)
        wqkv_gate = GroupedLinearWeights(
            parts=(q_w, k_w, v_w, g_w),
            widths=(local_q, local_k, local_v, local_o),
        )
        w_decay_beta = self._load_cast_bf16_linear_group(
            (f"{mixer_prefix}.decay_proj.weight", f"{mixer_prefix}.beta_proj.weight"),
            row_ranges=(head_range, beta_range) if sharded else None,
            temporary=temporary,
        )
        wo = self.load_exl3_linear(f"{mixer_prefix}.o_proj", columns=o_range if sharded else None, temporary=temporary)
        conv_raw = self.load_tensor(f"{mixer_prefix}.conv1d.weight", temporary=True)
        if conv_raw.ndim == 3 and conv_raw.shape[1] == 1:
            conv_raw = conv_raw.squeeze(1)
        if sharded:
            k_off = gdp.q_dim
            v_off = gdp.q_dim + gdp.k_dim
            conv_raw = torch.cat(
                (
                    conv_raw[q_range[0] : q_range[1]],
                    conv_raw[k_off + k_range[0] : k_off + k_range[1]],
                    conv_raw[v_off + v_range[0] : v_off + v_range[1]],
                ),
                dim=0,
            )
        conv_bf16 = conv_raw.to(torch.bfloat16).contiguous()
        conv1d = conv_bf16 if temporary else persistent_copy(conv_bf16)
        if not temporary:
            record_numeric_tensor(conv1d)
        a_log = self._load_fp32_vector(
            f"{mixer_prefix}.A_log", extent=slice(*head_range) if sharded else None, temporary=temporary
        )
        dt_bias = self._load_fp32_vector(
            f"{mixer_prefix}.dt_bias", extent=slice(*head_range) if sharded else None, temporary=temporary
        )
        o_norm = self.load_tensor(
            f"{mixer_prefix}.o_norm.weight", extent=slice(*o_range) if sharded else None, temporary=temporary
        )
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=w_decay_beta,
            wo=wo,
            conv1d=conv1d,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_dim=local_q,
            k_dim=local_k,
            v_dim=local_v,
            output_dim=local_o,
            local_heads=local_heads,
        )

    def _load_hf_exl3_sparse_mqa(
        self,
        mixer_prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
        temporary: bool = False,
    ) -> SparseMQAWeights:
        head_dim = self.config.head_dim
        sharded = self.shard.world_size > 1
        q_range = self.shard.partition(
            self.config.n_heads * head_dim, alignment=max(128, head_dim) if sharded else head_dim
        )
        q_size = q_range[1] - q_range[0]
        kv_size = self.config.n_kv_heads * head_dim
        q_w = self.load_exl3_linear(f"{mixer_prefix}.q_proj", rows=q_range if sharded else None, temporary=temporary)
        k_w = self.load_exl3_linear(f"{mixer_prefix}.k_proj", temporary=temporary)
        v_w = self.load_exl3_linear(f"{mixer_prefix}.v_proj", temporary=temporary)
        qkv_proj = GroupedLinearWeights(parts=(q_w, k_w, v_w), widths=(q_size, kv_size, kv_size))
        wo = self.load_exl3_linear(f"{mixer_prefix}.o_proj", columns=q_range if sharded else None, temporary=temporary)
        indexer: DSAIndexerWeights | None = None
        if has_indexer:
            q_norm_w, q_norm_b, k_norm_w, k_norm_b = self.load_tensors(
                (
                    f"{mixer_prefix}.indexer_q_input_norm.weight",
                    f"{mixer_prefix}.indexer_q_input_norm.bias",
                    f"{mixer_prefix}.indexer_k_norm.weight",
                    f"{mixer_prefix}.indexer_k_norm.bias",
                ),
                temporary=temporary,
            )
            wq_b = self._load_cast_bf16_linear_group((f"{mixer_prefix}.indexer_wq_b.weight",), temporary=temporary)
            wk_weights_proj = self._load_cast_bf16_linear_group(
                (f"{mixer_prefix}.indexer_wk.weight", f"{mixer_prefix}.indexer_weights_proj.weight"),
                temporary=temporary,
            )
            indexer = DSAIndexerWeights(
                q_input_norm_weight=q_norm_w,
                q_input_norm_bias=q_norm_b,
                wq_b=wq_b,
                wk_weights_proj=wk_weights_proj,
                k_norm_weight=k_norm_w,
                k_norm_bias=k_norm_b,
                head_dim=dsa.head_dim,
                n_heads=dsa.n_heads,
            )
        return SparseMQAWeights(
            qkv_proj=qkv_proj,
            wo=wo,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=q_size // head_dim,
        )

    def _load_hf_exl3_latent_moe(
        self,
        ffn_prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ) -> LatentMoEWeights:
        shortcut_read_logit = (
            self._load_fp32_vector(f"{ffn_prefix}.shortcut_moe_reader.read_logit", temporary=temporary)
            if (with_wide_residual and with_shortcut)
            else None
        )
        shortcut_norm = (
            self.load_tensor(f"{ffn_prefix}.shortcut_moe_pre_norm.weight", temporary=temporary)
            if with_shortcut
            else None
        )
        gate = self._load_cast_bf16_linear_group((f"{ffn_prefix}.gate.weight",), temporary=temporary)
        router_biases = (
            self.load_tensor(f"{ffn_prefix}.router_biases", temporary=temporary)
            if self.config.moe.use_load_balancing_bias
            else None
        )
        down_proj = self.load_exl3_linear(f"{ffn_prefix}.routed_expert_down_proj", temporary=temporary)
        latent_norm = self.load_tensor(f"{ffn_prefix}.routed_expert_norm.weight", temporary=temporary)
        up_proj = self.load_exl3_linear(f"{ffn_prefix}.routed_expert_up_proj", temporary=temporary)
        shared_range = (
            None
            if self.shard.world_size == 1
            else self.shard.partition(self.config.moe.shared_intermediate_dim, alignment=128)
        )
        shared = UngatedMLPWeights(
            w1=self.load_exl3_linear(f"{ffn_prefix}.shared_w1", rows=shared_range, temporary=temporary),
            w2=self.load_exl3_linear(f"{ffn_prefix}.shared_w2", columns=shared_range, temporary=temporary),
        )
        experts = self.load_exl3_routed_experts(ffn_prefix, expert_ids=expert_ids, temporary=temporary)
        return LatentMoEWeights(
            shortcut_read_logit=shortcut_read_logit,
            shortcut_norm=shortcut_norm,
            gate=gate,
            router_biases=router_biases,
            routed_expert_down_proj=down_proj,
            routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj,
            experts=experts,
            shared_experts=shared,
        )

    def _load_hf_exl3_block(
        self,
        block_idx: int,
        *,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ) -> BlockWeights:
        spec = self.config.blocks[block_idx]
        bp = f"model.language_model.layers.{block_idx}"
        attention_norm = self.load_tensor(f"{bp}.attention_norm.weight", temporary=temporary)
        attention_conn = self.load_wide_residual(bp, "attention", temporary=temporary)
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = self._load_hf_exl3_gdp(f"{bp}.mixer", temporary=temporary)
        else:
            mixer = self._load_hf_exl3_sparse_mqa(
                f"{bp}.mixer", has_indexer=spec.has_indexer, dsa=self.config.dsa, temporary=temporary
            )
        ffn_norm: torch.Tensor | None = None
        ffn_conn: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            ffn_norm = self.load_tensor(f"{bp}.ffn_norm.weight", temporary=temporary)
            ffn_conn = self.load_wide_residual(bp, "ffn", temporary=temporary)
            if spec.is_dense_ffn:
                inter_range = (
                    None
                    if self.shard.world_size == 1
                    else self.shard.partition(self.config.hidden_dim, alignment=128)
                )
                ffn = UngatedMLPWeights(
                    w1=self.load_exl3_linear(f"{bp}.ffn.w1", rows=inter_range, temporary=temporary),
                    w2=self.load_exl3_linear(f"{bp}.ffn.w2", columns=inter_range, temporary=temporary),
                )
            else:
                ffn = self._load_hf_exl3_latent_moe(
                    f"{bp}.ffn",
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                    expert_ids=expert_ids,
                    temporary=temporary,
                )
        return BlockWeights(
            spec=spec,
            attention_norm=attention_norm,
            attention_connection=attention_conn,
            mixer=mixer,
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=ffn,
        )

    def load_mtp(
        self,
        layer_idx: int = 0,
        *,
        expert_ids: Sequence[int] | None = None,
        prepare_b12x: bool = True,
        tiered_packer: TieredExpertExtentPacker | None = None,
        moe_layer_idx: int | None = None,
        draft_head: object | None = None,
        load_indexer: bool = True,
        temporary: bool = False,
    ) -> MTPWeights:
        """Load the 1-layer Mistral 5 MTP drafter weights."""
        if self.config.mtp is None:
            raise ValueError("Mistral 5 config does not declare an MTP drafter")
        mtp = self.config.mtp
        if not 0 <= layer_idx < mtp.n_layers:
            raise ValueError(f"MTP layer_idx {layer_idx} out of range [0, {mtp.n_layers})")
        if self.config.is_hf_exl3:
            if tiered_packer is not None:
                raise ValueError("tiered_packer is not supported for Mistral 5 EXL3 checkpoints")
            if not mtp.is_moe:
                raise ValueError("Mistral 5 EXL3 MTP loader requires mtp.is_moe=True")
            norm_e = (
                self.load_tensor("mtp.pre_fc_norm_embedding.weight", temporary=temporary)
                if mtp.norm_strategy == "megatron"
                else None
            )
            norm_h = (
                self.load_tensor("mtp.pre_fc_norm_hidden.weight", temporary=temporary)
                if mtp.norm_strategy == "megatron"
                else None
            )
            col_range = (
                None
                if self.shard.world_size == 1
                else self.shard.partition(2 * self.config.dim, alignment=128)
            )
            linear = self.load_exl3_linear("mtp.fc", columns=col_range, temporary=temporary)
            norm = self.load_tensor("mtp.norm.weight", temporary=temporary)
            lp = f"mtp.layers.{layer_idx}"
            mtp_dsa = mtp.dsa if mtp.dsa is not None else self.config.dsa
            attention_norm = self.load_tensor(f"{lp}.attention_norm.weight", temporary=temporary)
            attention = self._load_hf_exl3_sparse_mqa(
                f"{lp}.mixer", has_indexer=load_indexer, dsa=mtp_dsa, temporary=temporary
            )
            ffn_norm = self.load_tensor(f"{lp}.ffn_norm.weight", temporary=temporary)
            ffn = self._load_hf_exl3_latent_moe(
                f"{lp}.ffn",
                with_wide_residual=False,
                with_shortcut=mtp.shortcut_moe,
                expert_ids=expert_ids,
                temporary=temporary,
            )
            return MTPWeights(
                norm_e=norm_e,
                norm_h=norm_h,
                linear=linear,
                norm=norm,
                attention_norm=attention_norm,
                attention=attention,
                ffn_norm=ffn_norm,
                ffn=ffn,
                draft_head=None,
            )
        norm_e = (
            self.load_tensor("mtp_norm_e.weight", temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        norm_h = (
            self.load_tensor("mtp_norm_h.weight", temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        col_range = self.shard.partition(2 * self.config.dim, alignment=32)
        linear = self.load_mxfp8_linear("mtp_linear", columns=col_range, temporary=temporary)
        norm = self.load_tensor("mtp_norm.weight", temporary=temporary)

        lp = f"mtp_layers.{layer_idx}"
        mtp_dsa = mtp.dsa if mtp.dsa is not None else self.config.dsa
        attention_norm = self.load_tensor(f"{lp}.attention_norm.weight", temporary=temporary)
        attention = self.load_sparse_mqa(lp, has_indexer=load_indexer, dsa=mtp_dsa, temporary=temporary)
        ffn_norm = self.load_tensor(f"{lp}.ffn_norm.weight", temporary=temporary)
        if mtp.is_moe:
            ffn: LatentMoEWeights | UngatedMLPWeights = self.load_latent_moe(
                lp,
                with_wide_residual=False,
                with_shortcut=mtp.shortcut_moe,
                expert_ids=expert_ids,
                prepare_b12x=prepare_b12x,
                tiered_packer=tiered_packer,
                moe_layer_idx=moe_layer_idx,
                temporary=temporary,
            )
        else:
            ffn = self.load_dense_ffn(lp, subpath="ffn.ffn", temporary=temporary)
        global_kv_tap = self.load_global_kv_tap(f"{lp}.global_kv_tap", temporary=temporary)
        return MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=linear,
            norm=norm,
            attention_norm=attention_norm,
            attention=attention,
            ffn_norm=ffn_norm,
            ffn=ffn,
            draft_head=draft_head,
            global_kv_tap=global_kv_tap,
        )
