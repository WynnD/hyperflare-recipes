# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the text projections for each rank from the mixed ModelOpt checkpoint."""

from dataclasses import dataclass, replace

import torch

from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    GroupedLinearWeights,
    transient_storage_context,
)
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig, PREFIX

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@weight_container(("qkv", "output", "input_norm", "post_attention_norm", "pre_feedforward_norm",
                   "post_feedforward_norm", "mlp_gate_up", "mlp_down"))
@dataclass(frozen=True)
class LayerWeights:
    qkv: object
    output: object
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    pre_feedforward_norm: torch.Tensor
    post_feedforward_norm: torch.Tensor
    mlp_gate_up: object
    mlp_down: object


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    scale_scratch: tuple = ()

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        shard,
        progress=None,
        core_storage=None,
        draft_snapshot=None,
        vision: bool = False,
    ):
        config = ModelConfig.load(manifest.metadata_path)
        if config.is_exl3:
            if shard.world_size != 1:
                raise ValueError("Muse-Glimmer EXL3 checkpoints currently support TP=1 only")
            if vision:
                raise ValueError(
                    "Muse-Glimmer EXL3 checkpoints currently support language-model-only (--language-model-only)"
                )
        first, last, width = config.vocabulary_partition(shard)
        if draft_snapshot is not None:
            from .draft_config import DraftConfig
            config = replace(config, draft=DraftConfig.load(draft_snapshot, config))
        before = allocated_tensor_bytes(device)
        with transient_storage_context(core_storage), GlimmerLoader(
            manifest, device, prefixes=(PREFIX + ".", "lm_head."), progress=progress
        ) as loader:
            if config.is_exl3:
                embedding = loader.load_exl3_embedding(config)
                norm = loader.load_tensor(PREFIX + ".norm.weight", dtype=torch.bfloat16)
                head = loader.load_exl3_head(config, width)
                head_features = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
                if head_features != width:
                    raise ValueError("The Glimmer head must match the padded vocabulary partition")
                layers = tuple(loader.load_exl3_layer(i, config) for i in range(config.layers))
            else:
                embedding = loader.load_embedding(config, shard)
                norm = loader.load_tensor(PREFIX + ".norm.weight", dtype=torch.bfloat16)
                head = loader.load_head(first, last, width)
                if head.out_features != width:
                    raise ValueError("The Glimmer head must match the padded vocabulary partition")
                layers = tuple(loader.load_layer(i, config, shard) for i in range(config.layers))
        draft = None
        if draft_snapshot is not None:
            from .draft_weights import load_draft
            with transient_storage_context(core_storage):
                draft = load_draft(draft_snapshot, config.draft, device, shard, progress=progress)
        vision_weights = None
        if vision:
            from .vision import VisionWeights

            with transient_storage_context(core_storage):
                vision_weights = VisionWeights.load(manifest, config, device, progress=progress)
        return cls(
            config,
            shard,
            embedding,
            norm,
            head,
            layers,
            allocated_tensor_bytes(device) - before,
            draft=draft,
            vision=vision_weights,
        )


class GlimmerLoader(DirectWeightLoader):
    def load_exl3_linear(self, prefix, *, expected_in=None, expected_out=None):
        """Load one EXL3 MUL1 dense projection (trellis, suh, svh, mul1)."""
        from hyperflare_recipes.components.exl3 import (
            EXL3_DENSE_BITS,
            EXL3TrellisWeight,
            exl3_bits_from_trellis,
            validate_mul1_sentinel,
        )

        self._require_open()
        names = (f"{prefix}.trellis", f"{prefix}.suh", f"{prefix}.svh", f"{prefix}.mul1")
        missing = [name for name in names if name not in self._sources]
        if missing:
            raise ValueError(f"{prefix}: missing EXL3 tensors {missing}")
        t_src = self._sources[f"{prefix}.trellis"]
        suh_src = self._sources[f"{prefix}.suh"]
        svh_src = self._sources[f"{prefix}.svh"]
        mul1_src = self._sources[f"{prefix}.mul1"]
        if t_src.ndim != 3 or t_src.dtype != torch.int16:
            raise ValueError(f"{prefix}.trellis: expected 3D int16, got {t_src.dtype} {tuple(t_src.shape)}")
        bits = exl3_bits_from_trellis(
            tuple(t_src.shape), name=f"{prefix}.trellis", allowed=EXL3_DENSE_BITS
        )
        in_features = int(t_src.shape[0]) * 16
        out_features = int(t_src.shape[1]) * 16
        if expected_in is not None and in_features != expected_in:
            raise ValueError(f"{prefix}: expected in_features {expected_in}, got {in_features}")
        if expected_out is not None and out_features != expected_out:
            raise ValueError(f"{prefix}: expected out_features {expected_out}, got {out_features}")
        if suh_src.ndim != 1 or suh_src.dtype != torch.float16 or tuple(suh_src.shape) != (in_features,):
            raise ValueError(
                f"{prefix}.suh: expected 1D float16 ({in_features},), got {suh_src.dtype} {tuple(suh_src.shape)}"
            )
        if svh_src.ndim != 1 or svh_src.dtype != torch.float16 or tuple(svh_src.shape) != (out_features,):
            raise ValueError(
                f"{prefix}.svh: expected 1D float16 ({out_features},), got {svh_src.dtype} {tuple(svh_src.shape)}"
            )
        trellis = persistent_empty(tuple(t_src.shape), dtype=torch.int16, device=self.device)
        suh = persistent_empty(tuple(suh_src.shape), dtype=torch.float16, device=self.device)
        svh = persistent_empty(tuple(svh_src.shape), dtype=torch.float16, device=self.device)
        mul1_tmp = torch.empty(tuple(mul1_src.shape), dtype=mul1_src.dtype, device=self.device)
        self._copy(trellis, t_src, numeric=True)
        self._copy(suh, suh_src, numeric=True)
        self._copy(svh, svh_src, numeric=True)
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

    def load_exl3_linear_group(self, prefixes, *, expected_in, expected_outs):
        """Load consecutive EXL3 projections into one grouped linear weight."""
        prefixes = tuple(prefixes)
        expected_outs = tuple(expected_outs)
        if not prefixes or len(prefixes) != len(expected_outs):
            raise ValueError("EXL3 linear group requires matching prefixes and expected output widths")
        parts = tuple(
            self.load_exl3_linear(prefix, expected_in=expected_in, expected_out=expected_out)
            for prefix, expected_out in zip(prefixes, expected_outs, strict=True)
        )
        return GroupedLinearWeights(parts, tuple(part.out_features for part in parts))

    def load_exl3_embedding(self, config):
        """Load the BF16 lookup table or an optional EXL3 row-table embedding."""
        from hyperflare_recipes.components.exl3 import EXL3EmbeddingWeight, validate_mul1_sentinel

        self._require_open()
        prefix = PREFIX + ".embed_tokens"
        weight_name = f"{prefix}.weight"
        if weight_name in self._sources:
            embedding = self.load_tensor(weight_name, dtype=torch.bfloat16)
            if tuple(embedding.shape) != (config.vocabulary, config.hidden):
                raise ValueError(
                    f"{weight_name}: expected BF16 {(config.vocabulary, config.hidden)}, "
                    f"got {embedding.dtype} {tuple(embedding.shape)}"
                )
            return embedding
        trellis_name = f"{prefix}.trellis"
        if trellis_name in self._sources:
            t_src = self._sources[trellis_name]
            signs_name = f"{prefix}.signs"
            if signs_name not in self._sources:
                raise ValueError(f"{prefix}: EXL3 embedding requires matching {signs_name} table")
            s_src = self._sources[signs_name]
            if t_src.ndim != 2 or t_src.dtype != torch.int16:
                raise ValueError(f"{trellis_name}: expected 2D int16, got {t_src.dtype} {tuple(t_src.shape)}")
            if s_src.ndim != 2 or s_src.dtype != torch.float16:
                raise ValueError(f"{signs_name}: expected 2D float16, got {s_src.dtype} {tuple(s_src.shape)}")
            if int(t_src.shape[0]) != config.vocabulary:
                raise ValueError(
                    f"{trellis_name}: expected {config.vocabulary} vocabulary rows, got {int(t_src.shape[0])}"
                )
            if int(s_src.shape[0]) == 0 or int(s_src.shape[1]) != 256 or int(s_src.shape[0]) * 256 != config.hidden:
                raise ValueError(
                    f"{signs_name}: expected shape ({config.hidden // 256}, 256), got {tuple(s_src.shape)}"
                )
            if int(t_src.shape[1]) % int(s_src.shape[0]) != 0:
                raise ValueError(f"{trellis_name}: row width disagrees with {signs_name}")
            words_per_group = int(t_src.shape[1]) // int(s_src.shape[0])
            trellis = persistent_empty(tuple(t_src.shape), dtype=torch.int16, device=self.device)
            signs = persistent_empty(tuple(s_src.shape), dtype=torch.float16, device=self.device)
            self._copy(trellis, t_src, numeric=True)
            self._copy(signs, s_src, numeric=True)
            mul1_name = f"{prefix}.mul1"
            if mul1_name in self._sources:
                mul1_src = self._sources[mul1_name]
                mul1_tmp = torch.empty(tuple(mul1_src.shape), dtype=mul1_src.dtype, device=self.device)
                self._copy(mul1_tmp, mul1_src, numeric=False)
                self._session.flush()
                validate_mul1_sentinel(mul1_tmp, name=mul1_name)
            else:
                self._session.flush()
            return EXL3EmbeddingWeight(
                trellis=trellis,
                signs=signs,
                vocab_size=config.vocabulary,
                hidden_size=config.hidden,
                words_per_group=words_per_group,
            )
        raise ValueError(f"{prefix}: missing BF16 weight or EXL3 trellis embedding")

    def load_exl3_head(self, config, width):
        """Load the EXL3 trellis head or a BF16 head padded to the partitioned width."""
        self._require_open()
        if "lm_head.trellis" in self._sources:
            return self.load_exl3_linear("lm_head", expected_in=config.hidden, expected_out=width)
        if "lm_head.weight" in self._sources:
            source = self._sources["lm_head.weight"]
            if (
                source.ndim != 2
                or source.dtype != torch.bfloat16
                or tuple(source.shape) != (config.vocabulary, config.hidden)
            ):
                raise ValueError(
                    f"lm_head.weight: expected BF16 {(config.vocabulary, config.hidden)}, "
                    f"got {source.dtype} {tuple(source.shape)}"
                )
            weight = self.load_tensor(
                "lm_head.weight", dtype=torch.bfloat16, temporary=width > config.vocabulary
            )
            if width <= config.vocabulary:
                return weight
            padded = persistent_empty((width, config.hidden), dtype=torch.bfloat16, device=self.device)
            padded.zero_()
            padded[: config.vocabulary].copy_(weight)
            record_numeric_tensor(padded)
            return padded
        raise ValueError("lm_head: missing EXL3 trellis or BF16 weight")

    def load_exl3_layer(self, index, config):
        a = config.attention(index)
        q_dim = a.heads * a.key_dim
        kv_dim = a.kv_heads * a.key_dim
        base = f"{PREFIX}.layers.{index}"
        qkv = self.load_exl3_linear_group(
            tuple(f"{base}.self_attn.{name}_proj" for name in ("q", "k", "v", "gate")),
            expected_in=config.hidden,
            expected_outs=(q_dim, kv_dim, kv_dim, q_dim),
        )
        output = self.load_exl3_linear(
            f"{base}.self_attn.o_proj", expected_in=q_dim, expected_out=config.hidden
        )
        norms = self.load_tensors(
            tuple(
                f"{base}.{name}_layernorm.weight"
                for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
            )
        )
        gate_up = self.load_exl3_linear_group(
            (f"{base}.mlp.gate_proj", f"{base}.mlp.up_proj"),
            expected_in=config.hidden,
            expected_outs=(config.intermediate, config.intermediate),
        )
        down = self.load_exl3_linear(
            f"{base}.mlp.down_proj", expected_in=config.intermediate, expected_out=config.hidden
        )
        return LayerWeights(qkv, output, *norms, gate_up, down)

    def load_head(self, first, last, width):
        """Both ranks need the same output width, including the final vocabulary tail."""
        return self.load_linear_group(("lm_head",), row_ranges=((first, last),), row_alignment=width)

    def load_embedding(self, config, shard):
        """Materialize the BF16 lookup table in bounded chunks using both NVFP4 scales."""
        prefix = PREFIX + ".embed_tokens"
        vocab, hidden = config.vocabulary, config.hidden
        source = self._sources[f"{prefix}.weight"]
        scale = self._sources[f"{prefix}.weight_scale"]
        scale2 = self._sources[f"{prefix}.weight_scale_2"]
        if (source.dtype != torch.uint8 or source.shape != (vocab, hidden // 2)
                or scale.dtype != torch.float8_e4m3fn or scale.shape != (vocab, hidden // 16)
                or scale2.dtype != torch.float32 or scale2.numel() != 1
                or not bool((torch.isfinite(scale2) & (scale2 > 0)).all())):
            raise ValueError(f"{prefix}: invalid W4A16_NVFP4 embedding storage")
        gain = float(scale2.item())
        first, last = shard.partition(hidden, alignment=16)
        source = source[:, first // 2:last // 2]
        scale = scale[:, first // 16:last // 16]
        hidden = last - first
        out = persistent_empty((vocab, hidden), dtype=torch.bfloat16, device=self.device)
        lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=self.device)
        chunk_rows = 4096
        w_buf = torch.empty((chunk_rows, hidden // 2), dtype=torch.uint8, device=self.device)
        s_buf = torch.empty((chunk_rows, hidden // 16), dtype=torch.float8_e4m3fn, device=self.device)
        for start in range(0, vocab, chunk_rows):
            rows = min(chunk_rows, vocab - start)
            w = w_buf[:rows]
            s = s_buf[:rows]
            self._copy(w, source[start:start + rows], numeric=False)
            self._copy(s, scale[start:start + rows], numeric=False)
            self._session.flush()
            lo = lut[(w & 0x0F).to(torch.int64)]
            hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
            deq = torch.stack((lo, hi), dim=-1).view(rows, hidden // 16, 16)
            out[start:start + rows].copy_(
                (deq * (s.float() * gain).unsqueeze(-1)).reshape(rows, hidden).to(torch.bfloat16)
            )
        record_numeric_tensor(out)
        return out

    def load_layer(self, index, config, shard):
        a = config.attention(index)
        q = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        kv = shard.partition(a.kv_heads * a.key_dim, alignment=a.key_dim)
        intermediate = shard.partition(config.intermediate, alignment=128)
        base = f"{PREFIX}.layers.{index}"
        # The loader checks both calibration scales before joining projection rows.
        qkv = self.load_linear_group(tuple(
            f"{base}.self_attn.{name}_proj" for name in ("q", "k", "v", "gate")
        ), row_ranges=(q, kv, kv, q))
        output = self.load_linear(base + ".self_attn.o_proj", columns=q)
        norms = self.load_tensors(tuple(
            f"{base}.{name}_layernorm.weight"
            for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
        ))
        gate_up = self.load_linear_group(
            (base + ".mlp.gate_proj", base + ".mlp.up_proj"), row_ranges=(intermediate, intermediate)
        )
        down = self.load_linear(base + ".mlp.down_proj", columns=intermediate)
        return LayerWeights(qkv, output, *norms, gate_up, down)
