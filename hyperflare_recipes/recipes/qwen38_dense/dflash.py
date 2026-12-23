# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen target verification with DFlash2 and DFlash (MMFlash) parallel proposals."""

from functools import partial

from hyperflare_recipes.components.dflash import DFlashConfig, DFlashPreparation, PreparedDFlashContext
from hyperflare_recipes.components.dflash2 import PreparedContext
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder


def context_factory(weights, *, compact_prefill: bool):
    """Return the prefill context writer matching the loaded draft architecture."""
    draft = weights.config.draft
    if isinstance(draft, DFlashConfig):
        return partial(
            PreparedDFlashContext,
            runtime=None,
            coordinator=None,
            compact_prefill=compact_prefill and draft.attention.window is not None,
            page_tokens=PAGE_TOKENS,
        )
    return partial(PreparedContext, runtime=None, coordinator=None, compact_prefill=compact_prefill)


class SpeculativePreparation(DFlash2Preparation):
    def __init__(self, weights, pool, requests, inputs, scratch, *, completion, frame, sequence,
                 session, workspace, verification_width=8, study_width=None):
        width = verification_width if study_width is None else study_width
        self.records = GDNLayerRecords.allocate((i for i, kind in enumerate(weights.config.layers)
            if kind == "linear_attention"), requests.capacity, pool.backing.device,
            key_heads=weights.config.gdn_key_heads, value_heads=weights.config.gdn_value_heads, width=width)

        def decoder(weights, tables, scratch, metadata, pool, *, runtime, **kwargs):
            return PreparedDecoder(weights, scratch, metadata, pool, records=self.records, **kwargs)

        common = dict(
            decoder=decoder,
            embedding=weights.tree.embed_tokens.weight,
            head=weights.head if weights.draft_head is None else weights.draft_head,
            page_tokens=PAGE_TOKENS,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=workspace,
            verification_width=verification_width,
            study_width=study_width,
            block_proposal_broadcast=True,
        )
        if isinstance(weights.config.draft, DFlashConfig):
            DFlashPreparation.__init__(self, weights, pool, requests, inputs, scratch, **common)
        else:
            super().__init__(weights, pool, requests, inputs, scratch, shortlist_only=True, **common)

    def release_examples(self):
        super().release_examples()
        self.records = None
