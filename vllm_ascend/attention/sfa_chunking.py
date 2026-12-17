# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared token boundaries for eager SFA and its independent indexer cache."""

from dataclasses import dataclass, replace
from typing import Any

import torch


@dataclass(frozen=True)
class SFAChunk:
    start: int
    end: int
    metadata: Any


def _slice(value: torch.Tensor | None, start: int, end: int) -> torch.Tensor | None:
    return None if value is None else value[start:end]


def can_chunk_sfa(metadata, chunk_size: int, draft_index: int | None) -> bool:
    """Only the replicated, unpadded prefill layout can be sliced end to end."""
    n = metadata.num_actual_tokens
    return (
        0 < chunk_size < n
        and draft_index is None
        and metadata.num_prefills > 0
        and metadata.num_decode_tokens == 0
        and n == metadata.num_input_tokens
        and metadata.query_start_loc is not None
        and not metadata.uses_pcp_sharded_layout
        and metadata.slot_mapping.shape[0] >= n
        and all(t is None or t.shape[0] == n for t in (metadata.cos, metadata.sin, metadata.positions))
    )


def can_slice_indexer(indexer, num_tokens: int) -> bool:
    if indexer is None:
        return True
    return (
        indexer.num_actual_tokens == num_tokens
        and not indexer.uses_pcp_sharded_layout
        and indexer.kv_gather_block_ids is None
        and indexer.local_visible_lengths is None
        and indexer.topk_selector is None
        and indexer.qli_dcp_args is None
        and indexer.slot_mapping.shape[0] >= num_tokens
        and all(
            t is None or t.shape[0] >= num_tokens for t in (indexer.cos, indexer.sin, indexer.cache_scatter_indices)
        )
    )


def build_sfa_chunks(metadata, chunk_size: int) -> tuple[SFAChunk, ...]:
    """Keep request rows aligned with both block tables, including empty rows.

    Subtract only the query tail beyond the current chunk. This preserves
    cached prefixes and makes each query see its original causal endpoint.
    Use device lengths directly, without synchronizing an async batch to CPU.
    """
    offsets = metadata.query_start_loc
    assert offsets is not None
    chunks = []
    for start in range(0, metadata.num_actual_tokens, chunk_size):
        end = min(start + chunk_size, metadata.num_actual_tokens)
        qsl = offsets.clamp(min=start, max=end) - start
        tail = (offsets[1:] - end).clamp_min(0)
        lengths = (metadata.seq_lens - tail).masked_fill(qsl[1:] == qsl[:-1], 0)
        view = replace(
            metadata,
            num_input_tokens=end - start,
            num_actual_tokens=end - start,
            slot_mapping=metadata.slot_mapping[start:end],
            pcp_slot_mapping=None,
            cos=_slice(metadata.cos, start, end),
            sin=_slice(metadata.sin, start, end),
            positions=_slice(metadata.positions, start, end),
            query_start_loc=qsl,
            cum_query_lens=qsl[1:],
            seq_lens=lengths,
            seq_lens_cpu=None,
            max_query_len=min(end - start, metadata.max_query_len),
            chunks=(),
        )
        chunks.append(SFAChunk(start, end, view))
    return tuple(chunks)


def slice_sfa_indexer(metadata, chunk: SFAChunk):
    """Slice the indexer's own slots and RoPE, and invalidate whole-step QLI."""
    if metadata is None:
        return None
    start, end = chunk.start, chunk.end
    view = chunk.metadata
    return replace(
        metadata,
        num_actual_tokens=end - start,
        slot_mapping=metadata.slot_mapping[start:end],
        cache_scatter_indices=_slice(metadata.cache_scatter_indices, start, end),
        cos=_slice(metadata.cos, start, end),
        sin=_slice(metadata.sin, start, end),
        query_start_loc=view.query_start_loc,
        cum_query_lens=view.cum_query_lens,
        seq_lens=view.seq_lens,
        actual_seq_lengths_query=view.cum_query_lens,
        actual_seq_lengths_key=view.seq_lens,
        num_decode_tokens=0,
        qli_inputs=None,
        qli_metadata=None,
        qli_metadata_group_id=None,
    )
