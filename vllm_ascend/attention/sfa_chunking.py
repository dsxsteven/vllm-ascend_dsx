# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared token boundaries for eager SFA and its independent indexer cache."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm_ascend.attention.dsa_chunking import compute_dsa_chunk_geometries


@dataclass(frozen=True)
class SFAChunk:
    start: int
    end: int
    metadata: Any


def _slice(value: torch.Tensor | None, start: int, end: int) -> torch.Tensor | None:
    return None if value is None else value[start:end]


def glm_pcp_chunk_size(config, vllm_config) -> int:
    """GLM RoPE prefill with local queries and a replicated LightningIndexer."""
    parallel = vllm_config.parallel_config
    if (
        config.enable_attention_chunking is True
        and not config.verify_attn_chunk
        and parallel.tensor_parallel_size == 1
        and parallel.prefill_context_parallel_size > 1
        and parallel.decode_context_parallel_size == parallel.prefill_context_parallel_size
        and getattr(vllm_config.model_config.hf_text_config, "model_type", None) == "glm_moe_dsa"
        and vllm_config.model_config.enforce_eager
        and vllm_config.speculative_config is None
        and vllm_config.cache_config.cache_dtype in ("auto", "bfloat16")
        and not (config.enable_sparse_li_c8 or config.enable_sparse_li_c4)
    ):
        return config.attention_chunk_size
    return 0


def build_pcp_query_chunks(metadata, common, chunk_size: int, *, indexer: bool = False) -> tuple[SFAChunk, ...]:
    """Build read-only query views. Never narrow the slots used for collective writes.

    Each PCP half has its own absolute causal endpoint. The main cache reads
    compact gathered pages while the indexer reads its independent full table.
    """
    if not (0 < chunk_size < metadata.num_actual_tokens and common.causal and metadata.num_decode_tokens == 0):
        return ()
    if indexer:
        table = metadata.block_table
    else:
        if not metadata.pcp_has_global_prefill or metadata.dcp_context is None:
            return ()
        table = metadata.dcp_context.kv_gather_block_table
        if table is None:
            return ()
    offsets = common.query_start_loc_cpu[: common.num_reqs + 1]
    chunks = []
    for part in compute_dsa_chunk_geometries(offsets, metadata.num_actual_tokens, chunk_size):
        start, end = part.start, part.end
        rows = part.request_indices.to(table.device, non_blocking=True)
        qsl = part.query_start_loc.to(metadata.seq_lens.device, dtype=torch.int32, non_blocking=True)
        visible = metadata.seq_lens.index_select(0, rows) - part.trailing_tokens.to(
            metadata.seq_lens, non_blocking=True
        )
        fields = dict(
            num_actual_tokens=end - start,
            query_start_loc=qsl,
            cum_query_lens=qsl[1:],
            seq_lens=visible,
            block_table=table.index_select(0, rows),
            cos=metadata.cos[start:end],
            sin=metadata.sin[start:end],
            pcp_query_chunks=(),
        )
        if indexer:
            fields.update(
                actual_seq_lengths_query=qsl[1:],
                actual_seq_lengths_key=visible,
                qli_inputs=None,
                qli_metadata=None,
                qli_metadata_group_id=None,
            )
        else:
            fields.update(
                num_input_tokens=end - start,
                num_prefills=rows.numel(),
                seq_lens_cpu=None,
                positions=_slice(metadata.positions, start, end),
                max_query_len=int(part.query_start_loc.diff().max()),
            )
        chunks.append(SFAChunk(start, end, replace(metadata, **fields)))
    return tuple(chunks)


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
