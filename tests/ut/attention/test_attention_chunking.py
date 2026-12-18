# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for token geometry, cache identity and eager attention dispatch."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.attention import dsa_chunking as helper
from vllm_ascend.attention import dsa_v1, sfa_v1
from vllm_ascend.attention.context_parallel import dsa_cp, sfa_cp
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.attention.sfa_chunking import (
    build_pcp_query_chunks,
    build_sfa_chunks,
    can_chunk_sfa,
    can_slice_indexer,
    glm_pcp_chunk_size,
    slice_sfa_indexer,
)


class Common(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(
            **{
                "_seq_lens_cpu": None,
                "positions_cpu": None,
                "seq_lens_cpu_upper_bound": None,
                "is_prefilling": None,
                **kwargs,
            }
        )


def common_metadata(lengths, histories, request_ids=None, padding=0):
    lengths = torch.tensor(lengths, dtype=torch.int32)
    histories = torch.tensor(histories, dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int()))
    n = int(offsets[-1])
    request_ids = list(range(len(lengths))) if request_ids is None else request_ids
    positions = torch.cat([torch.arange(int(h), int(h + n)) for h, n in zip(histories, lengths)])
    slots = torch.cat([p + rid * 100000 for p, rid in zip(positions.split(lengths.tolist()), request_ids)])
    return Common(
        query_start_loc=offsets.clone(),
        query_start_loc_cpu=offsets,
        seq_lens=histories + lengths,
        seq_lens_cpu=histories + lengths,
        _seq_lens_cpu=histories + lengths,
        seq_lens_cpu_upper_bound=histories + lengths + 9,
        num_computed_tokens_cpu=histories,
        num_reqs=len(lengths),
        num_actual_tokens=n,
        num_input_tokens=n + padding,
        max_query_len=int(lengths.max()) if len(lengths) else 0,
        max_seq_len=int((histories + lengths).max()) if len(lengths) else 0,
        block_table_tensor=torch.tensor(request_ids).view(-1, 1),
        slot_mapping=torch.cat((slots, torch.full((padding,), -1))),
        positions=torch.cat((positions, torch.zeros(padding, dtype=torch.int64))),
        causal=True,
        attn_state="prefill",
        is_prefilling=lengths > 1,
    )


def chunks(common, size):
    return [
        (geometry, helper.slice_dsa_chunk_common_metadata(common, geometry))
        for geometry in helper.compute_dsa_chunk_geometries(common.query_start_loc_cpu, common.num_actual_tokens, size)
    ]


@pytest.mark.parametrize("size", [1, 4, 128, 2048])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_geometry_threshold_and_padding(size, delta):
    n = max(size + delta, 0)
    common = common_metadata([n, 0], [11, 0], padding=7)
    plan = chunks(common, size)
    assert sum(g.end - g.start for g, _ in plan) == n
    assert all(0 < g.end - g.start <= size for g, _ in plan)
    if n:
        assert torch.equal(torch.cat([c.positions for _, c in plan]), common.positions[:n])
        assert torch.equal(torch.cat([c.slot_mapping for _, c in plan]), common.slot_mapping[:n])
        assert all(c.num_input_tokens == c.num_actual_tokens for _, c in plan)


@pytest.mark.parametrize("seed", range(12))
def test_random_geometry_preserves_absolute_query_positions_and_request_identity(seed):
    gen = torch.Generator().manual_seed(seed)
    lengths = torch.randint(0, 40, (8,), generator=gen).tolist()
    histories = torch.randint(0, 200, (8,), generator=gen).tolist()
    common = common_metadata(lengths, histories, request_ids=[0, 1, 2, 0, 1, 2, 3, 3], padding=13)
    before = {name: value.clone() for name, value in vars(common).items() if isinstance(value, torch.Tensor)}
    original_rows = torch.repeat_interleave(common.block_table_tensor[:, 0], torch.tensor(lengths))
    for geometry, sliced in chunks(common, 7 + seed):
        assert torch.equal(
            torch.repeat_interleave(sliced.block_table_tensor[:, 0], sliced.query_start_loc_cpu.diff()),
            original_rows[geometry.start : geometry.end],
        )
        rebuilt_positions = torch.cat(
            [
                torch.arange(int(end - n), int(end))
                for end, n in zip(sliced.seq_lens_cpu, sliced.query_start_loc_cpu.diff())
            ]
        )
        assert torch.equal(rebuilt_positions, common.positions[geometry.start : geometry.end])
        assert torch.equal(sliced._seq_lens_cpu, sliced.seq_lens_cpu)
        assert torch.equal(sliced._num_computed_tokens_cpu, sliced.seq_lens_cpu - sliced.query_start_loc_cpu.diff())
        assert torch.equal(sliced.seq_lens_cpu_upper_bound, sliced.seq_lens_cpu + 9)
    for name, value in before.items():
        assert torch.equal(getattr(common, name), value), name


@pytest.mark.parametrize(
    "offsets,n,size", [([1, 3], 2, 1), ([0, 3, 2], 2, 1), ([0, 2], 3, 1), ([0], -1, 1), ([0], 0, 0)]
)
def test_invalid_geometry_fails_before_execution(offsets, n, size):
    with pytest.raises(ValueError):
        helper.compute_dsa_chunk_geometries(torch.tensor(offsets), n, size)


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("size", [1, 3, 129, 2048])
def test_global_chunk_geometry_preserves_incremental_compressor_state(ratio, size):
    # Independent CPU state machine: a compressed KV is emitted when a full
    # ratio-sized window ends. Exercise partial prefix state and row changes.
    common = common_metadata([257, 129, 0, 11], [ratio - 1, 3, 0, ratio + 1])
    gen = torch.Generator().manual_seed(901)
    incoming = torch.randn(common.num_actual_tokens, 3, generator=gen, dtype=torch.float64)
    initial = {
        i: [torch.randn(3, generator=gen, dtype=torch.float64) for _ in range(int(h))]
        for i, h in enumerate(common.num_computed_tokens_cpu)
    }

    def execute(parts):
        history = {i: list(values) for i, values in initial.items()}
        compressed = {}
        for start, end, metadata in parts:
            qsl = metadata.query_start_loc_cpu.tolist()
            for row, (left, right) in enumerate(zip(qsl, qsl[1:])):
                rid = int(metadata.block_table_tensor[row, 0])
                expected_start = int(metadata.seq_lens_cpu[row]) - (right - left)
                assert len(history[rid]) == expected_start
                for value in incoming[start + left : start + right]:
                    history[rid].append(value)
                    if len(history[rid]) % ratio == 0:
                        compressed[rid, len(history[rid]) // ratio - 1] = torch.stack(history[rid][-ratio:]).sum(0)
        return history, compressed

    reference = execute([(0, common.num_actual_tokens, common)])
    candidate = execute([(g.start, g.end, c) for g, c in chunks(common, size)])
    assert candidate[1].keys() == reference[1].keys()
    for key in reference[1]:
        assert torch.equal(candidate[1][key], reference[1][key])
    for key in reference[0]:
        assert all(torch.equal(a, b) for a, b in zip(candidate[0][key], reference[0][key]))


@pytest.mark.parametrize("n", [16383, 16384, 16385, 32767])
def test_production_sized_geometry_has_complete_coverage(n):
    common = common_metadata([n // 2, n - n // 2], [71, 131])
    plan = chunks(common, 2048)
    assert torch.equal(torch.cat([c.positions for _, c in plan]), common.positions)
    assert sum(c.num_actual_tokens for _, c in plan) == n


def sfa_inputs():
    common = common_metadata([2, 0, 5, 2], [11, 0, 5, 2])
    rows = torch.arange(9)
    kwargs = dict(
        num_actual_tokens=9,
        slot_mapping=rows,
        seq_lens=common.seq_lens,
        query_start_loc=common.query_start_loc,
        cum_query_lens=common.query_start_loc[1:],
        block_table=common.block_table_tensor,
        cos=rows + 10,
        sin=rows + 20,
    )
    metadata = sfa_v1.AscendSFAMetadata(
        **kwargs,
        num_input_tokens=9,
        seq_lens_cpu=common.seq_lens_cpu,
        positions=common.positions,
        max_query_len=5,
        num_prefills=3,
    )
    kwargs.update(slot_mapping=rows + 100, block_table=common.block_table_tensor + 100)
    indexer = AscendSFAIndexerMetadata(
        **kwargs,
        cache_scatter_indices=torch.stack((rows // 3, rows % 3), dim=1),
        qli_metadata_group_id=1,
        qli_metadata=rows,
        qli_inputs=object(),
    )
    metadata.chunks = build_sfa_chunks(metadata, 4)
    return metadata, indexer


def test_sfa_views_preserve_prefix_and_independent_indexer_slots():
    metadata, indexer = sfa_inputs()
    for chunk in metadata.chunks:
        view = chunk.metadata
        li = slice_sfa_indexer(indexer, chunk)
        rows = slice(chunk.start, chunk.end)
        assert li.block_table is indexer.block_table
        assert view.block_table is metadata.block_table
        assert li.qli_inputs is li.qli_metadata is li.qli_metadata_group_id is None
        assert torch.equal(li.slot_mapping, indexer.slot_mapping[rows])
        assert torch.equal(li.cache_scatter_indices, indexer.cache_scatter_indices[rows])
        assert torch.equal(view.cos, metadata.cos[rows])
        assert torch.equal(li.sin, indexer.sin[rows])
        assert li.actual_seq_lengths_query is view.cum_query_lens
        assert li.actual_seq_lengths_key is view.seq_lens
        positions = torch.cat(
            [torch.arange(int(end - count), int(end)) for end, count in zip(li.seq_lens, li.query_start_loc.diff())]
        )
        assert torch.equal(positions, metadata.positions[rows])
    assert indexer.qli_metadata_group_id == 1


@pytest.mark.parametrize("flavor", ["NATIVE", "PROLOG_V3", "MLAPO"])
def test_sfa_pipeline_projects_each_chunk_and_publishes_once(monkeypatch, flavor):
    metadata, indexer = sfa_inputs()
    impl = sfa_v1.AscendSFAImpl.__new__(sfa_v1.AscendSFAImpl)
    impl._is_mtp_layer = impl.pcp_enabled = impl._decode_o_proj_out = False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl._skip_topk = False
    impl.has_indexer = impl.use_index_cache = True
    impl.topk_indices_buffer = torch.full((9, 1), -1, dtype=torch.int64)
    impl.preprocess_type = getattr(sfa_v1.PreprocessType, flavor)
    impl.layer_name = "layer"
    impl.layerwise_kv_cache_hook = impl.g_proj = None
    impl.qk_rope_head_dim = impl.kv_lora_rank = impl.q_lora_rank = 1
    impl.o_proj = object()
    impl._compose_sfa_kv_cache = lambda cache: cache
    impl._get_indexer_attn_metadata = lambda: indexer
    impl._prefetch_o_proj_in_preprocess = MagicMock()
    impl._prefetch_o_proj_before_attention = MagicMock()
    impl._finalize_o_proj = MagicMock(side_effect=lambda x, out: out.copy_(x))
    impl.fused_qkv_a_proj = lambda x: (x.expand(-1, 3),)
    impl.q_a_layernorm = lambda x: x
    impl._q_proj_and_k_up_proj = lambda x: (x, x)
    impl.rope_single = lambda x, *_: x
    main_kv = torch.full((9,), -1.0)
    index_kv = torch.full_like(main_kv, -1)
    events = []

    def write_kv(x, slots):
        events.append(("kv", len(x)))
        main_kv[slots] = x[:, 0]
        return x, x

    def preprocess(hidden_states, slot_mapping, **_):
        write_kv(hidden_states, slot_mapping)
        return (hidden_states,) * 4

    def select(x, q, keys, md, *, compute_topk):
        assert compute_topk
        index_kv[md.slot_mapping - 100] = keys[:, 0]
        events.append(("topk", len(x)))
        return md.slot_mapping[:, None, None]

    def attention(q, pe, cache, indices, md, ends, lengths):
        events.append(("attn", len(q)))
        assert torch.equal(indices[:, 0, 0], md.slot_mapping + 100)
        assert ends[-1] == len(q)
        return q.expand(-1, 3)

    def project(latent):
        events.append(("v", len(latent)))
        return latent.sum(1, keepdim=True)

    impl.exec_kv = lambda kv, cos, sin, cache, slots, md: write_kv(kv, slots)
    impl._sfa_preprocess_prolog_v3 = impl._sfa_preprocess_mlapo = preprocess
    impl.indexer = select
    impl._execute_sparse_flash_attention_process = attention
    impl._v_up_proj = project
    monkeypatch.setattr(sfa_v1, "attention_transfer_window", nullcontext)
    for name in ("wait_for_kv_layer_from_connector", "notify_kv_cache_written", "maybe_save_kv_layer_to_connector"):
        monkeypatch.setattr(sfa_v1, name, MagicMock())
    x = torch.arange(9.0).view(-1, 1)
    output = impl._forward_impl("layer", x, (main_kv,), metadata, torch.empty_like(x))
    assert torch.equal(output, 3 * x)
    assert torch.equal(main_kv, x[:, 0]) and torch.equal(index_kv, x[:, 0])
    assert events == [(stage, n) for n in (4, 4, 1) for stage in ("kv", "topk", "attn", "v")]
    assert torch.equal(impl._get_indexcache_topk_indices(5, 4).flatten(), torch.arange(104, 109))
    impl._finalize_o_proj.assert_called_once()
    impl._prefetch_o_proj_in_preprocess.assert_called_once()
    impl._prefetch_o_proj_before_attention.assert_called_once()
    sfa_v1.wait_for_kv_layer_from_connector.assert_called_once()
    sfa_v1.notify_kv_cache_written.assert_called_once()
    sfa_v1.maybe_save_kv_layer_to_connector.assert_called_once()


def test_dsa_chunk_builder_isolates_scratch_and_preserves_prefill_tail():
    common = common_metadata([3, 6], [8, 17], padding=3)
    builder = dsa_v1.AscendDSAMetadataBuilder.__new__(dsa_v1.AscendDSAMetadataBuilder)
    builder.attention_chunk_size = 4
    builder.common_ratio_to_sas_metadata = {}
    builder.cache_group_key = "key"
    builder.hadamard = None
    builder.model_config = SimpleNamespace(get_head_size=lambda: 8)
    builder.slot_mapping = torch.full((12, 2), -1)
    for name in (
        "start_pos_prefill",
        "sas_metadata_buffer",
        "qli_metadata_buffer",
        "qli_seqused_k",
        "qli_cmp_residual_k",
    ):
        setattr(builder, name, torch.full((8,), -1))

    def request(self, view, *args, **kwargs):
        assert not self._device_metadata_enabled
        assert self.num_prefills == view.num_reqs and self.num_decodes == 0
        self.sas_metadata_buffer.fill_(view.num_actual_tokens)
        self.slot_mapping[:, 0].copy_(view.slot_mapping)
        return SimpleNamespace(buffer=self.sas_metadata_buffer, slots=self.slot_mapping, key=self.cache_group_key)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(builder), "build_req_metadata", request)
        plan = builder._build_chunks(common, build_query=True, update_cache=True)
        builder._chunk_scope = "global"
        builder.common_ratio_to_sas_metadata = {}
        other = builder._build_chunks(common, build_query=False, update_cache=True)
    assert len({c.metadata.req_metadata.key for c in plan + other}) == 6
    assert [int(c.metadata.req_metadata.buffer[0]) for c in plan] == [4, 4, 1]
    assert [c.metadata.req_metadata.chunk_offset for c in plan] == [0, 4, 8]
    assert torch.equal(torch.cat([c.metadata.req_metadata.slots[:, 0] for c in plan]), common.slot_mapping[:9])
    assert (builder.slot_mapping == -1).all() and (builder.sas_metadata_buffer == -1).all()


@pytest.mark.parametrize("local_tokens", [0, 5])
def test_pcp_canonical_writes_keep_one_gather_even_for_empty_rank(local_tokens):
    impl = dsa_cp.AscendDSAPCPImpl.__new__(dsa_cp.AscendDSAPCPImpl)
    impl.pcp_q_projection_overlap = True
    hidden = torch.arange(9).reshape(-1, 1)
    impl._gather_and_restore_hidden_states = MagicMock(return_value=hidden)
    impl._parallel_o_proj = MagicMock()
    impl._update_global_layer_caches = MagicMock()
    local = dsa_v1.AscendDSAMetadata(local_tokens, 0, 0, int(local_tokens > 0))
    if local_tokens:
        local.chunks = (helper.DSAChunk(0, 4, None), helper.DSAChunk(4, 5, None))
    canonical = dsa_v1.AscendDSAMetadata(9, 0, 0, 1)
    canonical.chunks = tuple(helper.DSAChunk(i, min(i + 4, 9), i) for i in range(0, 9, 4))

    def layer_metadata(name, groups):
        compressor = dsa_v1.AscendCompressorMetadata(cache=groups["indexer"], state=groups["swa"])
        return dsa_v1.AscendDSALayerMetadata(
            attention=groups["indexer"],
            swa=groups["swa"],
            compressor=compressor,
            indexer=dsa_v1.AscendIndexerMetadata(compressor=compressor),
        )

    impl._get_layer_metadata = layer_metadata
    md = dsa_cp.AscendDSAPCPMetadata.from_local_metadata(local, 5, torch.arange(9), canonical, True)
    assert md.chunks == local.chunks
    assert impl._prepare_caches_and_query(
        "layer", hidden[:local_tokens], (), {"swa": md, "indexer": md}, SimpleNamespace(attention=md)
    ) == (True, None)
    calls = impl._update_global_layer_caches.call_args_list
    assert len(calls) == 3
    for call, start in zip(calls, (0, 4, 8)):
        view = call.args[3]
        assert view.swa == view.attention == view.compressor.state == start
        assert view.indexer.compressor.cache == view.indexer.compressor.state == start
    assert torch.equal(torch.cat([call.args[1] for call in calls]), hidden)
    impl._gather_and_restore_hidden_states.assert_called_once()
    impl._parallel_o_proj.all_gather_weights.assert_called_once()


@pytest.mark.parametrize("size", [1, 3, 4, 8])
@pytest.mark.parametrize("prepared", [False, True])
def test_dsa_forward_matches_absolute_causal_attention(monkeypatch, size, prepared):
    """Independent dense CPU oracle with prefix KV, repeated PCP rows and padding."""
    common = common_metadata([3, 0, 4, 2], [2, 0, 9, 12], request_ids=[0, 1, 2, 0], padding=3)
    count = common.num_actual_tokens
    layer = "attention"
    inputs = torch.randn(count + 3, 1, 3, generator=torch.Generator().manual_seed(71))
    cache = torch.randn(3, 16, 3, generator=torch.Generator().manual_seed(9))
    rope = {layer: torch.zeros(count, 1)}
    md = dsa_v1.AscendDSAMetadata(count, 0, 0, 3, req_metadata=SimpleNamespace(cos=rope, sin=rope))
    md.chunks = tuple(helper.DSAChunk(g.start, g.end, view) for g, view in chunks(common, size))
    impl = dsa_v1.AscendDSAImpl.__new__(dsa_v1.AscendDSAImpl)
    impl.turboquant = impl.swa_cache_layer = None
    impl.nope_head_dim, impl.head_dim = 1, 3
    impl._get_layer_metadata = lambda *_: dsa_v1.AscendDSALayerMetadata(attention=None, swa=md)
    impl._get_o_proj_input_shape = lambda _: inputs.shape
    impl._prepare_caches_and_query = lambda *_: (prepared, None)
    impl._forward_o_proj = MagicMock(side_effect=lambda x, dst: dst.copy_(x))
    publishes = []

    def attention(name, q, kv_cache, metadata, cache_is_prepared, *, publish_kv):
        assert cache_is_prepared == prepared
        publishes.append(publish_kv)
        view = metadata.swa
        results = []
        offsets = view.query_start_loc.tolist()
        for row, (left, right) in enumerate(zip(offsets, offsets[1:])):
            request = int(view.block_table_tensor[row, 0])
            values = kv_cache[0][request, : int(view.seq_lens[row])]
            scores = q[left:right, 0] @ values.T
            mask = torch.tril(torch.ones_like(scores), diagonal=len(values) - (right - left))
            results.append(scores.masked_fill(mask == 0, -torch.inf).softmax(-1) @ values)
        return torch.cat(results).unsqueeze(1)

    impl._forward_attention = attention
    monkeypatch.setattr(dsa_v1, "get_current_hardware_profile", lambda: MagicMock())
    monkeypatch.setattr(dsa_v1.torch.ops._C_ascend, "inplace_partial_rotary_mul", MagicMock(), raising=False)
    for name in ("wait_for_kv_layer_from_connector", "maybe_save_kv_layer_to_connector"):
        monkeypatch.setattr(dsa_v1, name, MagicMock())
    out = impl.forward(layer, inputs, (cache,), {"swa": md}, torch.empty_like(inputs))
    oracle = []
    for q, slot in zip(inputs[:count, 0], common.slot_mapping[:count]):
        request, position = divmod(int(slot), 100000)
        visible = cache[request, : position + 1]
        oracle.append((q @ visible.T).softmax(-1) @ visible)
    torch.testing.assert_close(out[:count, 0], torch.stack(oracle))
    assert torch.count_nonzero(out[count:]) == 0
    assert publishes == [False] * (len(md.chunks) - 1) + [True]
    impl._forward_o_proj.assert_called_once()
    dsa_v1.maybe_save_kv_layer_to_connector.assert_called_once()


@pytest.mark.parametrize(
    "change", ["disabled", "threshold", "draft", "mixed", "decode", "padding", "pcp", "rope", "slots"]
)
def test_sfa_chunk_dispatch_excludes_incompatible_layouts(change):
    md, li = sfa_inputs()
    assert can_chunk_sfa(md, 4, None) and can_slice_indexer(li, 9)
    size = {"disabled": 0, "threshold": 9}.get(change, 4)
    draft = 0 if change == "draft" else None
    if change == "mixed":
        md.num_decode_tokens = 1
    if change == "decode":
        md.num_prefills = 0
    if change == "padding":
        md.num_input_tokens += 1
    if change == "pcp":
        md.uses_pcp_sharded_layout = True
    if change == "rope":
        md.cos = md.cos[:3]
    if change == "slots":
        md.slot_mapping = md.slot_mapping[:3]
    assert not can_chunk_sfa(md, size, draft)
    li.cache_scatter_indices = li.cache_scatter_indices[:2]
    assert not can_slice_indexer(li, 9)


def test_mtp_step_zero_uses_real_queries_and_zeroes_padding(monkeypatch):
    monkeypatch.setattr(sfa_v1, "_attn_chunk_rank0", lambda: False)
    md, _ = sfa_inputs()
    md.attn_state = sfa_v1.AscendAttentionState.DecodeOnly
    md.num_input_tokens = 12
    impl = sfa_v1.AscendSFAImpl.__new__(sfa_v1.AscendSFAImpl)
    impl.enable_attn_chunk = impl._is_mtp_layer = True
    impl.verify_attn_chunk = impl._attn_chunk_diag_logged = False
    impl.qk_rope_head_dim = impl.local_num_heads = impl.v_head_dim = 1
    impl.attn_chunk_size = 4
    x = torch.arange(12.0).reshape(-1, 1)
    seen = []

    def attention(q, pe, cache, indices, metadata, ends, lengths):
        assert int(ends[-1]) == len(q)
        counts = torch.diff(ends, prepend=ends.new_zeros(1))
        seen.extend(torch.cat([torch.arange(int(end - n), int(end)) for end, n in zip(lengths, counts)]).tolist())
        return q.expand(-1, 3)

    impl._execute_sparse_flash_attention_process = attention
    impl._v_up_proj = MagicMock(side_effect=lambda raw: raw.sum(1, keepdim=True))
    out = impl._run_sfa_attention(x, x, (), x.long(), md, md.cum_query_lens, md.seq_lens)
    assert seen == md.positions.tolist()
    assert [len(call.args[0]) for call in impl._v_up_proj.call_args_list] == [4, 4, 1]
    torch.testing.assert_close(out[:9], x[:9] * 3)
    assert torch.count_nonzero(out[9:]) == 0


def glm_metadata(lengths, size, padding=0):
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    rows, n = len(lengths), sum(lengths)
    common = SimpleNamespace(causal=True, num_reqs=rows, query_start_loc_cpu=starts)
    slots = torch.arange((n + padding) * 16)
    table = torch.arange(rows).view(-1, 1)
    fields = dict(
        num_actual_tokens=n,
        slot_mapping=slots,
        seq_lens=starts[1:] + torch.arange(rows, dtype=torch.int32) * 10000,
        cum_query_lens=starts[1:],
        query_start_loc=starts,
        sin=torch.zeros(n + padding, 1),
        cos=torch.ones(n + padding, 1),
        uses_pcp_sharded_layout=True,
    )
    md = sfa_cp.AscendSFADCPMetadata(
        **fields,
        num_input_tokens=n + padding,
        block_table=table,
        seq_lens_cpu=fields["seq_lens"],
        pcp_has_global_prefill=True,
        num_prefills=rows,
        positions=torch.arange(n + padding),
        dcp_context=sfa_cp.DCPContext(
            slots, table, fields["seq_lens"], kv_gather_block_ids=table.flatten(), kv_gather_block_table=table + 100
        ),
    )
    li = AscendSFAIndexerMetadata(**fields, block_table=table + 200)
    md.pcp_query_chunks = build_pcp_query_chunks(md, common, size)
    li.pcp_query_chunks = build_pcp_query_chunks(li, common, size, indexer=True)
    return md, li, common


@pytest.mark.parametrize(
    "lengths,size", [([1536, 1536], 2048), ([1612, 1612], 2048), ([2, 0, 5, 3], 3), ([0, 0], 4), ([1060], 2048)]
)
def test_glm_pcp_causal_positions_and_cache_tables(lengths, size):
    md, li, common = glm_metadata(lengths, size, padding=3)
    assert len(md.pcp_query_chunks) == len(li.pcp_query_chunks)
    if sum(lengths) <= size:
        assert not md.pcp_query_chunks
        return
    actual = []
    for main, index in zip(md.pcp_query_chunks, li.pcp_query_chunks):
        view = main.metadata
        assert main.start == index.start and main.end == index.end
        assert view.slot_mapping is md.slot_mapping and index.metadata.slot_mapping is li.slot_mapping
        assert torch.equal(view.block_table + 100, index.metadata.block_table)
        assert torch.equal(view.seq_lens, index.metadata.actual_seq_lengths_key)
        assert torch.equal(view.cum_query_lens, index.metadata.actual_seq_lengths_query)
        assert (view.query_start_loc.diff() > 0).all()
        for end, count in zip(view.seq_lens, view.query_start_loc.diff()):
            actual.extend(range(int(end - count), int(end)))
    expected = [i * 10000 + sum(lengths[:i]) + j for i, n in enumerate(lengths) for j in range(n)]
    assert actual == expected
    md.num_decode_tokens = 1
    assert not build_pcp_query_chunks(md, common, size)
    md.num_decode_tokens = 0
    common.causal = False
    assert not build_pcp_query_chunks(md, common, size)


def test_glm_pcp_config_limits():
    cfg = SimpleNamespace(
        enable_attention_chunking=True,
        verify_attn_chunk=False,
        attention_chunk_size=2048,
        enable_sparse_li_c8=False,
        enable_sparse_li_c4=False,
    )
    pc = SimpleNamespace(prefill_context_parallel_size=16, decode_context_parallel_size=16, tensor_parallel_size=1)
    vc = SimpleNamespace(
        parallel_config=pc,
        speculative_config=None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(enforce_eager=True, hf_text_config=SimpleNamespace(model_type="glm_moe_dsa")),
    )
    assert glm_pcp_chunk_size(cfg, vc) == 2048
    for obj, name, value in [
        (cfg, "enable_attention_chunking", False),
        (pc, "decode_context_parallel_size", 1),
        (pc, "tensor_parallel_size", 2),
        (vc, "speculative_config", object()),
        (cfg, "enable_sparse_li_c8", True),
        (vc.cache_config, "cache_dtype", "int8"),
        (vc.model_config.hf_text_config, "model_type", "kimi_k31"),
    ]:
        before = getattr(obj, name)
        setattr(obj, name, value)
        assert glm_pcp_chunk_size(cfg, vc) == 0
        setattr(obj, name, before)


@pytest.mark.parametrize("reuse", [False, True])
def test_glm_pcp_one_exchange_per_layer_and_topk_offsets(monkeypatch, reuse):
    md, li, _ = glm_metadata([3, 5], 3, padding=2)
    events = []
    x = torch.arange(10.0).view(-1, 1)
    out = torch.full_like(x, -1)
    impl = MagicMock()
    impl.preprocess_type = sfa_cp.PreprocessType.NATIVE
    impl.uses_packed_sfa_main_cache = False
    impl.skip_topk = reuse
    impl.runtime_has_indexer = not reuse
    impl.use_index_cache = True
    impl.q_lora_rank = impl.kv_lora_rank = impl.qk_rope_head_dim = 1
    impl.g_proj = impl.layerwise_kv_cache_hook = None
    impl._get_indexer_attn_metadata.return_value = None if reuse else li
    impl.fused_qkv_a_proj.return_value = (x.expand(-1, 3),)
    impl.q_a_layernorm.side_effect = lambda t: t
    impl.exec_kv.return_value = lambda: events.append("write")
    impl._on_kv_cache_written.side_effect = lambda *_: events.append("gather")
    impl.indexer.prepare_pcp_keys.side_effect = lambda *_: events.append("indexer") or x
    impl.indexer.select_pcp_queries.side_effect = lambda h, q, w, m: w
    impl._prefetch_o_proj_before_attention.side_effect = lambda *_: events.append("weights")
    impl._finish_dcp_kv_gather.side_effect = lambda *_: events.append("finish") or (x,)
    impl._q_proj_and_k_up_proj.side_effect = lambda t: (t, t)
    impl._get_indexcache_topk_indices.side_effect = lambda n, offset: x[offset : offset + n]
    impl._v_up_proj.side_effect = lambda t: t * 2
    impl._finalize_o_proj.side_effect = lambda t, dst: dst.copy_(t)

    def attention(owner, q, pe, cache, topk, view, ends, keys, **kw):
        assert torch.equal(q, topk)
        assert cache[0] is x and kw["block_table"] is view.block_table and kw["sparse_mode"] == 3
        events.append(len(q))
        return q

    monkeypatch.setattr(sfa_cp.DeviceOperator, "execute_sparse_flash_attention_process", attention)
    monkeypatch.setattr(sfa_cp, "attention_transfer_window", nullcontext)
    for name in ("notify_kv_cache_written", "wait_for_kv_layer_from_connector", "maybe_save_kv_layer_to_connector"):
        monkeypatch.setattr(sfa_cp, name, MagicMock())
    assert sfa_cp.AscendSFADCPImpl._forward_impl(impl, "layer", x, (x,), md, out) is out
    assert events == ["write", "gather", *([] if reuse else ["indexer"]), "weights", "finish", 3, 3, 2]
    assert (out[:8] == 2 * x[:8]).all() and not out[8:].any()
    assert impl._v_up_proj.call_count == impl._finalize_o_proj.call_count == 3
    if not reuse:
        assert [c.kwargs["offset"] for c in impl._update_indexcache_topk_indices.call_args_list] == [0, 3, 6]
    sfa_cp.notify_kv_cache_written.assert_called_once()
    sfa_cp.maybe_save_kv_layer_to_connector.assert_called_once()
