# SPDX-License-Identifier: Apache-2.0
"""Exercise FFN chunk execution through the communication backends on CPU."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe import moe_comm_method as comm
from vllm_ascend.ops.fused_moe import moe_mlp
from vllm_ascend.ops.fused_moe import token_dispatcher as td
from vllm_ascend.ops.fused_moe.dataclass import moe_mlp as mlp_contract
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchOutput
from vllm_ascend.ops.fused_moe.moe_ffn_chunking import uniform_chunk_count
from vllm_ascend.quantization.quant_type import QuantType


def _inputs(n=10, width=8, dtype=torch.float32):
    rows = torch.arange(n)
    return build_fused_experts_input(
        hidden_states=(torch.arange(n * width).view(n, width) % 61).to(dtype),
        topk_ids=(rows % 2).view(n, 1),
        topk_weights=(rows.float() + 1).view(n, 1),
        quant_type=QuantType.NONE,
        pertoken_scale=rows.float(),
        mc2_mask=rows % 3 != 1,
        w1=torch.ones(1),
        w2=torch.ones(1),
        w1_scale_bias=torch.zeros(1),
        w2_scale_bias=torch.zeros(1),
        layer=SimpleNamespace(),
    )


@pytest.fixture
def make_comm(monkeypatch):
    ctx = SimpleNamespace(moe_comm_method=True, use_mega_moe=False, is_decode_only_node=False)
    monkeypatch.setattr(comm, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(comm, "maybe_record_event", object)
    monkeypatch.setattr(mlp_contract, "enable_fusion_gmmswigluquant", lambda: False)
    monkeypatch.setattr(comm, "get_ascend_config", lambda: SimpleNamespace(mega_moe_max_tokens=0))

    def make(cls, dispatcher, size=4):
        impl = object.__new__(cls)
        impl.ffn_chunk_size = size
        impl.lora_context = None
        impl.token_dispatcher = dispatcher
        impl.moe_config = SimpleNamespace(
            activation_situ_beta=None,
            activation_situ_linear_beta=None,
            experts_per_token=2,
            num_experts=16,
            hidden_dim=8,
            intermediate_size_per_partition=32,
        )
        return impl

    return make


@pytest.mark.parametrize("cls,kind", [(comm.AllGatherCommImpl, 1), (comm.MC2CommImpl, 0)])
@pytest.mark.parametrize("size,expected", [(4, [4, 4, 2]), (0, [10]), (10, [10])])
def test_staged_experts(monkeypatch, make_comm, cls, kind, size, expected):
    data = _inputs()
    counts = torch.tensor([3, 0, 7])
    groups = counts if kind else counts.cumsum(0)
    dispatcher = Mock()
    dispatcher.token_dispatch.return_value = MoETokenDispatchOutput(
        hidden_states=data.hidden_states.clone(),
        group_list=groups,
        group_list_type=kind,
        combine_metadata=object(),
        dynamic_scale=data.routing.pertoken_scale,
        topk_scales=data.topk_weights,
    )
    dispatcher.token_combine.side_effect = lambda hidden_states, combine_metadata: hidden_states
    events = [object() for _ in expected]
    monkeypatch.setattr(moe_mlp, "maybe_record_event", Mock(side_effect=events))
    seen = []

    def gmm1(batch):
        seen.append(len(batch.hidden_states))
        sizes = batch.group_list if kind else torch.diff(batch.group_list, prepend=torch.zeros(1, dtype=groups.dtype))
        ids = torch.repeat_interleave(torch.arange(3), sizes)
        return batch.hidden_states + ids[:, None] + batch.dynamic_scale[:, None], None

    method = SimpleNamespace(
        supports_fused_activation=lambda _: True,
        apply_gmm1_act_quant=gmm1,
        apply_gmm2=lambda batch, x, scale: x * batch.topk_scales,
    )
    result = make_comm(cls, dispatcher, size).fused_experts(data, method)
    expert_ids = torch.tensor([0] * 3 + [2] * 7).view(-1, 1)
    torch.testing.assert_close(
        result.routed_out, (data.hidden_states + expert_ids + data.routing.pertoken_scale[:, None]) * data.topk_weights
    )
    torch.testing.assert_close(result.expert_tokens, groups)
    assert result.group_list_type == kind
    assert seen == expected
    assert result.shared_activation_overlap_start_evt is result.before_gmm2_evt is events[-1]
    dispatcher.token_dispatch.assert_called_once()
    dispatcher.token_combine.assert_called_once()


@pytest.mark.parametrize("local,peer,expected", [(9, 8, 3), (8, 9, 3), (3, 20, 3), (20, 1, 1), (0, 13, 1), (13, 0, 1)])
def test_all_ranks_agree_even_for_short_inputs(monkeypatch, local, peer, expected):
    ep = SimpleNamespace(cpu_group=object(), world_size=2)

    def reduce(tensor, op, group):
        assert group is ep.cpu_group
        assert op == torch.distributed.ReduceOp.MAX
        tensor.copy_(torch.maximum(tensor, torch.tensor([(peer + 3) // 4, -peer])))

    collective = Mock(side_effect=reduce)
    monkeypatch.setattr(torch.distributed, "all_reduce", collective)
    assert uniform_chunk_count(local, 4, ep) == expected
    collective.assert_called_once()


@pytest.mark.parametrize("width,dtype,tiles", [(8, torch.float32, 1), (4096, torch.bfloat16, 4)])
def test_alltoall_chunks_dispatch_and_combine(monkeypatch, make_comm, width, dtype, tiles):
    data = _inputs(width=width, dtype=dtype)
    ep = SimpleNamespace(device_group=object(), world_size=1)
    monkeypatch.setattr(comm, "get_ep_group", lambda: ep)
    monkeypatch.setattr(td, "get_ep_group", lambda: ep)
    dispatcher = object.__new__(td.TokenDispatcherWithAll2AllV)
    dispatcher.num_local_experts = 1
    rows = []
    exchanges = []

    def dispatch(token_dispatch_input):
        batch = token_dispatch_input
        n = len(batch.hidden_states)
        start = sum(rows)
        rows.append(n)
        torch.testing.assert_close(batch.routing.pertoken_scale, data.routing.pertoken_scale[start : start + n])
        return MoETokenDispatchOutput(
            hidden_states=batch.hidden_states.clone(),
            group_list=torch.bincount(batch.topk_ids.flatten(), minlength=2),
            group_list_type=1,
            combine_metadata=SimpleNamespace(
                reversed_global_input_permutation_mapping=None,
                input_splits=[n],
                output_splits=[n],
                topk_weights=batch.topk_weights,
            ),
        )

    def exchange(x, in_splits, out_splits, group):
        assert group is ep.device_group and in_splits == out_splits == [len(x)]
        exchanges.append(x.shape)
        return x, x.clone(), SimpleNamespace(wait=lambda: None)

    dispatcher.token_dispatch = dispatch
    dispatcher._combine_postprocess = lambda x, metadata: x * metadata.topk_weights.to(dtype)
    monkeypatch.setattr(td, "async_all_to_all", exchange)
    impl = make_comm(comm.AlltoAllCommImpl, dispatcher)
    impl._apply_mlp = lambda batch: (batch.hidden_states + 2, len(rows))
    result = impl.fused_experts(data)
    assert rows == [4, 3, 3]
    assert exchanges == [(n, width // tiles) for n in rows for _ in range(tiles)]
    assert result.shared_activation_overlap_start_evt == 3
    torch.testing.assert_close(result.routed_out, (data.hidden_states + 2) * data.topk_weights.to(dtype))
    torch.testing.assert_close(result.expert_tokens, torch.tensor([5, 5]))


def _fused_comm(make_comm, size=4, global_bs=0):
    dispatcher = object.__new__(td.TokenDispatcherWithMC2)
    dispatcher.global_bs = global_bs
    dispatcher.ep_world_size = 8
    dispatcher.max_num_tokens_per_rank = 128
    dispatcher.moe_all_to_all_group_name = "ep"
    impl = make_comm(comm.FusedMC2CommImpl, dispatcher, size)
    impl.swiglu_limit = 0.0
    impl.enable_fused_mc2 = 1
    impl.expert_token_nums = torch.empty(2, dtype=torch.int32)
    return impl


@pytest.mark.parametrize("n,size,expected,capacity", [(10, 4, [4, 3, 3], 64), (4, 4, [4], 65536), (10, 0, [10], 65536)])
def test_fused_mc2_reuses_counters(monkeypatch, make_comm, n, size, expected, capacity):
    data = _inputs(n)
    impl = _fused_comm(make_comm, size)
    rows = []

    def kernel(**kwargs):
        x = kwargs["x"]
        start = sum(rows)
        rows.append(len(x))
        part = slice(start, start + len(x))
        assert kwargs["max_output_size"] == capacity
        torch.testing.assert_close(kwargs["x_active_mask"], data.routing.mc2_mask[part])
        torch.testing.assert_close(kwargs["probs"], data.topk_weights[part])
        torch.testing.assert_close(kwargs["expert_idx"], data.topk_ids[part])
        kwargs["out"].copy_(2 * x)
        kwargs["expert_token_nums"].copy_(torch.bincount(kwargs["expert_idx"].flatten(), minlength=2))

    monkeypatch.setattr(torch.ops._C_ascend, "dispatch_ffn_combine", kernel, raising=False)
    result = impl.fused_experts(data)
    assert rows == expected
    torch.testing.assert_close(result.routed_out, 2 * data.hidden_states)
    torch.testing.assert_close(result.expert_tokens, torch.tensor([n // 2, n // 2], dtype=torch.int32))


@pytest.mark.parametrize("is_a5", [True, False])
def test_megamoe_preserves_shared_experts_and_mask(monkeypatch, make_comm, is_a5):
    impl = _fused_comm(make_comm)
    comm._EXTRA_CTX.use_mega_moe = True
    monkeypatch.setattr(comm.moe_utils, "_get_cann_mega_moe_quant_settings", lambda _: (0, None, None))
    monkeypatch.setattr(comm, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: is_a5))
    impl.mega_moe_symm_buffer = SimpleNamespace()
    impl._mega_moe_supported_kwargs = {
        "shared_l1_weights",
        "shared_l2_weights",
        "shared_l1_weights_sf",
        "shared_l2_weights_sf",
        "shared_expert_quant_out_dtype",
    }
    data = _inputs()
    data.layer.ascend_megamoe_fold_scale = 2.0
    data.layer.mega_moe_activation_kwargs = {"swiglu_limit": 7.0}
    weights = replace(data.weights, shared_w1=[torch.ones(1)], shared_w2=[torch.ones(1)])
    method = Mock()
    method.get_fused_mc2_weights.return_value = weights
    rows = []

    def mega(x, ids, probs, w1, w2, buf, **kwargs):
        start = sum(rows)
        rows.append(len(x))
        part = slice(start, start + len(x))
        assert buf is impl.mega_moe_symm_buffer
        assert kwargs["shared_l1_weights"] is weights.shared_w1
        assert kwargs["swiglu_limit"] == 7.0
        if is_a5:
            assert kwargs["x_active_mask"] is None
        else:
            torch.testing.assert_close(kwargs["x_active_mask"], data.routing.mc2_mask[part].to(torch.int8))
        torch.testing.assert_close(ids, data.topk_ids[part].int())
        torch.testing.assert_close(probs, 2 * data.topk_weights[part])
        return (x * probs + 1).bfloat16(), torch.bincount(ids.flatten(), minlength=2)

    impl.mega_moe = mega
    result = impl.fused_experts(data, method)
    method.get_fused_mc2_weights.assert_called_once_with(data.layer)
    assert rows == [4, 3, 3]
    torch.testing.assert_close(result.routed_out, (data.hidden_states * data.topk_weights * 2 + 1).bfloat16())
    torch.testing.assert_close(result.expert_tokens, torch.tensor([5, 5]))


@pytest.mark.parametrize("global_bs,size,limit", [(0, 4, 4), (1024, 4, 128), (0, 0, 128)])
def test_megamoe_static_capacity(make_comm, global_bs, size, limit):
    impl = _fused_comm(make_comm, size, global_bs)
    params = impl.mega_moe_buffer_params(0, None)
    assert params["num_max_tokens_per_rank"] == limit
    assert params["max_recv_token_num"] == 0
    if global_bs:
        # A peer with two tokens can force a 128-token rank to run just two rounds.
        assert impl._dispatch_capacity(2) == 64 * 8 * 2


@pytest.mark.parametrize("enabled,expected", [(True, 2048), (False, 0), (None, 0)])
def test_chunking_is_opt_in(monkeypatch, enabled, expected):
    get_config = Mock(return_value=SimpleNamespace(enable_ffn_chunking=enabled, ffn_chunk_size=2048))
    if enabled is None:
        get_config.side_effect = RuntimeError("uninitialized")
    monkeypatch.setattr(comm, "get_ascend_config", get_config)
    monkeypatch.setattr(comm.AllGatherCommImpl, "_get_token_dispatcher", Mock())
    monkeypatch.setattr(comm.AllGatherCommImpl, "_get_prepare_finalize", Mock())
    assert comm.AllGatherCommImpl(SimpleNamespace()).ffn_chunk_size == expected


def test_fused_mc2_short_peer_limits_rounds(monkeypatch, make_comm):
    impl = _fused_comm(make_comm, global_bs=1024)
    group = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(comm, "get_mc2_group", lambda: group)

    def reduce(tensor, op, group):
        tensor.copy_(torch.tensor([3, -2]))

    reduction = Mock(side_effect=reduce)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduction)
    data = _inputs()
    rows = []

    def kernel(chunk, weights, *, out, max_output_size):
        rows.append(len(out))
        assert max_output_size == 64 * 8 * 2
        out.copy_(chunk.hidden_states)
        return torch.bincount(chunk.topk_ids.flatten(), minlength=2)

    impl._apply_dispatch_ffn_combine = kernel
    result = impl.fused_experts(data)
    reduction.assert_called_once()
    assert reduction.call_args.kwargs["group"] is group.cpu_group
    assert rows == [5, 5]
    torch.testing.assert_close(result.routed_out, data.hidden_states)
    torch.testing.assert_close(result.expert_tokens, torch.tensor([5, 5]))
