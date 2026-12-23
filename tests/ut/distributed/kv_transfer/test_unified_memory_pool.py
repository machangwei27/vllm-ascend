from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    BlockTransferPlan,
    StoreEventResult,
    TransferJobStatus,
    UMBPConnectorMetadata,
    UMBPConnectorWorkerMetadata,
    UMBPNamespace,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
    _hold_mixed_pages,
    _require_complete_mixed_pages,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.hisparse.umbp_connector import HiSparseUMBPStoreConnectorScheduler
from vllm_ascend.hisparse.umbp_runtime import _HiSparsePageHandle, _umbp_store_enabled_for_role
from vllm_ascend.hisparse.umbp_worker import HiSparseUMBPStoreConnectorWorker
from vllm_ascend.hisparse.unified_memory_pool import (
    RetrievalGranularity,
    UnifiedMemoryPool,
)


def test_block_ids_are_stable_across_repeated_requests():
    pool = UnifiedMemoryPool(4)

    assert pool.bind_block("prefix-a", 2) == 2
    assert pool.bind_block("prefix-a") == 2
    assert pool.bind_block("prefix-b") == 0
    assert pool.lookup_blocks(["prefix-a", "missing", "prefix-b"]) == (2, None, 0)
    assert pool.lookup(RetrievalGranularity.BLOCK, block_keys=["prefix-a", "prefix-b"]) == (2, 0)


def test_tensor_lookup_uses_the_same_block_namespace():
    pool = UnifiedMemoryPool(4)
    cache = torch.empty((8, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)

    rows = pool.lookup_tensor_rows("indexer", [2, 1], [1, 0])

    assert [(item.block_id, item.row) for item in rows] == [(2, 1), (1, 0)]
    assert rows[0].address == cache.data_ptr() + 5 * cache.stride(0) * cache.element_size()
    assert rows[0].size_bytes == cache[0].numel() * cache.element_size()
    assert pool.lookup(
        "tensor",
        tensor_name="indexer",
        block_ids=[2],
        rows=[1],
    ) == (rows[0],)


def test_tensor_lookup_rejects_a_block_beyond_the_registered_tensor():
    pool = UnifiedMemoryPool(4)
    cache = torch.empty((4, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)

    with pytest.raises(ValueError, match="out of bounds"):
        pool.lookup_tensor_rows("indexer", [2], [0])


def test_recycled_block_invalidates_old_key_and_can_be_reactivated():
    pool = UnifiedMemoryPool(2)
    cache = torch.empty((4, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)
    pool.bind_block("old-prefix", 1)

    pool.invalidate_blocks([1])

    assert pool.lookup_block("old-prefix") is None
    with pytest.raises(RuntimeError, match="no longer active"):
        pool.lookup_tensor_rows("indexer", [1], [0])

    pool.activate_blocks([1])
    assert pool.bind_block("new-prefix", 1) == 1
    address = pool.lookup_tensor_rows("indexer", [1], [0])[0]
    assert address.block_id == 1
    assert address.generation == 1


def test_block_zero_is_a_valid_unified_pool_slot():
    pool = UnifiedMemoryPool(2)
    cache = torch.empty((4, 4), dtype=torch.float32)
    pool.register_tensor("indexer", cache, rows_per_block=2)

    pool.bind_block("zero", 0)

    assert pool.lookup_tensor_rows("indexer", [0], [1])[0].block_id == 0


@pytest.mark.parametrize(
    "role,options,expected",
    [
        ("kv_producer", {}, True),
        ("kv_consumer", {}, False),
        ("kv_consumer", {"enable_consumer_store": True}, True),
    ],
)
def test_hisparse_consumer_store_is_explicit(role, options, expected):
    transfer = SimpleNamespace(kv_role=role)
    assert _umbp_store_enabled_for_role(transfer, options) is expected


def _scheduler(role="kv_consumer", policy="fail", **options):
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    layer = FullAttentionManager.layer_config(spec)
    cache = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"host": layer}, host_resident=True),
            KVCacheGroup.from_layers({"indexer": layer}),
        ],
        hisparse_host_num_blocks=4,
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role=role, kv_connector_extra_config=options, kv_load_failure_policy=policy
        ),
        cache_config=SimpleNamespace(block_size=16, enable_prefix_caching=True, prefix_match_unit=None),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1, world_size=1
        ),
        model_config=SimpleNamespace(max_model_len=128),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        speculative_config=None,
        kv_events_config=None,
        max_in_flight_tokens=64,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
    )
    runtime = Mock(prefix="model")
    return HiSparseUMBPStoreConnectorScheduler(config, cache, runtime, BlockIdentityCodec(UMBPNamespace("epoch")))


@pytest.mark.parametrize("enabled", [False, True])
def test_consumer_load_then_decode_complete_block(enabled):
    scheduler = _scheduler(enable_consumer_store=enabled)
    pools = [Mock(blocks=[None, object(), object()]) for _ in range(2)]
    managers = [SimpleNamespace(block_pool=pool) for pool in pools]
    scheduler.bind_group_pools(SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=managers)))
    scheduler.bind_gpu_block_pool(pools[1])
    request = SimpleNamespace(request_id="req", num_tokens=31, num_prompt_tokens=31, block_hashes=[b"first"])
    scheduler.runtime.lookup.return_value = [False, False]
    assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
    blocks = Mock()
    blocks.get_block_ids.return_value = ([1, 2], [1, 2])
    scheduler.update_state_after_alloc(request, blocks, 16)
    step = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={},
    )
    load = scheduler.build_connector_meta(step)
    assert load.async_load and load.load_requests["req"].group_ids == [0, 1]
    scheduler.runtime.lookup.return_value = [True, True]
    request.block_hashes.append(b"second")
    request.num_tokens = 32
    step.scheduled_cached_reqs = SimpleNamespace(req_ids=["req"], num_computed_tokens=[31], new_block_ids=[None])
    step.num_scheduled_tokens = {"req": 1}
    store = scheduler.build_connector_meta(step)
    if not enabled:
        assert not store.store_requests
        return
    assert [(plan.group_id, plan.block_id) for plan in store.iter_store_plans()] == [(0, 2), (1, 2)]
    for pool in pools:
        pool.touch.assert_called_once_with((pool.blocks[2],))
        pool.free_blocks.assert_not_called()
    result = StoreEventResult(completed_workers=1, failed_objects={(1, b"second")})
    output = SimpleNamespace(kv_connector_worker_meta=UMBPConnectorWorkerMetadata({store.store_event: result}))
    scheduler.update_connector_output(output)
    scheduler.update_connector_output(output)
    for pool in pools:
        pool.free_blocks.assert_called_once()
        assert list(pool.free_blocks.call_args.args[0]) == [pool.blocks[2]]


def test_consumer_rejects_recompute_policy():
    with pytest.raises(ValueError, match="kv_load_failure_policy"):
        _scheduler(policy="recompute")


@pytest.mark.parametrize("reserved,matching", [(True, True), (True, False), (False, True)])
def test_producer_only_hands_off_reserved_pages(reserved, matching):
    producer = _scheduler("kv_producer")
    consumer = _scheduler()
    request = SimpleNamespace(
        request_id="req",
        num_tokens=31,
        num_prompt_tokens=31,
        block_hashes=[b"first"],
        kv_transfer_params={"do_remote_decode": True},
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
    )
    producer.runtime.lookup.return_value = [False, False]
    assert producer.get_num_new_matched_tokens(request, 0) == (0, False)
    producer.runtime.hold_handoff.return_value = reserved
    _, params = producer.request_finished(request, ([1, 2], [1, 2]))
    producer.runtime.hold_handoff.assert_called_once_with([producer.codec.key(b"first", group) for group in (0, 1)])
    request.kv_transfer_params = params
    assert params["do_remote_prefill"] is reserved
    if not matching:
        request.block_hashes = [b"other"]
    assert consumer.get_num_new_matched_tokens(request, 16) == (0, False)
    assert consumer.get_num_new_matched_tokens(request, 0) == (16, True)
    blocks = Mock()
    blocks.get_block_ids.return_value = ([1], [1])
    consumer.update_state_after_alloc(request, blocks, 16)
    step = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    )
    handle = _page_handle()
    handle.pool.m_store.get.return_value = [0]
    worker = HiSparseUMBPStoreConnectorWorker(handle, codec=consumer.codec, report_failed_requests=True)
    worker.start_load_kv(None, consumer.build_connector_meta(step))
    assert worker.get_finished(set()) == (None, {"req"})
    if reserved and matching:
        assert not worker.get_failed_recving()
        assert handle.pool.m_store.get.call_count == 2
    else:
        assert worker.get_failed_recving() == {"req"}
        handle.pool.m_store.get.assert_not_called()
        handle.pool.m_store.batch_add_lease.assert_not_called()


def test_mixed_page_lookup_rejects_partial_logical_pages():
    keys = [
        "hisparse-page-v1:5:epoch:base:g0:aaa",
        "hisparse-page-v1:5:epoch:base:g1:aaa",
        "hisparse-page-v1:5:epoch:base:g0:bbb",
        "hisparse-page-v1:5:epoch:base:g1:bbb",
    ]

    assert _require_complete_mixed_pages(keys, [True, False, True, True], (0, 1)) == [False, False, True, True]
    assert _require_complete_mixed_pages(keys[:1], [True], (0, 1)) == [False]
    assert _require_complete_mixed_pages([keys[0], "invalid"], [True, True], (0, 1)) == [False, False]
    assert _require_complete_mixed_pages(keys, [True], (0, 1)) == [False] * len(keys)


def test_handoff_rejects_unreadable_and_unleased_components():
    worker = Mock()
    worker.kv_cache_config.prefix_cacheable_group_ids = (0, 1)
    keys = [f"hisparse-page-v1:5:epoch:base:g{group}:aaa" for group in (0, 1)]
    worker.m_store.batch_is_readable.return_value = [True, False]
    with pytest.raises(RuntimeError, match="unpublished"):
        _hold_mixed_pages(worker, keys, 5000)
    worker.m_store.soft_pin_add.assert_not_called()
    worker.m_store.batch_is_readable.return_value = [True, True]
    worker.m_store.soft_pin_add.return_value = [0, -1]
    with pytest.raises(RuntimeError, match="lease acquisition failed"):
        _hold_mixed_pages(worker, keys, 5000)


def _page_handle():
    handle = object.__new__(_HiSparsePageHandle)
    handle.prefix = "epoch"
    handle.pool = Mock()
    handle.pool._transfer_layout.host_num_blocks = 3
    handle.pool.num_blocks = 8
    handle.pool._transfer_layout.host_memory_group_ids = {0}
    handle.pool.kv_cache_config.prefix_cacheable_group_ids = (0, 1)
    handle.pool.token_database.prepare_value.return_value = ([1024], [128], 0)
    handle.read_leases = MemcacheStoreLayoutIO(handle.pool.m_store)
    handle.pool.m_store.batch_add_lease.return_value = [0, 0]
    handle.pool.m_store.batch_remove_lease.return_value = 0
    return handle


def test_consumer_lease_failure_reports_request_without_copying():
    handle = _page_handle()
    handle.pool.m_store.batch_add_lease.return_value = [0, -1]
    worker = HiSparseUMBPStoreConnectorWorker(handle, report_failed_requests=True)
    plans = [BlockTransferPlan("host", 1, group_id=0), BlockTransferPlan("indexer", 1, group_id=1)]
    worker.start_load_kv(None, UMBPConnectorMetadata(async_load=True, load_requests={"failed": plans}))
    assert worker.get_finished(set()) == (None, {"failed"})
    assert worker.get_failed_recving() == {"failed"}
    assert not worker.get_failed_recving()
    assert not worker.get_block_ids_with_load_errors()
    handle.pool.m_store.get.assert_not_called()
    handle.pool.m_store.batch_remove_lease.assert_called_once_with(["hisparse-page-v1:5:epoch:host"])


@pytest.mark.parametrize("host_block,device_result", [(0, [0]), (-1, [0]), (3, [0]), (2, [-1]), (2, [])])
def test_mixed_page_load_requires_both_transfers(host_block, device_result):
    handle = _page_handle()
    handle.pool.m_store.get.side_effect = [[0], device_result]
    plans = [BlockTransferPlan("host", host_block, group_id=0), BlockTransferPlan("indexer", 5, group_id=1)]
    result = handle.load_blocks(plans)
    if host_block == 0:
        assert result.status == TransferJobStatus.COMPLETED
        assert result.completed_keys == {"host", "indexer"}
        assert result.completed_bytes == 256
    else:
        assert result.status == TransferJobStatus.FAILED
        assert result.failed_keys == {"host", "indexer"}
    if host_block in (-1, 3):
        handle.pool.m_store.get.assert_not_called()
        handle.pool.m_store.batch_add_lease.assert_not_called()
    else:
        assert handle.pool.m_store.get.call_count == 2
        handle.pool.m_store.batch_remove_lease.assert_called_once_with(
            ["hisparse-page-v1:5:epoch:host", "hisparse-page-v1:5:epoch:indexer"]
        )
