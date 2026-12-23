# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""HiSparse-scoped UMBP connector backed by the Ascend PD shared pool."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp import (
    UMBPStoreConnector,
    UMBPStoreKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    KVLayoutPlanner,
    LoadSpec,
    RankTopology,
    UMBPNamespace,
    tp_replicated_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.logger import logger
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import has_hisparse_cache_layout
from vllm_ascend.hisparse.umbp_runtime import (
    AscendUMBRuntime,
    HiSparseUMBRuntimeConfig,
    RejectedHiSparseLoad,
    _umbp_store_enabled_for_role,
)
from vllm_ascend.hisparse.umbp_worker import HiSparseUMBPStoreConnectorWorker

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


class HiSparseUMBPStoreConnectorScheduler(UMBPStoreConnectorScheduler):
    """Ascend policy for the generic UMBP scheduler.

    Upstream keeps ``kv_consumer`` read-only by default. Ascend's unified
    pool can opt in to D-side writeback without changing that generic policy.
    """

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        transfer = vllm_config.kv_transfer_config
        options = transfer.kv_connector_extra_config
        self._mixed_pages = has_hisparse_cache_layout(kv_cache_config)
        self._consumer = self._mixed_pages and transfer.kv_role == "kv_consumer"
        self._producer = self._mixed_pages and transfer.kv_role == "kv_producer"
        self._group_pools = ()
        self._store_holds = {}
        if self._consumer and transfer.kv_load_failure_policy != "fail":
            raise ValueError("HiSparse UMBP consumers require kv_load_failure_policy='fail'")
        if (self._consumer or self._producer) and vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("HiSparse UMBP handoff requires TP=1")
        if self._producer:
            ttl_s = options.get("handoff_ttl_s", 600)
            if type(ttl_s) not in (int, float) or not 5 <= ttl_s <= 3600:
                raise ValueError("HiSparse handoff_ttl_s must be between 5 and 3600 seconds")
        store_enabled = _umbp_store_enabled_for_role(transfer, options)
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        if self._mixed_pages:
            groups = kv_cache_config.prefix_cacheable_group_ids
            if not groups or any(self.group_block_sizes[group] != self.block_size for group in groups):
                raise ValueError("HiSparse UMBP requires uniform transferable block sizes")
            if self.num_hash_lookahead_tokens or self.lazy_offload or self.enable_partial_hash_hits:
                raise ValueError("HiSparse UMBP requires eager, complete blocks without hash lookahead")
        if self._consumer:
            self.load_async = True
        if transfer.kv_role == "kv_consumer" and store_enabled:
            self.store_enabled = True
            self.save_decode_cache = True
            self.lazy_offload = False

    def _handoff_descriptor(self, request, end):
        assert self.codec is not None
        return {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_num_prompt_tokens": request.num_prompt_tokens,
            "umbp_protocol": "hisparse-page-v1",
            "umbp_namespace": self.codec.namespace.value,
            "umbp_prefix": self.runtime.prefix,
            "umbp_block_size": self.block_size,
            "umbp_tokens": end,
            "umbp_digest": self._object_hash_at_token_end(request.block_hashes, end).hex() if end else None,
        }

    def request_finished(self, request, block_ids):
        result = super().request_finished(request, block_ids)
        if not self._producer or request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            return result
        if not (request.kv_transfer_params or {}).get("do_remote_decode"):
            return result
        end = max(0, request.num_prompt_tokens - 1) // self.block_size * self.block_size
        try:
            descriptor = self._handoff_descriptor(request, end)
            keys = [
                self.codec.key(self._object_hash_at_token_end(request.block_hashes, token_end), group_id)
                for group_id in self.kv_cache_config.prefix_cacheable_group_ids
                for token_end in range(self.block_size, end + 1, self.block_size)
            ]
            if keys and not self.runtime.hold_handoff(keys):
                raise RuntimeError("Worker could not reserve all HiSparse handoff pages")
        except Exception:
            logger.exception("HiSparse UMBP handoff rejected for request %s", request.request_id)
            return False, {"do_remote_prefill": False, "umbp_handoff_failed": True}
        return False, descriptor

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        """Reserve the required D prefix; only a successful GET admits the request."""
        if not self._consumer:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        self._load_specs.pop(request.request_id, None)
        end = (request.num_tokens - 1) // self.block_size * self.block_size
        if end <= num_computed_tokens:
            return 0, False
        if self.codec is None or self.runtime is None or getattr(request, "skip_reading_external_kv", False):
            raise ValueError("HiSparse UMBP consumer cannot skip a required prefix load")
        if num_computed_tokens % self.block_size or end > len(request.block_hashes) * self.hash_block_size:
            raise ValueError("HiSparse UMBP consumer requires block-aligned local hits and complete hashes")
        self._load_specs[request.request_id] = LoadSpec(local_tokens=num_computed_tokens, external_tokens=end)
        return end - num_computed_tokens, True

    def _load_plans_for_external_tokens(self, request, tracker, block_groups, num_external_tokens):
        batch = super()._load_plans_for_external_tokens(request, tracker, block_groups, num_external_tokens)
        if not self._consumer:
            return batch
        params = getattr(request, "kv_transfer_params", None) or {}
        if params.get("umbp_handoff_failed"):
            reason = "Producer rejected the handoff"
        elif params.get("do_remote_prefill"):
            end = max(0, request.num_prompt_tokens - 1) // self.block_size * self.block_size
            expected = self._handoff_descriptor(request, end)
            if all(params.get(key) == value for key, value in expected.items()):
                return batch
            reason = "Handoff does not match the decode request"
        else:
            return batch
        return RejectedHiSparseLoad(batch.keys, batch.block_ids, batch.group_ids, batch.request_id, reason)

    def bind_gpu_block_pool(self, gpu_block_pool):
        if not self._mixed_pages:
            super().bind_gpu_block_pool(gpu_block_pool)

    def bind_group_pools(self, kv_cache_manager):
        if self._mixed_pages:
            self._group_pools = tuple(
                manager.block_pool for manager in kv_cache_manager.coordinator.single_type_managers
            )

    def build_connector_meta(self, scheduler_output):
        """Hold each physical source once per event, even when different pools reuse an ID."""
        metadata = super().build_connector_meta(scheduler_output)
        if not self._mixed_pages or metadata.store_event < 0:
            return metadata
        sources = {}
        for plan in metadata.iter_store_plans():
            pool = self._group_pools[plan.group_id]
            sources.setdefault(pool, {})[plan.block_id] = pool.blocks[plan.block_id]
        held = []
        try:
            for pool, blocks in sources.items():
                batch = tuple(blocks.values())
                pool.touch(batch)
                held.append((pool, batch))
        except Exception:
            for pool, batch in held:
                pool.free_blocks(reversed(batch))
            self._store_events.pop(metadata.store_event, None)
            raise
        self._store_holds[metadata.store_event] = held
        return metadata

    def update_connector_output(self, output):
        super().update_connector_output(output)
        for event_id in self._store_holds.keys() - self._store_events.keys():
            for pool, batch in self._store_holds.pop(event_id):
                pool.free_blocks(reversed(batch))


class HiSparseUnifiedMemoryPoolConnector(UMBPStoreConnector):
    """Reuse the generic UMBP lifecycle with HiSparse-owned Ascend setup."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        topology = RankTopology.from_vllm_config(vllm_config)
        options = dict(vllm_config.kv_transfer_config.kv_connector_extra_config)
        runtime_config = HiSparseUMBRuntimeConfig(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            options=options,
            dp_index=int(getattr(vllm_config.parallel_config, "data_parallel_index", 0) or 0),
        ).resolve_for_rank_count(topology.rank_count)
        if topology.pp_size > 1:
            raise NotImplementedError("HiSparse unified memory pool does not support pipeline parallelism")
        runtime = AscendUMBRuntime.from_config(runtime_config)
        self._runtime = runtime
        self._topology = topology
        self._dedup_tp_replicated = bool(runtime_config.options.get("dedup_tp_replicated_kv", True))
        self._replicated_groups: frozenset[int] = frozenset()
        self._store_submitted = False
        self._kv_cache_events: UMBPStoreKVEvents | None = None
        self._namespace: UMBPNamespace | None = None
        self.connector_scheduler: HiSparseUMBPStoreConnectorScheduler | None = None
        self.connector_worker: HiSparseUMBPStoreConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = HiSparseUMBPStoreConnectorScheduler(
                vllm_config, kv_cache_config, None, None, topology
            )
            namespace = UMBPNamespace.configured(vllm_config)
            if namespace is not None:
                self._bind_scheduler_namespace(namespace)
            return
        if role != KVConnectorRole.WORKER:
            raise ValueError(f"Unsupported KV connector role: {role}")

        self._namespace = UMBPNamespace.from_vllm_config(vllm_config, kv_cache_config)
        layout = KVLayoutPlanner.from_kv_cache_config(kv_cache_config)
        if self._dedup_tp_replicated:
            self._replicated_groups = tp_replicated_group_ids(kv_cache_config, topology)
        self.connector_worker = HiSparseUMBPStoreConnectorWorker(
            runtime.create_worker_handle(self._namespace.value, topology, layout.describe(topology)),
            layout,
            codec=self._codec(self._namespace),
            report_failed_requests=len(kv_cache_config.kv_cache_groups) > 1,
            enable_kv_cache_events=bool(
                vllm_config.kv_events_config and vllm_config.kv_events_config.enable_kv_cache_events
            ),
        )

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_group_pools(kv_cache_manager)
