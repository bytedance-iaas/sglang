"""Unit tests for HiCache PP synchronization."""

import socket
import tempfile
import time
import unittest
from collections import deque
from contextlib import nullcontext
from datetime import timedelta
from os import environ
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed
import torch.multiprocessing

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

# Match the existing PP CPU tests: do this before importing scheduler/cache
# modules that may require sgl_kernel. It is a no-op with a working extension.
maybe_stub_sgl_kernel()

from sglang.srt.distributed import communication_op  # noqa: E402
from sglang.srt.distributed.communication_tags import P2PTag  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import (  # noqa: E402
    SchedulerPPMixin,
    _pp_build_batch_signature,
)
from sglang.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    CacheRequestHandle,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline  # noqa: E402
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries  # noqa: E402
from sglang.srt.mem_cache.unified_radix_cache import (  # noqa: E402
    UnifiedRadixCache,
    _OngoingPrefetch,
    _StoragePrefetchWait,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=45, suite="base-a-test-cpu")


class _FakeWork:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


class _Holder:
    pass  # carries only the attributes the PP-sync window touches


def _holder(*, window: int) -> _Holder:
    holder = _Holder()
    holder.pp_sync_window = window
    holder.work_rounds = deque([[]])
    return holder


def _round(holder: _Holder, *, sends: int) -> list[_FakeWork]:
    # one scheduler round: bound the outstanding sends, then issue this round's
    UnifiedRadixCache._bound_async_work(holder)
    works = [_FakeWork() for _ in range(sends)]
    holder.work_rounds[-1].extend(works)
    return works


class TestPPSyncWindow(CustomTestCase):
    """Sends inside the window are never waited on, so a rank is not tied to the next
    rank's progress; sends older than the window are, so the list stays bounded."""

    def test_rounds_within_window_are_not_waited(self):
        holder = _holder(window=3)
        rounds = [_round(holder, sends=2) for _ in range(3)]
        self.assertFalse(any(w.waited for works in rounds for w in works))

        _round(holder, sends=1)
        self.assertTrue(all(w.waited for w in rounds[0]))
        self.assertFalse(any(w.waited for works in rounds[1:] for w in works))
        self.assertEqual(len(holder.work_rounds), 3)

    def test_window_one_is_the_single_round_drain(self):
        holder = _holder(window=1)
        first = _round(holder, sends=2)
        self.assertFalse(any(w.waited for w in first))

        _round(holder, sends=1)
        self.assertTrue(all(w.waited for w in first))
        self.assertEqual(len(holder.work_rounds), 1)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gloo_pp_rank(rank: int, port: int, result: dict) -> None:
    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}"
    )
    cache = _holder(window=1)
    cache.pp_rank = rank
    cache.pp_size = 2
    cache.pp_group = torch.distributed.group.WORLD
    data = torch.zeros(2, dtype=torch.int64)
    elapsed = {}
    for phase, window, rounds in (("drain", 1, 2), ("window", 4, 4)):
        cache.pp_sync_window = window
        if rank == 1:
            time.sleep(1.0)
        start = time.perf_counter()
        for _ in range(rounds):
            UnifiedRadixCache._bound_async_work(cache)
            UnifiedRadixCache._pp_sync(cache, data)
        elapsed[phase] = time.perf_counter() - start
        for works in cache.work_rounds:
            for work in works:
                work.wait()
        cache.work_rounds = deque([[]])
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
    if rank == 0:
        result.update(elapsed)


class TestPPSyncWindowGloo(CustomTestCase):
    """With real gloo sends, rank 0 must issue a window's worth of rounds while rank 1
    has posted no recv; a single-round window blocks rank 0 on rank 1 instead."""

    def test_leader_runs_ahead_by_window(self):
        ctx = torch.multiprocessing.get_context("spawn")
        with ctx.Manager() as manager:
            result = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(target=_gloo_pp_rank, args=(rank, port, result))
                for rank in range(2)
            ]
            for proc in procs:
                proc.start()
            for proc in procs:
                proc.join(timeout=60)
            self.assertTrue(all(proc.exitcode == 0 for proc in procs), procs)
            elapsed = dict(result)
        self.assertGreater(elapsed["drain"], 0.5, elapsed)
        self.assertLess(elapsed["window"], 0.5, elapsed)


class TestUnifiedPPSyncBatching(CustomTestCase):
    def _make_cache(self, pp_rank, write_ready, load_ready):
        cache = object.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(
            enable_storage=False,
            write_back_duplicate_reclaim_digest=0,
        )
        cache.pp_rank = pp_rank
        cache.pp_size = 2
        cache.pp_sync_window = 1
        cache.work_rounds = deque([[]])
        cache.host_memory_mode = "cache"
        # The per-tick deadline vote runs under storage; no live prefetch
        # means it issues no collective, which the asserts below pin.
        cache.prefetch_stop_policy = "timeout"
        cache.ongoing_prefetch = {}
        cache.enable_storage_metrics = False
        cache.storage_metrics_collector = None
        cache.buffer_pipeline = None
        cache.linker = None
        cache._all_reduce = MagicMock()
        cache.writing_check = MagicMock()
        cache.loading_check = MagicMock()
        cache.cache_controller = SimpleNamespace(
            start_writing=MagicMock(),
            # The tick's rank-local dead-worker check; no workers started here.
            dead_storage_workers=lambda: [],
            ack_write_queue=[
                SimpleNamespace(
                    finish_event=SimpleNamespace(query=MagicMock(return_value=ready))
                )
                for ready in write_ready
            ],
            ack_load_queue=[
                SimpleNamespace(
                    finish_event=SimpleNamespace(query=MagicMock(return_value=ready))
                )
                for ready in load_ready
            ],
        )
        return cache

    def _arm_live_prefetch(self, cache):
        """Cache-mode storage with one live prefetch on this PP stage."""
        cache.tree_core.enable_storage = True
        cache._drain_storage_control_queues_impl = MagicMock()
        cache.storage_prefetch_retries = StoragePrefetchRetries()
        cache._storage_prefetch_wait = {}
        cc = cache.cache_controller
        for name in (
            "prefetch_hit_queue",
            "ack_prefetch_queue",
            "ack_backup_queue",
            "host_mem_release_queue",
        ):
            setattr(cc, name, Queue())
        cc.extra_host_mem_release_queues = {}
        cc.terminate_prefetch = MagicMock()
        handle = CacheRequestHandle("r", 0)
        operation = SimpleNamespace(
            handle=handle,
            deadline_expired=False,
            host_indices=None,
            hash_value=[],
            completed_tokens=0,
        )
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, None, None, operation, None, {}
        )
        return handle, operation

    def test_pp_relays_the_deadline_vote_after_the_counts(self):
        """PP0 evaluates the clocks and votes; a follower contributes zeros,
        receives the verdict through the same tag after the counts, and marks
        and terminates the operation without reading its own clock."""
        leader = self._make_cache(0, [True], [True])
        handle, operation = self._arm_live_prefetch(leader)
        wait = _StoragePrefetchWait(timeout_s=1.0)
        with patch("time.perf_counter", return_value=100.0):
            wait.timer.observe(ready=False)
        leader._storage_prefetch_wait[handle] = wait
        with patch("time.perf_counter", return_value=103.0):
            leader.check_hicache_events()

        counts, vote = leader._all_reduce.call_args_list
        self.assertIs(counts.args[1], torch.distributed.ReduceOp.MIN)
        self.assertEqual(vote.args[0].tolist(), [1])
        self.assertIs(vote.args[1], torch.distributed.ReduceOp.MAX)
        self.assertTrue(wait.expired)
        self.assertTrue(operation.deadline_expired)
        leader.cache_controller.terminate_prefetch.assert_called_once_with(operation)

        follower = self._make_cache(1, [True], [True])
        handle, operation = self._arm_live_prefetch(follower)
        follower._prefetch_deadline_expired = MagicMock()
        relayed = []

        def relay_from_pp0(data, _):
            relayed.append(data.tolist())
            if len(relayed) == 1:
                data[0], data[1] = 1, 1  # counts; digest slots stay local
            else:
                data.fill_(1)  # PP0's verdict

        follower._all_reduce.side_effect = relay_from_pp0
        follower.check_hicache_events()

        self.assertEqual(relayed[1], [0])
        self.assertEqual(follower._all_reduce.call_count, 2)
        follower._prefetch_deadline_expired.assert_not_called()
        self.assertTrue(follower._storage_prefetch_wait[handle].expired)
        self.assertTrue(operation.deadline_expired)
        follower.cache_controller.terminate_prefetch.assert_called_once_with(operation)
        follower.writing_check.assert_called_once_with(finish_count=1)

    def test_pp_batches_write_and_load_counts_once(self):
        leader = self._make_cache(0, [True, False], [True, True])
        leader.check_hicache_events()

        leader._all_reduce.assert_called_once()
        self.assertEqual(leader._all_reduce.call_args.args[0].tolist(), [1, 2, 0, 0])
        leader.writing_check.assert_called_once_with(finish_count=1)
        leader.loading_check.assert_called_once_with(finish_count=2)

        follower = self._make_cache(1, [True], [True])

        def reduce_to_min(counts, _):
            counts.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int64))

        follower._all_reduce.side_effect = reduce_to_min
        follower.check_hicache_events()

        for queue in (
            follower.cache_controller.ack_write_queue,
            follower.cache_controller.ack_load_queue,
        ):
            queue[0].finish_event.query.assert_not_called()
        follower._all_reduce.assert_called_once()
        follower.writing_check.assert_called_once_with(finish_count=1)
        follower.loading_check.assert_called_once_with(finish_count=1)

    def test_buffer_mode_follower_drains_rank_local_completions(self):
        cache = self._make_cache(1, [True, False], [True, True])
        cache.host_memory_mode = "buffer_only"
        cache.tree_core.enable_storage = True
        cache._all_reduce_attn_groups = MagicMock()
        cache._drain_storage_control_queues_impl = MagicMock()
        cc = cache.cache_controller
        for size, name in enumerate(
            (
                "prefetch_hit_queue",
                "ack_prefetch_queue",
                "ack_backup_queue",
                "host_mem_release_queue",
            ),
            start=1,
        ):
            queue = Queue()
            for _ in range(size):
                queue.put(object())
            setattr(cc, name, queue)

        cache.check_hicache_events()

        cache._all_reduce.assert_not_called()
        cache._all_reduce_attn_groups.assert_called_once()
        cache.writing_check.assert_called_once_with(finish_count=1)
        cache.loading_check.assert_called_once_with(finish_count=2)
        cache._drain_storage_control_queues_impl.assert_called_once_with(
            n_storage_hit=1,
            n_ack_prefetch=2,
            n_backup=3,
            n_release=4,
            extra_release_counts={},
            log_metrics=True,
        )

    def test_buffer_mode_follower_waits_for_one_full_ring_ack_and_admits(self):
        # All three producer slots are occupied on PP1, while PP0 may have
        # already drained its own ACKs. Drive the real buffer admission and
        # oldest-ACK retirement; no PP0 verdict/collective is needed to wait.
        cache = self._make_cache(1, [], [False] * 3)
        cache.host_memory_mode = "buffer_only"
        cache.tree_core.page_size = 4
        cache.metrics_collector = None
        cache.loading_check = UnifiedRadixCache.loading_check.__get__(cache)
        cache._all_reduce_attn_groups = MagicMock()
        cc = cache.cache_controller
        cc.layer_done_counter = SimpleNamespace(num_counters=3)
        cc.prefetch_tokens_occupied = 12 + 4  # 3 in-flight bounces + new staging
        acks = list(cc.ack_load_queue)
        for index, ack in enumerate(acks, start=1):
            ack.node_ids = [-index]
            ack.finish_event.synchronize = MagicMock()

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline._swa_component = None
        pipeline._further_window_components = ()
        pipeline._ownership_checks = {}
        pipeline._staged_admission_defers = {}
        pipeline.anchor_locked_tokens_ = 0
        pipeline.ongoing_buffer_load_back = {
            -i: SimpleNamespace(
                request=CacheRequestHandle(f"old-{i}", 0),
                num_tokens=4,
                occupied_tokens=4,
            )
            for i in range(1, 4)
        }
        oldest = pipeline.ongoing_buffer_load_back[-1]

        def free_oldest(state):
            self.assertIs(state, oldest)
            acks[0].finish_event.synchronize.assert_called_once()

        pipeline._free_completed_load_back_buffers = MagicMock(side_effect=free_oldest)
        cache._finish_storage_prefetch = MagicMock()
        cache.buffer_pipeline = pipeline
        handle = CacheRequestHandle("new", 0)
        staged = SimpleNamespace(
            request=handle,
            operation_id=99,
            extra_key=None,
            cache_salt=None,
            matched_len=0,
            num_tokens=4,
            aux_xfers=[],
        )
        plan = SimpleNamespace(
            operation_id=99,
            full_tokens=4,
            mamba_slots=0,
            device_prefix_len=0,
            key=object(),
        )
        req = SimpleNamespace(
            rid=handle.rid,
            cache_request_handle=handle,
            last_node=0,
            staged_prefetch_plan=plan,
            extra_key=None,
            cache_salt=None,
            host_hit_length=4,
            mamba_host_hit_length=0,
            prefix_len=0,
            storage_hit_length=4,
        )
        pipeline.staged_prefetches = {handle: staged}
        indices = torch.arange(4)
        new_state = SimpleNamespace(device_indices=indices, load_transfers=[])

        def allocate(*args):
            self.assertTrue(cache.has_free_load_back_slot())
            self.assertNotIn(-1, pipeline.ongoing_buffer_load_back)
            self.assertEqual(cc.prefetch_tokens_occupied, 12)
            return new_state, ""

        pipeline._allocate_and_queue_load_back = MagicMock(side_effect=allocate)
        pipeline._staged_rotation_base = MagicMock(return_value=None)
        pipeline._insert_loaded_prefix = MagicMock(
            return_value=SimpleNamespace(prefix_len=0)
        )
        pipeline.release_anchor_lock = MagicMock()
        cache.prefix_device_indices = MagicMock(
            return_value=torch.empty(0, dtype=torch.long)
        )
        cache.name_loaded_window_rows_by_owner = MagicMock()
        cache._settle_storage_prefetch_hit = MagicMock()
        cache.match_prefix = MagicMock(
            return_value=SimpleNamespace(last_device_node=77, device_prefix_len=4)
        )
        cache.path_device_indices = MagicMock(return_value=indices)

        self.assertEqual(
            cache.init_load_back(InitLoadBackParams(0, 4, req=req)), (4, 77)
        )
        self.assertEqual(cc.ack_load_queue, acks[1:])
        for ack in acks[1:]:
            ack.finish_event.synchronize.assert_not_called()
        pipeline._free_completed_load_back_buffers.assert_called_once_with(oldest)
        pipeline._allocate_and_queue_load_back.assert_called_once()
        self.assertIs(pipeline.ongoing_buffer_load_back[-100], new_state)
        self.assertNotIn(handle, pipeline.staged_prefetches)
        cache._all_reduce.assert_not_called()
        cache._all_reduce_attn_groups.assert_not_called()

    def test_load_back_slot_wait_is_only_for_full_pp_buffer_rings(self):
        for mode, pp_size, load_acks in (
            ("buffer_only", 2, [False, False]),
            ("buffer_only", 1, [False] * 3),
            ("cache", 2, [False] * 3),
        ):
            with self.subTest(mode=mode, pp_size=pp_size, load_acks=load_acks):
                cache = self._make_cache(0, [], load_acks)
                cache.pp_size = pp_size
                cache.host_memory_mode = mode
                cache.cache_controller.layer_done_counter = SimpleNamespace(
                    num_counters=3
                )
                cache._ensure_local_load_back_slot_for_pp()
                cache.loading_check.assert_not_called()


def _signature_stage(rank, *, pp_size=3, loop_size=3):
    stage = SchedulerPPMixin()
    stage.pp_group = SimpleNamespace(
        is_first_rank=rank == 0, is_last_rank=rank == pp_size - 1
    )
    stage._pp_slot_seq = 0
    stage.pp_loop_size = loop_size
    stage._pp_sig_send_rounds = deque()
    stage.pp_comm_stream_ctx = nullcontext()
    stage.waiting_queue = []
    stage.tree_cache = SimpleNamespace(ongoing_prefetch={})
    return stage


def _signature_parallel(rank, **kwargs):
    config = dict(
        pp_rank=rank,
        pp_size=3,
        tp_size=1,
        attn_tp_size=1,
        attn_cp_size=1,
        attn_tp_rank=0,
        attn_cp_rank=0,
        attn_dp_rank=0,
        pp_async_batch_depth=0,
    )
    config.update(kwargs)
    return SimpleNamespace(**config)


def _signature_batch(
    rid="r",
    *,
    prefix_len=4,
    extend_end=8,
    forward_mode=ForwardMode.EXTEND,
    output_count=0,
):
    return SimpleNamespace(
        forward_mode=forward_mode,
        reqs=[
            SimpleNamespace(
                rid=rid,
                bootstrap_room=17,
                prefix_len=prefix_len,
                extend_end=extend_end,
                output_ids=list(range(output_count)),
            )
        ],
    )


class TestPPBatchSignature(CustomTestCase):
    def test_signature_flag_follows_checker_but_can_be_overridden(self):
        with patch.dict(environ):
            environ.pop("SGLANG_PP_VERIFY_BATCH_SIGNATURE", None)
            with envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER.override(True):
                self.assertTrue(envs.SGLANG_PP_VERIFY_BATCH_SIGNATURE.get())
                with envs.SGLANG_PP_VERIFY_BATCH_SIGNATURE.override(False):
                    self.assertFalse(envs.SGLANG_PP_VERIFY_BATCH_SIGNATURE.get())
            with envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER.override(False):
                self.assertFalse(envs.SGLANG_PP_VERIFY_BATCH_SIGNATURE.get())
                with envs.SGLANG_PP_VERIFY_BATCH_SIGNATURE.override(True):
                    self.assertTrue(envs.SGLANG_PP_VERIFY_BATCH_SIGNATURE.get())

    def test_signature_distinguishes_slot_mode_order_and_token_boundaries(self):
        first = _signature_batch("a")
        second = _signature_batch("b", prefix_len=8, extend_end=12)
        both = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, reqs=first.reqs + second.reqs
        )
        expected = (
            1,
            0,
            int(ForwardMode.EXTEND),
            (("a", 17, 4, 8, 0), ("b", 17, 8, 12, 0)),
        )
        self.assertEqual(_pp_build_batch_signature(1, 0, both), expected)
        both.reqs.reverse()
        self.assertNotEqual(_pp_build_batch_signature(1, 0, both), expected)
        self.assertNotEqual(
            _pp_build_batch_signature(1, 0, first),
            _pp_build_batch_signature(1, 0, _signature_batch("a", extend_end=12)),
        )
        self.assertNotEqual(
            _pp_build_batch_signature(1, 0, None),
            _pp_build_batch_signature(
                1, 0, SimpleNamespace(forward_mode=ForwardMode.IDLE, reqs=[])
            ),
        )

    def test_decode_output_count_drift_fails_before_proxy_receive(self):
        # Both stages select the same request with identical prefill boundaries;
        # only their generated-token counts differ.
        expected = _signature_batch(forward_mode=ForwardMode.DECODE, output_count=3)
        local = _signature_batch(forward_mode=ForwardMode.DECODE, output_count=4)
        expected_sig = _pp_build_batch_signature(1, 0, expected)
        self.assertEqual(
            expected_sig, (1, 0, int(ForwardMode.DECODE), (("r", 17, 4, 8, 3),))
        )
        self.assertNotEqual(expected_sig, _pp_build_batch_signature(1, 0, local))
        # The guard compares the number of tokens, not token payloads.
        same_count = _signature_batch(forward_mode=ForwardMode.DECODE, output_count=3)
        same_count.reqs[0].output_ids[:] = [11, 12, 13]
        self.assertEqual(expected_sig, _pp_build_batch_signature(1, 0, same_count))
        follower = _signature_stage(1, pp_size=2)
        follower._pp_recv_pyobj_from_prev_stage = MagicMock(
            return_value=[expected_sig, None]
        )
        with (
            patch.object(
                scheduler_pp_mixin,
                "get_parallel",
                return_value=_signature_parallel(1, pp_size=2),
            ),
            self.assertRaisesRegex(
                RuntimeError, "PP batch selection diverged.*diverged_stage=1"
            ),
        ):
            follower._pp_verify_batch_signature(0, local)

    def test_signature_sends_every_slot_with_a_bounded_async_window(self):
        stage = _signature_stage(0)
        works = []

        def send(data, *, async_send, tag):
            self.assertTrue(async_send)
            self.assertIs(tag, P2PTag.PP_BATCH_SIG)
            work = _FakeWork()
            works.append(work)
            seq = len(works)
            self.assertEqual(data, [(seq, (seq - 1) % 3, -1, ()), None])
            return [SimpleNamespace(work=work)]

        stage._pp_send_pyobj_to_next_stage = MagicMock(side_effect=send)
        with patch.object(
            scheduler_pp_mixin, "get_parallel", return_value=_signature_parallel(0)
        ):
            for slot in range(5):
                stage._pp_verify_batch_signature(slot % 3, None)
        self.assertEqual(
            [work.waited for work in works], [True, True, False, False, False]
        )
        self.assertEqual(len(stage._pp_sig_send_rounds), 3)

    def test_middle_stage_relays_failure_before_raising(self):
        expected_batch = _signature_batch()
        expected_sig = _pp_build_batch_signature(1, 0, expected_batch)
        middle = _signature_stage(1)
        middle._pp_recv_pyobj_from_prev_stage = MagicMock(
            return_value=[expected_sig, None]
        )
        pending_work = _FakeWork()
        middle._pp_send_pyobj_to_next_stage = MagicMock(
            return_value=[SimpleNamespace(work=pending_work)]
        )
        with (
            patch.object(
                scheduler_pp_mixin, "get_parallel", return_value=_signature_parallel(1)
            ),
            self.assertRaisesRegex(
                RuntimeError, "PP batch selection diverged.*diverged_stage=1.*mb_id=0"
            ),
        ):
            middle._pp_verify_batch_signature(0, None)
        middle._pp_recv_pyobj_from_prev_stage.assert_called_once_with(
            tag=P2PTag.PP_BATCH_SIG
        )
        middle._pp_send_pyobj_to_next_stage.assert_called_once_with(
            [expected_sig, 1], async_send=True, tag=P2PTag.PP_BATCH_SIG
        )
        self.assertFalse(pending_work.waited, "failure path must not wait downstream")

        last = _signature_stage(2)
        last._pp_recv_pyobj_from_prev_stage = MagicMock(return_value=[expected_sig, 1])
        with (
            patch.object(
                scheduler_pp_mixin, "get_parallel", return_value=_signature_parallel(2)
            ),
            self.assertRaisesRegex(RuntimeError, "diverged_stage=1"),
        ):
            # Even a locally matching later stage observes the earlier error.
            last._pp_verify_batch_signature(0, expected_batch)

    def test_signature_hook_precedes_proxy_on_active_and_paused_slots(self):
        for loop in (
            SchedulerPPMixin.event_loop_pp,
            SchedulerPPMixin.event_loop_pp_disagg_prefill,
        ):
            for launch in (True, False):
                with self.subTest(loop=loop.__name__, launch=launch):
                    stage = _signature_stage(1, pp_size=2, loop_size=2)
                    stage.init_pp_loop_state = MagicMock()
                    stage._pp_verify_batch_signature_enabled = True
                    stage._pp_verify_batch_signature = MagicMock(
                        side_effect=StopIteration
                    )
                    stage._pp_recv_proxy_tensors = MagicMock()
                    stage.increment_scheduler_iterations = MagicMock()
                    stage.running_mbs = [object(), object()]
                    stage.last_mbs = [None, None]
                    stage.mbs = [None, None]
                    stage.pause_state = SimpleNamespace(may_launch=lambda: launch)
                    for name in (
                        "_pp_mark_capacity_digest",
                        "_pp_ingest_requests",
                        "_pp_check_capacity_digest",
                        "process_bootstrapped_queue",
                        "_pp_pd_get_prefill_transferred_ids",
                        "_pp_commit_comm_work",
                        "process_pending_chunked_abort",
                        "process_prefill_chunk",
                        "_process_hicache_events",
                    ):
                        setattr(stage, name, MagicMock())
                    before_sync = _signature_batch()
                    after_sync = SimpleNamespace(forward_mode=ForwardMode.IDLE, reqs=[])
                    stage.get_next_batch_to_run = MagicMock(
                        return_value=SimpleNamespace(
                            running_batch=stage.running_mbs[0],
                            batch_to_run=after_sync,
                        )
                    )
                    stage.get_new_batch_prefill = MagicMock(
                        return_value=SimpleNamespace(
                            running_batch=stage.running_mbs[0],
                            batch_to_run=before_sync,
                        )
                    )
                    stage.dp_attn_adapter = SimpleNamespace(
                        maybe_prepare_mlp_sync_batch=MagicMock(return_value=after_sync)
                    )
                    with (
                        patch.object(
                            scheduler_pp_mixin,
                            "get_parallel",
                            return_value=_signature_parallel(1, pp_size=2),
                        ),
                        self.assertRaises(StopIteration),
                    ):
                        loop.__wrapped__(stage)
                    stage._pp_verify_batch_signature.assert_called_once_with(
                        0, after_sync if launch else None
                    )
                    stage._pp_recv_proxy_tensors.assert_not_called()
                    if launch and loop is SchedulerPPMixin.event_loop_pp_disagg_prefill:
                        stage.dp_attn_adapter.maybe_prepare_mlp_sync_batch.assert_called_once_with(
                            before_sync
                        )


def _gloo_signature_rank(rank, rendezvous):
    """Exercise the real tagged P2P and local broadcast/reduce on four CPUs.

    Reuse PP2 x TP2 as an attention-TP, attention-CP, or attention-DP layout.
    The third layout must isolate its independent DP lanes.
    """
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=60),
    )
    try:
        pp_rank, lane = divmod(rank, 2)
        groups = [
            dist.new_group(ranks, timeout=timedelta(seconds=30))
            for ranks in ([0, 1], [2, 3])
        ]
        stage_group = SimpleNamespace(
            world_size=2,
            rank_in_group=lane,
            rank=rank,
            ranks=[pp_rank * 2, pp_rank * 2 + 1],
            cpu_group=groups[pp_rank],
        )
        single_group = SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            rank=rank,
            ranks=[rank],
            cpu_group=None,
        )

        for axis, bad_rank, decode_drift, expected_errors in (
            ("tp", 3, True, [False, False, True, True]),
            ("cp", 3, False, [False, False, True, True]),
            ("tp", 1, False, [True, True, True, True]),
            ("dp", 3, True, [False, False, False, True]),
        ):
            stage = _signature_stage(pp_rank, pp_size=2, loop_size=3)
            stage.world_group = SimpleNamespace(cpu_group=dist.group.WORLD)
            tp_group = stage_group if axis == "tp" else single_group
            cp_group = stage_group if axis == "cp" else single_group
            stage.attn_tp_cpu_group = tp_group.cpu_group
            stage.attn_cp_cpu_group = cp_group.cpu_group
            parallel = _signature_parallel(
                pp_rank,
                pp_size=2,
                tp_size=2,
                attn_tp_size=tp_group.world_size,
                attn_tp_rank=tp_group.rank_in_group,
                attn_cp_size=cp_group.world_size,
                attn_cp_rank=cp_group.rank_in_group,
                attn_dp_rank=lane if axis == "dp" else 0,
                pp_async_batch_depth=1,
            )
            # The two DP shards intentionally select different requests.
            batch = _signature_batch(f"dp-{parallel.attn_dp_rank}")
            idle = SimpleNamespace(forward_mode=ForwardMode.IDLE, reqs=[])
            with (
                patch.object(scheduler_pp_mixin, "get_parallel", return_value=parallel),
                patch.object(
                    communication_op, "get_attn_tp_group", return_value=tp_group
                ),
                patch.object(
                    communication_op, "get_attn_cp_group", return_value=cp_group
                ),
            ):
                for slot, current in enumerate((None, batch, idle, batch, None)):
                    stage._pp_verify_batch_signature(slot % 3, current)
                # A single non-leader rank diverges, not the whole stage.
                # Its peers must fail before conditional proxy communication.
                # In the decode cases, the batch remains non-empty and only
                # the generated-token count differs on the bad rank.
                if decode_drift:
                    final_batch = _signature_batch(
                        f"dp-{parallel.attn_dp_rank}",
                        forward_mode=ForwardMode.DECODE,
                        output_count=3 + int(rank == bad_rank),
                    )
                else:
                    final_batch = None if rank == bad_rank else batch
                failed = False
                try:
                    stage._pp_verify_batch_signature(5 % 3, final_batch)
                except RuntimeError as exc:
                    assert "PP batch selection diverged" in str(exc), str(exc)
                    failed = True
                for works in stage._pp_sig_send_rounds:
                    stage._pp_commit_comm_work(works)
            failures = [None] * 4
            dist.all_gather_object(failures, failed)
            assert failures == expected_errors, (axis, bad_rank, failures)
    finally:
        dist.destroy_process_group()


class TestPPBatchSignatureGloo(CustomTestCase):
    def test_real_tp_cp_and_dp_stage_wide_fail_fast(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _gloo_signature_rank,
                args=(str(Path(directory) / "gloo"),),
                nprocs=4,
            )


if __name__ == "__main__":
    unittest.main()
