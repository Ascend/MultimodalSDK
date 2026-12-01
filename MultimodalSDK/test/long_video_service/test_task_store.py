#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
#  This file is part of the MultimodalSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MultimodalSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#           http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Unit tests for the task registry (lifecycle, gate, TTL reaping)."""

from service.long_video.errors import ErrorCode, LongVideoError
from service.long_video.models import SegmentTaskRequest, Stage, TaskStatus
from service.long_video.task_store import TaskStore


def _req() -> SegmentTaskRequest:
    return SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})


class TestLifecycle:
    def test_create_and_get(self):
        store = TaskStore()
        record = store.create(_req())
        assert record.task_id.startswith("lv_")
        assert record.status is TaskStatus.PENDING
        assert store.get(record.task_id) is record
        assert store.get("lv_nope") is None

    def test_start_once(self):
        store = TaskStore()
        record = store.create(_req())
        assert store.try_start(record.task_id)
        assert record.status is TaskStatus.RUNNING
        assert not store.try_start(record.task_id)  # already running

    def test_progress_updates(self):
        store = TaskStore()
        record = store.create(_req())
        store.try_start(record.task_id)
        store.set_stage(record.task_id, Stage.DECODE)
        store.set_embedding_progress(record.task_id, 50, 100)
        store.set_elapsed(record.task_id, 12.5)
        assert record.progress.stage is Stage.EMBEDDING
        assert record.progress.done_frames == 50 and record.progress.total_frames == 100
        payload = record.to_detail_payload()["progress"]
        assert payload["stage"] == "embedding" and payload["elapsed_sec"] == 12.5

    def test_set_elapsed_refreshes_updated_at(self):
        store = TaskStore()
        record = store.create(_req())
        store.try_start(record.task_id)
        record.updated_at -= 100.0
        aged = record.updated_at
        store.set_elapsed(record.task_id, 5.0)
        assert record.progress.elapsed_sec == 5.0
        assert record.updated_at > aged

    def test_complete_and_fail_payloads(self):
        store = TaskStore()
        ok_record = store.create(_req())
        store.try_start(ok_record.task_id)
        store.complete(ok_record.task_id, result=None)
        assert ok_record.status is TaskStatus.SUCCESS

        err = LongVideoError(ErrorCode.TIMEOUT, "watchdog", "超时")
        bad_record = store.create(_req())
        store.try_start(bad_record.task_id)
        store.fail(bad_record.task_id, err)
        assert bad_record.status is TaskStatus.FAILED
        assert bad_record.error == {"code": "TIMEOUT", "stage": "watchdog", "message": "超时"}

    def test_cancel_semantics(self):
        store = TaskStore()
        record = store.create(_req())
        assert store.cancel(record.task_id)
        assert record.status is TaskStatus.CANCELLED
        assert not store.cancel(record.task_id)  # terminal
        assert not store.cancel("lv_unknown")
        assert not store.try_start(record.task_id)  # cancelled while queued

    def test_gate_counts(self):
        store = TaskStore()
        r1, r2, r3 = store.create(_req()), store.create(_req()), store.create(_req())
        store.try_start(r1.task_id)
        assert store.running_count() == 1 and store.pending_count() == 2
        store.cancel(r2.task_id)
        assert store.pending_count() == 1
        store.complete(r3.task_id, result=None)  # completes a PENDING task; r1 still RUNNING
        assert store.running_count() == 1
        store.complete(r1.task_id, result=None)
        assert store.running_count() == 0

    def test_reap_expired(self):
        store = TaskStore(ttl_sec=10.0)
        old = store.create(_req())
        store.complete(old.task_id, result=None)
        old.updated_at -= 100.0  # age it beyond ttl
        live = store.create(_req())
        store.complete(live.task_id, result=None)
        running = store.create(_req())
        store.try_start(running.task_id)
        running.updated_at -= 100.0  # running tasks are never reaped
        assert store.reap_expired() == 1
        assert store.get(old.task_id) is None
        assert store.get(live.task_id) is not None
        assert store.get(running.task_id) is not None
