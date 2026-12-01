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
"""Thread-safe in-memory task registry for the long-video service.

The store owns the task lifecycle state machine
(PENDING -> RUNNING -> SUCCESS/FAILED/CANCELLED) and nothing else: no file
IO, no pipeline logic. Terminal records are reaped after ``ttl_sec`` so the
registry stays bounded on long-running deployments.
"""

import threading
import time
import uuid
from typing import Dict, List, Optional

from .errors import LongVideoError
from .models import Stage, TaskRecord, TaskResult, TaskStatus, SegmentTaskRequest


def new_task_id() -> str:
    """Generates an unguessable task id (``lv_`` + 12 hex chars)."""
    return "lv_" + uuid.uuid4().hex[:12]


class TaskStore:
    """In-memory, lock-protected task registry with TTL reaping."""

    def __init__(self, ttl_sec: float = 86400.0):
        if ttl_sec <= 0:
            raise ValueError("ttl_sec must be positive")
        self._ttl = float(ttl_sec)
        self._tasks: Dict[str, TaskRecord] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def create(self, request: SegmentTaskRequest) -> TaskRecord:
        with self._lock:
            record = TaskRecord(task_id=new_task_id(), request=request)
            self._tasks[record.task_id] = record
            return record

    def get(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def try_start(self, task_id: str) -> bool:
        """PENDING -> RUNNING; returns False when the task no longer exists or
        already left PENDING (e.g. cancelled while queued).
        """
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status is not TaskStatus.PENDING:
                return False
            record.status = TaskStatus.RUNNING
            record.updated_at = time.time()
            return True

    def cancel(self, task_id: str) -> bool:
        """Cancels a PENDING/RUNNING task; False for unknown or terminal tasks."""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status.is_terminal:
                return False
            record.status = TaskStatus.CANCELLED
            record.updated_at = time.time()
            return True

    # ------------------------------------------------------------------ #
    # progress / completion
    # ------------------------------------------------------------------ #
    def set_stage(self, task_id: str, stage: Stage) -> None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status is not TaskStatus.RUNNING:
                return
            record.progress.stage = stage
            record.updated_at = time.time()

    def set_embedding_progress(self, task_id: str, done_frames: int, total_frames: int) -> None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status is not TaskStatus.RUNNING:
                return
            record.progress.stage = Stage.EMBEDDING
            record.progress.done_frames = done_frames
            record.progress.total_frames = total_frames
            record.updated_at = time.time()

    def set_elapsed(self, task_id: str, elapsed_sec: float) -> None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status is not TaskStatus.RUNNING:
                return
            record.progress.elapsed_sec = elapsed_sec
            record.updated_at = time.time()

    def complete(self, task_id: str, result: TaskResult) -> None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status.is_terminal:
                return
            # Publish the result payload before the terminal status: readers use
            # get() + to_detail_payload() outside the lock and would otherwise see
            # status=SUCCESS with a stale result.
            record.result = result
            record.progress.stage = Stage.DONE
            record.updated_at = time.time()
            record.status = TaskStatus.SUCCESS

    def fail(self, task_id: str, error: LongVideoError) -> None:
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status.is_terminal:
                return
            # Same publish order as complete(): status last.
            record.error = error.to_payload()
            record.updated_at = time.time()
            record.status = TaskStatus.FAILED

    # ------------------------------------------------------------------ #
    # gate / housekeeping
    # ------------------------------------------------------------------ #
    def running_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._tasks.values() if r.status is TaskStatus.RUNNING)

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._tasks.values() if r.status is TaskStatus.PENDING)

    def reap_expired(self, now: Optional[float] = None) -> int:
        """Removes terminal records older than ttl; returns the removed count."""
        now = time.time() if now is None else now
        with self._lock:
            expired = [
                tid for tid, r in self._tasks.items() if r.status.is_terminal and (now - r.updated_at) > self._ttl
            ]
            for tid in expired:
                del self._tasks[tid]
            return len(expired)

    def list_tasks(self) -> List[TaskRecord]:
        with self._lock:
            return list(self._tasks.values())
