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
"""API tests for the long-video service (FastAPI TestClient, fake runner)."""

import threading
import time

from fastapi.testclient import TestClient

from service.long_video.app import create_app
from service.long_video.config import ServiceConfig
from service.long_video.models import SegmentInfo, TaskResult

_TERMINAL_STATUSES = ("SUCCESS", "FAILED", "CANCELLED")


def _poll_until_terminal(client, task_id, timeout=5.0, interval=0.02):
    """Polls the detail endpoint until the task leaves PENDING/RUNNING.

    ``POST /segment`` answers 202 as soon as the task is queued: the worker
    thread may not have run yet, so a single immediate GET is racy (and turns
    flaky under CI load). The deadline keeps a broken worker from hanging the
    suite; the assertions below still check the terminal payload.
    """
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get(f"/v1/long_video/tasks/{task_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in _TERMINAL_STATUSES or time.monotonic() >= deadline:
            return body
        time.sleep(interval)


def _result() -> TaskResult:
    return TaskResult(
        video_relpath="videos/a.mp4",
        source_format="mp4",
        format_adapted=False,
        adapt_path="direct",
        video_duration_sec=10.0,
        fps=25.0,
        n_sample_frames=10,
        lambda_penalty=0.83,
        total_segments=1,
        processing_time_sec=1.5,
        cache_hit=False,
        segments=[SegmentInfo(0, 0.0, 10.0, 10, 1, ["kts_cache/frames_k/f000000.jpg"])],
        stats={"timing": {"total_s": 1.5}},
    )


class _CompletingRunner:
    """Immediately completes the task with a fixed result."""

    def run(self, store, task_id):
        if store.try_start(task_id):
            store.complete(task_id, _result())


class _BlockingRunner:
    """Occupies the gate until released (for the 429 test)."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def run(self, store, task_id):
        if store.try_start(task_id):
            self.entered.set()
            self.release.wait(timeout=5.0)


def _app(tmp_path, runner=None, max_tasks=2, probe=lambda: True):
    config = ServiceConfig(
        shared_root=str(tmp_path),
        embed_base_url="http://127.0.0.1:18080/v1",
        max_concurrent_tasks=max_tasks,
    )
    return create_app(config, runner=runner, embed_probe=probe)


class TestSegmentFlow:
    def test_submit_poll_success(self, tmp_path):
        with TestClient(_app(tmp_path, _CompletingRunner())) as client:
            resp = client.post("/v1/long_video/segment", json={"video_relpath": "videos/a.mp4"})
            assert resp.status_code == 202
            task_id = resp.json()["task_id"]
            assert task_id.startswith("lv_")

            body = _poll_until_terminal(client, task_id)
            assert body["status"] == "SUCCESS"
            assert body["result"]["total_segments"] == 1
            assert body["result"]["adapt_path"] == "direct"
            assert body["result"]["segments"][0]["frame_relpaths"] == ["kts_cache/frames_k/f000000.jpg"]
            assert body["progress"]["stage"] == "done"

    def test_submit_validation_error_400(self, tmp_path):
        with TestClient(_app(tmp_path, _CompletingRunner())) as client:
            resp = client.post("/v1/long_video/segment", json={"video_relpath": "../evil.mp4"})
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == "VIDEO_INVALID"

    def test_unknown_task_404(self, tmp_path):
        with TestClient(_app(tmp_path, _CompletingRunner())) as client:
            assert client.get("/v1/long_video/tasks/lv_unknown").status_code == 404
            assert client.delete("/v1/long_video/tasks/lv_unknown").status_code == 404

    def test_cancel(self, tmp_path):
        with TestClient(_app(tmp_path, _CompletingRunner())) as client:
            resp = client.post("/v1/long_video/segment", json={"video_relpath": "videos/a.mp4"})
            task_id = resp.json()["task_id"]
            first = client.delete(f"/v1/long_video/tasks/{task_id}")
            assert first.status_code == 200
            # completing runner already finished the task -> terminal -> cancelled False is also valid;
            # but if the worker has not run yet, cancelled is True. Accept either consistent outcome.
            assert first.json()["cancelled"] in (True, False)
            second = client.delete(f"/v1/long_video/tasks/{task_id}")
            assert second.status_code == 200
            assert second.json()["cancelled"] is False  # terminal now for sure

    def test_concurrency_gate_429(self, tmp_path):
        runner = _BlockingRunner()
        with TestClient(_app(tmp_path, runner, max_tasks=1)) as client:
            first = client.post("/v1/long_video/segment", json={"video_relpath": "videos/a.mp4"})
            assert first.status_code == 202
            assert runner.entered.wait(timeout=5.0)  # first task now RUNNING
            second = client.post("/v1/long_video/segment", json={"video_relpath": "videos/b.mp4"})
            assert second.status_code == 429
            assert second.headers.get("Retry-After") == "30"
            assert "并发" in second.json()["error"]["message"]
            runner.release.set()


class TestHealth:
    def test_health_ok(self, tmp_path):
        with TestClient(_app(tmp_path, _CompletingRunner(), probe=lambda: True)) as client:
            resp = client.get("/v1/long_video/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["checks"] == {"service": True, "shared_root": True, "embedding": True}

    def test_health_degraded_when_embed_down(self, tmp_path):
        with TestClient(_app(tmp_path, _CompletingRunner(), probe=lambda: False)) as client:
            resp = client.get("/v1/long_video/health")
            assert resp.status_code == 503
            assert resp.json()["status"] == "degraded"
            assert resp.json()["checks"]["embedding"] is False

    def test_health_degraded_when_root_missing(self, tmp_path):
        config = ServiceConfig(shared_root=str(tmp_path / "missing"), embed_base_url="http://127.0.0.1:18080/v1")
        with TestClient(create_app(config, runner=_CompletingRunner(), embed_probe=lambda: True)) as client:
            resp = client.get("/v1/long_video/health")
            assert resp.status_code == 503
            assert resp.json()["checks"]["shared_root"] is False
