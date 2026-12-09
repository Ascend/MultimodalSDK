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
"""FastAPI application factory for the long-video service (RFC §5.1~§5.3).

Thin HTTP layer: it only translates between wire payloads and the task
store / runner. Error-code → HTTP-status mapping (RFC §5.2):

- VIDEO_INVALID / FORMAT_UNSUPPORTED -> 400
- EMBED_UNAVAILABLE                  -> 502
- TIMEOUT                            -> 504
- OOM / INTERNAL                     -> 500
- concurrency gate full              -> 429 (+ Retry-After)
"""

import logging
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

from .config import ServiceConfig
from .errors import ErrorCode, LongVideoError
from .models import SegmentTaskRequest
from .segment_runner import SegmentRunner
from .task_store import TaskStore

_STATUS_BY_CODE = {
    ErrorCode.VIDEO_INVALID: 400,
    ErrorCode.FORMAT_UNSUPPORTED: 400,
    ErrorCode.EMBED_UNAVAILABLE: 502,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.OOM: 500,
    ErrorCode.INTERNAL: 500,
}

_RETRY_AFTER_SEC = "30"

_LOGGER = logging.getLogger("service.long_video")


def _shared_root_ok(config: ServiceConfig) -> bool:
    """Write-read loopback probe of the shared root (RFC §5.4 health check)."""
    probe_path = None
    try:
        root = os.path.realpath(config.shared_root)
        if not os.path.isdir(root):
            return False
        with tempfile.NamedTemporaryFile(mode="w", dir=root, prefix=".lv_probe_", delete=False) as probe:
            probe.write("ok")
            probe_path = probe.name
        with open(probe_path, "r", encoding="utf-8") as fh:
            return fh.read() == "ok"
    except OSError:
        return False
    finally:
        if probe_path:
            try:
                os.remove(probe_path)
            except OSError:
                pass


def _default_embed_probe(config: ServiceConfig) -> bool:
    """Probes the embedding service via OpenAI-compatible /v1/models."""
    try:
        import httpx
    except ImportError as exc:
        # A missing dependency is a deployment error, not a transient outage:
        # without this line /health stays "degraded" with no clue why.
        _LOGGER.warning("embedding 健康探测不可用：未安装 httpx（%s），/health 将持续 degraded", exc)
        return False
    try:
        headers = {}
        if config.embed_api_key:
            headers["Authorization"] = f"Bearer {config.embed_api_key}"
        resp = httpx.get(f"{config.embed_base_url}/models", headers=headers, timeout=5.0)
        return resp.status_code == 200
    except Exception as exc:  # noqa: BLE001  any failure means unreachable
        # Probes are frequent (liveness): keep transient failures out of warning.
        _LOGGER.debug("embedding 健康探测失败：%s", exc)
        return False


def create_app(
    config: ServiceConfig,
    task_store: Optional[TaskStore] = None,
    runner: Optional[SegmentRunner] = None,
    embed_probe: Optional[Callable[[], bool]] = None,
) -> FastAPI:
    """Builds the FastAPI application.

    Args:
        config: validated service configuration.
        task_store: injectable task registry (default: fresh TaskStore).
        runner: injectable segment runner (default: real SegmentRunner).
        embed_probe: injectable embedding health probe (default: /v1/models).
    """
    store = task_store or TaskStore(ttl_sec=config.task_ttl_sec)
    segment_runner = runner or SegmentRunner(config)
    probe = embed_probe or (lambda: _default_embed_probe(config))
    executor = ThreadPoolExecutor(max_workers=config.max_concurrent_tasks, thread_name_prefix="lv-segment")

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="LV-Service (long video understanding)", version="0.1.0", lifespan=_lifespan)

    @app.exception_handler(LongVideoError)
    def _long_video_error_handler(_request, exc: LongVideoError):  # noqa: ANN001  FastAPI handler signature
        status = _STATUS_BY_CODE.get(exc.code, 500)
        return JSONResponse(status_code=status, content={"error": exc.to_payload()})

    @app.post("/v1/long_video/segment", status_code=202)
    def submit_segment_task(payload: dict = Body(...)):
        store.reap_expired()
        request = SegmentTaskRequest.from_dict(payload)  # VIDEO_INVALID -> 400 via handler
        if store.running_count() + store.pending_count() >= config.max_concurrent_tasks:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "CONCURRENCY_LIMIT",
                        "stage": "gate",
                        "message": f"并发任务数已达上限（{config.max_concurrent_tasks}），请稍后重试",
                    }
                },
                headers={"Retry-After": _RETRY_AFTER_SEC},
            )
        record = store.create(request)
        executor.submit(segment_runner.run, store, record.task_id)
        return record.to_created_payload()

    def _task_not_found(task_id: str) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "TASK_NOT_FOUND", "stage": "query", "message": f"任务不存在：{task_id}"}},
        )

    @app.get("/v1/long_video/tasks/{task_id}")
    def get_task(task_id: str):
        record = store.get(task_id)
        if record is None:
            return _task_not_found(task_id)
        return record.to_detail_payload()

    @app.delete("/v1/long_video/tasks/{task_id}")
    def cancel_task(task_id: str):
        record = store.get(task_id)
        if record is None:
            return _task_not_found(task_id)
        cancelled = store.cancel(task_id)
        shutil.rmtree(os.path.join(config.workspace_root, task_id), ignore_errors=True)
        return {
            "task_id": task_id,
            "cancelled": cancelled,
            "status": record.status.value,
            "message": "已取消" if cancelled else "任务已处于终态，无需取消",
        }

    @app.get("/v1/long_video/health")
    def health():
        checks = {
            "service": True,
            "shared_root": _shared_root_ok(config),
            "embedding": bool(probe()),
        }
        ok = all(checks.values())
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ok" if ok else "degraded", "checks": checks},
        )

    return app
