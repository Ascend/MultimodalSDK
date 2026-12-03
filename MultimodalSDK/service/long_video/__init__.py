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
"""Long-video understanding service (LV-Service, RFC v0.9 §4~§5).

HTTP wrapper around ``mm.KtsSegmenter`` exposing semantic segmentation and
representative-frame selection as an asynchronous task API. Package layout
(single-responsibility modules):

- ``config``: environment-driven service configuration + deployment gate
- ``errors``: unified error taxonomy (codes -> HTTP/task status mapping)
- ``models``: wire & domain models (request/progress/result/task record)
- ``task_store``: thread-safe task registry (lifecycle state machine + TTL)
- ``frame_selector``: content-adaptive representative-frame selection
- ``format_adapter``: ffprobe/remux/transcode pipeline with product validation
- ``segment_runner``: KTS orchestration (permission fix, adaptation, segment,
  select, result assembly, watchdog, cache LRU)
- ``app``: FastAPI application factory (thin HTTP layer)
- ``main``: uvicorn entry point
"""

from .config import ServiceConfig
from .errors import ErrorCode, LongVideoError
from .format_adapter import AdaptPath, AdaptResult, ProbeInfo, adapt_video
from .frame_selector import select_frames_content_adaptive, select_frames_fixed
from .models import (
    ProgressInfo,
    SegmentInfo,
    SegmentTaskRequest,
    Stage,
    TaskRecord,
    TaskResult,
    TaskStatus,
)
from .task_store import TaskStore

__all__ = [
    "ServiceConfig",
    "ErrorCode",
    "LongVideoError",
    "AdaptPath",
    "AdaptResult",
    "ProbeInfo",
    "adapt_video",
    "select_frames_content_adaptive",
    "select_frames_fixed",
    "ProgressInfo",
    "SegmentInfo",
    "SegmentTaskRequest",
    "Stage",
    "TaskRecord",
    "TaskResult",
    "TaskStatus",
    "TaskStore",
]
