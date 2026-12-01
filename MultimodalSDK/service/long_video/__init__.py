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
"""Long-video understanding service (LV-Service).

HTTP wrapper around ``mm.KtsSegmenter`` exposing semantic segmentation and
representative-frame selection as an asynchronous task API. This package
re-exports the foundational building blocks:

- ``config``: environment-driven service configuration + deployment gate
- ``errors``: unified error taxonomy (codes -> HTTP/task status mapping)
- ``models``: wire & domain models (request/progress/result/task record)
- ``task_store``: thread-safe task registry (lifecycle state machine + TTL)
"""

from .config import ServiceConfig
from .errors import ErrorCode, LongVideoError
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
    "ProgressInfo",
    "SegmentInfo",
    "SegmentTaskRequest",
    "Stage",
    "TaskRecord",
    "TaskResult",
    "TaskStatus",
    "TaskStore",
]
