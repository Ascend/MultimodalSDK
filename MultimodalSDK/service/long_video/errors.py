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
"""Unified error taxonomy for the long-video service (RFC §5.2).

Every failure inside the service is expressed as :class:`LongVideoError`
carrying a machine-readable :class:`ErrorCode`, the pipeline ``stage`` where
it happened and a human-readable ``message``. The API layer maps the error
code to an HTTP status (400/404/502/504) and serializes the error payload;
the task store persists the same payload on FAILED tasks so callers can map
it to their own status semantics (RAG side: 400/502/504).
"""

from enum import Enum
from typing import Optional


class ErrorCode(str, Enum):
    """Machine-readable error codes serialized into task/error payloads."""

    VIDEO_INVALID = "VIDEO_INVALID"  # bad request input (params, path, traversal, security baseline)
    FORMAT_UNSUPPORTED = "FORMAT_UNSUPPORTED"  # container/codec not adaptable (RFC §4.5 F1~F5)
    EMBED_UNAVAILABLE = "EMBED_UNAVAILABLE"  # embedding service unreachable / unhealthy
    OOM = "OOM"  # memory pressure detected (reserved; watchdog/guard hooks)
    TIMEOUT = "TIMEOUT"  # cooperative watchdog fired (task exceeded its time budget)
    INTERNAL = "INTERNAL"  # anything else (bug/unexpected)


class LongVideoError(Exception):
    """Service-internal error with code + stage + message (RFC §5.2 error payload)."""

    def __init__(self, code: ErrorCode, stage: str, message: str):
        if not isinstance(code, ErrorCode):
            raise TypeError("code must be an ErrorCode")
        if not isinstance(stage, str) or not stage:
            raise ValueError("stage must be a non-empty string")
        if not isinstance(message, str) or not message:
            raise ValueError("message must be a non-empty string")
        super().__init__(f"[{code.value}][{stage}] {message}")
        self.code = code
        self.stage = stage
        self.message = message

    def to_payload(self) -> dict:
        """Serializes to the RFC §5.2 structured error shape."""
        return {"code": self.code.value, "stage": self.stage, "message": self.message}


def wrap_unexpected(stage: str, exc: Exception) -> LongVideoError:
    """Wraps an arbitrary exception as INTERNAL, preserving the stage context."""
    if isinstance(exc, LongVideoError):
        return exc
    return LongVideoError(ErrorCode.INTERNAL, stage, f"{type(exc).__name__}: {exc}")


def classify_os_error(stage: str, exc: OSError, path: Optional[str] = None) -> LongVideoError:
    """Maps common OS errors on video/workspace files to VIDEO_INVALID."""
    suffix = f": {path}" if path else ""
    return LongVideoError(ErrorCode.VIDEO_INVALID, stage, f"{type(exc).__name__}: {exc}{suffix}")
