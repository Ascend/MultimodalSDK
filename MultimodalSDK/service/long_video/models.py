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
"""Wire and domain models for the long-video service (RFC §5.1~§5.2).

The request model deliberately validates *wire-level* concerns only (types,
ranges, basic path hygiene); the runner re-checks path containment against
the configured shared root with ``realpath`` before touching the filesystem.
Time fields are plain float seconds everywhere (RFC §5.2 rule 1: never the
``"16.64s"`` string form).
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .errors import ErrorCode, LongVideoError


class TaskStatus(str, Enum):
    """Task lifecycle states (RFC §5.2)."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def is_terminal(self) -> bool:
        return self in (TaskStatus.SUCCESS, TaskStatus.FAILED, TaskStatus.CANCELLED)


class Stage(str, Enum):
    """Pipeline stages surfaced in progress reporting (RFC §5.2)."""

    FORMAT_ADAPT = "format_adapt"
    DECODE = "decode"
    EMBEDDING = "embedding"
    LAMBDA = "lambda"
    DP = "dp"
    SELECT_FRAMES = "select_frames"
    DONE = "done"


_SUPPORTED_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm")


@dataclass(frozen=True)
class SegmentTaskRequest:
    """Validated POST /v1/long_video/segment request (RFC §5.2)."""

    video_relpath: str
    target_segment_duration: float = 25.0
    min_segment_duration: float = 10.0
    boundary_align_window: int = 3
    dedup_diff_threshold: float = 0.05
    max_frames_per_segment: int = 8
    seg_frames: Optional[int] = None
    transcode_enabled: bool = False
    sample_interval_sec: float = 1.0
    jpeg_quality: int = 80
    use_cache: bool = True
    keep_frames: bool = True

    @staticmethod
    def _fail(field_name: str, reason: str) -> LongVideoError:
        return LongVideoError(ErrorCode.VIDEO_INVALID, "request", f"field '{field_name}': {reason}")

    @classmethod
    def from_dict(cls, payload: dict) -> "SegmentTaskRequest":
        """Parses and validates a raw JSON payload; raises LongVideoError(VIDEO_INVALID)."""
        if not isinstance(payload, dict):
            raise cls._fail("body", "JSON object expected")

        relpath = payload.get("video_relpath")
        if not isinstance(relpath, str) or not relpath:
            raise cls._fail("video_relpath", "non-empty string required")
        if "\x00" in relpath:
            raise cls._fail("video_relpath", "must not contain null characters")
        if relpath.startswith(("/", "\\")) or (len(relpath) > 1 and relpath[1] == ":"):
            raise cls._fail("video_relpath", "must be a relative path (no leading slash / drive letter)")
        parts = [p for p in relpath.replace("\\", "/").split("/") if p not in ("", ".")]
        if any(p == ".." for p in parts):
            raise cls._fail("video_relpath", "must not contain '..' segments")
        if not relpath.lower().endswith(_SUPPORTED_EXTS):
            raise cls._fail("video_relpath", f"unsupported video extension; supported: {', '.join(_SUPPORTED_EXTS)}")

        def _num(name, default, lo, hi, integer=False, allow_none=False):
            raw = payload.get(name, default)
            if raw is None and allow_none:
                return None
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise cls._fail(name, "number expected")
            if integer and not float(raw).is_integer():
                raise cls._fail(name, "integer expected")
            val = int(raw) if integer else float(raw)
            if not (lo <= val <= hi):
                raise cls._fail(name, f"must be in [{lo}, {hi}]")
            return val

        def _bool(name, default):
            raw = payload.get(name, default)
            if not isinstance(raw, bool):
                raise cls._fail(name, "boolean expected")
            return raw

        target = _num("target_segment_duration", 25.0, 1e-6, 86400.0)
        # Default floor must not exceed target, otherwise a valid omission of
        # min_segment_duration (e.g. target_segment_duration=5.0) is rejected.
        min_seg = _num("min_segment_duration", min(10.0, target), 0.0, target)
        window = _num("boundary_align_window", 3, 0, 10, integer=True)
        threshold = _num("dedup_diff_threshold", 0.05, 0.0, 0.999999)
        max_frames = _num("max_frames_per_segment", 8, 1, 24, integer=True)
        seg_frames = _num("seg_frames", None, 1, 24, integer=True, allow_none=True)
        interval = _num("sample_interval_sec", 1.0, 1e-6, 3600.0)
        quality = _num("jpeg_quality", 80, 50, 100, integer=True)

        return cls(
            video_relpath=relpath,
            target_segment_duration=target,
            min_segment_duration=min_seg,
            boundary_align_window=window,
            dedup_diff_threshold=threshold,
            max_frames_per_segment=max_frames,
            seg_frames=seg_frames,
            transcode_enabled=_bool("transcode_enabled", False),
            sample_interval_sec=interval,
            jpeg_quality=quality,
            use_cache=_bool("use_cache", True),
            keep_frames=_bool("keep_frames", True),
        )


@dataclass
class ProgressInfo:
    """Live progress snapshot (RFC §5.2 progress object)."""

    stage: Stage = Stage.FORMAT_ADAPT
    done_frames: int = 0
    total_frames: int = 0
    elapsed_sec: float = 0.0

    def to_payload(self) -> dict:
        return {
            "stage": self.stage.value,
            "done_frames": self.done_frames,
            "total_frames": self.total_frames,
            "elapsed_sec": round(self.elapsed_sec, 2),
        }


@dataclass(frozen=True)
class SegmentInfo:
    """One output segment with selected representative frames (relative paths)."""

    segment_index: int
    start_time: float
    end_time: float
    n_frames: int
    n_selected_frames: int
    frame_relpaths: List[str]

    def to_payload(self) -> dict:
        return {
            "segment_index": self.segment_index,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "n_frames": self.n_frames,
            "n_selected_frames": self.n_selected_frames,
            "frame_relpaths": list(self.frame_relpaths),
        }


@dataclass(frozen=True)
class TaskResult:
    """SUCCESS result payload (RFC §5.2 result object)."""

    video_relpath: str
    source_format: str
    format_adapted: bool
    adapt_path: str
    video_duration_sec: float
    fps: float
    n_sample_frames: int
    lambda_penalty: float
    total_segments: int
    processing_time_sec: float
    cache_hit: bool
    segments: List[SegmentInfo]
    stats: Dict[str, object] = field(default_factory=dict)

    def to_payload(self) -> dict:
        return {
            "video_relpath": self.video_relpath,
            "source_format": self.source_format,
            "format_adapted": self.format_adapted,
            "adapt_path": self.adapt_path,
            "video_duration_sec": self.video_duration_sec,
            "fps": self.fps,
            "n_sample_frames": self.n_sample_frames,
            "lambda_penalty": self.lambda_penalty,
            "total_segments": self.total_segments,
            "processing_time_sec": self.processing_time_sec,
            "cache_hit": self.cache_hit,
            "segments": [s.to_payload() for s in self.segments],
            "stats": dict(self.stats),
        }


@dataclass
class TaskRecord:
    """Full task state held by the task store."""

    task_id: str
    request: SegmentTaskRequest
    status: TaskStatus = TaskStatus.PENDING
    progress: ProgressInfo = field(default_factory=ProgressInfo)
    result: Optional[TaskResult] = None
    error: Optional[Dict[str, str]] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_created_payload(self) -> dict:
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.created_at)),
        }

    def to_detail_payload(self) -> dict:
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "progress": self.progress.to_payload(),
            "result": self.result.to_payload() if self.result else None,
            "error": self.error,
        }
