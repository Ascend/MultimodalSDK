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
"""Unit tests for the KTS orchestration runner (fake segmenter, no _acc)."""

import os
import sys
import types
from dataclasses import dataclass
from typing import List

import numpy as np
import pytest

from service.long_video import segment_runner as sr
from service.long_video.config import ServiceConfig
from service.long_video.errors import ErrorCode
from service.long_video.format_adapter import AdaptPath, AdaptResult
from service.long_video.models import SegmentTaskRequest, TaskStatus
from service.long_video.task_store import TaskStore


@dataclass
class _FakeSeg:
    start_sec: float
    end_sec: float
    n_frames: int
    frame_indices: List[int]


class _FakeSegResult:
    def __init__(self, segments, stats, n_sample=10):
        self.segments = segments
        self.stats = stats
        self.n_sample_frames = n_sample
        self.video_duration_sec = 10.0
        self.fps = 25.0
        self.lambda_penalty = 0.83


class _FakeSegmenter:
    def __init__(self, seg_result, embeds, frame_paths):
        self._seg_result = seg_result
        self.embeds = embeds
        self.sample_frame_paths = frame_paths
        self.closed = False

    def segment(self):
        return self._seg_result

    def close(self):
        self.closed = True


def _embeds(n=10, static=True) -> np.ndarray:
    mat = np.zeros((n, 8), dtype=np.float32)
    mat[:, 0] = 1.0
    if not static:
        mat[n // 2 :, 0] = 0.0
        mat[n // 2 :, 1] = 1.0
    return mat


def _config(root) -> ServiceConfig:
    return ServiceConfig(
        shared_root=str(root),
        embed_base_url="http://127.0.0.1:18080/v1",
        cache_max_entries=5,
        watchdog_base_sec=900.0,
    )


def _make_video(root, relpath="videos/a.mp4") -> str:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 64)
    return str(path)


def _frame_paths(root, n=10) -> list:
    frame_dir = root / "kts_cache" / "frames_k"
    frame_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = frame_dir / f"f{i:06d}.jpg"
        p.write_bytes(b"\xff\xd8\xff")
        paths.append(str(p))
    return paths


def _run_task(root, request, seg_result, embeds=None, frame_paths=None):
    store = TaskStore()
    record = store.create(request)
    frames = frame_paths if frame_paths is not None else _frame_paths(root, seg_result.n_sample_frames)
    fake = _FakeSegmenter(seg_result, embeds if embeds is not None else _embeds(seg_result.n_sample_frames), frames)
    captured = {}

    def factory(video_path, config, req, progress_callback):
        captured["video_path"] = video_path
        captured["req"] = req
        captured["progress_callback"] = progress_callback
        return fake

    runner = sr.SegmentRunner(_config(root), segmenter_factory=factory)
    runner.run(store, record.task_id)
    return store.get(record.task_id), fake, captured


class TestHappyPath:
    def test_mp4_direct_success(self, tmp_path):
        _make_video(tmp_path)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})
        seg_result = _FakeSegResult(
            [_FakeSeg(0.0, 6.0, 6, [0, 1, 2, 3, 4, 5]), _FakeSeg(6.0, 10.0, 4, [6, 7, 8, 9])],
            {"timing": {"decode_s": 1.0, "embed_s": 2.0, "total_s": 3.0}},
        )
        record, fake, captured = _run_task(tmp_path, request, seg_result)

        assert record.status is TaskStatus.SUCCESS
        result = record.result
        assert result.adapt_path == "direct" and result.source_format == "mp4"
        assert result.format_adapted is False
        assert result.cache_hit is False  # decode_s present in timing
        assert result.total_segments == 2
        assert result.lambda_penalty == pytest.approx(0.83)
        for seg in result.segments:
            assert seg.n_selected_frames >= 1
            for rp in seg.frame_relpaths:
                assert rp.startswith("kts_cache/frames_k/") and "\\" not in rp
        # static embeddings -> content-adaptive collapses to 1 frame per segment
        assert [s.n_selected_frames for s in result.segments] == [1, 1]
        assert fake.closed  # resources released
        assert captured["video_path"].endswith("a.mp4")

    def test_cache_hit_detected(self, tmp_path):
        _make_video(tmp_path)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})
        seg_result = _FakeSegResult([_FakeSeg(0.0, 10.0, 10, list(range(10)))], {"timing": {"total_s": 0.5}})
        record, _, _ = _run_task(tmp_path, request, seg_result)
        assert record.status is TaskStatus.SUCCESS and record.result.cache_hit is True

    def test_fixed_seg_frames_override(self, tmp_path):
        _make_video(tmp_path)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4", "seg_frames": 3})
        seg_result = _FakeSegResult([_FakeSeg(0.0, 10.0, 10, list(range(10)))], {"timing": {"decode_s": 1.0}})
        record, _, _ = _run_task(tmp_path, request, seg_result)
        assert record.status is TaskStatus.SUCCESS
        assert [s.n_selected_frames for s in record.result.segments] == [3]

    def test_adaptive_selection_with_theme_switch(self, tmp_path):
        _make_video(tmp_path)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})
        seg_result = _FakeSegResult([_FakeSeg(0.0, 10.0, 10, list(range(10)))], {"timing": {"decode_s": 1.0}})
        record, _, _ = _run_task(tmp_path, request, seg_result, embeds=_embeds(10, static=False))
        assert [s.n_selected_frames for s in record.result.segments] == [2]  # first + theme switch


class TestFailures:
    def test_traversal_rejected(self, tmp_path):
        request = SegmentTaskRequest(video_relpath="../evil.mp4")  # bypass wire validation on purpose
        seg_result = _FakeSegResult([], {"timing": {}})
        record, _, _ = _run_task(tmp_path, request, seg_result)
        assert record.status is TaskStatus.FAILED
        assert record.error["code"] == ErrorCode.VIDEO_INVALID.value

    def test_missing_video(self, tmp_path):
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/nope.mp4"})
        seg_result = _FakeSegResult([], {"timing": {}})
        record, _, _ = _run_task(tmp_path, request, seg_result)
        assert record.status is TaskStatus.FAILED
        assert record.error["code"] == ErrorCode.VIDEO_INVALID.value
        assert "不存在" in record.error["message"]

    def test_factory_exception_maps_internal(self, tmp_path):
        _make_video(tmp_path)
        store = TaskStore()
        record = store.create(SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"}))

        def factory(_p, _c, _r, _cb):
            raise RuntimeError("boom")

        sr.SegmentRunner(_config(tmp_path), segmenter_factory=factory).run(store, record.task_id)
        assert store.get(record.task_id).status is TaskStatus.FAILED
        assert store.get(record.task_id).error["code"] == ErrorCode.INTERNAL.value

    def test_watchdog_timeout(self, tmp_path):
        _make_video(tmp_path)
        ticks = iter([0.0, 0.0, 5000.0, 5000.0, 5000.0, 5000.0, 5000.0])

        def clock():
            return next(ticks, 5000.0)

        store = TaskStore()
        record = store.create(SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"}))
        seg_result = _FakeSegResult([_FakeSeg(0.0, 10.0, 10, list(range(10)))], {"timing": {}})
        fake = _FakeSegmenter(seg_result, _embeds(10), _frame_paths(tmp_path, 10))
        runner = sr.SegmentRunner(_config(tmp_path), segmenter_factory=lambda *a: fake, time_fn=clock)
        runner.run(store, record.task_id)
        final = store.get(record.task_id)
        assert final.status is TaskStatus.FAILED
        assert final.error["code"] == ErrorCode.TIMEOUT.value


class TestNonMp4Adaptation:
    def test_adapt_invoked_and_workspace_cleaned(self, tmp_path, monkeypatch):
        src = _make_video(tmp_path, "videos/a.mkv")
        mp4 = _make_video(tmp_path, "videos/a.remux.mp4")
        calls = {}

        def fake_adapt(source, work_dir, transcode_enabled, ffmpeg_bin, ffprobe_bin, video_info_fn, decode_probe_fn):
            calls["source"] = source
            calls["work_dir"] = work_dir
            return AdaptResult(
                path=mp4, adapt_path=AdaptPath.REMUX, source_format=".mkv", format_adapted=True, probe=None
            )

        monkeypatch.setattr(sr, "adapt_video", fake_adapt)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mkv"})
        seg_result = _FakeSegResult([_FakeSeg(0.0, 10.0, 10, list(range(10)))], {"timing": {"decode_s": 1.0}})
        record, _, captured = _run_task(tmp_path, request, seg_result)

        assert record.status is TaskStatus.SUCCESS
        assert calls["source"] == src
        assert captured["video_path"] == mp4  # KTS ran on the adapted product
        assert not os.path.exists(calls["work_dir"])  # scratch space cleaned in finally


class TestResourceRelease:
    """The backend built per task must be released with the segmenter."""

    @staticmethod
    def _install_fake_mm(monkeypatch, closed):
        class _FakeBackend:
            backend_id = "openai:fake"

            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def close(self):
                closed["backend"] += 1

        class _FakeKtsSegmenter:
            def __init__(self, video_path, **kwargs):
                self.video_path = video_path
                self.kwargs = kwargs
                self.embeds = None
                self.sample_frame_paths = []

            def close(self):
                closed["segmenter"] += 1

        fake_mm = types.SimpleNamespace(KtsSegmenter=_FakeKtsSegmenter, OpenAIEmbeddingBackend=_FakeBackend)
        monkeypatch.setitem(sys.modules, "mm", fake_mm)
        return _FakeKtsSegmenter, _FakeBackend

    def test_owned_backend_closed_with_segmenter(self, tmp_path, monkeypatch):
        # KtsSegmenter never closes an injected backend, so the runner's default
        # factory must hand ownership back or one HTTP client leaks per task.
        closed = {"backend": 0, "segmenter": 0}
        _, backend_cls = self._install_fake_mm(monkeypatch, closed)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})

        owned = sr._default_segmenter_factory("v.mp4", _config(tmp_path), request, lambda done, total: None)
        assert isinstance(owned._backend, backend_cls)
        owned.close()
        assert closed == {"backend": 1, "segmenter": 1}

    def test_default_factory_forces_keep_frames(self, tmp_path, monkeypatch):
        # The result carries frame paths, so keep_frames=False cannot be honored:
        # honoring it would empty sample_frame_paths after a successful segment().
        closed = {"backend": 0, "segmenter": 0}
        self._install_fake_mm(monkeypatch, closed)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4", "keep_frames": False})

        owned = sr._default_segmenter_factory("v.mp4", _config(tmp_path), request, lambda done, total: None)
        assert owned.kwargs["keep_frames"] is True
        assert owned.kwargs["embed_backend"] is owned._backend
        assert owned.kwargs["cache_dir"] == _config(tmp_path).cache_root


class TestSecurityBaseline:
    def test_symlink_escaping_shared_root_rejected(self, tmp_path):
        # realpath containment (not islink) is what keeps the target inside root.
        outside = tmp_path.parent / "outside.mp4"
        outside.write_bytes(b"\x00" * 64)
        link = tmp_path / "videos" / "esc.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not supported on this platform")

        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/esc.mp4"})
        record, _, _ = _run_task(tmp_path, request, _FakeSegResult([], {"timing": {}}))
        assert record.status is TaskStatus.FAILED
        assert record.error["code"] == ErrorCode.VIDEO_INVALID.value
        assert "越出共享根" in record.error["message"]

    def test_missing_frame_files_report_frame_error(self, tmp_path):
        # A cache hit whose JPEGs were cleaned must not degrade into the
        # misleading "选帧索引越界：0 >= 0" internal error.
        _make_video(tmp_path)
        request = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})
        seg_result = _FakeSegResult([_FakeSeg(0.0, 10.0, 10, list(range(10)))], {"timing": {"decode_s": 1.0}})
        record, fake, _ = _run_task(tmp_path, request, seg_result, frame_paths=[])

        assert record.status is TaskStatus.FAILED
        assert record.error["code"] == ErrorCode.INTERNAL.value
        assert "代表帧" in record.error["message"] and "越界" not in record.error["message"]
        assert fake.closed  # resources are still released on the failure path
