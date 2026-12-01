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
"""Unit tests for wire models and service configuration (RFC §5.2/§5.4)."""

import os

import pytest

from service.long_video.config import ServiceConfig
from service.long_video.errors import ErrorCode, LongVideoError
from service.long_video.models import SegmentTaskRequest


class TestSegmentTaskRequest:
    def test_defaults(self):
        req = SegmentTaskRequest.from_dict({"video_relpath": "videos/a.mp4"})
        assert req.target_segment_duration == 25.0
        assert req.min_segment_duration == 10.0
        assert req.boundary_align_window == 3
        assert req.dedup_diff_threshold == 0.05
        assert req.max_frames_per_segment == 8
        assert req.seg_frames is None
        assert req.transcode_enabled is False
        assert req.use_cache and req.keep_frames

    def test_full_custom(self):
        req = SegmentTaskRequest.from_dict(
            {
                "video_relpath": "a/b/c.mkv",
                "target_segment_duration": 60.0,
                "min_segment_duration": 5.0,
                "boundary_align_window": 0,
                "dedup_diff_threshold": 0.1,
                "max_frames_per_segment": 12,
                "seg_frames": 4,
                "transcode_enabled": True,
                "sample_interval_sec": 2.0,
                "jpeg_quality": 90,
                "use_cache": False,
                "keep_frames": False,
            }
        )
        assert req.target_segment_duration == 60.0 and req.seg_frames == 4
        assert req.transcode_enabled and not req.use_cache

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"video_relpath": ""},
            {"video_relpath": 123},
            {"video_relpath": "a\x00b.mp4"},
            {"video_relpath": "/abs/a.mp4"},
            {"video_relpath": "C:/a.mp4"},
            {"video_relpath": "../a.mp4"},
            {"video_relpath": "a/../b.mp4"},
            {"video_relpath": "a.rmvb"},
            {"video_relpath": "a.txt"},
            {"video_relpath": "a.mp4", "target_segment_duration": "x"},
            {"video_relpath": "a.mp4", "target_segment_duration": True},
            {"video_relpath": "a.mp4", "min_segment_duration": 100.0},  # > target
            {"video_relpath": "a.mp4", "boundary_align_window": 11},
            {"video_relpath": "a.mp4", "dedup_diff_threshold": 1.0},
            {"video_relpath": "a.mp4", "max_frames_per_segment": 25},
            {"video_relpath": "a.mp4", "seg_frames": 0},
            {"video_relpath": "a.mp4", "jpeg_quality": 49},
            {"video_relpath": "a.mp4", "use_cache": "yes"},
        ],
    )
    def test_invalid_payloads(self, payload):
        with pytest.raises(LongVideoError) as err:
            SegmentTaskRequest.from_dict(payload)
        assert err.value.code is ErrorCode.VIDEO_INVALID

    def test_body_not_dict(self):
        with pytest.raises(LongVideoError):
            SegmentTaskRequest.from_dict(["not", "a", "dict"])

    def test_min_segment_default_clamped_to_target(self):
        req = SegmentTaskRequest.from_dict({"video_relpath": "a.mp4", "target_segment_duration": 5.0})
        assert req.min_segment_duration == 5.0


def _config(root: str, **kw) -> ServiceConfig:
    return ServiceConfig(shared_root=root, embed_base_url="http://127.0.0.1:18080/v1", **kw)


class TestServiceConfig:
    def test_validate_ok(self, tmp_path):
        _config(str(tmp_path)).validate()  # write-read loopback passes

    def test_validate_missing_root(self):
        with pytest.raises(ValueError, match="未配置"):
            _config("").validate()

    def test_validate_root_not_dir(self, tmp_path):
        with pytest.raises(ValueError, match="不存在或不是目录"):
            _config(str(tmp_path / "nope")).validate()

    def test_validate_bad_embed_url(self, tmp_path):
        with pytest.raises(ValueError, match="v1"):
            ServiceConfig(shared_root=str(tmp_path), embed_base_url="http://x:8080").validate()

    def test_resolve_relpath_ok(self, tmp_path):
        cfg = _config(str(tmp_path))
        resolved = cfg.resolve_relpath("videos/a.mp4")
        assert os.path.commonpath([os.path.realpath(str(tmp_path)), resolved]) == os.path.realpath(str(tmp_path))

    def test_resolve_relpath_escape(self, tmp_path):
        cfg = _config(str(tmp_path))
        with pytest.raises(ValueError, match="越出共享根"):
            cfg.resolve_relpath("../outside.mp4")

    def test_workspace_and_cache_roots(self, tmp_path):
        cfg = _config(str(tmp_path))
        assert cfg.workspace_root.endswith(".lv_workspace")
        assert cfg.cache_root.endswith("kts_cache")

    def test_api_key_not_in_repr(self, tmp_path):
        cfg = _config(str(tmp_path), embed_api_key="unit-test-placeholder")
        assert "unit-test-placeholder" not in repr(cfg)
        assert cfg.embed_api_key == "unit-test-placeholder"
