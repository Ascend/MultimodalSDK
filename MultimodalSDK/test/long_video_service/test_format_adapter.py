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
"""Unit tests for the container/codec adaptation pipeline (RFC §4.5)."""

import json

import pytest

from service.long_video import format_adapter as fa
from service.long_video.errors import ErrorCode, LongVideoError


def _probe_json(codec="h264", duration="100.0", rate="25/1"):
    return json.dumps(
        {
            "streams": [{"codec_type": "video", "codec_name": codec, "avg_frame_rate": rate}],
            "format": {"duration": duration},
        }
    ).encode()


class _FakeProc:
    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class TestProbeVideo:
    def test_parses_json(self, monkeypatch):
        monkeypatch.setattr(
            fa.subprocess, "run", lambda *a, **k: _FakeProc(0, _probe_json("hevc", "60.5", "30000/1001"))
        )
        info = fa.probe_video("x.mkv")
        assert info.video_codec == "hevc"
        assert info.duration_sec == pytest.approx(60.5)
        assert info.fps == pytest.approx(30000 / 1001, rel=1e-6)
        assert info.has_video_stream

    def test_failure_returns_zero_info(self, monkeypatch):
        monkeypatch.setattr(fa.subprocess, "run", lambda *a, **k: _FakeProc(1, b""))
        info = fa.probe_video("x.mkv")
        assert not info.has_video_stream and info.duration_sec == 0.0 and info.fps == 0.0

    def test_malformed_json_returns_zero_info(self, monkeypatch):
        monkeypatch.setattr(fa.subprocess, "run", lambda *a, **k: _FakeProc(0, b"not-json"))
        assert not fa.probe_video("x.mkv").has_video_stream


class TestDecideAdaptation:
    def test_mp4_is_direct(self):
        assert fa.decide_adaptation("a.mp4", fa.ProbeInfo("h264", 100.0, 25.0), False) is fa.AdaptPath.DIRECT

    def test_remuxable_codec(self):
        assert fa.decide_adaptation("a.mkv", fa.ProbeInfo("h264", 100.0, 25.0), False) is fa.AdaptPath.REMUX
        assert fa.decide_adaptation("a.avi", fa.ProbeInfo("mpeg4", 100.0, 25.0), False) is fa.AdaptPath.REMUX

    def test_f1_codec_incompatible_without_transcode(self):
        with pytest.raises(LongVideoError) as err:
            fa.decide_adaptation("a.wmv", fa.ProbeInfo("wmv3", 100.0, 25.0), False)
        assert err.value.code is ErrorCode.FORMAT_UNSUPPORTED
        assert "F1" in err.value.message

    def test_incompatible_codec_with_transcode_goes_reencode(self):
        assert fa.decide_adaptation("a.wmv", fa.ProbeInfo("wmv3", 100.0, 25.0), True) is fa.AdaptPath.REENCODE

    def test_f2_no_video_stream(self):
        with pytest.raises(LongVideoError) as err:
            fa.decide_adaptation("a.mkv", fa.ProbeInfo("", 100.0, 0.0), False)
        assert "F2" in err.value.message

    def test_f3_unreadable_duration(self):
        with pytest.raises(LongVideoError) as err:
            fa.decide_adaptation("a.flv", fa.ProbeInfo("h264", 0.0, 25.0), False)
        assert "F3" in err.value.message


class TestValidateProduct:
    def _ok_probe(self, *_a, **k):
        return fa.ProbeInfo("h264", 100.0, 25.0)

    def test_ok(self, monkeypatch):
        monkeypatch.setattr(fa, "probe_video", self._ok_probe)
        fa.validate_product("p.mp4", 100.0, video_info_fn=lambda p: {"fps": 25.0, "duration_sec": 100.0})

    def test_f2_duration_mismatch(self, monkeypatch):
        monkeypatch.setattr(fa, "probe_video", lambda *a, **k: fa.ProbeInfo("h264", 95.0, 25.0))
        with pytest.raises(LongVideoError) as err:
            fa.validate_product("p.mp4", 100.0)
        assert "F2" in err.value.message

    def test_f5_unreadable_fps(self, monkeypatch):
        monkeypatch.setattr(fa, "probe_video", lambda *a, **k: fa.ProbeInfo("h264", 100.0, 0.0))
        with pytest.raises(LongVideoError) as err:
            fa.validate_product("p.mp4", 100.0)
        assert "F5" in err.value.message

    def test_f2_sdk_info_failure(self, monkeypatch):
        monkeypatch.setattr(fa, "probe_video", self._ok_probe)

        def _boom(_p):
            raise RuntimeError("sdk broken")

        with pytest.raises(LongVideoError) as err:
            fa.validate_product("p.mp4", 100.0, video_info_fn=_boom)
        assert "F2" in err.value.message

    def test_f2_decode_probe_failure(self, monkeypatch):
        monkeypatch.setattr(fa, "probe_video", self._ok_probe)
        with pytest.raises(LongVideoError) as err:
            fa.validate_product("p.mp4", 100.0, decode_probe_fn=lambda p: False)
        assert "F2" in err.value.message


class TestAdaptVideo:
    def test_mp4_direct_untouched(self, monkeypatch, tmp_path):
        monkeypatch.setattr(fa, "probe_video", lambda *a, **k: fa.ProbeInfo("h264", 100.0, 25.0))
        src = str(tmp_path / "a.mp4")
        result = fa.adapt_video(src, work_dir=str(tmp_path / "w"))
        assert result.adapt_path is fa.AdaptPath.DIRECT
        assert result.path == src and not result.format_adapted

    def test_remux_success(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(fa, "probe_video", lambda *a, **k: fa.ProbeInfo("h264", 100.0, 25.0))
        monkeypatch.setattr(fa, "_run_command", lambda cmd, timeout: calls.append(cmd))
        src = str(tmp_path / "a.mkv")
        result = fa.adapt_video(
            src,
            work_dir=str(tmp_path / "w"),
            video_info_fn=lambda p: {"fps": 25.0, "duration_sec": 100.0},
            decode_probe_fn=lambda p: True,
        )
        assert result.adapt_path is fa.AdaptPath.REMUX and result.format_adapted
        assert result.path.endswith(".remux.mp4")
        assert calls and "-c" in calls[0] and "copy" in calls[0]  # stream-copy remux

    def test_transcode_success(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(fa, "probe_video", lambda *a, **k: fa.ProbeInfo("wmv3", 100.0, 25.0))
        monkeypatch.setattr(fa, "_run_command", lambda cmd, timeout: calls.append(cmd))
        result = fa.adapt_video(str(tmp_path / "a.wmv"), work_dir=str(tmp_path / "w"), transcode_enabled=True)
        assert result.adapt_path is fa.AdaptPath.REENCODE
        assert result.path.endswith(".reencode.mp4")
        assert "libx264" in calls[0]

    def test_f1_reject_when_transcode_disabled(self, monkeypatch, tmp_path):
        monkeypatch.setattr(fa, "probe_video", lambda *a, **k: fa.ProbeInfo("wmv3", 100.0, 25.0))
        with pytest.raises(LongVideoError) as err:
            fa.adapt_video(str(tmp_path / "a.wmv"), work_dir=str(tmp_path / "w"))
        assert err.value.code is ErrorCode.FORMAT_UNSUPPORTED
        assert "F1" in err.value.message
