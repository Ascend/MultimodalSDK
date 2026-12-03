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
"""Container/codec adaptation pipeline (RFC §4.5).

Four-step pipeline:

1. ``ffprobe`` pre-check (codec / duration / stream structure, <1s);
2. decision: MP4 direct / remux / transcode / reject (outside the support
   matrix);
3. execution with hardened flags (``-fflags +genpts`` rebuilds timestamps,
   ``-map 0:v:0`` keeps only the first video stream, watchdog timeout and
   minimal-privilege subprocess);
4. three-fold product validation: ffprobe metadata cross-check -> SDK
   ``video_info`` self-check -> first/middle/last frame decode probe.

All subprocess interaction is funnelled through :func:`_run_command` and all
ffprobe parsing through :func:`probe_video`, so unit tests can run entirely
on mocks (no ffmpeg binary / no real media needed).
"""

import json
import os
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Optional, Sequence

from .errors import ErrorCode, LongVideoError

_STAGE = "format_adapt"

# codecs the MP4 muxer accepts for stream copy (RFC §4.5 F1 whitelist)
REMUXABLE_CODECS = frozenset({"h264", "hevc", "h265", "mpeg4", "mjpeg"})

# phase-1 support matrix advertised in error messages (RFC §12.1-9)
SUPPORT_MATRIX_HINT = (
    "一期支持矩阵：h264/h265 编码 + mp4/mov/mkv/avi 容器（可 remux）；其余编码需开启转码（transcode_enabled）"
)


class AdaptPath(str, Enum):
    """Which route produced the final MP4 (serialized into task results)."""

    DIRECT = "direct"
    REMUX = "remux"
    REENCODE = "reencode"


@dataclass(frozen=True)
class ProbeInfo:
    """Minimal ffprobe facts needed by the decision step."""

    video_codec: str  # codec_name of the first video stream, "" when none
    duration_sec: float  # container duration (0 when unreadable)
    fps: float  # avg_frame_rate of the first video stream (0 when unreadable)

    @property
    def has_video_stream(self) -> bool:
        return bool(self.video_codec)


@dataclass(frozen=True)
class AdaptResult:
    """Outcome of :func:`adapt_video`."""

    path: str  # final MP4 path fed into KTS (== source when DIRECT)
    adapt_path: AdaptPath
    source_format: str  # original suffix, e.g. ".mkv"
    format_adapted: bool  # True when a new file was produced
    probe: ProbeInfo = field(default=None)


def _fail(reason_class: str, detail: str) -> LongVideoError:
    return LongVideoError(ErrorCode.FORMAT_UNSUPPORTED, _STAGE, f"{reason_class}：{detail}；{SUPPORT_MATRIX_HINT}")


def _run_command(cmd: Sequence[str], timeout: float) -> None:
    """Runs a subprocess with a watchdog timeout; raises LongVideoError on failure."""
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise LongVideoError(
            ErrorCode.FORMAT_UNSUPPORTED, _STAGE, f"F2 文件损坏或处理超时：命令超时（{timeout}s）"
        ) from exc
    except OSError as exc:
        raise LongVideoError(
            ErrorCode.FORMAT_UNSUPPORTED,
            _STAGE,
            f"F2 处理失败：无法执行 {cmd[0]}（{exc}）；请确认 ffmpeg/ffprobe 已安装",
        ) from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()[-3:]
        raise LongVideoError(ErrorCode.FORMAT_UNSUPPORTED, _STAGE, f"F2 文件损坏或处理失败：{' | '.join(tail)}")


def probe_video(path: str, ffprobe_bin: str = "ffprobe", timeout: float = 30.0) -> ProbeInfo:
    """Probes container facts via ffprobe JSON output.

    Returns a zero-valued ProbeInfo (instead of raising) when the file cannot
    be probed at all — the caller treats that as a corrupt input (F2/F3).
    """
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return ProbeInfo(video_codec="", duration_sec=0.0, fps=0.0)
    if proc.returncode != 0:
        return ProbeInfo(video_codec="", duration_sec=0.0, fps=0.0)
    try:
        data = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
    except json.JSONDecodeError:
        return ProbeInfo(video_codec="", duration_sec=0.0, fps=0.0)

    codec = ""
    fps = 0.0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            codec = str(stream.get("codec_name", ""))
            rate = str(stream.get("avg_frame_rate", "0/1"))
            try:
                num, den = rate.split("/", 1)
                fps = float(num) / float(den) if float(den) > 0 else 0.0
            except (ValueError, ZeroDivisionError):
                fps = 0.0
            break
    duration = 0.0
    try:
        duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return ProbeInfo(video_codec=codec, duration_sec=duration, fps=fps)


def decide_adaptation(source_path: str, probe: ProbeInfo, transcode_enabled: bool) -> AdaptPath:
    """Decision step of the pipeline (RFC §4.5 step 2).

    Raises FORMAT_UNSUPPORTED with the F1~F3 reason class when the input is
    not adaptable under the current switches.
    """
    suffix = os.path.splitext(source_path)[1].lower()
    if suffix == ".mp4":
        return AdaptPath.DIRECT
    if not probe.has_video_stream:
        raise _fail("F2 文件损坏", "ffprobe 未探测到视频流")
    if probe.duration_sec <= 0:
        raise _fail("F3 时间戳异常", f"容器时长不可读（duration={probe.duration_sec}）")
    if probe.video_codec.lower() in REMUXABLE_CODECS:
        return AdaptPath.REMUX
    if transcode_enabled:
        return AdaptPath.REENCODE
    raise _fail("F1 编码-容器不兼容", f"编码 {probe.video_codec} 不可 remux 进 MP4 且转码未开启")


def _remux_cmd(source_path: str, output_path: str, ffmpeg_bin: str) -> list:
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-err_detect",
        "ignore_err",
        "-fflags",
        "+genpts",
        "-i",
        source_path,
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        output_path,
    ]


def _transcode_cmd(source_path: str, output_path: str, ffmpeg_bin: str) -> list:
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-fflags",
        "+genpts",
        "-i",
        source_path,
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        output_path,
    ]


def validate_product(
    product_path: str,
    expected_duration_sec: float,
    ffprobe_bin: str = "ffprobe",
    video_info_fn: Optional[Callable[[str], Dict[str, float]]] = None,
    decode_probe_fn: Optional[Callable[[str], bool]] = None,
    duration_tolerance_sec: float = 1.0,
) -> None:
    """Three-fold product validation (RFC §4.5 step 4).

    1. ffprobe metadata cross-check (video stream present, fps > 0, duration
       deviation <= tolerance);
    2. SDK ``video_info`` self-check (same code path as KTS, when injected);
    3. first/middle/last frame decode probe (when injected).
    """
    probe = probe_video(product_path, ffprobe_bin=ffprobe_bin)
    if not probe.has_video_stream:
        raise _fail("F2 文件损坏", "适配产物缺少视频流")
    if probe.fps <= 0:
        raise _fail("F5 VFR 源", "适配产物帧率不可读")
    if expected_duration_sec > 0 and abs(probe.duration_sec - expected_duration_sec) > duration_tolerance_sec:
        raise _fail(
            "F2 文件损坏",
            f"适配产物时长 {probe.duration_sec:.2f}s 与源 {expected_duration_sec:.2f}s 偏差超 {duration_tolerance_sec}s",
        )
    if video_info_fn is not None:
        try:
            info = video_info_fn(product_path)
        except Exception as exc:  # noqa: BLE001  any SDK failure means the product is unusable
            raise _fail("F2 文件损坏", f"SDK video_info 自检失败：{exc}") from exc
        if float(info.get("fps", 0.0)) <= 0 or float(info.get("duration_sec", 0.0)) <= 0:
            raise _fail("F3 时间戳异常", "SDK video_info 返回非法 fps/duration")
    if decode_probe_fn is not None and not decode_probe_fn(product_path):
        raise _fail("F2 文件损坏", "首/中/尾抽帧探测失败")


def adapt_video(
    source_path: str,
    work_dir: str,
    transcode_enabled: bool = False,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    timeout: float = 300.0,
    video_info_fn: Optional[Callable[[str], Dict[str, float]]] = None,
    decode_probe_fn: Optional[Callable[[str], bool]] = None,
) -> AdaptResult:
    """Full adaptation pipeline for one source video (RFC §4.5).

    MP4 inputs are returned untouched (DIRECT). Non-MP4 inputs are probed,
    remuxed (codec whitelist) or transcoded (when enabled), and the product
    is validated before being returned. Temporary products are written into
    ``work_dir`` (cleaned up by the caller's task-finalization).
    """
    suffix = os.path.splitext(source_path)[1].lower()
    probe = probe_video(source_path, ffprobe_bin=ffprobe_bin)
    route = decide_adaptation(source_path, probe, transcode_enabled)
    if route is AdaptPath.DIRECT:
        return AdaptResult(
            path=source_path,
            adapt_path=AdaptPath.DIRECT,
            source_format=suffix,
            format_adapted=False,
            probe=probe,
        )

    os.makedirs(work_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(source_path))[0]
    product = os.path.join(work_dir, f"{stem}.{route.value}.mp4")
    cmd_fn = _remux_cmd if route is AdaptPath.REMUX else _transcode_cmd
    try:
        _run_command(cmd_fn(source_path, product, ffmpeg_bin), timeout)
        validate_product(
            product,
            expected_duration_sec=probe.duration_sec,
            ffprobe_bin=ffprobe_bin,
            video_info_fn=video_info_fn,
            decode_probe_fn=decode_probe_fn,
        )
    except LongVideoError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _fail("F2 文件损坏", f"{type(exc).__name__}: {exc}") from exc
    # the product feeds the SDK security baseline: pin ownership-friendly 0640
    try:
        os.chmod(product, 0o640)
    except OSError:
        pass  # best effort on posix; the segmenter re-validates and reports clearly
    return AdaptResult(
        path=product,
        adapt_path=route,
        source_format=suffix,
        format_adapted=True,
        probe=probe,
    )
