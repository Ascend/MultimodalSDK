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
"""KTS orchestration for the long-video service (RFC §4.1~§4.4).

One :class:`SegmentRunner` instance drives a task through:

1. path resolution & security baseline (realpath containment + regular file;
   symlinks are dereferenced by ``realpath``, so a link must resolve inside
   the shared root; same-uid ``chmod 0640`` for direct MP4, RFC §2.3-3);
2. container adaptation for non-MP4 inputs (``format_adapter``, §4.5);
3. KTS segmentation via ``mm.KtsSegmenter`` (lazy-imported so this module
   stays importable on machines without the ``_acc.so`` runtime — unit
   tests inject a fake factory);
4. content-adaptive representative-frame selection (``frame_selector``, §4.4);
5. result assembly with shared-root-relative frame paths (RFC §5.4) and a
   cooperative watchdog (RFC §6.3).

The runner owns no HTTP concerns (that's ``app``) and no task state machine
(that's ``task_store``); it reports exclusively through the injected store.
"""

import dataclasses
import json
import logging
import os
import shutil
import time
from typing import Callable, Dict, List, Optional

from .cache_janitor import cleanup_cache_lru
from .config import ServiceConfig
from .errors import ErrorCode, LongVideoError, wrap_unexpected
from .format_adapter import AdaptPath, AdaptResult, adapt_video
from .frame_selector import select_frames_content_adaptive, select_frames_fixed
from .models import SegmentInfo, Stage, TaskRecord, TaskResult
from .task_store import TaskStore

_STAGE_RESOLVE = "resolve"
_SEGMENTER_TIMEOUT_MARGIN_SEC = 5.0

_LOGGER = logging.getLogger("service.long_video")


def _default_video_info_fn() -> Callable[[str], Dict[str, float]]:
    """Default SDK video_info probe (lazy import; requires the _acc runtime)."""

    def _probe(path: str) -> Dict[str, float]:
        from mm import video_info  # lazy: module import must not need _acc.so

        info = video_info(path)
        return {
            "fps": float(info["fps"]),
            "n_frames": int(info["n_frames"]),
            "duration_sec": float(info["duration_sec"]),
        }

    return _probe


def _default_decode_probe_fn() -> Callable[[str], bool]:
    """Default first/middle/last frame decode probe (lazy import)."""

    def _probe(path: str) -> bool:
        from mm import video_decode, video_info  # lazy import

        info = video_info(path)
        n = int(info["n_frames"])
        if n <= 0:
            return False
        indices = {0, n // 2, n - 1}
        frames = video_decode(path, "cpu", frame_indices=indices)
        return len(frames) == len(indices)

    return _probe


class _OwnedSegmenter:
    """A segmenter paired with the embedding backend this service built.

    ``KtsSegmenter.close()`` only releases a backend it constructed itself
    (``_owns_backend`` is False for an injected one), so passing
    ``embed_backend=...`` would leak the ``openai`` HTTP client of every task:
    connections and file descriptors would pile up in a long-running service
    until the GC happens to run. This thin proxy closes both and forwards all
    other attribute access (``segment``, ``embeds``, ``sample_frame_paths``,
    ``close``) to the wrapped segmenter.
    """

    def __init__(self, segmenter, backend):
        self._segmenter = segmenter
        self._backend = backend

    def __getattr__(self, name):
        # Guard against recursion while ``__init__`` has not run yet (copy/pickle).
        if name in ("_segmenter", "_backend"):
            raise AttributeError(name)
        return getattr(self._segmenter, name)

    def close(self) -> None:
        """Closes the segmenter and the backend; safe to call more than once."""
        try:
            self._segmenter.close()
        finally:
            self._backend.close()


def _default_segmenter_factory(video_path: str, config: ServiceConfig, request, progress_callback):
    """Builds a real KtsSegmenter with an explicitly constructed backend
    (api_key honored, RFC §5.2); lazy-imports mm so dev machines without
    the _acc runtime can still import this module.

    Returns an :class:`_OwnedSegmenter` so the backend built here is released
    together with the segmenter.
    """
    from mm import KtsSegmenter, OpenAIEmbeddingBackend  # lazy import

    if not request.keep_frames:
        # The result payload carries representative-frame paths (RFC §5.2), so
        # the frame JPEGs must survive the embedding stage: keep_frames=False
        # would empty sample_frame_paths and leave nothing to report.
        _LOGGER.warning("keep_frames=False 不受支持：服务需返回代表帧路径，已按 keep_frames=True 处理")

    backend = OpenAIEmbeddingBackend(
        base_url=config.embed_base_url,
        model_name=config.embed_model_name,
        timeout=config.embed_timeout,
        api_key=config.embed_api_key,
    )
    segmenter = KtsSegmenter(
        video_path,
        embed_backend=backend,
        sample_interval_sec=request.sample_interval_sec,
        target_segment_duration=request.target_segment_duration,
        min_segment_duration=request.min_segment_duration,
        boundary_align_window=request.boundary_align_window,
        cache_dir=config.cache_root,
        use_cache=request.use_cache,
        keep_frames=True,
        jpeg_quality=request.jpeg_quality,
        progress_callback=progress_callback,
    )
    return _OwnedSegmenter(segmenter, backend)


class SegmentRunner:
    """Executes segmentation tasks against the task store."""

    def __init__(
        self,
        config: ServiceConfig,
        segmenter_factory: Optional[Callable] = None,
        video_info_fn: Optional[Callable[[str], Dict[str, float]]] = None,
        decode_probe_fn: Optional[Callable[[str], bool]] = None,
        time_fn: Callable[[], float] = time.time,
    ):
        self._config = config
        self._segmenter_factory = segmenter_factory or _default_segmenter_factory
        self._video_info_fn = video_info_fn if video_info_fn is not None else _default_video_info_fn()
        self._decode_probe_fn = decode_probe_fn if decode_probe_fn is not None else _default_decode_probe_fn()
        self._time = time_fn

    # ------------------------------------------------------------------ #
    # entry point (executed in a worker thread by the API layer)
    # ------------------------------------------------------------------ #
    def run(self, store: TaskStore, task_id: str) -> None:
        record = store.get(task_id)
        if record is None or not store.try_start(task_id):
            return  # unknown task, or cancelled while queued
        t0 = self._time()
        workspace = os.path.join(self._config.workspace_root, task_id)
        try:
            result = self._execute(store, record, workspace, t0)
        except LongVideoError as exc:
            store.fail(task_id, exc)
        except Exception as exc:  # noqa: BLE001  last-resort guard: task must reach a terminal state
            store.fail(task_id, wrap_unexpected("internal", exc))
        else:
            store.complete(task_id, result)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)  # adaptation products are scratch space

    # ------------------------------------------------------------------ #
    # pipeline
    # ------------------------------------------------------------------ #
    def _execute(self, store: TaskStore, record: TaskRecord, workspace: str, t0: float) -> TaskResult:
        cfg = self._config
        req = record.request
        task_id = record.task_id

        # 1. resolve + security baseline ----------------------------------
        source = self._resolve_video(req.video_relpath)
        store.set_stage(task_id, Stage.FORMAT_ADAPT)

        # 2. format adaptation (non-MP4 -> validated MP4 product) ---------
        adapt_result = self._adapt(source, workspace, req.transcode_enabled)

        # 3. cache root + LRU housekeeping --------------------------------
        os.makedirs(cfg.cache_root, exist_ok=True)
        cleanup_cache_lru(cfg.cache_root, cfg.cache_max_entries)

        # 4. KTS segmentation ----------------------------------------------
        store.set_stage(task_id, Stage.DECODE)

        def _progress(done: int, total: int) -> None:
            store.set_embedding_progress(task_id, done, total)

        segmenter = self._segmenter_factory(adapt_result.path, cfg, req, _progress)
        started = self._time()
        try:
            seg_result = segmenter.segment()
            self._check_watchdog(task_id, started, seg_result.n_sample_frames)
            # 5. representative-frame selection (RFC §4.4) ------------------
            store.set_stage(task_id, Stage.SELECT_FRAMES)
            segments = self._build_segments(segmenter, seg_result, req)
        finally:
            try:
                segmenter.close()
            except Exception:  # noqa: BLE001  close must never mask the task outcome
                _LOGGER.debug("segmenter close failed for task %s", task_id)

        timings = dict(seg_result.stats.get("timing", {})) if seg_result.stats else {}
        result = TaskResult(
            video_relpath=req.video_relpath,
            source_format=adapt_result.source_format.lstrip("."),
            format_adapted=adapt_result.format_adapted,
            adapt_path=adapt_result.adapt_path.value,
            video_duration_sec=float(seg_result.video_duration_sec),
            fps=float(seg_result.fps),
            n_sample_frames=int(seg_result.n_sample_frames),
            lambda_penalty=float(seg_result.lambda_penalty),
            total_segments=len(segments),
            processing_time_sec=round(self._time() - t0, 3),
            cache_hit="decode_s" not in timings,
            segments=segments,
            stats={"timing": timings},
        )
        self._log_result(task_id, result)
        return result

    # ------------------------------------------------------------------ #
    # observation logs (tagged, for T1 verification & D6 profiling)
    # ------------------------------------------------------------------ #
    def _log_result(self, task_id: str, result: TaskResult) -> None:
        """Logs the FULL task result with identification tags (nothing truncated).

        Tags (all carrying task_id for grep):
          [LV-RESULT]        task-level result summary (key=value)
          [LV-RESULT-FIELDS] meaning of every field above (incl. segment fields)
          [LV-RESULT-JSON]   the complete result payload as one JSON line
          [LV-SEG]           per-segment detail (EVERY segment, full frame paths)
          [LV-TIMING]        end-to-end processing time + SDK per-stage timings
        """
        _LOGGER.info(
            "[LV-RESULT] task_id=%s video_relpath=%s source_format=%s format_adapted=%s "
            "adapt_path=%s video_duration_sec=%.3f fps=%.3f n_sample_frames=%d "
            "lambda_penalty=%s total_segments=%d cache_hit=%s processing_time_sec=%.3f",
            task_id,
            result.video_relpath,
            result.source_format,
            result.format_adapted,
            result.adapt_path,
            result.video_duration_sec,
            result.fps,
            result.n_sample_frames,
            result.lambda_penalty,
            result.total_segments,
            result.cache_hit,
            result.processing_time_sec,
        )
        _LOGGER.info(
            "[LV-RESULT-FIELDS] task_id=%s 字段含义: video_relpath=视频在共享根下的相对路径; "
            "source_format=原始容器格式; format_adapted=是否经服务端格式适配; "
            "adapt_path=适配方式(direct=直连MP4/remux=转封装/transcode=转码); "
            "video_duration_sec=视频时长(秒); fps=视频帧率; "
            "n_sample_frames=KTS采样帧数(约1fps,用于embedding与分段); "
            "lambda_penalty=KTS分段正则强度(自动标定); total_segments=语义分段总数; "
            "cache_hit=KTS分析缓存是否命中(命中则跳过解码与帧embedding); "
            "processing_time_sec=LV-Service分段端到端总耗时(秒,含排队后全流程); "
            "segments=分段列表(每段字段见[LV-SEG]行); "
            "stats.timing=SDK分阶段耗时(秒,decode_s=解码/embed_s=帧embedding/lambda_s=正则标定/dp_s=动态规划)",
            task_id,
        )
        # 完整返回值（不省略：全部段落、全部代表帧路径，单行 JSON）
        try:
            full_payload = json.dumps(dataclasses.asdict(result), ensure_ascii=False, default=str)
            _LOGGER.info("[LV-RESULT-JSON] task_id=%s payload=%s", task_id, full_payload)
        except Exception as exc:  # noqa: BLE001  日志序列化失败不得影响任务结果
            _LOGGER.warning("[LV-RESULT-JSON] task_id=%s 序列化失败: %s", task_id, exc)
        # 逐段明细（每段一行、代表帧路径全量，不截断）
        for seg in result.segments:
            _LOGGER.info(
                "[LV-SEG] task_id=%s segment_index(段序号)=%d start_time_sec(段起始秒)=%.3f "
                "end_time_sec(段结束秒)=%.3f n_frames(段内采样帧数)=%d "
                "n_selected_frames(送VLM描述的代表帧数)=%d frame_relpaths(代表帧相对路径,全量)=%s",
                task_id,
                seg.segment_index,
                seg.start_time,
                seg.end_time,
                seg.n_frames,
                seg.n_selected_frames,
                ",".join(seg.frame_relpaths),
            )
        _LOGGER.info(
            "[LV-TIMING] task_id=%s processing_time_sec(分段端到端总耗时,秒)=%.3f stage_timings(SDK分阶段耗时,秒)=%s",
            task_id,
            result.processing_time_sec,
            result.stats.get("timing", {}),
        )

    # ------------------------------------------------------------------ #
    # steps
    # ------------------------------------------------------------------ #
    def _resolve_video(self, relpath: str) -> str:
        cfg = self._config
        try:
            abspath = cfg.resolve_relpath(relpath)
        except ValueError as exc:
            raise LongVideoError(ErrorCode.VIDEO_INVALID, _STAGE_RESOLVE, str(exc)) from exc
        # No separate symlink check here: resolve_relpath() already applied
        # os.path.realpath(), so abspath is fully dereferenced and islink()
        # could never be True. Containment (the commonpath check inside
        # resolve_relpath) is what keeps the target inside the shared root.
        if not os.path.exists(abspath):
            raise LongVideoError(ErrorCode.VIDEO_INVALID, _STAGE_RESOLVE, f"视频文件不存在：{relpath}")
        if not os.path.isfile(abspath):
            raise LongVideoError(ErrorCode.VIDEO_INVALID, _STAGE_RESOLVE, f"视频路径不是常规文件：{relpath}")
        return abspath

    def _adapt(self, source: str, workspace: str, transcode_enabled: bool) -> AdaptResult:
        if os.path.splitext(source)[1].lower() == ".mp4":
            self._pin_permission_0640(source)
            return AdaptResult(
                path=source,
                adapt_path=AdaptPath.DIRECT,
                source_format=".mp4",
                format_adapted=False,
                probe=None,
            )
        return adapt_video(
            source,
            work_dir=workspace,
            transcode_enabled=transcode_enabled,
            ffmpeg_bin=self._config.ffmpeg_bin,
            ffprobe_bin=self._config.ffprobe_bin,
            video_info_fn=self._video_info_fn,
            decode_probe_fn=self._decode_probe_fn,
        )

    @staticmethod
    def _pin_permission_0640(path: str) -> None:
        """Same-uid in-place permission fix (RFC §2.3-3); posix best effort."""
        if os.name != "posix":
            return
        try:
            os.chmod(path, 0o640)
        except OSError as exc:
            raise LongVideoError(
                ErrorCode.VIDEO_INVALID, _STAGE_RESOLVE, f"视频权限修正失败（须同 uid 部署）：{exc}"
            ) from exc

    def _check_watchdog(self, task_id: str, started: float, n_frames: int) -> None:
        """Cooperative watchdog (RFC §6.3): fails the task when the KTS stage
        exceeded max(base, per_frame * n_frames).
        """
        budget = max(self._config.watchdog_base_sec, self._config.watchdog_per_frame_sec * max(1, n_frames))
        elapsed = self._time() - started
        if elapsed > budget:
            raise LongVideoError(
                ErrorCode.TIMEOUT,
                "watchdog",
                f"分段处理超时：耗时 {elapsed:.1f}s 超过预算 {budget:.1f}s（帧数 {n_frames}）",
            )

    def _build_segments(self, segmenter, seg_result, req) -> List[SegmentInfo]:
        out: List[SegmentInfo] = []
        frame_paths = segmenter.sample_frame_paths
        if not frame_paths:
            # Cache hit whose frame JPEGs were cleaned by an earlier run (the
            # factory always keeps frames, so keep_frames is not the cause here):
            # embeddings alone cannot produce frame paths. Without this guard the
            # empty list would surface as a misleading "选帧索引越界：0 >= 0".
            raise LongVideoError(
                ErrorCode.INTERNAL,
                "select_frames",
                "代表帧文件不可用（缓存帧已被清理），无法组装结果；请清理该视频的 KTS 缓存后重试",
            )
        for index, seg in enumerate(seg_result.segments):
            if req.seg_frames is not None:
                picked = select_frames_fixed(seg.frame_indices, req.seg_frames, req.max_frames_per_segment)
            else:
                picked = select_frames_content_adaptive(
                    segmenter.embeds,
                    seg.frame_indices,
                    dedup_diff_threshold=req.dedup_diff_threshold,
                    max_frames=req.max_frames_per_segment,
                )
            relpaths = self._frame_relpaths(frame_paths, picked)
            out.append(
                SegmentInfo(
                    segment_index=index,
                    start_time=float(seg.start_sec),
                    end_time=float(seg.end_sec),
                    n_frames=int(seg.n_frames),
                    n_selected_frames=len(picked),
                    frame_relpaths=relpaths,
                )
            )
        return out

    def _frame_relpaths(self, frame_paths: List[str], picked: List[int]) -> List[str]:
        root = os.path.realpath(self._config.shared_root)
        out = []
        for i in picked:
            if i >= len(frame_paths):
                raise LongVideoError(ErrorCode.INTERNAL, "select_frames", f"选帧索引越界：{i} >= {len(frame_paths)}")
            abspath = os.path.realpath(frame_paths[i])
            if os.path.commonpath([root, abspath]) != root:
                raise LongVideoError(ErrorCode.INTERNAL, "select_frames", f"帧文件越出共享根：{frame_paths[i]}")
            out.append(os.path.relpath(abspath, root).replace(os.sep, "/"))
        return out
