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
"""Service configuration for the long-video service (RFC §5.4 / §12.1-14).

Configuration is environment-driven (12-factor); ``validate()`` performs the
deployment gate: the shared root must exist and pass a write-read loopback
self-check, otherwise the service refuses to start (RFC §11-5).
"""

import os
import tempfile
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ServiceConfig:
    """Runtime configuration of the long-video service."""

    shared_root: str  # shared root directory; all wire paths are relative to it
    embed_base_url: str  # OpenAI-compatible embedding service, http(s)://ip:port/v1
    embed_model_name: str = "Qwen3-VL-Embedding-2B"
    embed_api_key: Optional[str] = field(default=None, repr=False)  # None -> backend default placeholder "EMPTY"
    embed_timeout: float = 60.0
    max_concurrent_tasks: int = 2  # concurrency gate (memory bound, RFC §7.1)
    task_ttl_sec: float = 86400.0  # terminal-state retention before reaping
    watchdog_base_sec: float = 900.0  # cooperative watchdog: max(base, per_frame * n_frames)
    watchdog_per_frame_sec: float = 0.25
    cache_max_entries: int = 20  # LRU cap of KTS cache entries under cache_root
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    @classmethod
    def from_env(cls, prefix: str = "LONG_VIDEO_") -> "ServiceConfig":
        """Builds configuration from environment variables (prefix LONG_VIDEO_)."""
        env = os.environ

        def _get(name: str, default: Optional[str] = None) -> Optional[str]:
            return env.get(prefix + name, default)

        return cls(
            shared_root=_get("SHARED_ROOT", ""),
            embed_base_url=_get("EMBED_BASE_URL", ""),
            embed_model_name=_get("EMBED_MODEL_NAME", "Qwen3-VL-Embedding-2B"),
            embed_api_key=_get("EMBED_API_KEY") or None,
            embed_timeout=float(_get("EMBED_TIMEOUT", "60")),
            max_concurrent_tasks=int(_get("MAX_CONCURRENT_TASKS", "2")),
            task_ttl_sec=float(_get("TASK_TTL_SEC", "86400")),
            watchdog_base_sec=float(_get("WATCHDOG_BASE_SEC", "900")),
            watchdog_per_frame_sec=float(_get("WATCHDOG_PER_FRAME_SEC", "0.25")),
            cache_max_entries=int(_get("CACHE_MAX_ENTRIES", "20")),
            ffmpeg_bin=_get("FFMPEG_BIN", "ffmpeg"),
            ffprobe_bin=_get("FFPROBE_BIN", "ffprobe"),
        )

    # ------------------------------------------------------------------ #
    # derived paths
    # ------------------------------------------------------------------ #
    @property
    def workspace_root(self) -> str:
        """Per-task scratch space (format adaptation products)."""
        return os.path.join(self.shared_root, ".lv_workspace")

    @property
    def cache_root(self) -> str:
        """Shared KTS analysis cache root (frames + embeddings, LRU-managed)."""
        return os.path.join(self.shared_root, "kts_cache")

    # ------------------------------------------------------------------ #
    # deployment gate
    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """Validates the configuration; raises ValueError with a Chinese hint.

        The shared root must exist, be a directory and pass a write-read
        loopback self-check (RFC §5.4 startup gate).
        """
        if not self.shared_root:
            raise ValueError("共享根 shared_root 未配置（环境变量 LONG_VIDEO_SHARED_ROOT）")
        root = os.path.realpath(self.shared_root)
        if not os.path.isdir(root):
            raise ValueError(f"共享根不存在或不是目录：{self.shared_root}（请检查 NAS 挂载状态）")
        probe_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=root, prefix=".lv_probe_", delete=False) as probe:
                probe.write("ok")
                probe_path = probe.name
            with open(probe_path, "r", encoding="utf-8") as fh:
                if fh.read() != "ok":
                    raise ValueError(f"共享根写读回环自检失败（读回内容不符）：{self.shared_root}")
        except OSError as exc:
            raise ValueError(f"共享根不可写：{self.shared_root}（{exc}）") from exc
        finally:
            if probe_path:
                try:
                    os.remove(probe_path)
                except OSError:
                    pass

        if not self.embed_base_url:
            raise ValueError("embedding 服务地址未配置（环境变量 LONG_VIDEO_EMBED_BASE_URL）")
        if not (
            self.embed_base_url.startswith("http://") or self.embed_base_url.startswith("https://")
        ) or not self.embed_base_url.endswith("/v1"):
            raise ValueError(f"embedding 服务地址须为 http(s)://ip:port/v1 形式：{self.embed_base_url}")
        if self.max_concurrent_tasks < 1:
            raise ValueError("max_concurrent_tasks 必须为正整数")
        if self.cache_max_entries < 1:
            raise ValueError("cache_max_entries 必须为正整数")

    def resolve_relpath(self, relpath: str) -> str:
        """Resolves a wire relative path to an absolute path under shared_root.

        Raises ValueError when the resolved path escapes the shared root
        (realpath containment check, RFC §9 path-traversal rule).
        """
        root = os.path.realpath(self.shared_root)
        abspath = os.path.realpath(os.path.join(root, relpath))
        if os.path.commonpath([root, abspath]) != root:
            raise ValueError(f"路径越出共享根：{relpath}")
        return abspath
