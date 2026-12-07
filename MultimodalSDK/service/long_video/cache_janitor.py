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
"""LRU housekeeping for the shared KTS cache root (RFC §7.1/§11-6).

A KTS cache *entry* under the shared cache root consists of
``kts_<key>_meta.json`` / ``kts_<key>_times.npy`` / ``kts_<key>_embeds.npy``
and the ``frames_<key>/`` directory (see ``mm.core.segmenter.kts_cache``).
When the entry count exceeds ``max_entries``, the oldest entries (by meta
file mtime) are removed. Failures are logged and skipped — janitor work
must never break a running task.
"""

import logging
import os
import shutil
from typing import List, Tuple

_LOGGER = logging.getLogger("service.long_video")


def _list_entries(cache_root: str) -> List[Tuple[str, float]]:
    """Lists (key, meta_mtime) pairs for complete-or-partial cache entries."""
    entries = []
    try:
        names = os.listdir(cache_root)
    except OSError as exc:
        # An unreadable cache root means "nothing to clean", not a task failure;
        # keep the reason visible for ops instead of dropping it silently.
        _LOGGER.warning("KTS 缓存清理：无法读取缓存根 %s（%s），跳过本轮清理", cache_root, exc)
        return entries
    for name in names:
        if name.startswith("kts_") and name.endswith("_meta.json"):
            key = name[len("kts_") : -len("_meta.json")]
            try:
                entries.append((key, os.path.getmtime(os.path.join(cache_root, name))))
            except OSError:
                continue  # entry removed between listdir() and getmtime(): ignore
    return entries


def _remove_entry(cache_root: str, key: str) -> bool:
    """Removes one cache entry; True when nothing of the entry is left on disk."""
    removed_all = True
    for suffix in ("_meta.json", "_times.npy", "_embeds.npy"):
        path = os.path.join(cache_root, f"kts_{key}{suffix}")
        try:
            os.remove(path)
        except FileNotFoundError:
            continue  # partial entry (or a concurrent janitor): already gone
        except OSError as exc:
            # Permission/hold-open failures are reported, never raised: janitor
            # work must not break a running task.
            _LOGGER.warning("KTS 缓存清理：删除缓存文件失败，已跳过 %s（%s）", path, exc)
            removed_all = False
    frames_dir = os.path.join(cache_root, f"frames_{key}")
    shutil.rmtree(frames_dir, ignore_errors=True)  # never raises by design
    if os.path.exists(frames_dir):
        _LOGGER.warning("KTS 缓存清理：删除帧目录失败，已跳过 %s", frames_dir)
        removed_all = False
    return removed_all


def cleanup_cache_lru(cache_root: str, max_entries: int) -> int:
    """Removes oldest cache entries beyond ``max_entries``; returns removed count.

    Only entries whose files were all removed are counted, so the return value
    means "the cache actually shrank by N entries".
    """
    if max_entries < 1:
        raise ValueError("max_entries must be a positive integer")
    entries = _list_entries(cache_root)
    if len(entries) <= max_entries:
        return 0
    entries.sort(key=lambda item: item[1])  # oldest first
    removed = 0
    for key, _ in entries[: len(entries) - max_entries]:
        if _remove_entry(cache_root, key):
            removed += 1
    if removed:
        _LOGGER.info("KTS 缓存清理：已淘汰 %d 个最旧条目（上限 %d）", removed, max_entries)
    return removed
