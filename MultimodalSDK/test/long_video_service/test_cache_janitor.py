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
"""Unit tests for the KTS cache LRU janitor (no _acc runtime required)."""

import logging
import os

import pytest

from service.long_video import cache_janitor
from service.long_video.cache_janitor import cleanup_cache_lru

_LOGGER_NAME = "service.long_video"


def _make_entry(root, key, mtime=None):
    """Creates a complete cache entry (meta + times + embeds + frames dir)."""
    for suffix in ("_meta.json", "_times.npy", "_embeds.npy"):
        (root / f"kts_{key}{suffix}").write_bytes(b"{}")
    frames = root / f"frames_{key}"
    frames.mkdir()
    (frames / "f000000.jpg").write_bytes(b"\xff\xd8\xff")
    if mtime is not None:
        os.utime(root / f"kts_{key}_meta.json", (mtime, mtime))


class TestCleanupCacheLru:
    def test_noop_when_within_cap(self, tmp_path):
        _make_entry(tmp_path, "a")
        assert cleanup_cache_lru(str(tmp_path), 5) == 0
        assert (tmp_path / "kts_a_meta.json").exists()

    def test_oldest_entries_removed(self, tmp_path):
        _make_entry(tmp_path, "old", mtime=1000.0)
        _make_entry(tmp_path, "mid", mtime=2000.0)
        _make_entry(tmp_path, "new", mtime=3000.0)

        assert cleanup_cache_lru(str(tmp_path), 1) == 2
        assert (tmp_path / "kts_new_meta.json").exists()
        for stale in ("old", "mid"):
            assert not (tmp_path / f"kts_{stale}_meta.json").exists()
            assert not (tmp_path / f"kts_{stale}_times.npy").exists()
            assert not (tmp_path / f"frames_{stale}").exists()

    def test_partial_entry_is_removed(self, tmp_path):
        # meta only: the missing siblings raise FileNotFoundError, which is benign.
        (tmp_path / "kts_partial_meta.json").write_bytes(b"{}")
        os.utime(tmp_path / "kts_partial_meta.json", (500.0, 500.0))
        _make_entry(tmp_path, "full", mtime=3000.0)

        assert cleanup_cache_lru(str(tmp_path), 1) == 1
        assert not (tmp_path / "kts_partial_meta.json").exists()
        assert (tmp_path / "kts_full_meta.json").exists()

    def test_remove_failure_is_logged_and_not_counted(self, tmp_path, monkeypatch, caplog):
        _make_entry(tmp_path, "old", mtime=1000.0)
        _make_entry(tmp_path, "new", mtime=3000.0)

        def _deny(_path):
            raise PermissionError("read-only file system")

        monkeypatch.setattr(cache_janitor.os, "remove", _deny)
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            removed = cleanup_cache_lru(str(tmp_path), 1)

        # Nothing was deleted, so the caller must not be told the cache shrank.
        assert removed == 0
        assert "删除缓存文件失败" in caplog.text
        assert (tmp_path / "kts_old_meta.json").exists()

    def test_missing_cache_root_is_logged_not_raised(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            assert cleanup_cache_lru(str(tmp_path / "absent"), 3) == 0
        assert "无法读取缓存根" in caplog.text

    @pytest.mark.parametrize("cap", [0, -1])
    def test_invalid_cap_rejected(self, tmp_path, cap):
        with pytest.raises(ValueError):
            cleanup_cache_lru(str(tmp_path), cap)
