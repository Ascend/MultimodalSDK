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
"""Unit tests for content-adaptive frame selection (RFC §4.4)."""

import numpy as np
import pytest

from service.long_video.frame_selector import select_frames_content_adaptive, select_frames_fixed


def _onehot(n: int, dim: int = 8) -> np.ndarray:
    """Rows all equal to the same unit vector (fully static content)."""
    mat = np.zeros((n, dim), dtype=np.float32)
    mat[:, 0] = 1.0
    return mat


def _two_theme(n: int, switch_at: int, dim: int = 8) -> np.ndarray:
    """Rows 0..switch_at-1 = theme A, then theme B (orthogonal)."""
    mat = np.zeros((n, dim), dtype=np.float32)
    mat[:switch_at, 0] = 1.0
    mat[switch_at:, 1] = 1.0
    return mat


class TestContentAdaptive:
    def test_static_segment_collapses_to_one_frame(self):
        embeds = _onehot(10)
        picked = select_frames_content_adaptive(embeds, list(range(10)), 0.05, 8)
        assert picked == [0]

    def test_static_with_lighting_jitter_stays_collapsed(self):
        rng = np.random.default_rng(42)
        base = np.zeros((10, 8), dtype=np.float32)
        base[:, 0] = 1.0
        base += rng.normal(0, 0.005, base.shape).astype(np.float32)  # tiny jitter, diff << tau
        picked = select_frames_content_adaptive(base, list(range(10)), 0.05, 8)
        assert picked == [0]

    def test_theme_switch_selects_change_point(self):
        embeds = _two_theme(10, switch_at=4)
        picked = select_frames_content_adaptive(embeds, list(range(10)), 0.05, 8)
        assert picked == [0, 4]

    def test_first_frame_always_selected(self):
        embeds = _two_theme(6, switch_at=1)
        picked = select_frames_content_adaptive(embeds, list(range(6)), 0.05, 8)
        assert picked[0] == 0

    def test_threshold_boundary_is_inclusive(self):
        mat = np.zeros((2, 2), dtype=np.float32)
        mat[0] = [1.0, 0.0]
        cos = 1.0 - 0.05  # diff exactly tau
        mat[1] = [cos, float(np.sqrt(max(0.0, 1 - cos * cos)))]
        mat[1] /= np.linalg.norm(mat[1])
        picked = select_frames_content_adaptive(mat, [0, 1], 0.05, 8)
        assert picked == [0, 1]

    def test_cap_downsamples_and_keeps_ends(self):
        n = 20
        mat = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):  # alternating orthogonal themes -> every frame selected
            mat[i, i % 2] = 1.0
        picked = select_frames_content_adaptive(mat, list(range(n)), 0.05, 8)
        assert len(picked) == 8
        assert picked[0] == 0 and picked[-1] == n - 1
        assert picked == sorted(picked)

    def test_segment_offset_indices(self):
        embeds = _two_theme(30, switch_at=15)
        picked = select_frames_content_adaptive(embeds, list(range(10, 20)), 0.05, 8)
        assert picked == [10, 15]

    def test_degenerate_falls_back_to_time_uniform(self):
        mat = _onehot(24)
        mat[5] = 0.0  # zero row -> degenerate
        picked = select_frames_content_adaptive(mat, list(range(24)), 0.05, 8)
        # fallback: ceil(24/6)=4 -> clamp 3..8 -> 4 uniform picks incl. ends
        assert len(picked) == 4
        assert picked[0] == 0 and picked[-1] == 23

    def test_degenerate_fallback_clamps(self):
        mat = np.zeros((100, 4), dtype=np.float32)  # all zero -> degenerate
        picked = select_frames_content_adaptive(mat, list(range(100)), 0.05, 8)
        assert len(picked) == 8  # ceil(100/6)=17 -> cap 8

    def test_invalid_args(self):
        with pytest.raises(ValueError):
            select_frames_content_adaptive(np.ones((3,)), [0, 1], 0.05, 8)
        with pytest.raises(ValueError):
            select_frames_content_adaptive(np.ones((3, 2), dtype=np.float32), [], 0.05, 8)
        with pytest.raises(ValueError):
            select_frames_content_adaptive(np.ones((3, 2), dtype=np.float32), [2, 1], 0.05, 8)
        with pytest.raises(ValueError):
            select_frames_content_adaptive(np.ones((3, 2), dtype=np.float32), [5], 0.05, 8)
        with pytest.raises(ValueError):
            select_frames_content_adaptive(np.ones((3, 2), dtype=np.float32), [0], 1.5, 8)
        with pytest.raises(ValueError):
            select_frames_content_adaptive(np.ones((3, 2), dtype=np.float32), [0], 0.05, 0)


class TestFixedSelection:
    def test_fixed_count(self):
        assert select_frames_fixed(list(range(10)), 4, 8) == [0, 3, 6, 9]

    def test_fixed_capped_by_max(self):
        assert len(select_frames_fixed(list(range(10)), 10, 4)) == 4

    def test_more_than_available(self):
        assert select_frames_fixed([2, 5, 7], 8, 8) == [2, 5, 7]

    def test_invalid(self):
        with pytest.raises(ValueError):
            select_frames_fixed([], 4, 8)
        with pytest.raises(ValueError):
            select_frames_fixed([0], 0, 8)
