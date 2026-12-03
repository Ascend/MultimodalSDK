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
"""Content-adaptive representative-frame selection (RFC §4.4).

Pure-numpy implementation of the similarity-dedup greedy selection:

- the first frame of a segment is always selected;
- a later frame is selected only when it carries new content, i.e. its diff
  (``1 - cosine``) to the *last selected* frame is >= ``dedup_diff_threshold``;
- when more than ``max_frames`` are selected, the selection is uniformly
  downsampled (first/last kept);
- a fully static segment (only lighting changes, diff < threshold all along)
  naturally collapses to exactly 1 frame;
- degenerate embeddings (non-finite or all-zero rows inside the segment)
  fall back to time-uniform selection (``ceil(n/6)`` clamped to ``3..8``).

The function is side-effect free and does no IO; embeddings come from the
KTS stage (already computed and cached), so selection costs O(segment) dot
products and no extra embedding calls.
"""

from typing import List, Sequence

import numpy as np

_FALLBACK_INTERVAL = 6  # seconds per frame for the time-uniform fallback
_FALLBACK_MIN = 3
_FALLBACK_MAX = 8


def _uniform_indices(n: int, k: int) -> List[int]:
    """Uniformly spaced positions over [0, n), always including both ends."""
    if k >= n:
        return list(range(n))
    return sorted(set(int(i) for i in np.linspace(0, n - 1, k)))


def _is_degenerate(embeds: np.ndarray) -> bool:
    """Detects degenerate embedding rows (non-finite or all-zero)."""
    if embeds.size == 0:
        return True
    if not np.isfinite(embeds).all():
        return True
    return bool((np.abs(embeds).sum(axis=1) == 0).any())


def select_frames_content_adaptive(
    embeds: np.ndarray,
    frame_indices: Sequence[int],
    dedup_diff_threshold: float = 0.05,
    max_frames: int = 8,
) -> List[int]:
    """Selects representative sample-sequence indices inside one segment.

    Args:
        embeds: full-video frame embeddings, shape (N, dim), L2-normalized
            rows (zero rows tolerated via the degenerate fallback).
        frame_indices: ascending sample-sequence indices of the segment
            (non-empty, all < N).
        dedup_diff_threshold: diff threshold τ (1 - cosine); a frame is
            selected when its diff to the last selected frame is >= τ.
        max_frames: per-segment cap; exceeded selections are uniformly
            downsampled keeping first/last.

    Returns:
        Ascending sample-sequence indices, at least 1 element.

    Raises:
        ValueError: on invalid arguments (shape/range/order/threshold).
    """
    mat = np.asarray(embeds, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"embeds must be 2-D, got shape {mat.shape}")
    if isinstance(frame_indices, (str, bytes)) or not isinstance(frame_indices, Sequence):
        raise ValueError("frame_indices must be a sequence of ints")
    idx = [int(i) for i in frame_indices]
    if not idx:
        raise ValueError("frame_indices must be non-empty")
    if any(i < 0 or i >= mat.shape[0] for i in idx):
        raise ValueError("frame_indices out of range of embeds")
    if idx != sorted(idx):
        raise ValueError("frame_indices must be ascending")
    if not (0.0 <= dedup_diff_threshold < 1.0):
        raise ValueError("dedup_diff_threshold must be in [0, 1)")
    if max_frames < 1:
        raise ValueError("max_frames must be a positive integer")

    seg = mat[idx]
    if _is_degenerate(seg):
        k = min(max(_FALLBACK_MIN, (len(idx) + _FALLBACK_INTERVAL - 1) // _FALLBACK_INTERVAL), _FALLBACK_MAX)
        return [idx[p] for p in _uniform_indices(len(idx), k)]

    picked = [0]
    last_vec = seg[0]
    for pos in range(1, len(idx)):
        diff = 1.0 - float(np.dot(seg[pos], last_vec))
        if diff >= dedup_diff_threshold:
            picked.append(pos)
            last_vec = seg[pos]

    if len(picked) > max_frames:
        picked = [picked[p] for p in _uniform_indices(len(picked), max_frames)]
    return [idx[p] for p in picked]


def select_frames_fixed(
    frame_indices: Sequence[int],
    seg_frames: int,
    max_frames: int = 8,
) -> List[int]:
    """Fixed-count uniform selection (debug/compare override, RFC §5.2 seg_frames)."""
    idx = [int(i) for i in frame_indices]
    if not idx:
        raise ValueError("frame_indices must be non-empty")
    if seg_frames < 1 or max_frames < 1:
        raise ValueError("seg_frames and max_frames must be positive integers")
    k = min(seg_frames, max_frames)
    return [idx[p] for p in _uniform_indices(len(idx), k)]
