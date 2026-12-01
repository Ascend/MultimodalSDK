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
"""Regression tests for the numpy LRU cacher used by the VRAG example.

``vrag/__init__.py`` imports the BentoML services, so importing
``vrag.tools.np_cacher`` normally pulls in the whole serving stack. The module
under test therefore gets loaded straight from its file with a minimal
``vrag.logger`` stub. Run with::

    python -m pytest examples/AutoOptimizeAndSample/tests/test_np_cacher.py
"""

# pylint: skip-file

import importlib.util
import logging
import sys
import types
from pathlib import Path

import numpy as np

_EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
_NP_CACHER_PATH = _EXAMPLE_ROOT / "vrag" / "tools" / "np_cacher.py"


def _load_np_cacher():
    if "vrag" not in sys.modules:
        pkg = types.ModuleType("vrag")
        pkg.__path__ = []
        logger_module = types.ModuleType("vrag.logger")
        logger_module.logger = logging.getLogger("vrag")
        sys.modules["vrag"] = pkg
        sys.modules["vrag.logger"] = logger_module
    spec = importlib.util.spec_from_file_location("_vrag_np_cacher", _NP_CACHER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


np_cacher = _load_np_cacher()


def test_zero_capacity_put_does_not_raise():
    cacher = np_cacher.get_cacher(0)
    cacher.put("key", 1)
    assert cacher.get("key") is None
    assert len(cacher.cache) == 0


def test_zero_capacity_cached_sync_returns_results():
    cacher = np_cacher.get_cacher(0)

    @cacher.cached_sync
    def double(arr):
        return [int(item) * 2 for item in arr]

    assert double(np.array([1, 2, 3], dtype=np.int64)) == [2, 4, 6]


def test_positive_capacity_still_evicts_oldest():
    cacher = np_cacher.get_cacher(2)
    cacher.put("a", 1)
    cacher.put("b", 2)
    cacher.put("c", 3)
    assert cacher.get("a") is None
    assert cacher.get("b") == 2
    assert cacher.get("c") == 3
