#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
#  This file is part of the MultimodalSDK project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# MultimodalSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#           http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Unit tests for mm.comm.log._Logger._filter_invalid_chars.

Covers the behavior of the invalid-char filter that the precompiled class-level
regex (the optimization under test) must preserve: control characters collapse
to a single space, clean strings are untouched, and the pattern is a compiled
object built once at class definition time.
"""

import re
import unittest

from mm.comm.log import _Logger


class TestFilterInvalidChars(unittest.TestCase):
    def test_clean_string_unchanged(self):
        self.assertEqual(_Logger._filter_invalid_chars("hello world"), "hello world")
        self.assertEqual(_Logger._filter_invalid_chars("no_control_here"), "no_control_here")

    def test_empty_string(self):
        self.assertEqual(_Logger._filter_invalid_chars(""), "")

    def test_single_control_char_replaced_with_space(self):
        self.assertEqual(_Logger._filter_invalid_chars("a\nb"), "a b")
        self.assertEqual(_Logger._filter_invalid_chars("a\tb"), "a b")
        self.assertEqual(_Logger._filter_invalid_chars("a\rb"), "a b")
        self.assertEqual(_Logger._filter_invalid_chars("a\x07b"), "a b")

    def test_consecutive_control_chars_collapse_to_single_space(self):
        # Multiple adjacent invalid chars are matched as one run -> one space.
        self.assertEqual(_Logger._filter_invalid_chars("a\n\n\nb"), "a b")
        self.assertEqual(_Logger._filter_invalid_chars("x\n\ty\x0bz"), "x y z")

    def test_pattern_precompiled_at_class_level(self):
        # The optimization builds this regex once at class level; assert it is a
        # compiled pattern (not rebuilt per call) and stays reusable.
        self.assertIsInstance(_Logger._INVALID_CHARS_PATTERN, re.Pattern)
        first = _Logger._INVALID_CHARS_PATTERN
        _Logger._filter_invalid_chars("a\nb")
        self.assertIs(_Logger._INVALID_CHARS_PATTERN, first)


if __name__ == "__main__":
    unittest.main()
