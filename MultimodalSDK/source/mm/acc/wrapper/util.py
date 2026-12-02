#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# MultimodalSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from importlib import import_module


def _import_optional(name):
    try:
        return import_module(name)
    except ImportError as exc:
        raise ImportError(f"Please install {name} firstly, error: {exc}") from exc


def _require_contiguous_ndarray(nd_array):
    np = _import_optional("numpy")
    if not isinstance(nd_array, np.ndarray):
        raise TypeError("The input param 'nd_array' must be of numpy's ndarray type.")

    if not nd_array.flags['C_CONTIGUOUS']:
        raise ValueError(
            "The input param 'nd_array' must be c_contiguous. Please use np.ascontiguousarray() "
            "to convert the array to C-contiguous format before passing it to this function."
        )
    return np


def _require_contiguous_torch_tensor(torch_tensor):
    torch = _import_optional("torch")
    if not isinstance(torch_tensor, torch.Tensor):
        raise TypeError("The parameter 'torch_tensor' must be of torch.Tensor type.")

    if not torch_tensor.is_contiguous():
        raise ValueError(
            "The parameter 'torch_tensor' must be c_contiguous. Please "
            "use torch_tensor.contiguous() to convert the tensor to "
            "contiguous format before passing it to this function."
        )
    return torch


def _require_cpu_tensor(torch_tensor):
    if torch_tensor.device.type != "cpu":
        raise ValueError(
            "The parameter 'torch_tensor' must be on CPU device, "
            "Please use torch_tensor.cpu() to move the tensor to CPU "
            "before passing it to this function."
        )


def _ensure_bytes(value, name: str) -> bytes:
    """
    Convert a str to bytes (UTF-8) or ensure it's bytes.
    Reject any bytes containing NULL (\x00) to prevent C++ strcmp bypass.
    """
    if isinstance(value, str):
        value = value.encode("utf-8")
    elif not isinstance(value, bytes):
        raise TypeError(f"{name} must be str or bytes")
    if b'\x00' in value:
        raise ValueError(f"{name} contains NULL byte (\\x00), which is not allowed")
    return value


class ObjectWrapper:
    """
    Temporary wrapper class to implement numpy's __array_interface__ protocol

    numpy's asarray() function checks if an object has the __array_interface__ attribute.
    If it exists, NumPy uses this interface to create an ndarray without copying data.
    This enables zero-copy data conversion.

    Args:
        __array_interface__ (dict): __array_interface__ protocol dictionary
    """

    def __init__(self, interface_dict):
        # Set the NumPy array interface containing data pointer, shape, dtype, etc.
        self.__array_interface__ = interface_dict.get('__array_interface__')
