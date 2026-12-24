"""Helpers that keep numerically sensitive code in float32 under AMP.

``fp32_region`` disables autocast for the wrapped call and casts every
half/bfloat16 tensor argument to float32.  With autocast inactive (the default,
``use_amp=False``) it is an exact no-op apart from an ``.float()`` on tensors
that are already float32.
"""

from __future__ import annotations

import functools

import torch

_LOW = (torch.float16, torch.bfloat16)


def _cast(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.dtype in _LOW else obj
    if isinstance(obj, tuple):
        return tuple(_cast(o) for o in obj)
    if isinstance(obj, list):
        return [_cast(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _cast(v) for k, v in obj.items()}
    return obj


def _device_type(args, kwargs) -> str:
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, torch.Tensor):
            return a.device.type
        if isinstance(a, (tuple, list)):
            for b in a:
                if isinstance(b, torch.Tensor):
                    return b.device.type
    return "cuda" if torch.cuda.is_available() else "cpu"


def fp32_region(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.autocast(device_type=_device_type(args, kwargs), enabled=False):
            return fn(*_cast(args), **_cast(kwargs))

    return wrapper


def cast_outputs_fp32(res):
    """Cast floating tensors of a (possibly nested) result to float32."""
    return _cast(res)
