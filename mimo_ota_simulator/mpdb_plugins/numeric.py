"""宿主与可独立安装的整段算法共用的数值约束和相干求和。"""

import math
from numbers import Integral

import numpy as np


def _identifier(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _coherent_sum(column):
    # 强径相消后仍需保留弱径。停留和移动段共用同一复数锚点，不能依赖源行排列。
    return complex(math.fsum(column.real), math.fsum(column.imag))


def _port_list(ports):
    keys = list(ports)
    if (
        not keys
        or any(
            not isinstance(p, tuple) or len(p) != 2 or not all(map(_identifier, p))
            for p in keys
        )
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("需要唯一的收发端口对")
    return sorted(keys)


def _sum(z):
    # 与跟踪锚点相同，强径相消时应保留弱径。
    total = np.sum(z, axis=1)
    for k in np.flatnonzero(abs(total) < 1e-6 * abs(z).sum(axis=1)):
        total[k] = _coherent_sum(z[k])
    return total


def _real(value, name):
    a = np.asarray(value)
    if np.iscomplexobj(a) or a.dtype.kind not in "iuf":
        raise ValueError(f"{name}必须为实数")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}必须为有限数值")
    return a
