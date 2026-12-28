"""传导交接与 PFS 功率份额的局部守恒检查，完全独立于具体算法。"""

import itertools
from collections.abc import Mapping

import numpy as np

from .contracts import MAX_TAPS

Arrays = Mapping[str, np.ndarray]


def _offsets(offsets: np.ndarray, count: int, limits: np.ndarray) -> None:
    # 先限在本地数组范围内再相减，防止 int64 绕回。
    if (
        offsets[0] != 0
        or offsets[-1] != count
        or np.any((offsets < 0) | (offsets > count))
    ):
        raise ValueError("偏移量必须完整覆盖数组")
    sizes = np.diff(offsets)
    if np.any((sizes < 0) | (sizes > limits)):
        raise ValueError("偏移量逆序或组数超出端口预算")


def _groups(a: Arrays, side: str, i: int) -> set[int]:
    start, end = a[side + "_offsets"][i : i + 2]
    groups = set(a[side + "_group_id"][start:end].tolist())
    if len(groups) != end - start:
        raise ValueError(f"端口记录 {i} 的 {side} 组号重复")
    return groups


def _tap_inputs(a: Arrays) -> None:
    k = a["tap_limit"]
    if np.any((k < 1) | (k > MAX_TAPS)):
        raise ValueError("传导端口预算应在 1 至 24 之间")
    for side in ("left", "right"):
        group = a[side + "_group_id"]
        _offsets(a[side + "_offsets"], len(group), k)
        if (
            np.any(group < 0)
            or np.any(a[side + "_amplitude"] < 0)
            or np.any(a[side + "_delay_s"] < 0)
        ):
            raise ValueError("输入组号、幅度和时延必须非负")
        for i in range(len(k)):
            _groups(a, side, i)


def _tap_output(a: Arrays, b: Arrays) -> None:
    offsets, pairs = b["pair_offsets"], b["pairs"]
    _offsets(offsets, len(pairs), a["tap_limit"])
    if np.any(pairs < -1) or np.any((pairs == -1).all(axis=1)):
        raise ValueError("每对交接最多只允许一侧为 −1")
    for i, (start, stop) in enumerate(itertools.pairwise(offsets)):
        part = pairs[start:stop]
        left, right = _groups(a, "left", i), _groups(a, "right", i)
        for col, expected in enumerate((left, right)):
            present = part[:, col]
            present = present[present >= 0].tolist()
            if len(present) != len(expected) or set(present) != expected:
                raise ValueError(f"端口记录 {i} 有遗漏、重复或串组")
        kept = {x for x, y in part.tolist() if x == y}
        if kept != left & right:
            raise ValueError(f"端口记录 {i} 的共同组必须保持原对应")


def record_keys(a: Arrays):
    if "row_keys" in a:
        return a["row_keys"].tolist()
    return [tuple(k) for k in a["port_keys"].tolist()]


def validate_decision(a: Arrays, b: Arrays | None = None) -> None:
    """在字段、类型、形状、数值有限性已检查后调用。a 来自宿主，b 为对应回包。"""
    if b is None:
        keys = a["row_keys"] if "row_keys" in a else a["port_keys"]
        if np.any(keys < 0) or len(set(record_keys(a))) != len(keys):
            raise ValueError("行键或段与端口组合重复或为负")
        if "tap_limit" in a:
            _tap_inputs(a)
        else:
            for name in ("direction", "probe_direction"):
                vectors = a[name]
                if np.any(np.abs(vectors) > 1 + 1e-12) or np.any(
                    np.abs(np.linalg.norm(vectors, axis=1) - 1) > 1e-12
                ):
                    raise ValueError("来波和物理探头方向必须为单位向量")
        return

    if "tap_limit" in a:
        _tap_output(a, b)
        return
    if not np.array_equal(b["row_keys"], a["row_keys"]):
        raise ValueError("PFS 行键或顺序与输入不符")
    w = b["power_share"]
    if (
        np.any(w < 0)
        or np.any(w > 1 + 1e-12)
        or np.any(np.abs(w.sum(axis=1) - 1) > 1e-12)
    ):
        raise ValueError("PFS 功率份额须非负且每行和与 1 的差不超过 1e-12")
