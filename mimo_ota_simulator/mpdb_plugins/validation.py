"""各阶段的局部守恒与归属检查，独立于具体算法。"""

import itertools
from collections.abc import Mapping

import numpy as np

from .contracts import MAX_TAPS
from .evolve_checks import evolution_input, evolution_output
from .track_checks import track_inputs, track_output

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
        raise ValueError("端口预算应在 1 至 24 之间")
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


def _cluster_inputs(a):
    ports = a["port_keys"]
    rows = a["source_rows"]
    kinds = a["source_kind"]
    limits = a["group_limit"]
    if (
        np.any(ports[:, 0] != ports[0, 0])
        or np.any(kinds != kinds[0])
        or not 0 <= kinds[0] <= 3
    ):
        raise ValueError("帧号或聚簇来源不一致")
    if np.any((limits < 1) | (limits > MAX_TAPS)) or np.any(limits != limits[0]):
        raise ValueError("同一帧需要一致的有效聚簇上限")
    _offsets(a["row_offsets"], len(rows), len(rows))
    if np.any(rows < 0) or len(np.unique(rows)) != len(rows):
        raise ValueError("源行号重复或为负")
    if (
        np.any(a["channel_type"] < -1)
        or np.any(a["delay_s"] < 0)
        or np.any(a["power"] < 0)
    ):
        raise ValueError("类型码、时延或功率无效")
    for key in ("arrival_deg", "departure_deg"):
        az, zen = a[key].T
        if np.any((az < 0) | (az >= 360) | (zen < 0) | (zen > 180)):
            raise ValueError("方位角或天顶角越界")
    prior = a["source_group"]
    if np.any(prior < -1) or (
        np.any(prior != -1) if kinds[0] == 0 else np.any(prior[a["power"] > 0] < 0)
    ):
        raise ValueError("缺少有效源行的成员依据或无表时携带了原簇号")


def _cluster_output(a, b):
    if not np.array_equal(b["source_rows"], a["source_rows"]):
        raise ValueError("聚簇源行有遗漏、重复或错位")
    labels = b["local_group"]
    if np.any((labels < -1) | (labels >= MAX_TAPS)) or np.any(
        (labels == -1) != (a["power"] == 0)
    ):
        raise ValueError("局部簇号越界，或有效行与静默行未一一对应")
    for i, (start, end) in enumerate(itertools.pairwise(a["row_offsets"])):
        local = labels[start:end]
        if len(np.unique(local[local >= 0])) > a["group_limit"][i]:
            raise ValueError("链路聚簇数超过上限")


def record_keys(a: Arrays):
    if "row_keys" in a:
        return a["row_keys"].tolist()
    return [tuple(k) for k in a["port_keys"].tolist()]


def validate_decision(a: Arrays, b: Arrays | None = None) -> None:
    """在字段、类型、形状、数值有限性已检查后调用。a 来自宿主，b 为对应回包。"""
    if "elapsed_s" in a:
        if b is None:
            evolution_input(a)
        else:
            evolution_output(a, b)
        return
    if b is None:
        keys = a["row_keys"] if "row_keys" in a else a["port_keys"]
        if np.any(keys < 0) or len(set(record_keys(a))) != len(keys):
            raise ValueError("行键或段与端口组合重复或为负")
        if "group_limit" in a:
            _cluster_inputs(a)
        elif "previous_track" in a:
            track_inputs(a)
        elif "tap_limit" in a:
            _tap_inputs(a)
        else:
            for name in ("direction", "probe_direction"):
                vectors = a[name]
                if np.any(np.abs(vectors) > 1 + 1e-12) or np.any(
                    np.abs(np.linalg.norm(vectors, axis=1) - 1) > 1e-12
                ):
                    raise ValueError("来波和物理探头方向必须为单位向量")
        return

    if "group_limit" in a:
        _cluster_output(a, b)
        return
    if "previous_track" in a:
        track_output(a, b)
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
