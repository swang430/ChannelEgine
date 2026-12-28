"""逐径关联的公共数值约束。算法不能自行指定轨迹号、物理身份或匹配功率。"""

import math

import numpy as np

MATCHED, BORN, ENDED, AMBIGUOUS, TX_CONFLICT = range(1, 6)


def status_codes(a, peers):
    """歧义保留在证据中。未续接时，实际演进仍按右侧出生、左侧消失处理。"""
    left = np.arange(len(peers)) < a["left_count"][0]
    absent = np.where(a["ambiguous"] != 0, AMBIGUOUS, np.where(left, ENDED, BORN))
    return np.where(peers >= 0, MATCHED, absent).astype("<i8")


def _pairs(a, peers):
    rows = a["source_rows"]
    if np.any(peers < -1):
        raise ValueError("对端行号只能使用原行号或缺侧标记")
    ii = np.flatnonzero(peers >= 0)
    order = np.argsort(rows)
    where = np.searchsorted(rows[order], peers[ii])
    if np.any(where >= len(rows)):
        raise ValueError("关联超出所给源行")
    jj = order[where]
    n = a["left_count"][0]
    if (
        not np.array_equal(rows[jj], peers[ii])
        or np.any((ii < n) == (jj < n))
        or not np.array_equal(peers[jj], rows[ii])
    ):
        raise ValueError("相邻帧关联必须一一对应、双向一致且属于不同帧")
    if np.any(a["channel_type"][ii] != a["channel_type"][jj]):
        raise ValueError("不能跨射线类型关联")
    with np.errstate(over="ignore", invalid="ignore"):
        distance = np.linalg.norm(a["geometry"][ii] - a["geometry"][jj], axis=1)
    if not np.all(distance <= 1 + 1e-12):
        raise ValueError("候选超出宿主的时延与方向联合容差")
    return ii, jj


def track_inputs(a):
    rows = a["source_rows"]
    n = a["left_count"][0]
    if (
        len(a["port_keys"]) != 1
        or int(a["port_keys"][0, 0]) + 1 != int(a["right_frame"][0])
        or not 0 <= n <= len(rows)
        or a["stationary"][0] not in (0, 1)
        or a["duration_s"][0] <= 0
    ):
        raise ValueError("需要一条链路的相邻帧、正段长和有效停留标志")
    previous = a["previous_track"]
    if (
        np.any(rows < 0)
        or np.unique(rows).size != len(rows)
        or np.any(a["local_group"] < 0)
        or np.any(previous[:n] < 0)
        or np.unique(previous[:n]).size != n
        or np.any(previous[n:] != -1)
    ):
        raise ValueError("源行、簇号或左端的长期轨迹无效")
    for part in (a["component"][:n], a["component"][n:]):
        if np.any(part < 0) or np.unique(part).size != len(part):
            raise ValueError("同一端口和源帧中分量必须唯一")
    kind = a["channel_type"]
    if np.any(kind < 0) and not np.all(kind == -1):
        raise ValueError("同一关联请求的射线类型须成对提供或全部缺省")
    az = a["angle_limit_deg"][0]
    delay = a["delay_s"]
    scale = a["delay_limit_s"][0]
    origin = a["delay_origin_s"][0]
    if (
        not 0 < az <= 180
        or scale <= 0
        or origin < 0
        or np.any(delay < origin)
        or np.any(a["power"] <= 0)
    ):
        raise ValueError("射线功率、容差或时延无效")
    points = a["geometry"]
    with np.errstate(over="ignore", invalid="ignore"):
        chord = 2 * math.sin(math.radians(float(az)) / 2)
        norms = np.linalg.norm(points[:, 1:].reshape(-1, 3) * chord, axis=1)
        if (
            not chord
            or not np.all(np.abs(norms - 1) <= 1e-12)
            or not np.allclose(
                points[:, 0], (delay - origin) / scale, rtol=1e-12, atol=1e-12
            )
        ):
            raise ValueError("几何列与时延或方向容差不符")
    peer = a["suggested_peer"]
    uncertain = a["ambiguous"]
    if np.any((uncertain != 0) & ((uncertain != 1) | (peer >= 0))):
        raise ValueError("宿主未解歧义和已配对行重叠或标志无效")
    _pairs(a, peer)


def track_output(a, b):
    if not np.array_equal(a["source_rows"], b["source_rows"]):
        raise ValueError("关联源行遗漏、重复或错序")
    peers = b["peer_rows"]
    ii, jj = _pairs(a, peers)
    if a["stationary"][0] and not np.array_equal(peers, a["suggested_peer"]):
        raise ValueError("静止段不能替换宿主核对的端点对应")
    if not np.array_equal(b["status"], status_codes(a, peers)):
        raise ValueError("提议的出生、消失、未解歧义或关联标志与源行不符")
    score = b["confidence"]
    if (
        np.any((score < 0) | (score > 1))
        or np.any((peers < 0) != (score == 0))
        or not np.array_equal(score[ii], score[jj])
    ):
        raise ValueError("关联置信度须双向一致，缺侧取零，已关联取大于零且不超过一")
