"""跟踪策略示例。只对相邻帧的有效射线给出双向行号和置信度。"""

import numpy as np

from .codec import make_response, read_request
from .track_checks import AMBIGUOUS, BORN, ENDED, MATCHED, TX_CONFLICT, status_codes

__all__ = (
    "MATCHED",
    "BORN",
    "ENDED",
    "AMBIGUOUS",
    "TX_CONFLICT",
    "track_input",
    "propose",
    "mutual",
    "narrow",
)


def track_input(packet):
    batch = read_request(packet)
    if batch.header["stage"] != "track/1":
        raise ValueError("需要相邻快照的射线跟踪请求")
    return batch


def _reply(packet, a, peer_rows, confidence):
    if (
        type(peer_rows) is not np.ndarray
        or peer_rows.shape != a["source_rows"].shape
        or peer_rows.dtype.str != "<i8"
    ):
        raise ValueError("请为每条源行提供对端源行号或缺侧标记")
    return make_response(
        packet,
        dict(
            source_rows=a["source_rows"],
            peer_rows=peer_rows,
            status=status_codes(a, peer_rows),
            confidence=confidence,
        ),
    )


def propose(packet, peer_rows, confidence):
    """每一行对应一条有效源行。两侧均须填写，未采用的候选仍保留为生灭或歧义。"""
    return _reply(packet, track_input(packet).arrays, peer_rows, confidence)


def _suggested(packet, limit):
    a = track_input(packet).arrays
    rows = a["source_rows"]
    peer = a["suggested_peer"].copy()
    i = np.flatnonzero(peer >= 0)
    order = np.argsort(rows)
    j = order[np.searchsorted(rows[order], peer[i])]
    distance = np.linalg.norm(a["geometry"][i] - a["geometry"][j], axis=1)
    if not a["stationary"][0]:
        peer[i[distance > limit]] = -1
    # 仅为几何接近程度，不能用它代替宿主的独立匹配功率。
    score = np.zeros(len(rows), dtype="<f8")
    score[i] = np.where(peer[i] < 0, 0.0, 1.0 / (1.0 + distance))
    return _reply(packet, a, peer, score)


def mutual(packet):
    """接受宿主原有的双向唯一近邻及静止多重集核对结果。"""
    return _suggested(packet, 1.0 + 1e-12)


def narrow(packet):
    """鉴别示例。移动段仅采用联合距离不超过原容差一半的建议。"""
    return _suggested(packet, 0.5)
