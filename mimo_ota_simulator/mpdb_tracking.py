"""逐段整理原件关联。轴顺序、长期轨迹、跨口冲突及实际功率由宿主负责。"""

from dataclasses import dataclass, replace
from hashlib import sha256
from secrets import token_hex

import numpy as np

from .mpdb_plugins import Packet, make_request, read_response
from .mpdb_plugins.contracts import MAX_RECORDS
from .mpdb_plugins.track import TX_CONFLICT


@dataclass(frozen=True)
class TrackEvidence:
    # 所有数组按左侧有效源行、右侧有效源行排列。最终列号和轨迹见 Members / ProbeMap 与 LinkTransition。
    input_sha256: str
    decision_sha256: str
    left_count: int
    source_rows: np.ndarray
    component: np.ndarray
    previous_track: np.ndarray
    ambiguous: np.ndarray
    proposed_peer: np.ndarray
    confidence: np.ndarray
    status: np.ndarray


def _digest(arrays, domain):
    h = sha256(domain)
    for key in sorted(arrays):
        col = arrays[key]
        h.update(f"{key}/{col.shape}/{col.dtype.str}".encode())
        h.update(col)
    return h


def select_matches(
    strategy,
    frame,
    port,
    links,
    points,
    match,
    *,
    duration,
    stationary,
    delay_limit_s,
    angle_limit_deg,
    incident,
    previous,
    components=None,
):
    """一次提供一个区段、一个发收对的全部有效行。空链路也交换确认。"""
    if not callable(strategy):
        raise ValueError("需要明确的逐径关联策略")
    x, y = points
    i, j, typed = match
    n = len(x[2])
    if n + len(y[2]) > MAX_RECORDS:
        raise ValueError("相邻帧同一链路的有效源行超过整段跟踪配额")
    rows = np.concatenate([x[2], y[2]]).astype("<i8")
    peer = np.full(len(rows), -1, dtype="<i8")
    peer[i] = y[2][j]
    peer[n + j] = x[2][i]
    near = np.concatenate([x[3], y[3]])
    basis = "incident" if incident else "h"
    profile = "ota_pfs" if incident else "conducted_dynamic"
    masks = [
        (link.rays[basis] != 0).any(axis=1) if incident else link.rays[basis] != 0
        for link in links
    ]

    def column(key):
        return np.concatenate(
            [link.rays[key][mask] for link, mask in zip(links, masks, strict=True)]
        )

    if not np.array_equal(rows, column("row_ids")):
        raise ValueError("有效射线和匹配器源行次序不一致")
    origin = min(link.rays["delay"].min(initial=np.inf) for link in links)
    if not np.isfinite(origin):
        origin = 0.0
    if max(int(frame) + 1, *port) > np.iinfo(np.int64).max:
        raise ValueError("跟踪帧或端口超出 int64 范围")
    arrays = dict(
        port_keys=np.array([(frame, *port)], dtype="<i8"),
        right_frame=np.array([int(frame) + 1], dtype="<i8"),
        left_count=np.array([n], dtype="<i8"),
        stationary=np.array([stationary], dtype="<i8"),
        duration_s=np.array([duration], dtype="<f8"),
        delay_limit_s=np.array([delay_limit_s], dtype="<f8"),
        angle_limit_deg=np.array([angle_limit_deg], dtype="<f8"),
        delay_origin_s=np.array([origin], dtype="<f8"),
        source_rows=rows,
        component=rows
        if components is None
        else np.concatenate(components).astype("<i8"),
        previous_track=np.concatenate(
            [previous, np.full(len(rows) - n, -1, dtype="<i8")]
        ).astype("<i8"),
        local_group=column("labels").astype("<i8"),
        channel_type=column("channel_type").astype("<i8")
        if typed
        else np.full(len(rows), -1, dtype="<i8"),
        geometry=np.ascontiguousarray(
            np.vstack([x[0][:, :7], y[0][:, :7]]), dtype="<f8"
        ),
        delay_s=column("delay").astype("<f8"),
        doppler_hz=column("doppler").astype("<f8"),
        power=np.concatenate([x[1], y[1]]).astype("<f8"),
        suggested_peer=peer,
        ambiguous=(near & (peer < 0)).astype("<i8"),
    )
    identity = _digest(arrays, f"{profile}/track/1".encode())
    packet = make_request(
        stage="track/1",
        profile=profile,
        task_id=token_hex(16),
        input_sha256=identity.hexdigest(),
        sequence=0,
        start=0,
        stop=1,
        total=1,
        arrays=arrays,
    )
    reply = strategy(packet)
    if type(reply) is not Packet:
        raise ValueError("跟踪策略未返回阶段数据包")
    b = read_response(packet, reply).arrays
    for a in arrays.values():
        a.flags.writeable = False
    proof = TrackEvidence(
        identity.hexdigest(),
        _digest(b, identity.digest()).hexdigest(),
        n,
        b["source_rows"],
        arrays["component"],
        arrays["previous_track"],
        arrays["ambiguous"],
        b["peer_rows"],
        b["confidence"],
        b["status"],
    )
    taken = np.flatnonzero(proof.proposed_peer[:n] >= 0)
    order = np.argsort(y[2])
    paired = order[np.searchsorted(y[2][order], proof.proposed_peer[taken])]
    return taken, paired, proof


def attach_tracking(link, proof, left, right, *, incident=False):
    """按源行回查实际轨迹，不能把未被跨口一致性检查接受的提议计入匹配。"""
    if proof is None:
        return link
    if (
        left.shape != right.shape
        or link.tracks.shape != left.shape
        or np.any(left < -1)
        or np.any(right < -1)
        or np.any((left < 0) & (right < 0))
        or np.any(link.tracks < 0)
        or len(np.unique(link.tracks)) != len(left)
    ):
        raise ValueError("轨迹号、端点行或列数无效")
    n = proof.left_count
    rejected = np.zeros(len(proof.source_rows), bool)
    for side, other, part in (
        (left, right, slice(None, n)),
        (right, left, slice(n, None)),
    ):
        order = np.argsort(side)
        active = order[side[order] >= 0]
        source = proof.source_rows[part]
        permutation = np.argsort(source)
        if not np.array_equal(side[active], source[permutation]):
            raise ValueError("实际轨迹重复或遗漏有效射线")
        where = np.empty_like(active)
        where[permutation] = active
        if side is left and not np.array_equal(
            link.tracks[where], proof.previous_track[:n]
        ):
            raise ValueError("相邻两段的长期轨迹发生重置")
        selected = other[where]
        different = selected != proof.proposed_peer[part]
        if different.any() and (not incident or np.any(selected[different] >= 0)):
            raise ValueError("存在未提议的射线关联或传导决策未应用")
        rejected[part] = different
    if rejected.any():
        status = np.where(rejected, TX_CONFLICT, proof.status)
        status.flags.writeable = False
        proof = replace(proof, status=status)
    return replace(link, tracking=proof)
