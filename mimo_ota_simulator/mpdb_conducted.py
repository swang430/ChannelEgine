"""下行传导的逐射线参考与同源固定成员基线。H 已含天线和载频相位。"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .channel_comparison import _real
from .mpdb_clock import Timeline, plan_timeline
from .mpdb_evolution import _adjacent, _Edge, _ray_match, _times, _transition
from .mpdb_evolve_stage import freeze_assignments
from .mpdb_tracking import attach_tracking, select_matches
from .mpdb_tracks import _coherent_sum, _needs_denser_input


@dataclass(frozen=True)
class Members:
    # 按参考射线列排列。-1 只表示该端没有源行或所属的簇轨迹。
    duration_s: float
    left_rows: np.ndarray
    right_rows: np.ndarray
    left_groups: np.ndarray
    right_groups: np.ndarray


@dataclass(frozen=True)
class Conducted:
    timeline: Timeline
    members: tuple[Mapping[tuple[int, int], Members], ...]


@dataclass(frozen=True)
class GroupSamples:
    groups: np.ndarray
    coefficients: np.ndarray
    delay_s: np.ndarray


def _side(link, index):
    # index 是端点非零 H 子表的下标。额外的末行只供 -1 引用，兼容整口无射线。
    active = link.rays["h"] != 0

    def col(key, default):
        return np.append(link.rays[key][active], default)[index]

    tracks = np.fromiter(
        (link.tracks[k] for k in link.rays["labels"][active]), np.int64
    )
    return (
        col("row_ids", -1),
        np.append(tracks, -1)[index],
        col("h", 0j),
        col("delay", 0.0),
        col("doppler", 0.0),
    )


def _edge(a, b):
    present = a[0] >= 0
    delay = np.where(present, a[3], b[3])
    fd = np.where(present, a[4], b[4])
    return _Edge(a[2][:, None], delay, fd, abs(fd), present)


def _fraction(power, matched):
    total = math.fsum(power)
    return math.fsum(power[matched]) / total if total else None


def _stationary_order(link, points):
    active = link.rays["h"] != 0
    # 使用匹配器已经统一的方向（整周和两极等价）以及两侧都有的类型码。
    columns = [link.rays["h"][active], link.rays["delay"][active], *points[:, 1:].T]
    order = np.lexsort(columns)
    return order, [c[order] for c in columns]


def _connect(
    a,
    b,
    duration,
    delay_limit_s,
    angle_limit_deg,
    stationary,
    prior,
    *,
    frame,
    port,
    track,
):
    x, y, i, j, typed = _ray_match(a, b, "h", delay_limit_s, angle_limit_deg)
    old, new = len(x[1]), len(y[1])
    if (
        stationary
        and len(i) < old == new
        and all(not link.rays["doppler"][link.rays["h"] != 0].any() for link in (a, b))
    ):
        # 停留时允许完全相同的射线多重集换序。保留重复次数，不用于移动段消歧。
        li, lc = _stationary_order(a, x[0])
        ri, rc = _stationary_order(b, y[0])
        if all(np.array_equal(m, n) for m, n in zip(lc, rc, strict=True)):
            i, j = li, ri
    proof = None
    if track is not None:
        previous = (
            x[2] if prior is None else np.array([prior[k] for k in x[2]], dtype="<i8")
        )
        i, j, proof = select_matches(
            track,
            frame,
            port,
            (a, b),
            (x, y),
            (i, j, typed),
            duration=duration,
            stationary=stationary,
            delay_limit_s=delay_limit_s,
            angle_limit_deg=angle_limit_deg,
            incident=False,
            previous=previous,
        )
    # 左端原顺序接右端新生行。歧义射线保留各自的生灭，不用同列位置猜身份。
    born = np.ones(new, bool)
    born[j] = False
    size = old + int(born.sum())
    left = np.full(size, -1, dtype=int)
    right = np.full(size, -1, dtype=int)
    left[:old] = np.arange(old)
    right[i] = j
    right[old:] = np.flatnonzero(born)
    l, r = _side(a, left), _side(b, right)
    members = Members(duration, l[0], r[0], l[1], r[1])
    previous, current = _fraction(x[1], i), _fraction(y[1], j)
    floor = min(previous, current) if None not in (previous, current) else None
    events = {
        "previous_fraction": previous,
        "current_fraction": current,
        "matched_floor": floor,
        "needs_denser_input": _needs_denser_input(floor),
        "same_type_required": typed,
        "matched": len(i),
        "born": new - len(i),
        "ended": old - len(i),
    }
    ids = np.where(l[0] >= 0, l[0], r[0])
    if prior is not None:
        ids[:old] = [prior[row] for row in l[0][:old]]
    link = _transition(ids, events, _edge(l, r), _edge(r, l), duration, anchored=True)
    return attach_tracking(link, proof, l[0], r[0]), members


def plan_conducted(frames, *, delay_limit_s, angle_limit_deg, track=None, **clock):
    """传入 track_frames 的同一次 H 跟踪及 plan_timeline 参数。时钟按未合并的射线计算。"""
    members = []
    tracks = {}

    def connect(left, right, *, duration_s, stationary):
        _adjacent(left, right)
        if left.power_basis != "h":
            raise ValueError("传导参考需要包含两端天线响应的 H")
        links = {}
        pair = {}
        for port, link in left.links.items():
            links[port], pair[port] = _connect(
                link,
                right.links[port],
                duration_s,
                delay_limit_s,
                angle_limit_deg,
                stationary,
                tracks.get(port),
                frame=left.frame_id,
                port=port,
                track=track,
            )
            rows = pair[port].right_rows
            present = rows >= 0
            tracks[port] = dict(
                zip(rows[present], links[port].tracks[present], strict=True)
            )
        members.append(pair)
        return links

    timeline = plan_timeline(frames, _connect=connect, **clock)
    return Conducted(timeline, freeze_assignments(timeline, members))


def _sum(z):
    # 与跟踪锚点相同，强径相消时应保留弱径。
    total = np.sum(z, axis=1)
    for k in np.flatnonzero(abs(total) < 1e-6 * abs(z).sum(axis=1)):
        total[k] = _coherent_sum(z[k])
    return total


def _power_delay(amplitudes, delays):
    # 先将幅度归一化，再按逐射线非相干功率加权。用相对时延求和，
    # 保证相同时延的组不会因功率或成员数不同出现末位差，导致误换槽。
    scale = amplitudes.max(axis=1, keepdims=True)
    power = np.zeros_like(amplitudes)
    np.divide(amplitudes, scale, out=power, where=scale > 0)
    power **= 2
    total = power.sum(axis=1, keepdims=True)
    np.divide(power, total, out=power, where=total > 0)
    origin = delays.min(axis=1, keepdims=True, where=power > 0, initial=np.inf)
    origin[total == 0] = 0
    return origin[:, 0] + (power * (delays - origin)).sum(axis=1)


def fixed_groups(paths, members, elapsed_s):
    """按两端固定成员表归并。跨组时只在两个归属间平滑转交同一条已演进的射线。"""
    t = _times(elapsed_s)
    a, b = members.left_groups, members.right_groups
    if (
        t[0] < 0
        or t[-1] > members.duration_s
        or paths.coefficients.shape != (len(t), len(a), 1)
        or paths.delay_s.shape != (len(t), len(a))
        or b.shape != a.shape
        or np.any((a < 0) & (b < 0))
    ):
        raise ValueError("传导时刻、射线或成员表不匹配")
    u = t[:, None] / members.duration_s
    s = u * u * (3 - 2 * u)
    # 单侧射线已由演进器淡入淡出，归属权重保持 1。
    start, stop = np.where(a < 0, b, a), np.where(b < 0, a, b)
    groups = np.union1d(start, stop)
    coeff = np.zeros((len(t), len(groups)), complex)
    delay = np.zeros(coeff.shape)
    h = paths.coefficients[..., 0]
    for col, track in enumerate(groups):
        mask = (start == track) | (stop == track)
        w = (1 - s) * (start[mask] == track) + s * (stop[mask] == track)
        # 布尔列选择可能返回列优先数组。固定沿连续的射线轴归并，避免分块改变舍入顺序。
        z = np.ascontiguousarray(h[:, mask])
        delays = np.ascontiguousarray(paths.delay_s[:, mask])
        coeff[:, col] = _sum(z * w)
        delay[:, col] = _power_delay(abs(z) * np.sqrt(w), delays)
    if not np.isfinite(coeff).all() or not np.isfinite(delay).all():
        raise ValueError("固定分组结果超出可表示范围")
    return GroupSamples(groups, coeff, delay)


def responses(coefficients, delay_s, offsets_hz):
    """分块计算 (行, 频偏) 频响。频偏以 Hz 计，不能逐端口移动时延零点。"""
    z = np.asarray(coefficients, complex)
    tau, f = _real(delay_s, "时延"), _real(offsets_hz, "频偏")
    if (
        z.ndim != 2
        or z.shape != tau.shape
        or not np.isfinite(z).all()
        or np.any(tau < 0)
        or f.ndim != 1
        or not len(f)
    ):
        raise ValueError("需要同形的二维复系数和非负时延，以及一维频偏")
    out = np.empty((len(z), len(f)), complex)
    for k, offset in enumerate(f):
        out[:, k] = _sum(z if offset == 0 else z * np.exp(-2j * np.pi * offset * tau))
    if not np.isfinite(out).all():
        raise ValueError("频响超过可表示范围")
    return out


def port_phase_errors(reference, candidate):
    """首轴为端口。按端口对字典序返回绝对相位差（度）。NaN 仅表示参考过弱。"""
    ref, test = (np.asarray(v, complex) for v in (reference, candidate))
    if (
        ref.ndim < 2
        or len(ref) == 0
        or test.shape != ref.shape
        or not np.isfinite(ref).all()
        or not np.isfinite(test).all()
    ):
        raise ValueError("端口复响应必须同形且为有限值")
    magnitude = abs(ref)
    if not np.isfinite(magnitude).all():
        raise ValueError("端口幅度超出范围")
    valid = (magnitude > 0) & (magnitude >= magnitude.max(axis=0) * math.sqrt(0.001))
    i, j = np.triu_indices(len(ref), 1)
    delta = np.angle(test) - np.angle(ref)
    wrapped = (np.degrees(delta[i] - delta[j]) + 180) % 360 - 180
    missing = (test[i] == 0) | (test[j] == 0)
    return np.where(valid[i] & valid[j], np.where(missing, 180, abs(wrapped)), np.nan)
