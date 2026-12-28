"""动态统计 PFS。初相只按来波轨迹和物理探头分配，不随源行、发射口或分块改变。"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from .mpdb_clock import SampleBlock, Timeline, plan_timeline
from .mpdb_conducted import _fraction
from .mpdb_evolution import _adjacent, _Edge, _ray_match, _times, _transition
from .mpdb_evolve_stage import _frozen, freeze_assignments
from .mpdb_incident import IncidentTarget, incident_target
from .mpdb_pfs import METHOD, phase_stream, power_shares
from .mpdb_tracking import attach_tracking, select_matches
from .mpdb_tracks import _identifier, _needs_denser_input
from .probe_mapping import independent_phases

Port = tuple[int, int]


@dataclass(frozen=True)
class ProbeMap:
    """与同段同端口的 LinkTransition.tracks 逐列对应。缺侧的行号和簇号记 -1。"""

    duration_s: float
    tracks: np.ndarray
    left_rows: np.ndarray
    right_rows: np.ndarray
    left_labels: np.ndarray
    right_labels: np.ndarray
    left_direction: np.ndarray
    right_direction: np.ndarray
    start_power: np.ndarray
    stop_power: np.ndarray

    def amplitudes(self, elapsed_s, probe):
        """(时刻, 射线)。端点间平滑转移探头功率，开方后才乘复场。"""
        if not _identifier(probe) or probe >= self.start_power.shape[1]:
            raise ValueError("物理探头编号无效")
        t = _times(elapsed_s)
        if t[0] < 0 or t[-1] > self.duration_s:
            raise ValueError("探头取样时刻超出当前区段")
        u = t[:, None] / self.duration_s
        # 正余弦互补功率。权重为零的侧也要有零斜率，防止候选切换时突跳。
        s = u * u * (3 - 2 * u)
        a = np.cos(np.pi / 2 * s) ** 2
        a[u == 1] = 0
        b = np.sin(np.pi / 2 * s) ** 2
        return np.sqrt(a * self.start_power[:, probe] + b * self.stop_power[:, probe])

    def _apply(self, field, elapsed_s, probe, phases):
        amp = self.amplitudes(elapsed_s, probe)
        rotation = np.exp(1j * phases[self.tracks, probe])
        return field * amp[:, :, None] * rotation[:, None]


@dataclass(frozen=True)
class PfsBlock:
    sample: SampleBlock
    mappings: Mapping[Port, ProbeMap]
    elapsed_s: np.ndarray
    phase_rad: np.ndarray

    def coefficients(self, port, probe):
        """(时刻, 射线, θ/φ)。时延、频移从 sample.paths[port] 读取。"""
        return self.mappings[port]._apply(
            self.sample.paths[port].coefficients, self.elapsed_s, probe, self.phase_rad
        )


@dataclass(frozen=True)
class PfsRoute:
    timeline: Timeline
    mappings: tuple[Mapping[Port, ProbeMap], ...]
    track_count: int
    num_probes: int
    method = METHOD
    physical_identity = "unverified"

    def dense(self):
        return replace(self, timeline=self.timeline.dense())

    def realize(self, seed):
        phases = independent_phases(
            phase_stream(seed), (self.track_count, self.num_probes), start=0.0
        )
        if self.timeline.evolution_clock_sha256 is not None:
            phases = _frozen(phases)
        else:
            phases.flags.writeable = False
        return PfsPlayback(self, int(seed), phases)


@dataclass(frozen=True)
class PfsPlayback:
    route: PfsRoute
    seed: int
    phase_rad: np.ndarray

    def blocks(self, max_rows):
        """连续写出，分块不消耗随机数。只保留当前块的未压缩源场。"""
        clock = self.route.timeline
        for block in clock.blocks(max_rows):
            i = block.segment_index
            yield PfsBlock(
                block,
                self.route.mappings[i],
                block.times_s - clock.segments[i].start_s,
                self.phase_rad,
            )

    def sample(self, index, port, probe, elapsed_s):
        """直接取指定段的同一实现。允许取闭区间右端以交叉核对相邻段。"""
        if not _identifier(index) or index >= len(self.route.mappings):
            raise ValueError("区段编号无效")
        link = self.route.timeline.segments[index].links[port]
        return self.route.mappings[index][port]._apply(
            link.sample(elapsed_s).coefficients, elapsed_s, probe, self.phase_rad
        )


@dataclass(frozen=True)
class _Frame:
    target: IncidentTarget
    power: np.ndarray
    ports: tuple[set, ...]

    @classmethod
    def prepare(cls, frame, chamber, source, policy):
        t = incident_target(frame, **source)
        ports = tuple(set() for _ in range(t.component.max(initial=-1) + 1))
        for c, k in zip(t.component, t.tx_index, strict=True):
            ports[c].add(k)
        return cls(t, power_shares(t, chamber, **policy), ports)


def _stationary(link, points):
    # 静止时只接受完全相同的多重集。相同几何下再用入射场区分重复射线。
    r = link.rays
    idx = (r["incident"] != 0).any(axis=1)
    cols = [*r["incident"][idx].T, r["delay"][idx], *points[:, 1:].T]
    order = np.lexsort(cols)
    return order, [c[order] for c in cols]


def _correspond(a, b, left, right, limits, stationary, *, duration, tracks, track):
    """先逐口匹配，再要求同一分量在所有同时出现的口上一致。"""
    pairs = defaultdict(set)
    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    typed = {}
    proposals = {}
    for k, tx in enumerate(a.target.transmitters):
        port = (tx, a.target.receiver)
        l, r = left.links[port], right.links[port]
        x, y, i, j, typed[port] = _ray_match(l, r, "incident", **limits)
        if (
            stationary
            and len(x[1]) == len(y[1])
            and all(
                not link.rays["doppler"][(link.rays["incident"] != 0).any(axis=1)].any()
                for link in (l, r)
            )
        ):
            li, lc = _stationary(l, x[0])
            ri, rc = _stationary(r, y[0])
            if all(np.array_equal(m, n) for m, n in zip(lc, rc, strict=True)):
                i, j = li, ri
        if track is not None:
            first = a.target.component[np.searchsorted(a.target.row_ids, x[2])]
            last = b.target.component[np.searchsorted(b.target.row_ids, y[2])]
            i, j, proposals[port] = select_matches(
                track,
                left.frame_id,
                port,
                (l, r),
                (x, y),
                (i, j, typed[port]),
                duration=duration,
                stationary=stationary,
                incident=True,
                previous=tracks[first],
                components=(first, last),
                **limits,
            )
        prev = a.target.component[np.searchsorted(a.target.row_ids, x[2][i])]
        curr = b.target.component[np.searchsorted(b.target.row_ids, y[2][j])]
        for m, n in zip(prev, curr, strict=True):
            pairs[m, n].add(k)
            outgoing[m].add(n)
            incoming[n].add(m)

    accepted = {}
    conflicts = np.zeros(len(typed), int)
    for (m, n), common in pairs.items():
        if (
            len(outgoing[m]) == len(incoming[n]) == 1
            and common == a.ports[m] & b.ports[n]
        ):
            accepted[n] = m
        else:
            for k in common:
                conflicts[k] += 1
    return accepted, conflicts, typed, proposals


@dataclass(frozen=True)
class _Side:
    rows: np.ndarray
    labels: np.ndarray
    field: np.ndarray
    delay: np.ndarray
    fd: np.ndarray
    direction: np.ndarray
    power: np.ndarray

    def edge(self, opposite):
        here = self.rows >= 0
        delay = np.where(here, self.delay, opposite.delay)
        freq = np.where(here, self.fd, opposite.fd)
        return _Edge(self.field, delay, freq, abs(freq), here)

    def geometry(self, opposite):
        here = self.rows[:, None] >= 0
        return np.where(here, self.direction, opposite.direction), np.where(
            here, self.power, opposite.power
        )


def _side(frame, link, src, local, all_ids):
    """每个轨迹各口至多一行。按公共轨迹号定位，源行号可不连续。"""
    t = frame.target
    dest = np.searchsorted(all_ids, local)

    def align(col, fill=0):
        out = np.full((len(all_ids), *col.shape[1:]), fill, dtype=col.dtype)
        out[dest] = col
        return out

    rays = link.rays
    order = np.argsort(rays["row_ids"])
    index = order[np.searchsorted(rays["row_ids"][order], t.row_ids[src])]
    return _Side(
        align(t.row_ids[src], -1),
        align(t.labels[src], -1),
        align(t.field[src]),
        align(t.delay_s[src]),
        align(rays["doppler"][index]),
        align(t.direction[src]),
        align(frame.power[src]),
    )


def _link(a, b, ids, duration, typed, conflicts, dwell):
    start, stop = a.edge(b), b.edge(a)
    da, pa = a.geometry(b)
    db, pb = b.geometry(a)
    # 近极点的三维向量相近时，方位差仍可能让实际馈口完全不同。
    if dwell and (
        not np.allclose(da, db, rtol=1e-14, atol=1e-14)
        or not np.allclose(pa, pb, rtol=1e-12, atol=0)
    ):
        raise ValueError("静态停留期间来波方向或探头功率分配发生变化")
    both = start.present & stop.present
    left, right = (_fraction((abs(z.field) ** 2).sum(axis=1), both) for z in (a, b))
    floor = min(left, right) if None not in (left, right) else None
    events = {
        "previous_fraction": left,
        "current_fraction": right,
        "matched_floor": floor,
        "needs_denser_input": _needs_denser_input(floor),
        "same_type_required": typed,
        "matched": int(both.sum()),
        "born": int((~start.present).sum()),
        "ended": int((~stop.present).sum()),
        "conflicts": int(conflicts),
    }
    mapping = ProbeMap(
        duration, ids, a.rows, b.rows, a.labels, b.labels, da, db, pa, pb
    )
    return _transition(ids, events, start, stop, duration, anchored=True), mapping


def plan_pfs(
    frames,
    chamber,
    *,
    transmitters,
    receiver,
    tx_delay_limit_s,
    tx_angle_limit_deg,
    delay_limit_s,
    angle_limit_deg,
    track=None,
    weights=None,
    weight_batch_size=2048,
    **clock,
):
    """一次规划源场和随机状态索引。跨口和跨帧容差分别指定，时间规则沿用 plan_timeline。"""
    source = {
        "transmitters": tuple(transmitters),
        "receiver": receiver,
        "delay_limit_s": tx_delay_limit_s,
        "angle_limit_deg": tx_angle_limit_deg,
    }
    limits = {"delay_limit_s": delay_limit_s, "angle_limit_deg": angle_limit_deg}
    policy = {"weights": weights, "weight_batch_size": weight_batch_size}
    maps = []
    previous = None
    tracks = None
    count = 0

    def connect(left, right, *, duration_s, stationary):
        nonlocal previous, tracks, count
        _adjacent(left, right)
        if previous is None:
            previous = _Frame.prepare(left, chamber, source, policy)
            count = len(previous.ports)
            tracks = np.arange(count, dtype=np.int64)
        a, b = previous, _Frame.prepare(right, chamber, source, policy)
        matching, conflicts, typed, proposals = _correspond(
            a,
            b,
            left,
            right,
            limits,
            stationary,
            duration=duration_s,
            tracks=tracks,
            track=track,
        )
        # 首次出现顺序由源帧、分量最小源行给出。一个分量新增发射口仍取旧轨迹号。
        current = np.full(len(b.ports), -1, dtype=np.int64)
        for new, old in matching.items():
            current[new] = tracks[old]
        born = current < 0
        current[born] = np.arange(count, count + int(born.sum()))
        count += int(born.sum())
        links = {}
        info = {}
        # 有原始时间时仍按原频移演进。仅手工重定时的静态停留要求两端不变。
        dwell = stationary and clock["clock"] != "source"
        for k, port in enumerate(typed):
            i = np.flatnonzero(a.target.tx_index == k)
            j = np.flatnonzero(b.target.tx_index == k)
            m, n = tracks[a.target.component[i]], current[b.target.component[j]]
            ids = np.union1d(m, n)
            l = _side(a, left.links[port], i, m, ids)
            r = _side(b, right.links[port], j, n, ids)
            link, info[port] = _link(
                l, r, ids, duration_s, typed[port], conflicts[k], dwell
            )
            links[port] = attach_tracking(
                link, proposals.get(port), l.rows, r.rows, incident=True
            )
        previous, tracks = b, current
        maps.append(info)
        return links

    timeline = plan_timeline(frames, _connect=connect, **clock)
    return PfsRoute(
        timeline, freeze_assignments(timeline, maps), count, chamber.num_probes
    )
