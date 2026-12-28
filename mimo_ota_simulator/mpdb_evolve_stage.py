"""宿主按绝对时间规划和核验逐径演进。每段每链路一次规划，按工作台时钟分块写出。"""

from dataclasses import dataclass, field, replace
from hashlib import sha256
from secrets import token_hex
from types import MappingProxyType
from typing import Callable

import numpy as np

from .mpdb_plugins import Packet, make_request
from .mpdb_plugins.codec import read_evolution
from .mpdb_plugins.contracts import EMPTY_STATE, MAX_RECORDS, MAX_TOTAL
from .mpdb_plugins.evolution_law import PathSamples
from .mpdb_plugins.evolve_checks import render_limit


@dataclass(frozen=True)
class EvolutionPlan:
    frame: int
    port: tuple[int, int]
    profile: str
    bandwidth_hz: float
    input_sha256: str
    decision_sha256: str
    peak_doppler_hz: float
    peak_band_hz: float
    blend: np.ndarray
    block_rows: int
    strategy: Callable[[Packet], Packet] = field(repr=False, compare=False)


def _inputs(link, frame, port, bandwidth):
    left, right = link.start, link.stop
    if not link.anchored or max(int(frame), *port) > np.iinfo(np.int64).max:
        raise ValueError("只允许在逐射线传导或统计 PFS 入口使用演进阶段")
    if len(link.tracks) > MAX_RECORDS:
        raise ValueError("整条链路的轨迹数超过演进配额")
    return dict(
        port_keys=np.array([(frame, *port)], dtype="<i8"),
        track_ids=np.ascontiguousarray(link.tracks, dtype="<i8"),
        duration_s=np.array([link.duration_s], dtype="<f8"),
        bandwidth_hz=np.array([bandwidth], dtype="<f8"),
        present=np.column_stack((left.present, right.present)).astype("<i8"),
        edge_delay_s=np.column_stack((left.delay_s, right.delay_s)).astype("<f8"),
        edge_frequency_hz=np.column_stack((left.doppler_hz, right.doppler_hz)).astype(
            "<f8"
        ),
        edge_re=np.stack(
            (left.coefficients.real, right.coefficients.real), axis=1
        ).astype("<f8"),
        edge_im=np.stack(
            (left.coefficients.imag, right.coefficients.imag), axis=1
        ).astype("<f8"),
        residual_rad=np.ascontiguousarray(link.residual_rad, dtype="<f8"),
    )


def _identity(domain, arrays):
    h = sha256(domain.encode())
    for key, x in sorted(arrays.items()):
        h.update(f"{key}/{x.shape}/{x.dtype.str}".encode())
        h.update(x)
    return h.hexdigest()


def _decision(identity, blend, bound):
    return _identity(identity, dict(blend=blend, bound_hz=np.array(bound, dtype="<f8")))


def _exchange(strategy, profile, identity, task, seq, start, stop, total, arrays):
    p = make_request(
        stage="evolve/1",
        profile=profile,
        task_id=task,
        input_sha256=identity,
        sequence=seq,
        start=start,
        stop=stop,
        total=total,
        arrays=arrays,
    )
    r = strategy(p)
    if type(r) is not Packet:
        raise ValueError("演进策略未返回本次阶段数据包")
    return read_evolution(p, r)


def _frozen(a):
    # bytes 持有独立数据。只设 writeable=False 时仍可借旧引用写入或重新启用写权限。
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _frozen_edge(edge):
    return replace(edge, **{key: _frozen(value) for key, value in vars(edge).items()})


def freeze_assignments(timeline, records):
    """冻结演进计划对应的传导成员或 PFS 映射。每处理一段就释放旧表。"""
    if timeline.evolution_clock_sha256 is None:
        return tuple(records)
    for k, (segment, per_port) in enumerate(
        zip(timeline.segments, records, strict=True)
    ):
        frozen = {}
        for port, assignment in per_port.items():
            arrays = {
                key: _frozen(value)
                for key, value in vars(assignment).items()
                if isinstance(value, np.ndarray) and key != "tracks"
            }
            if hasattr(assignment, "tracks"):
                tracks = segment.links[port].tracks
                if not np.array_equal(assignment.tracks, tracks):
                    raise ValueError("PFS 映射与逐径演进的轨迹顺序不同")
                arrays["tracks"] = tracks
            frozen[port] = replace(assignment, **arrays)
        records[k] = MappingProxyType(frozen)
    return tuple(records)


def plan_evolution(link, frame, port, bandwidth, profile, strategy, block_rows):
    link = replace(
        link,
        start=_frozen_edge(link.start),
        stop=_frozen_edge(link.stop),
        tracks=_frozen(link.tracks),
        residual_rad=_frozen(link.residual_rad),
        phase_observed=_frozen(link.phase_observed),
    )
    a = _inputs(link, frame, port, bandwidth)
    identity = _identity(profile + "/evolve/1", a)
    a.update(
        elapsed_s=np.empty(0, dtype="<f8"),
        blend=np.zeros((len(link.tracks), 3), dtype="<f8"),
    )
    out = _exchange(strategy, profile, identity, token_hex(16), 0, 0, 1, 1, a)[0].arrays
    mix = out["blend"]
    peak, band = map(float, out["bound_hz"])
    law = EvolutionPlan(
        frame,
        port,
        profile,
        bandwidth,
        identity,
        _decision(identity, mix, (peak, band)),
        peak,
        band,
        mix,
        block_rows,
        strategy,
    )
    transition = replace(link, evolution=law)
    # 上界、两端、内部样点及两侧极限在选定更新率前复核。实际写出每块再次复核。
    dt = link.duration_s
    times = np.array(
        [
            0.0,
            np.finfo(float).eps * dt,
            0.25 * dt,
            0.5 * dt,
            0.75 * dt,
            np.nextafter(dt, 0.0),
            dt,
        ]
    )
    probe = transition.sample(times)
    # 精确端点会原样回填。另查紧靠边界的非端点行，确保相位推进本身也到达原锚点。
    scale = np.maximum(abs(link.start.coefficients), abs(link.stop.coefficients))
    for row, edge in ((1, link.start), (-2, link.stop)):
        if np.any(abs(probe.coefficients[row] - edge.coefficients) > 1e-8 * scale):
            raise ValueError("演进的单侧极限与原始复响应不连续")
    return transition


class EvolutionStream:
    """跨块保留任务、行游标和端点摘要，计算完全由段内绝对时刻确定。"""

    def __init__(self, link, total, time_basis):
        law = self.law = link.evolution
        a = self.anchors = _inputs(link, law.frame, law.port, law.bandwidth_hz)
        if (
            _identity(law.profile + "/evolve/1", a) != law.input_sha256
            or _decision(
                law.input_sha256, law.blend, (law.peak_doppler_hz, law.peak_band_hz)
            )
            != law.decision_sha256
        ):
            raise ValueError("演进端点或曲线已改变，须重新规划")
        if not 1 <= total <= MAX_TOTAL:
            raise ValueError("单段演进采样数超过配额")
        self.task = token_hex(16)
        self.identity = sha256(law.decision_sha256.encode() + time_basis).hexdigest()
        self.total = total
        self.sequence = self.cursor = 0
        self.last = None
        self.state = EMPTY_STATE
        self.step = min(law.block_rows, render_limit(*link.start.coefficients.shape))

    def render(self, t):
        if (
            not len(t)
            or self.cursor + len(t) > self.total
            or (self.last is not None and t[0] <= self.last)
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("演进块的行序或覆盖范围错误")
        blocks = []
        law = self.law
        for i in range(0, len(t), self.step):
            times = np.ascontiguousarray(t[i : i + self.step], dtype="<f8")
            stop = self.cursor + len(times)
            reply, verified = _exchange(
                law.strategy,
                law.profile,
                self.identity,
                self.task,
                self.sequence,
                self.cursor,
                stop,
                self.total,
                dict(self.anchors, elapsed_s=times, blend=law.blend),
            )
            if reply.header["state_in_sha256"] != self.state:
                raise ValueError("演进分块的前后状态不衔接")
            self.state = reply.header["state_out_sha256"]
            self.sequence += 1
            self.cursor = stop
            # 不把容差内的外部舍入差带入相干叠加、延时排序和按时刻分块的结果。
            blocks.append(verified)
        self.last = t[-1]
        if len(blocks) == 1:
            return blocks[0]
        return PathSamples(
            *(
                np.concatenate([getattr(part, key) for part in blocks])
                for key in ("coefficients", "delay_s", "doppler_hz", "envelope")
            )
        )

    def finish(self):
        if self.cursor != self.total:
            raise ValueError("演进未覆盖完整的采样时钟")


def render_times(link, t):
    stream = EvolutionStream(link, len(t), sha256(np.ascontiguousarray(t)).digest())
    result = stream.render(t)
    stream.finish()
    return result


def _grid(clock):
    rows = []
    for segment in clock.segments:
        plans = []
        for key, link in segment.links.items():
            law = link.evolution
            if (
                law is None
                or law.frame != segment.left_frame
                or law.port != key
                or law.bandwidth_hz != clock.bandwidth_hz
            ):
                raise ValueError("演进计划和区段、采样带宽或端口对应不符")
            plans.append((tuple(map(int, key)), law.decision_sha256))
        rows.append(
            (
                int(segment.left_frame),
                int(segment.right_frame),
                segment.start_s,
                segment.stop_s,
                segment.peak_doppler_hz,
                segment.peak_band_hz,
                plans,
            )
        )
    data = (
        clock.rows,
        clock.rate_hz,
        clock.duration_s,
        clock.carrier_hz,
        clock.bandwidth_hz,
        clock.peak_doppler_hz,
        clock.peak_band_hz,
        clock.clock,
        clock.environment,
        rows,
    )
    return sha256(repr(data).encode()).hexdigest()


def check_grid(clock):
    bound = clock.evolution_clock_sha256
    if bound is not None:
        if bound != _grid(clock):
            raise ValueError("演进时间轴发生变化，须重新规划")
    elif any(l.evolution is not None for s in clock.segments for l in s.links.values()):
        raise ValueError("缺少演进时间轴依据")


def _anchor(link, edge):
    chosen = np.flatnonzero(edge.present)
    k = chosen[np.argsort(link.tracks[chosen])]
    return link.tracks[k], edge.delay_s[k], edge.coefficients[k]


def freeze_grid(clock):
    for previous, current in zip(clock.segments, clock.segments[1:]):
        if (
            previous.right_frame != current.left_frame
            or previous.links.keys() != current.links.keys()
            or previous.stop_s != current.start_s
        ):
            raise ValueError("演进区段交界的源帧、端口或时间不一致")
        for p, left in previous.links.items():
            right = current.links[p]
            # 只核对持续到共享源帧的射线。转向或变速时两侧的频移允许不同。
            a = _anchor(left, left.stop)
            b = _anchor(right, right.start)
            if not all(np.array_equal(x, y) for x, y in zip(a, b, strict=True)):
                raise ValueError("演进区段交界的轨迹、时延或复响应发生变化")
    bound = replace(clock, evolution_clock_sha256=_grid(clock))
    if any(stop - first > MAX_TOTAL for _, first, stop in bound.row_ranges()):
        raise ValueError("单段演进采样数超过配额")
    return bound
