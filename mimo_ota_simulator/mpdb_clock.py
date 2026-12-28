"""共用 MPDB 时钟。输入来自已核对的源帧时间表，输出从零开始、末时刻不重复。"""

import math
from bisect import bisect_left
from dataclasses import dataclass, replace
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

from .mpdb_evolution import PathSamples, Segment, _times, connect_frames
from .mpdb_evolve_stage import EvolutionStream, check_grid, freeze_grid, plan_evolution
from .mpdb_plugins.contracts import MAX_RECORDS
from .mpdb_plugins.evolution_law import bounds
from .mpdb_tracks import _clusters, _identifier
from .port_evidence import _directions

_C = 299792458.0
_SPEED = "operator_constant_speed"
_SEGMENTS = "operator_segment_durations"


@dataclass(frozen=True)
class TimedSegment(Segment):
    motion: str
    velocity_m_s: tuple[float, float, float] | None
    peak_doppler_hz: float
    peak_band_hz: float
    static_ray_limit_hz: float | None

    @property
    def exceeds_static_ray_limit(self):
        if self.static_ray_limit_hz is None:
            return None
        return self.peak_doppler_hz > self.static_ray_limit_hz and not math.isclose(
            self.peak_doppler_hz, self.static_ray_limit_hz, rel_tol=1e-12
        )


@dataclass(frozen=True)
class SampleBlock:
    first_row: int
    segment_index: int
    times_s: np.ndarray
    paths: dict[tuple[int, int], PathSamples]


@dataclass(frozen=True)
class Timeline:
    segments: tuple[TimedSegment, ...]
    clock: str
    environment: str
    carrier_hz: float
    bandwidth_hz: float
    duration_s: float
    peak_doppler_hz: float
    peak_band_hz: float
    shortest_interval_s: float
    rows: int
    rate_hz: float
    limitations: tuple[str, ...]
    evolution_clock_sha256: str | None = None

    def dense(self):
        """加密时整条时间轴同时加倍。原网格等于加密网格的偶数行。"""
        check_grid(self)
        result = replace(
            self, rows=2 * self.rows, rate_hz=_rate(2 * self.rows, self.duration_s)
        )
        return freeze_grid(result) if self.evolution_clock_sha256 else result

    def row_ranges(self):
        """逐段返回段号、首行、开区间末行。可在分配采样数组前精确估算各端口字节数。"""
        check_grid(self)
        return _row_ranges(self.segments, self.rows, self.rate_hz)

    def blocks(self, max_rows):
        if (
            not isinstance(max_rows, Integral)
            or isinstance(max_rows, bool)
            or max_rows <= 0
        ):
            raise ValueError("每块行数须为正整数")
        cursor = ordinal = 0
        for index, first, stop in self.row_ranges():
            if (
                index != ordinal
                or index >= len(self.segments)
                or first != cursor
                or not first < stop <= self.rows
            ):
                raise ValueError("演进区段或全程行号遗漏、重复或倒序")
            segment = self.segments[index]
            if (
                first / self.rate_hz < segment.start_s
                or (stop - 1) / self.rate_hz >= segment.stop_s
            ):
                raise ValueError("演进采样行不在当前源帧区段内")
            cursor = stop
            ordinal += 1
            streams = {
                k: EvolutionStream(
                    v, stop - first, self.evolution_clock_sha256.encode()
                )
                for k, v in segment.links.items()
                if v.evolution is not None
            }
            for row in range(first, stop, int(max_rows)):
                times = (
                    np.arange(row, min(row + int(max_rows), stop), dtype=float)
                    / self.rate_hz
                )
                elapsed = times - segment.start_s
                yield SampleBlock(
                    row,
                    index,
                    times,
                    {
                        k: streams[k].render(elapsed)
                        if k in streams
                        else v.sample(elapsed)
                        for k, v in segment.links.items()
                    },
                )
            for stream in streams.values():
                stream.finish()
        if cursor != self.rows or ordinal != len(self.segments):
            raise ValueError("演进缺少完整区段或尾行")


def _row_ranges(segments, rows, rate):
    first = 0
    # 按实际写出的 i/rate 比较边界，避免 ceil(t*rate) 的乘法舍入错分一行。
    for index, segment in enumerate(segments):
        stop = bisect_left(
            range(rows), segment.stop_s, lo=first, key=lambda k: k / rate
        )
        yield index, first, stop
        first = stop


def _positive(value, name):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            value = float(value)
            if math.isfinite(value) and value > 0:
                return value
        except OverflowError:
            pass
    raise ValueError(f"{name}须为有限正数")


def _positions(values, count):
    if values is None:
        return None
    column = np.asarray(values)
    if (
        column.shape != (count, 3)
        or column.dtype.kind not in "iuf"
        or any(
            isinstance(x, (bool, np.bool_))
            for x in np.asarray(values, dtype=object).flat
        )
    ):
        raise ValueError("每帧须给出同一参考阵元的三维位置")
    column = column.astype(float)
    if not np.isfinite(column).all():
        raise ValueError("位置必须有限")
    return column


def _project(frame, velocity, carrier):
    # 同一段两端使用相同速度向量。在转弯处允许相位斜率改变，仍共用原始复数锚点。
    result = {}
    for port, link in frame.links.items():
        rays = link.rays
        z = rays["zoa"]
        directions = _directions(rays["aoa"] % 360, z)
        directions[(z == 0) | (z == 180), :2] = 0.0
        frequency = (carrier / _C) * (directions @ velocity)
        if not np.isfinite(frequency).all():
            raise ValueError("投影频移超过可表示范围")
        # 原始射线及原频移保留。用每条射线的投影重新按原功率依据归并。
        projected = {**rays, "doppler": frequency}
        groups, _ = _clusters(projected, frame.power_basis)
        result[port] = replace(link, rays=projected, clusters=groups)
    return replace(frame, links=result)


def _peaks(transition, bandwidth):
    if transition.evolution is not None:
        law = transition.evolution
        return law.peak_doppler_hz, law.peak_band_hz
    return bounds(
        transition.start,
        transition.stop,
        transition.duration_s,
        transition.residual_rad,
        bandwidth,
    )


def _rate(rows, duration):
    # 不在这里分配输出数组。行号和相邻秒值都须可由双精度区分。
    if rows > 2**52 or rows < 1 or not math.isfinite(rows / duration):
        raise ValueError("采样行数或更新率超过可表示范围")
    return rows / duration


def _motion(clock, environment, velocity, limitations):
    if clock == "source":
        return "source"
    limitations.add("operator_time")
    if environment != "static" or velocity is None:
        limitations.add("source_doppler_preview")
        return "unretimed"
    return "projected" if velocity.any() else "dwell"


def _same_dwell(t):
    # 簇内射线换序可能改变累加的末几位。绝对容差取零，以免吞掉弱径或亚纳秒变化。
    a, b = t.start, t.stop
    rounding = 16 * np.finfo(float).eps
    return (
        np.array_equal(a.present, b.present)
        and np.allclose(a.coefficients, b.coefficients, rtol=rounding, atol=0)
        and np.allclose(a.delay_s, b.delay_s, rtol=rounding, atol=0)
    )


def _plan_segment(
    a,
    b,
    start,
    stop,
    position,
    speed,
    clock,
    environment,
    carrier,
    bandwidth,
    limitations,
    connect,
    evolve,
    evolve_block_rows,
):
    duration = stop - start
    velocity = None
    if position is not None:
        displacement = position[1] - position[0]
        distance = math.hypot(*displacement)
        if speed is not None and (
            distance == 0 or not math.isclose(distance, speed * duration, rel_tol=1e-9)
        ):
            raise ValueError("恒速假设与源帧位置、区段时长不符，停留时请指定逐段时长")
        velocity = displacement / duration
        if not np.isfinite(velocity).all():
            raise ValueError("移动速度超过可表示范围")
    motion = _motion(clock, environment, velocity, limitations)
    if motion in ("dwell", "projected"):
        a, b = _project(a, velocity, carrier), _project(b, velocity, carrier)
    links = (
        connect_frames(a, b, duration_s=duration)
        if connect is None
        else connect(
            a,
            b,
            duration_s=duration,
            stationary=environment == "static"
            and velocity is not None
            and not velocity.any(),
        )
    )
    if motion == "dwell":
        if not all(_same_dwell(t) for t in links.values()):
            raise ValueError(
                f"第 {a.frame_id} 至 {b.frame_id} 帧停留期间响应有变化，无法按静态环境重算"
            )
        # 保留两端已核对的复响应，不把末位舍入差解释成静止时的载频运动。
        links = {
            k: replace(t, residual_rad=np.zeros_like(t.residual_rad))
            for k, t in links.items()
        }
    if evolve is not None:
        profile = "conducted_dynamic" if a.power_basis == "h" else "ota_pfs"
        links = {
            port: plan_evolution(
                link, a.frame_id, port, bandwidth, profile, evolve, evolve_block_rows
            )
            for port, link in links.items()
        }
    peaks = [_peaks(t, bandwidth) for t in links.values()]
    limit = None
    if velocity is not None and environment == "static":
        limit = (carrier / _C) * math.hypot(*velocity)
        if not math.isfinite(limit):
            raise ValueError("单径频移超出可表示范围")
    segment = TimedSegment(
        a.frame_id,
        b.frame_id,
        start,
        stop,
        MappingProxyType(links) if evolve is not None else links,
        motion,
        tuple(float(v) for v in velocity) if velocity is not None else None,
        max(v[0] for v in peaks),
        max(v[1] for v in peaks),
        limit,
    )
    # 簇相位斜率可以大于单条几何射线的投影。保留原始锚点，单独提示复核。
    if segment.exceeds_static_ray_limit:
        limitations.add("above_static_ray_limit")
    return segment


def plan_timeline(
    frames,
    *,
    frame_ids,
    times_s,
    clock,
    environment,
    carrier_hz,
    bandwidth_hz,
    positions_m=None,
    speed_m_s=None,
    minimum_rate_hz=None,
    _connect=None,
    evolve=None,
    evolve_block_rows=128,
):
    """输入采用调用方已核对且归零的秒值。只有明确的静态环境才按运动重算频移。"""
    if (
        type(evolve_block_rows) is not int
        or not 1 <= evolve_block_rows <= MAX_RECORDS
        or (evolve is None and evolve_block_rows != 128)
        or (evolve is not None and (not callable(evolve) or _connect is None))
    ):
        raise ValueError("逐径演进需要明确的策略、逐径入口和有效分块行数")
    carrier = _positive(carrier_hz, "载频")
    bandwidth = _positive(bandwidth_hz, "带宽")
    if clock not in ("source", _SPEED, _SEGMENTS):
        raise ValueError("时间依据无效")
    if environment not in ("static", "moving_scatterers", "unknown"):
        raise ValueError("散射体运动依据无效")
    times = _times(times_s)
    if len(times) < 2 or times[0] != 0:
        raise ValueError("时间轴至少两帧且从零开始")
    positions = _positions(positions_m, len(times))
    if clock == _SPEED:
        if positions is None or environment != "static":
            raise ValueError("按恒速重算须确认静态环境并提供完整参考位置")
        speed_m_s = _positive(speed_m_s, "速度")
    elif speed_m_s is not None:
        raise ValueError("原始时钟或逐段时长不能再指定恒速")
    segments = []
    limitations = set()
    previous = None
    for k, (frame, frame_id) in enumerate(zip(frames, frame_ids, strict=True)):
        if not _identifier(frame_id) or frame_id != frame.frame_id or k >= len(times):
            raise ValueError("时间轴与源帧编号不符")
        if previous is not None:
            segments.append(
                _plan_segment(
                    previous,
                    frame,
                    float(times[k - 1]),
                    float(times[k]),
                    None if positions is None else positions[k - 1 : k + 1],
                    speed_m_s,
                    clock,
                    environment,
                    carrier,
                    bandwidth,
                    limitations,
                    _connect,
                    evolve,
                    evolve_block_rows,
                )
            )
        previous = frame
    if len(segments) != len(times) - 1:
        raise ValueError("时间轴与源帧数量不符")
    peak = max(s.peak_doppler_hz for s in segments)
    edge = max(s.peak_band_hz for s in segments)
    shortest = float(np.diff(times).min())
    duration = float(times[-1])
    lower = 0 if minimum_rate_hz is None else _positive(minimum_rate_hz, "最低更新率")
    # 研发采样策略。至少每个最快相位周期四点、每个最短源帧间隔四点。
    minimum = max(lower, 4 * edge, 4 / shortest)
    needed = duration * minimum
    if not math.isfinite(needed):
        raise ValueError("更新率超过可表示范围")
    rows = math.ceil(needed)
    # 乘积取整后仍须复核实际除法和逐段行号。极长时间轴按倍增步长补行，直到满足或越界。
    step = 1
    while True:
        rate = _rate(rows, duration)
        if rate >= minimum and all(
            stop - first >= 4 for _, first, stop in _row_ranges(segments, rows, rate)
        ):
            break
        rows += step
        step *= 2
    timeline = Timeline(
        tuple(segments),
        clock,
        environment,
        carrier,
        bandwidth,
        duration,
        peak,
        edge,
        shortest,
        rows,
        rate,
        tuple(sorted(limitations)),
    )
    return freeze_grid(timeline) if evolve is not None else timeline
