"""在同一次跟踪的两个源帧间演进。H 与双极化入射场均已含载频相位。"""

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .mpdb_tracking import TrackEvidence
from .mpdb_tracks import TrackedFrame


@dataclass(frozen=True)
class PathSamples:
    # 系数、瞬时频移按 (时刻, 轨迹, 分量) 排列。时延和生灭包络按 (时刻, 轨迹) 排列。
    coefficients: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    envelope: np.ndarray


@dataclass(frozen=True)
class _Edge:
    coefficients: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    rms_hz: np.ndarray
    present: np.ndarray


@dataclass(frozen=True)
class LinkTransition:
    duration_s: float
    tracks: np.ndarray
    events: dict
    start: _Edge
    stop: _Edge
    phase_observed: np.ndarray
    residual_rad: np.ndarray
    anchored: bool = False
    tracking: TrackEvidence | None = None

    def sample(self, elapsed_s):
        """按段内秒数计算。对任意子区间都使用相同源锚点，不从上一块尾行起算。"""
        t = _times(elapsed_s)
        if t[0] < 0 or t[-1] > self.duration_s:
            raise ValueError("取样时刻超出当前源帧区段")
        a, b = self.start, self.stop
        u = t[:, None] / self.duration_s
        s = u * u * (3 - 2 * u)
        # 互补的功率权重，两端斜率为零。分量缺失的一端幅度为零。
        fade_in = np.sin(np.pi / 2 * s)
        fade_out = np.cos(np.pi / 2 * s)
        fade_out[u == 1] = 0.0
        envelope = np.where(~a.present, fade_in, np.where(~b.present, fade_out, 1.0))
        magnitude = np.hypot(
            fade_out[:, :, None] * abs(a.coefficients),
            fade_in[:, :, None] * abs(b.coefficients),
        )

        # 线性频移积分一次。相位残差的平滑修正也贡献瞬时频移。
        f0, f1 = a.doppler_hz, b.doppler_hz
        fd = (1 - u) * f0 + u * f1
        forward = t[:, None] * (f0 * 0.5 + fd * 0.5)
        backward = (t[:, None] - self.duration_s) * (fd * 0.5 + f1 * 0.5)
        origin = np.where(a.coefficients != 0, a.coefficients, b.coefficients)
        cycles = np.where(
            a.coefficients != 0, forward[:, :, None], backward[:, :, None]
        )
        rotation = 2 * np.pi * cycles
        correction = s[:, :, None] * self.residual_rad
        if self.anchored:
            # 同频反相强径必须乘同一个旋转量。分别累加绝对角度会淹没相消后的弱径。
            signal = magnitude * _unit(origin) * np.exp(1j * (rotation + correction))
        else:
            # 旧轨迹预览与归档回读共用原有的绝对相角运算顺序。
            signal = magnitude * np.exp(1j * (np.angle(origin) + rotation + correction))
        frequency = fd[:, :, None] + (6 * u * (1 - u))[:, :, None] * (
            self.residual_rad / (2 * np.pi) / self.duration_s
        )
        delay = (1 - u) * a.delay_s + u * b.delay_s
        if t[0] == 0:
            signal[0] = a.coefficients
        if t[-1] == self.duration_s:
            signal[-1] = b.coefficients
        return PathSamples(signal, delay, frequency, envelope)


def _times(values):
    if isinstance(values, (list, tuple)) and any(
        isinstance(x, (bool, np.bool_)) for x in values
    ):
        raise ValueError("时间不能为布尔值")
    t = np.asarray(values)
    if t.dtype.kind not in "fiu" or t.ndim != 1 or not t.size:
        raise ValueError("时间需要非空一维实数列")
    t = t.astype(float, copy=False)
    if not np.all(np.isfinite(t)) or np.any(t[1:] <= t[:-1]):
        raise ValueError("时刻须有限且严格递增")
    return t


def _edge(tracks, here, opposite, components):
    # 单侧出现的轨迹沿用可观测一侧的时延、频移，另一端仅衰减为零。
    anchors = [here[k] if k in here else opposite[k] for k in tracks]
    z = np.zeros((len(tracks), components), complex)
    for index, k in enumerate(tracks):
        if k in here:
            z[index] = here[k]["coefficient"]
    return _Edge(
        z,
        np.asarray([c["delay_s"] for c in anchors]),
        np.asarray([c["doppler_mean_hz"] for c in anchors]),
        np.asarray(
            [math.hypot(c["doppler_mean_hz"], c["doppler_spread_hz"]) for c in anchors]
        ),
        np.asarray([k in here for k in tracks], dtype=bool),
    )


def _link_transition(left, right, duration, components):
    old = {track: left.clusters[label] for label, track in left.tracks.items()}
    new = {track: right.clusters[label] for label, track in right.tracks.items()}
    keys = sorted(old.keys() | new.keys())
    a, b = _edge(keys, old, new, components), _edge(keys, new, old, components)
    return _transition(keys, right.events, a, b, duration)


def _unit(z):
    return np.divide(z, abs(z), out=np.zeros_like(z), where=z != 0)


def _transition(keys, events, a, b, duration, *, anchored=False):
    f0, f1 = a.doppler_hz, b.doppler_hz
    # 在 10^-8 的交界误差目标内为双精度相位累积留出舍入余量。
    peak = max(np.max(a.rms_hz, initial=0), np.max(b.rms_hz, initial=0))
    if (
        not math.isfinite(peak)
        or float(peak) * duration * 2 * math.pi * 8 * math.ulp(1.0) > 1e-8
    ):
        raise ValueError("当前区段的相位推进超出可用精度")
    both = (a.coefficients != 0) & (b.coefficients != 0)
    advance = (duration * f0 * 0.5 + duration * f1 * 0.5)[:, None]
    relative = (
        np.angle(_unit(b.coefficients) * _unit(a.coefficients).conj())
        if anchored
        else np.angle(b.coefficients) - np.angle(a.coefficients)
    )
    delta = relative - 2 * np.pi * np.remainder(advance, 1.0)
    residual = (delta + np.pi) % (2 * np.pi) - np.pi
    # 相同的频移经各口不同功率加权后，积分的舍入误差随周数增长。
    # 用均方根保留正负频移抵消前的量级。半周附近只加整周，保留源端点相角。
    scale = np.pi * (duration * a.rms_hz + duration * b.rms_hz)[:, None]
    rounding = 64 * math.ulp(1.0) * (1 + scale)
    residual[abs(residual + np.pi) <= rounding] += 2 * np.pi
    residual[~both] = 0.0
    with np.errstate(over="ignore"):
        correction = 1.5 * abs(residual) / (2 * np.pi) / duration
        if not np.isfinite(peak + correction).all():
            raise ValueError("当前区段的频移不可表示")
    return LinkTransition(
        duration,
        np.asarray(keys, dtype=np.int64),
        events,
        a,
        b,
        both,
        residual,
        anchored,
    )


def _adjacent(left, right):
    if (
        left.sequence is not right.sequence
        or right.frame_id != left.frame_id + 1
        or left.power_basis != right.power_basis
        or left.links.keys() != right.links.keys()
    ):
        raise ValueError("两端必须是同一次跟踪、同一组端口和功率依据的相邻源帧")


def connect_frames(left: TrackedFrame, right: TrackedFrame, *, duration_s: float):
    """连接一段所有端口。频移为 Hz，时延为秒，初相只来自原始复系数。"""
    _adjacent(left, right)
    if (
        not isinstance(duration_s, Real)
        or isinstance(duration_s, bool)
        or not math.isfinite(duration_s)
        or duration_s <= 0
    ):
        raise ValueError("帧间时长须为有限正数")
    components = 1 if left.power_basis == "h" else 2
    return {
        port: _link_transition(link, right.links[port], float(duration_s), components)
        for port, link in left.links.items()
    }


@dataclass(frozen=True)
class Segment:
    left_frame: int
    right_frame: int
    start_s: float
    stop_s: float
    links: dict[tuple[int, int], LinkTransition]


def iter_evolution(frames, times_s):
    """每次只需两帧源数据。消费到末尾时核对时间数和帧数完全一致。"""
    times = _times(times_s)
    if len(times) < 2:
        raise ValueError("动态演进至少需要两帧")
    previous = None
    start = float(times[0])
    for current, time in zip(frames, times, strict=True):
        stop = float(time)
        if previous is not None:
            links = connect_frames(previous, current, duration_s=stop - start)
            yield Segment(previous.frame_id, current.frame_id, start, stop, links)
        previous, start = current, stop


def _ray_points(rays, basis, delay_origin, delay_scale, angle_scale, types):
    from .port_evidence import _directions

    field = rays[basis]
    power = abs(field) ** 2
    if basis == "incident":
        power = power.sum(axis=1)
    active = power > 0
    parts = [(rays["delay"][active] - delay_origin) / delay_scale]
    for az, zenith in (("aoa", "zoa"), ("aod", "zod")):
        # 先统一整周与两极的等价表示，避免小角度归一化把舍入误差放大成唯一候选。
        z = rays[zenith][active]
        directions = _directions(rays[az][active] % 360, z)
        directions[(z == 0) | (z == 180), :2] = 0.0
        parts.append(directions / angle_scale)
    if types is not None:
        # 同一文件内仅等码可对应。编号本身不说明物理成因。
        parts.append(2 * np.searchsorted(types, rays["channel_type"][active]))
    points = np.column_stack(parts)
    if not np.isfinite(points).all():
        raise ValueError("射线匹配容差过小")
    return points, power[active], rays["row_ids"][active]


def _nearest_unique(src, dst):
    from scipy.spatial import cKDTree

    distance, index = cKDTree(dst).query(src, k=2)
    unique = ~np.isclose(distance[:, 0], distance[:, 1], rtol=1e-12, atol=1e-12)
    within = distance[:, 0] <= 1 + 1e-12
    return np.where(unique & within, index[:, 0], -1), within


def compare_ray_tracks(left, right, port, *, delay_limit_s, angle_limit_deg):
    """只对双侧匹配功率低于 90% 的端口区段做一次射线级几何对照，不修改簇轨迹。"""
    _adjacent(left, right)
    a, b = left.links[port], right.links[port]
    floor = b.events["matched_floor"]
    if not b.events["needs_denser_input"] or floor is None:
        return None
    x, y, i, j, typed = _ray_match(
        a, b, left.power_basis, delay_limit_s, angle_limit_deg
    )
    previous = math.fsum(x[1][i]) / math.fsum(x[1])
    current = math.fsum(y[1][j]) / math.fsum(y[1])
    return {
        "cluster_floor": floor,
        "ray_floor": min(previous, current),
        "previous_fraction": previous,
        "current_fraction": current,
        "coverage_change": min(previous, current) - floor,
        "same_type_required": typed,
        "pairs": sorted(zip(x[2][i].tolist(), y[2][j].tolist(), strict=True)),
    }


def _ray_match(a, b, basis, delay_limit_s, angle_limit_deg):
    if (
        not all(
            isinstance(x, Real)
            and not isinstance(x, bool)
            and math.isfinite(x)
            and x > 0
            for x in (delay_limit_s, angle_limit_deg)
        )
        or angle_limit_deg > 180
    ):
        raise ValueError("射线时延容差须为正，角度容差须在 (0,180] 度")
    chord = 2 * math.sin(math.radians(float(angle_limit_deg)) / 2)
    if not chord:
        raise ValueError("射线角度容差过小")
    types = None
    if "channel_type" in a.rays and "channel_type" in b.rays:
        types = np.union1d(a.rays["channel_type"], b.rays["channel_type"])
    origin = min(link.rays["delay"].min(initial=np.inf) for link in (a, b))
    if not math.isfinite(origin):
        origin = 0.0
    x, y = (
        _ray_points(item.rays, basis, origin, float(delay_limit_s), chord, types)
        for item in (a, b)
    )
    if not len(x[0]) or not len(y[0]):
        empty = np.empty(0, dtype=int)
        return (
            (*x, np.zeros(len(x[1]), bool)),
            (*y, np.zeros(len(y[1]), bool)),
            empty,
            empty,
            types is not None,
        )
    to_y, near_x = _nearest_unique(x[0], y[0])
    to_x, near_y = _nearest_unique(y[0], x[0])
    i = np.flatnonzero((to_y >= 0) & (to_x[to_y] == np.arange(len(to_y))))
    return (*x, near_x), (*y, near_y), i, to_y[i], types is not None
