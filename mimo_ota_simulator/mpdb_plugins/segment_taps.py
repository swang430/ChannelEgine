"""动态传导的整段抽头内核。只消费逐径演进数据，不接触独立评分或文件。"""

import heapq
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from . import joint_band
from .evolution_law import PathSamples, SampleBlock
from .numeric import _identifier, _port_list, _real, _sum

CONTRACT = "taps/2"
SHARED_VERSION = "shared_a/1"
REGULARIZATION = 0.001
CANDIDATES = ("fixed_members", "split_12_12", "shared_a", "guarded_d")
BANDS = (20_000_000, 100_000_000)
SLOTS = 24
_STEPS = 8


@dataclass(frozen=True)
class Move:
    row: int
    keep: int
    lo: int
    hi: int
    removed_fraction: float


def _power(z):
    """末轴按端口归一化非相干功率。全零行不贡献位置。"""
    amp = abs(z)
    scale = amp.max(axis=-1, keepdims=True, initial=0.0)
    weight = np.zeros_like(amp, dtype=float)
    np.divide(amp, scale, out=weight, where=scale > 0)
    weight **= 2
    den = weight.sum(axis=-1, keepdims=True)
    np.divide(weight, den, out=weight, where=den > 0)
    return weight


def _ward(delay, power, limit):
    """相同时延先合并。每次只将相邻合并后增加的加权时延方差最小的一对合并。"""
    centers, indices = np.unique(delay, return_inverse=True)
    n = len(centers)
    if n <= limit:
        return indices
    w = np.bincount(indices, weights=power)
    if np.any(w <= 0):
        raise ValueError("分组功率超出可表示范围")
    left = np.arange(n) - 1
    right = np.arange(n) + 1
    version = np.zeros(n, int)
    heap = []

    def offer(a):
        if a < 0 or right[a] >= n:
            return
        b = right[a]
        cost = w[a] / (w[a] + w[b]) * w[b] * (centers[a] - centers[b]) ** 2
        heapq.heappush(heap, (cost, a, b, version[a], version[b]))

    for a in range(n - 1):
        offer(a)
    for _ in range(n - limit):
        while True:
            _, a, b, i, j = heapq.heappop(heap)
            if (i, j) == (version[a], version[b]):
                break
        centers[a] += (centers[b] - centers[a]) * w[b] / (w[a] + w[b])
        w[a] += w[b]
        version[a] += 1
        version[b] += 1
        right[a], right[b] = right[b], -1
        if right[a] < n:
            left[right[a]] = a
        offer(left[a])
        offer(a)
    return np.searchsorted(np.flatnonzero(right >= 0), indices, side="right") - 1


def _ordered(z, delay, frequency):
    # 同一帧在两段内的轨迹顺序、缺席槽数量可能不同。并列峰不能由求和舍入决定。
    active = np.flatnonzero(z)
    order = np.lexsort((frequency[active], abs(z[active]), delay[active]))
    return active[order]


def _end_groups(edges):
    # 每口等权提出时延。簇中心与多普勒由各口自己的射线决定。
    active = [_ordered(e.coefficients[:, 0], e.delay_s, e.doppler_hz) for e in edges]
    h = [e.coefficients[idx, 0] for e, idx in zip(edges, active, strict=True)]
    delays = [e.delay_s[idx] for e, idx in zip(edges, active, strict=True)]
    labels = _ward(
        np.concatenate(delays), np.concatenate([_power(z) for z in h]), SLOTS // 2
    )
    groups = []
    start = 0
    for edge, idx in zip(edges, active, strict=True):
        group = labels[start : start + len(idx)]
        start += len(idx)
        local = []
        for tag in np.unique(group):
            ids = idx[group == tag]
            weight = _power(edge.coefficients[ids, 0])
            local.append(
                (ids, weight @ edge.delay_s[ids], weight @ edge.doppler_hz[ids])
            )
        groups.append(local)
    return groups


def _smooth(x):
    return x * x * (3 - 2 * x)


def _split(duration, both, parts, z, t, carrier):
    # 匹配径的同一复值拆给两端。单侧径已在射线演进时施加生灭包络。
    right = _smooth(t[:, None] / duration)
    out = np.zeros((len(t), SLOTS, 3))
    i = 0
    for groups, share, dt in zip(
        parts, (1 - right, right), (t, t - duration), strict=True
    ):
        for ids, delay, frequency in groups:
            joint = np.ascontiguousarray(z[:, ids] * np.where(both[ids], share, 1.0))
            value = _sum(joint)
            projected = delay - dt * frequency / carrier
            # 已消失或未出现的槽不再外推到负时延。有效抽头仍须通过非负检查。
            out[:, i, 0] = (
                np.where((projected < 0) & (value == 0), delay, projected) * 1e9
            )
            out[:, i, 1] = value.real
            out[:, i, 2] = value.imag
            i += 1
    if i:
        out[:, i:, 0] = out[:, :i, 0].max(axis=1, keepdims=True)
    order = np.argsort(out[:, :, 0], axis=1, kind="stable")
    return np.take_along_axis(out, order[:, :, None], axis=1), np.where(
        order < i, order, -1
    )


def _kernel(ns):
    # 两个连续矩形频带上的复指数内积。拟合不使用评分的离散网格。
    return 0.65 * np.sinc(0.1 * ns) + 0.35 * np.sinc(0.02 * ns)


def _pick(delay_ns, power):
    """按 1 ns 网格提出峰位置。计算内积的投影残差，已选位置不会重复计功。"""
    mask = power > 0
    result = np.full(SLOTS, np.nan)
    if not mask.any():
        return result
    tau, w = delay_ns[mask], power[mask]
    index = np.rint(tau)
    if not np.isfinite(tau).all() or index.max() > 2**52 or np.ptp(index) > 1_000_000:
        raise ValueError("共享时延提议网格超限，请检查时延单位和跨度")
    # 跳过远离所有射线的空前缀，保留滤波器的完整支撑。
    origin = max(0, int(index.min()) - 8)
    bins = index.astype(np.int64) - origin
    mass = np.bincount(bins, weights=w)
    smooth = gaussian_filter1d(mass, 1.75)
    peaks = np.flatnonzero(
        (smooth >= np.r_[0, smooth[:-1]])
        & (smooth >= np.r_[smooth[1:], 0])
        & (smooth > 0)
    )
    peaks = peaks[np.argsort(-smooth[peaks], kind="stable")[:220]]
    moment = gaussian_filter1d(np.bincount(bins, weights=w * tau), 1.75)
    offsets = moment[peaks] / smooth[peaks]
    order = np.argsort(offsets, kind="stable")
    neighbors = offsets[order]
    active = np.flatnonzero(mass > 0)
    nearest = order[
        np.searchsorted((neighbors[:-1] + neighbors[1:]) / 2, active + origin)
    ]
    weights = np.bincount(nearest, weights=mass[active], minlength=len(offsets))
    gram = _kernel(offsets[:, None] - offsets)
    for slot in range(SLOTS):
        diag = np.maximum(gram.diagonal(), 1e-12)
        gain = ((gram * gram) @ weights) / diag
        gain[diag < 0.02] = -1
        best = gain.argmax()
        if gain[best] <= 1e-12:
            break
        result[slot] = offsets[best]
        gram -= np.outer(gram[:, best], gram[best]) / diag[best]
    return np.sort(result)


def _knots(samples):
    selected = []
    for i in range(_STEPS + 1):
        weights, delays = [], []
        for sample in samples:
            z, d = sample.coefficients[i, :, 0], sample.delay_s[i]
            idx = _ordered(z, d, sample.doppler_hz[i, :, 0])
            weights.append(_power(z[idx]))
            delays.append(d[idx])
        selected.append(_pick(np.concatenate(delays) * 1e9, np.concatenate(weights)))
    return _pair_knots(selected)


def _pair_knots(selected):
    y = np.stack(selected)
    targets = []
    for a, b in pairwise(y):
        delta = abs(a[:, None] - b)
        cost = 1 - np.exp(-((delta / 12) ** 2)) + 0.03 * np.minimum(delta / 500, 1) ** 2
        cost[np.isnan(cost)] = 1.1
        cost[np.isnan(a)[:, None] & np.isnan(b)] = 0
        _, j = linear_sum_assignment(cost)
        targets.append(b[j])
    return y[:-1], np.array(targets)


def _positions(knots, t, duration):
    u = t / duration * _STEPS
    k = np.minimum(np.floor(u).astype(int), _STEPS - 1)
    v = (u - k)[:, None]
    a, b = knots[0][k], knots[1][k]
    s = _smooth(v)
    weights = (1 - s) * np.isfinite(a) + s * np.isfinite(b)
    a = np.where(np.isnan(a), b, a)
    b = np.where(np.isnan(b), a, b)
    pad = np.max(a, axis=1, keepdims=True, where=np.isfinite(a), initial=0.0)
    a = np.where(np.isnan(a), pad, a)
    b = np.where(np.isnan(b), a, b)
    # 优先跟踪近邻位置，长距离迁移只在小区间的中段发生。
    q = _smooth(np.clip((abs(a - b) - 5) / 21, 0, 1))
    fraction = (1 - q) * v + q * _smooth(np.clip((v - 0.26) / 0.48, 0, 1))
    delay = np.where(v == 1, b, a + (b - a) * fraction)
    order = np.argsort(delay, axis=1, kind="stable")
    return np.take_along_axis(delay, order, 1), np.take_along_axis(weights, order, 1)


def project_shared(knots_ns, weights, coefficients, delay_s):
    """共享抽头位置，每个端口分别解带正则项的最小二乘，硬约束载频复数和。"""
    x, u = _real(knots_ns, "位置"), _real(weights, "权重")
    z, d = np.asarray(coefficients, complex, order="C"), _real(delay_s, "时延")
    if (
        x.ndim != 2
        or u.shape != x.shape
        or z.ndim != 2
        or d.shape != z.shape
        or len(x) != len(z)
        or not 1 <= x.shape[1] <= SLOTS
        or np.any(x < 0)
        or np.any(d < 0)
        or not np.isfinite(z).all()
        or np.any((u < 0) | (u > 1))
    ):
        raise ValueError("共享位置、权重或逐射线输入无效")
    if np.any(~u.any(axis=1) & z.any(axis=1)):
        raise ValueError("有效射线缺少共享位置")
    mat = _kernel(x[:, :, None] - x[:, None, :]) * u[:, :, None] * u[
        :, None, :
    ] + REGULARIZATION * np.eye(x.shape[1])
    rhs = np.empty_like(x, dtype=complex)
    for start in range(0, len(x), 16):
        sl = slice(start, start + 16)
        inner = _kernel(x[sl, :, None] - 1e9 * d[sl, None, :])
        # 每个位置的投影也可能有强径相消。与载频约束一致，保留相消后的弱径。
        terms = inner * z[sl, None, :]
        rhs[sl] = (
            _sum(terms.reshape(x[sl].size, z.shape[1])).reshape(x[sl].shape) * u[sl]
        )
    sol = np.linalg.solve(mat, np.stack([rhs.real, rhs.imag, u], axis=2))
    w = sol[:, :, 0] + 1j * sol[:, :, 1]
    g = sol[:, :, 2]
    norm = (g * u).sum(1)
    delta = _sum(z) - (w * u).sum(1)
    correction = np.divide(delta, norm, out=np.zeros_like(delta), where=norm > 0)
    value = u * (w + correction[:, None] * g)
    if not np.isfinite(value).all():
        raise ValueError("共享抽头计算溢出")
    return value


def _validate(rows):
    if (
        rows.ndim != 4
        or not rows.size
        or rows.shape[3] != 3
        or rows.shape[2] > SLOTS
        or not np.isfinite(rows).all()
        or (rows[:, :, :, 0] < 0).any()
        or (np.diff(rows[:, :, :, 0], axis=-1) < 0).any()
    ):
        raise ValueError(
            "抽头须为端口、时刻、至多 24 个有序槽位及非负纳秒时延、实部和虚部"
        )


def protect_handoffs(rows, *, first_row=0, protect_first=False, protect_last=False):
    """D 仅看 A。换序时将弱槽并到最近保留槽，以同延迟零幅向另一槽交接。"""
    data = _real(rows, "共享抽头")
    _validate(data)
    delays = data[0, :, :, 0]
    if not np.all(data[:, :, :, 0] == delays):
        raise ValueError("交接保护需要全部端口共用位置")
    fractions = _power(data[:, :, :, 1] + 1j * data[:, :, :, 2])
    peak = fractions.max(axis=0)
    jobs = []
    for i in range(int(protect_first), len(delays) - 1 - int(protect_last)):
        for k in np.flatnonzero(peak[i] > 0.01):
            err = abs(delays[i + 1] - delays[i, k])
            j = int(err.argmin())
            if k == j or err[j] > 3 or peak[i + 1, j] < 0.01:
                continue
            if max(err[k], abs(delays[i, j] - delays[i + 1, j])) <= 3:
                continue
            jobs.append((min(peak[i, k], peak[i + 1, j]), i, int(k), j))
    sacrificed = np.zeros_like(peak, dtype=bool)
    moves = []
    for _, i, k, j in sorted(jobs, reverse=True):
        lo, hi = min(k, j), max(k, j)
        for t, keep in ((i, k), (i + 1, j)):
            cut = sacrificed[t].copy()
            if cut[lo : hi + 1].any():
                continue
            cut[lo : hi + 1] = True
            cut[keep] = False
            loss = float(fractions[:, t, cut].sum(1).max())
            if loss > 0.005:
                continue
            sacrificed[t] = cut
            moves.append(Move(first_row + t, keep, lo, hi, loss))
    result = data.copy()
    for move in moves:
        t = move.row - first_row
        live = np.flatnonzero(~sacrificed[t])
        for j in range(move.lo, move.hi + 1):
            if j != move.keep:
                nearest = live[abs(delays[t, live] - delays[t, j]).argmin()]
                result[:, t, nearest, 1:] += data[:, t, j, 1:]
                result[:, t, j, 1:] = 0
                result[:, t, j, 0] = delays[t, move.keep]
    _validate(result)
    return result, tuple(moves)


@dataclass(frozen=True)
class SegmentInput:
    """时间列是全程秒数。每个端口按同一列顺序给出左右源行键与等间隔规划节点。"""

    index: int
    frames: tuple[int, int]
    first_row: int
    total_rows: int
    start_s: float
    stop_s: float
    rate_hz: float
    carrier_hz: float
    ports: tuple[tuple[int, int], ...]
    times_s: np.ndarray
    sources: tuple[tuple[np.ndarray, np.ndarray], ...]
    nodes: tuple[PathSamples, ...]

    @property
    def duration_s(self):
        return self.stop_s - self.start_s


@dataclass(frozen=True)
class SegmentPlan:
    grid: SegmentInput
    methods: tuple[str, ...]
    allocations: tuple | None
    sides: tuple | None
    knots: tuple | None


@dataclass(frozen=True)
class TapTable:
    """保留原对照表的逐值精度。对外接口只取秒、实部、虚部和有效掩码。"""

    columns_ns: np.ndarray
    left_groups: np.ndarray | None = None
    right_groups: np.ndarray | None = None
    order: np.ndarray | None = None
    carrier_residual: np.ndarray | None = None

    @property
    def delay_s(self):
        return self.columns_ns[..., 0] / 1e9

    @property
    def re(self):
        return self.columns_ns[..., 1]

    @property
    def im(self):
        return self.columns_ns[..., 2]

    @property
    def valid(self):
        return (self.re != 0) | (self.im != 0)

    def slice(self, sl):
        return TapTable(
            *(
                None if v is None else v[:, sl]
                for v in (
                    self.columns_ns,
                    self.left_groups,
                    self.right_groups,
                    self.order,
                    self.carrier_residual,
                )
            )
        )


@dataclass(frozen=True)
class Solution:
    first_row: int
    rows: TapTable
    anchors: TapTable
    moves: tuple[Move, ...] = ()
    dependency: str | None = None
    members: tuple | None = None

    def blocks(self, max_rows):
        """交接已在全段完成。任意切块只能影响输出方式。"""
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("分块行数须为正整数")
        for i in range(0, self.rows.columns_ns.shape[1], max_rows):
            yield self.first_row + i, self.rows.slice(slice(i, i + max_rows))


def check_capacity(ports, rows, extra_per_row=0):
    # 保守地按四张结果表、左右组号、拆分次序和拟合残差核算。独立评分由外层另计。
    if (
        type(extra_per_row) is not int
        or extra_per_row < 0
        or rows <= 0
        or ports <= 0
        or ports * (rows + 2) * ((4 * 3 + 3) * SLOTS * 8 + 3 * 16 + extra_per_row)
        > 256 * 1024**2
    ):
        raise ValueError("单段抽头数组为空或超过 256 MiB，请缩短源区段")


def _check_sample(sample, n, size):
    for x, shape, kind in (
        (sample.coefficients, (n, size, 1), "c"),
        (sample.delay_s, (n, size), "f"),
        (sample.doppler_hz, (n, size, 1), "f"),
        (sample.envelope, (n, size), "f"),
    ):
        if x.shape != shape or x.dtype.kind != kind or not np.isfinite(x).all():
            raise ValueError("逐径样点与端口来源、行数或数值类型不符")
    if (sample.delay_s < 0).any():
        raise ValueError("逐径时延不能为负")


def _check_grid(g):
    n = len(g.times_s)
    check_capacity(len(g.ports), n)
    end = g.first_row + n
    if (
        any(type(x) is not int or x < 0 for x in (g.index, g.first_row, g.total_rows))
        or end > g.total_rows
        or tuple(_port_list(g.ports)) != g.ports
        or len(g.frames) != 2
        or not all(map(_identifier, g.frames))
        or g.frames[1] != g.frames[0] + 1
        or not len(g.nodes) == len(g.sources) == len(g.ports)
        or not np.isfinite([g.start_s, g.stop_s, g.rate_hz, g.carrier_hz]).all()
        or not (g.rate_hz > 0 and g.carrier_hz > 0 and 0 <= g.start_s < g.stop_s)
        or not np.array_equal(
            g.times_s, np.arange(g.first_row, end, dtype=float) / g.rate_hz
        )
        or g.times_s[0] < g.start_s
        or g.times_s[-1] >= g.stop_s
        or (g.first_row and (g.first_row - 1) / g.rate_hz >= g.start_s)
        or (end < g.total_rows and end / g.rate_hz < g.stop_s)
        or (end == g.total_rows and g.rate_hz != g.total_rows / g.stop_s)
    ):
        raise ValueError("区段端口或时间网格不完整")
    for (left, right), node in zip(g.sources, g.nodes, strict=True):
        if left.ndim != 1 or left.shape != right.shape:
            raise ValueError("两端源行键数量不一致")
        for keys in (left, right):
            if (
                keys.dtype.kind != "i"
                or (keys < -1).any()
                or len(np.unique(keys[keys >= 0])) != np.count_nonzero(keys >= 0)
            ):
                raise ValueError("源行键须唯一，缺侧用 -1")
        if np.any((left < 0) & (right < 0)):
            raise ValueError("轨迹缺少两侧来源")
        _check_sample(node, _STEPS + 1, len(left))
        for row, keys in ((0, left), (-1, right)):
            if not np.array_equal(node.coefficients[row, :, 0] != 0, keys >= 0):
                raise ValueError("两端非零的传导射线须与源行键逐列对应")


@dataclass(frozen=True)
class _Endpoint:
    coefficients: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray


def _freeze(x):
    # 不能仅设只读标志，调用方可能仍持有原数组的其他可写视图。
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


def _snapshot(grid):
    return replace(
        grid,
        times_s=_freeze(grid.times_s),
        sources=tuple((_freeze(left), _freeze(right)) for left, right in grid.sources),
        nodes=tuple(
            PathSamples(
                _freeze(p.coefficients),
                _freeze(p.delay_s),
                _freeze(p.doppler_hz),
                _freeze(p.envelope),
            )
            for p in grid.nodes
        ),
    )


def plan_segment(grid, methods, *, allocations=None):
    """固定成员沿用宿主分配。联合选点有独立节点，只能单独规划。"""
    methods = tuple(methods)
    if (
        not methods
        or len(set(methods)) != len(methods)
        or (methods != ("joint_band",) and not set(methods) <= set(CANDIDATES))
        or ("fixed_members" in methods) != (allocations is not None)
    ):
        raise ValueError("抽头方案或固定成员分配不匹配")
    _check_grid(grid)
    if methods == ("joint_band",):
        joint_band.check_paths(grid.nodes)
    grid = _snapshot(grid)
    fixed = sides = knots = None
    if allocations is not None:
        if tuple(allocations) != grid.ports:
            raise ValueError("固定成员端口顺序不符")
        frozen = []
        for a, (left, right) in zip(allocations.values(), grid.sources, strict=True):
            if (
                a.members.duration_s != grid.duration_s
                or not np.array_equal(a.members.left_rows, left)
                or not np.array_equal(a.members.right_rows, right)
            ):
                raise ValueError("固定成员与区段来源不符")
            members = replace(
                a.members,
                left_rows=left,
                right_rows=right,
                left_groups=_freeze(a.members.left_groups),
                right_groups=_freeze(a.members.right_groups),
            )
            frozen.append(
                replace(
                    a,
                    members=members,
                    left=_freeze(a.left),
                    right=_freeze(a.right),
                    vacant_delay=_freeze(a.vacant_delay),
                )
            )
        fixed = tuple(frozen)
    if "split_12_12" in methods:

        def groups(i):
            return _end_groups(
                [
                    _Endpoint(v.coefficients[i], v.delay_s[i], v.doppler_hz[i, :, 0])
                    for v in grid.nodes
                ]
            )

        sides = tuple(zip(groups(0), groups(-1), strict=True))
    if "shared_a" in methods or "guarded_d" in methods:
        knots = _knots(grid.nodes)
    if methods == ("joint_band",):
        knots = _pair_knots(
            [
                joint_band.propose(grid.nodes, i, SLOTS, _kernel, REGULARIZATION)
                for i in range(_STEPS + 1)
            ]
        )
    return SegmentPlan(grid, methods, fixed, sides, knots)


def _tables(plan, n):
    shape = (len(plan.grid.ports), n, SLOTS)

    def values():
        return np.empty((*shape, 3))

    def keys():
        return np.empty(shape, np.int64)

    out = {}
    if plan.allocations is not None:
        out["fixed_members"] = TapTable(values(), keys(), keys())
    if plan.sides is not None:
        out["split_12_12"] = TapTable(values(), order=keys())
    if plan.knots is not None:
        # 同一次规划只有一组节点。这里暂存逐口投影，方法名只在交接后对外给出。
        out["_fit"] = TapTable(values())
    return out


def _fill(plan, targets, sl, t, samples, carrier):
    grid = plan.grid
    # 只比较恰好重合的真实采样，不把附近的行挪到规划节点。
    _, actual, planned = np.intersect1d(
        t,
        np.linspace(0, grid.duration_s, _STEPS + 1),
        assume_unique=True,
        return_indices=True,
    )
    if plan.knots is not None:
        x, u = _positions(plan.knots, t, grid.duration_s)
    for i, sample in enumerate(samples):
        left, right = grid.sources[i]
        _check_sample(sample, len(t), len(left))
        if actual.size and any(
            not np.array_equal(
                getattr(sample, k)[actual], getattr(grid.nodes[i], k)[planned]
            )
            for k in ("coefficients", "delay_s", "doppler_hz")
        ):
            raise ValueError("实际逐径样点与同一时刻的规划节点不符")
        # 固定沿连续的射线轴求和，避免列优先输入因分块大小产生末位差异。
        h = np.ascontiguousarray(sample.coefficients[:, :, 0])
        if plan.allocations is not None:
            result = plan.allocations[i].render(sample, t, SLOTS)
            table = targets["fixed_members"]
            table.columns_ns[i, sl] = result.columns_ns().reshape(len(t), SLOTS, 3)
            table.left_groups[i, sl] = result.left_groups
            table.right_groups[i, sl] = result.right_groups
        if plan.sides is not None:
            table = targets["split_12_12"]
            table.columns_ns[i, sl], table.order[i, sl] = _split(
                grid.duration_s,
                (left >= 0) & (right >= 0),
                plan.sides[i],
                h,
                t,
                grid.carrier_hz,
            )
        if plan.knots is not None:
            z = project_shared(x, u, h, sample.delay_s)
            targets["_fit"].columns_ns[i, sl] = np.stack((x, z.real, z.imag), axis=2)
            carrier[i, sl] = _sum(h)


def _fit_table(columns, carrier):
    # 只核对载频复数和约束。不能用这个残差代替独立带内评分。
    z = columns[..., 1] + 1j * columns[..., 2]
    residual = abs(_sum(z.reshape(-1, SLOTS)).reshape(carrier.shape) - carrier)
    if not np.isfinite(residual).all():
        raise ValueError("共享时延拟合残差无效")
    return TapTable(columns, carrier_residual=residual)


def _members(plan):
    # 次序与排序前各口的非空槽一致。左右成员分别使用相应帧的源行键。
    return tuple(
        tuple(
            tuple(tuple(map(int, keys[ids])) for ids, _, _ in groups)
            for keys, groups in zip(pair, sides, strict=True)
        )
        for pair, sides in zip(plan.grid.sources, plan.sides, strict=True)
    )


def render_segment(
    plan: SegmentPlan, blocks: Iterable[SampleBlock]
) -> dict[str, Solution]:
    """输入块须恰好覆盖该段。先算全部端口，再做一次跨块交接，失败不返回部分结果。"""
    grid = plan.grid
    n = len(grid.times_s)
    rows, anchors = _tables(plan, n), _tables(plan, 2)
    carrier = np.empty((len(grid.ports), n), complex)
    ends = np.empty((len(grid.ports), 2), complex)
    boundary = [
        PathSamples(
            v.coefficients[[0, -1]],
            v.delay_s[[0, -1]],
            v.doppler_hz[[0, -1]],
            v.envelope[[0, -1]],
        )
        for v in grid.nodes
    ]
    _fill(plan, anchors, slice(None), np.array([0.0, grid.duration_s]), boundary, ends)
    cursor = 0
    for block in blocks:
        stop = cursor + len(block.times_s)
        sl = slice(cursor, stop)
        if (
            type(block.segment_index) is not int
            or type(block.first_row) is not int
            or block.segment_index != grid.index
            or block.first_row != grid.first_row + cursor
            or stop <= cursor
            or stop > n
            or tuple(block.paths) != grid.ports
            or not np.array_equal(block.times_s, grid.times_s[sl])
        ):
            raise ValueError("区段、时刻、端口或分块顺序不匹配")
        _fill(
            plan,
            rows,
            sl,
            grid.times_s[sl] - grid.start_s,
            block.paths.values(),
            carrier,
        )
        cursor = stop
    if cursor != n:
        raise ValueError("整段抽头没有覆盖全部行")
    for v in (*rows.values(), *anchors.values()):
        _validate(v.columns_ns)
    out = {}
    for name in plan.methods:
        if name in ("guarded_d", "joint_band"):
            data, moves = protect_handoffs(
                rows["_fit"].columns_ns,
                first_row=grid.first_row,
                protect_first=grid.index > 0,
                protect_last=grid.first_row + n < grid.total_rows,
            )
            out[name] = Solution(
                grid.first_row,
                _fit_table(data, carrier),
                _fit_table(anchors["_fit"].columns_ns.copy(), ends),
                moves,
                SHARED_VERSION if name == "guarded_d" else None,
            )
        elif name == "shared_a":
            out[name] = Solution(
                grid.first_row,
                _fit_table(rows["_fit"].columns_ns, carrier),
                _fit_table(anchors["_fit"].columns_ns, ends),
            )
        else:
            out[name] = Solution(
                grid.first_row,
                rows[name],
                anchors[name],
                members=_members(plan) if name == "split_12_12" else None,
            )
    return out
