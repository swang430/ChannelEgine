"""下行动态传导的 24 槽离线对照。整段独立导出，各带宽共用输出，不选择默认版本。"""

import heapq
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from .channel_comparison import _real
from .mpdb_conducted import Conducted, _sum, responses
from .tap_budget import plan_slot_budgets

VERSION = "mpdb-conducted-trials/1"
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


@dataclass(frozen=True)
class Trial:
    index: int
    first_row: int
    ports: tuple[tuple[int, int], ...]
    times_s: np.ndarray
    offsets_hz: np.ndarray
    reference: np.ndarray
    # 端口、时刻、槽号、(纳秒、实部、虚部)。左右锚点单列，不重复写入。
    rows: dict[str, np.ndarray]
    anchors: dict[str, np.ndarray]
    moves: tuple[Move, ...]
    sequence: object = field(repr=False, compare=False)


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


def _split(link, parts, z, t, carrier):
    # 匹配径的同一复值拆给两端。单侧径已在射线演进时施加生灭包络。
    right = _smooth(t[:, None] / link.duration_s)
    both = link.start.present & link.stop.present
    out = np.zeros((len(t), SLOTS, 3))
    i = 0
    for groups, share, dt in zip(
        parts, (1 - right, right), (t, t - link.duration_s), strict=True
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
    return np.take_along_axis(out, order[:, :, None], axis=1)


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


def _knots(links, duration):
    samples = [link.sample(np.linspace(0, duration, _STEPS + 1)) for link in links]
    selected = []
    for i in range(_STEPS + 1):
        weights, delays = [], []
        for sample in samples:
            z, d = sample.coefficients[i, :, 0], sample.delay_s[i]
            idx = _ordered(z, d, sample.doppler_hz[i, :, 0])
            weights.append(_power(z[idx]))
            delays.append(d[idx])
        selected.append(_pick(np.concatenate(delays) * 1e9, np.concatenate(weights)))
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
    z, d = np.asarray(coefficients, complex), _real(delay_s, "时延")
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
    ] + 0.001 * np.eye(x.shape[1])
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


def _render(segment, allocations, ports, carrier):
    links = [segment.links[p] for p in ports]
    duration = segment.stop_s - segment.start_s
    sides = tuple(
        zip(
            _end_groups([v.start for v in links]),
            _end_groups([v.stop for v in links]),
            strict=True,
        )
    )
    knots = _knots(links, duration)

    def render(t, rows, ref=None, offsets=None):
        x, u = _positions(knots, t, duration)
        for ip, p in enumerate(ports):
            link = links[ip]
            rays = link.sample(t)
            h = rays.coefficients[:, :, 0]
            fixed = allocations[p].render(rays, t, SLOTS)
            rows["fixed_members"][ip] = fixed.columns_ns().reshape(len(t), SLOTS, 3)
            rows["split_12_12"][ip] = _split(link, sides[ip], h, t, carrier)
            z = project_shared(x, u, h, rays.delay_s)
            rows["shared_a"][ip] = np.stack((x, z.real, z.imag), axis=2)
            if ref is not None:
                ref[ip] = responses(h, rays.delay_s, offsets)

    return render


def iter_trials(model: Conducted, *, block_rows=32, dense=False, spectrum_only=False):
    """用相同射线和时钟依次产生整段试验。加密时重做交接，禁止按频带或区段拼接。"""
    if (
        type(block_rows) is not int
        or block_rows < 1
        or type(dense) is not bool
        or type(spectrum_only) is not bool
    ):
        raise ValueError("分块行数须为正整数，加密和仅频谱选项须为布尔值")
    fixed = plan_slot_budgets(model, budgets=(SLOTS,))[SLOTS]
    timeline = fixed.dense().timeline if dense else fixed.timeline
    if timeline.bandwidth_hz < max(BANDS):
        raise ValueError("双带宽比较需要覆盖 100 MHz 的共同时间轴")
    offsets = (
        np.array([-50e6, 0, 50e6])
        if spectrum_only
        else np.concatenate([np.linspace(-bw / 2, bw / 2, 41) for bw in BANDS])
    )
    ports = tuple(timeline.segments[0].links)
    ranges = list(timeline.row_ranges())
    # D 按整段优势顺序处理冲突。分段限制只拒绝过大的试验，不重新设置速率或压缩行数。
    for _, lo, hi in ranges:
        if (hi - lo) * len(ports) * (
            4 * SLOTS * 3 * 8 + len(offsets) * 16
        ) > 256 * 1024**2:
            raise ValueError("单段对照数组超过 256 MiB，请缩短源区段")
    sequence = object()
    for k, lo, hi in ranges:
        segment = timeline.segments[k]
        render = _render(segment, fixed.allocations[k], ports, timeline.carrier_hz)
        times = np.arange(lo, hi, dtype=float) / timeline.rate_hz
        reference = np.empty((len(ports), len(times), len(offsets)), complex)

        def empty(n):
            return {
                name: np.empty((len(ports), n, SLOTS, 3)) for name in CANDIDATES[:-1]
            }

        anchors = empty(2)
        render(np.array([0.0, segment.stop_s - segment.start_s]), anchors)
        anchors["guarded_d"] = anchors["shared_a"].copy()
        rows = empty(len(times))
        for start in range(0, len(times), block_rows):
            sl = slice(start, start + block_rows)
            render(
                times[sl] - segment.start_s,
                {name: v[:, sl] for name, v in rows.items()},
                reference[:, sl],
                offsets,
            )
        for taps in (*anchors.values(), *rows.values()):
            _validate(taps)
        rows["guarded_d"], moves = protect_handoffs(
            rows["shared_a"],
            first_row=lo,
            protect_first=k > 0,
            protect_last=hi < timeline.rows,
        )
        yield Trial(
            k,
            lo,
            ports,
            times,
            offsets.copy(),
            reference,
            rows,
            anchors,
            moves,
            sequence,
        )
