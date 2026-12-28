"""在每口每行的预算内交接固定成员组。设备槽号始终取最终的时延顺序。"""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .mpdb_clock import SampleBlock, Timeline
from .mpdb_conducted import Conducted, Members, _power_delay, fixed_groups

Port = tuple[int, int]


@dataclass(frozen=True)
class Usage:
    device_slots: int
    used_taps: np.ndarray
    zero_slots: np.ndarray


def slot_usage(coefficients, *, tap_limit=24):
    """按实际复系数逐行计数。零幅包含预留、相消和文件补齐的位置。"""
    values = np.asarray(coefficients)
    if (
        type(tap_limit) is not int
        or not 1 <= tap_limit <= 24
        or values.ndim != 2
        or not len(values)
        or not 1 <= values.shape[1] <= tap_limit
        or values.dtype.kind not in "iufc"
        or not np.isfinite(values).all()
    ):
        raise ValueError("设备槽位须在预算内，复系数须为非空有限二维数组")
    slots = values.shape[1]
    used = np.count_nonzero(values, axis=1)
    return Usage(slots, used, slots - used)


@dataclass(frozen=True)
class TapRows:
    coefficients: np.ndarray
    delay_s: np.ndarray
    # 每行按最终输出顺序记录原两侧簇轨迹。-1 表示该侧无分配。
    left_groups: np.ndarray
    right_groups: np.ndarray

    @property
    def usage(self):
        return slot_usage(self.coefficients)

    def columns_ns(self):
        """输出列按槽位交替排列。时延秒只在此处转纳秒。"""
        with np.errstate(over="ignore"):
            delay = self.delay_s * 1e9
        if not np.isfinite(delay).all():
            raise ValueError("输出时延超过纳秒可表示范围")
        z = self.coefficients
        return np.stack((delay, z.real, z.imag), axis=2).reshape(len(z), -1)


@dataclass(frozen=True)
class SlotBlock:
    source: SampleBlock
    taps: dict[Port, TapRows]


@dataclass(frozen=True)
class _Allocation:
    members: Members
    left: np.ndarray
    right: np.ndarray
    vacant_delay: np.ndarray
    reserved: tuple[float, ...] = ()

    def render(self, paths, elapsed_s, limit):
        t = np.asarray(elapsed_s)[:, None]
        x = fixed_groups(paths, self.members, elapsed_s)
        n, count = x.coefficients.shape
        z = np.zeros((n, limit), complex)
        delay = np.zeros((n, limit))
        left = np.full((n, limit), -1, np.int64)
        right = left.copy()
        if count:
            # 单侧组也在零幅端点预留自己的时延。其余补齐位置始终排在末尾。
            raw = x.delay_s
            raw[0] = np.where((t[0] == 0) & (self.left < 0), self.vacant_delay, raw[0])
            raw[-1] = np.where(
                (t[-1] == self.members.duration_s) & (self.right < 0),
                self.vacant_delay,
                raw[-1],
            )
            delay[:, :count] = raw
            coeff = x.coefficients
            z[:, :count] = coeff
            left[:, :count] = np.where(
                (coeff != 0) & (t < self.members.duration_s), self.left, -1
            )
            right[:, :count] = np.where((coeff != 0) & (t > 0), self.right, -1)
        end = count + len(self.reserved)
        if end:
            delay[:, count:end] = self.reserved
            delay[:, end:] = delay[:, :end].max(axis=1, keepdims=True)
        # 时延相同按同一端点的簇轨迹排序，不能由下一段的生灭改变当前槽位顺序。
        key = np.where(
            (t > self.members.duration_s / 2) & (right >= 0),
            right,
            np.where(left >= 0, left, right),
        )
        key[key < 0] = np.iinfo(np.int64).max
        order = np.lexsort((key, delay), axis=1)
        return TapRows(
            *(np.take_along_axis(v, order, axis=1) for v in (z, delay, left, right))
        )


@dataclass(frozen=True)
class Schedule:
    timeline: Timeline
    tap_limit: int
    allocations: tuple[dict[Port, _Allocation], ...]

    def sample(self, segment_index, port, elapsed_s):
        """在指定段内取样。可含首尾时刻，用于交界核对。"""
        if type(segment_index) is not int or not 0 <= segment_index < len(
            self.allocations
        ):
            raise ValueError("区段序号越界")
        segment = self.timeline.segments[segment_index]
        x = segment.links[port].sample(elapsed_s)
        return self.allocations[segment_index][port].render(
            x, elapsed_s, self.tap_limit
        )

    def dense(self):
        return replace(self, timeline=self.timeline.dense())

    def blocks(self, max_rows):
        """与未压缩参考使用相同的采样、行号和分块。"""
        for source in self.timeline.blocks(max_rows):
            k = source.segment_index
            t = source.times_s - self.timeline.segments[k].start_s
            yield SlotBlock(
                source,
                {
                    p: self.allocations[k][p].render(paths, t, self.tap_limit)
                    for p, paths in source.paths.items()
                },
            )


def _groups(ids, edge, frame, port, limit):
    groups = np.unique(ids[ids >= 0])
    if len(groups) and int(groups[-1]) > np.iinfo(np.int64).max:
        raise ValueError("组号超出非负 int64 范围")
    if len(groups) > limit:
        raise ValueError(
            f"第 {frame} 帧发射口 {port[0]} 接收口 {port[1]} 有 {len(groups)} 组，超过预算 {limit}"
        )
    result = {}
    for track in groups:
        mask = ids == track
        h = abs(edge.coefficients[mask, 0])
        amplitude = np.hypot.reduce(h)
        delay = _power_delay(h[None, :], edge.delay_s[mask][None, :])[0]
        result[int(track)] = (amplitude, delay)
    return result


def _handoff(a, b, limit):
    common = sorted(a.keys() & b.keys())
    old = sorted(a.keys() - b.keys())
    new = sorted(b.keys() - a.keys())
    pairs = [(k, k) for k in common]
    needed = len(common) + len(old) + len(new) - limit
    if needed > 0:
        # 合并两个端点的功率分布，新增的时延平方误差为 Pa Pb Δτ² / (Pa + Pb)。
        # 只配预算所需的对数。每个负成本虚列恰好让一个旧组独自淡出。
        x, t0 = np.array([a[k] for k in old]).T
        y, t1 = np.array([b[k] for k in new]).T
        small = np.minimum(x[:, None], y)
        large = np.maximum(x[:, None], y)
        ratio = np.divide(
            small, large, out=np.zeros_like(small, dtype=float), where=large > 0
        )
        gain = small / np.hypot(1, ratio)
        span = max(t0.max(), t1.max())
        cost = (gain / (gain.max() or 1) * ((t0[:, None] - t1) / (span or 1))) ** 2
        padded = np.pad(cost, ((0, 0), (0, len(old) - needed)), constant_values=-1)
        ii, jj = linear_sum_assignment(padded)
        joined = [(old[i], new[j]) for i, j in zip(ii, jj, strict=True) if j < len(new)]
        pairs.extend(joined)
        old = sorted(set(old) - {i for i, _ in joined})
        new = sorted(set(new) - {j for _, j in joined})
    return pairs + [(k, -1) for k in old] + [(-1, k) for k in new]


def _decide(request, *, equal):
    from .mpdb_plugins import make_response
    from .mpdb_plugins.taps import iter_groups

    offsets = [0]
    pairs = []
    for left, right, limit in iter_groups(request):
        if equal:
            left = {k: (1.0, x[1]) for k, x in left.items()}
            right = {k: (1.0, x[1]) for k, x in right.items()}
        pairs.extend(_handoff(left, right, limit))
        offsets.append(len(pairs))
    return make_response(
        request,
        {
            "pair_offsets": np.asarray(offsets, dtype="<i8"),
            "pairs": np.asarray(pairs, dtype="<i8").reshape(-1, 2),
        },
    )


def weighted(request):
    """现有幅度加权时延代价。"""
    return _decide(request, equal=False)


def delay_only(request):
    """仅用于鉴别。选择交接时令各组等幅，宿主渲染仍用实际复量。"""
    return _decide(request, equal=True)


def _allocate(members, a, b, pairs):
    left = np.array([i for i, _ in pairs], np.int64)
    right = np.array([j for _, j in pairs], np.int64)

    def remap(ids, tracks):
        dest = {int(k): i for i, k in enumerate(tracks) if k >= 0}
        dest[-1] = -1
        return np.fromiter((dest[k] for k in ids), np.int64)

    # 只替换当前区段的归并编号。相邻时刻不复用已排序的列号推断射线身份。
    view = replace(
        members,
        left_groups=remap(members.left_groups, left),
        right_groups=remap(members.right_groups, right),
    )
    vacant = np.array([a[i][1] if i >= 0 else b[j][1] for i, j in pairs])
    return _Allocation(view, left, right, vacant)


def _reserve(plans, port, limit):
    # 空列延续相邻段已预留的时延，避免仅因补零位置改变而让强径换槽。
    # 先延续上一段的空位，再容纳下一段的预留。等时延也按出现次数核对。
    for sequence, entry, exit_side in (
        (plans, "left", "right"),
        (reversed(plans), "right", "left"),
    ):
        reserve = Counter()
        for plan in sequence:
            a = plan[port]
            spare = limit - len(a.left) - len(a.reserved)
            if reserve and spare:
                present = Counter(a.vacant_delay[getattr(a, entry) < 0]) + Counter(
                    a.reserved
                )
                extra = tuple((reserve - present).elements())[:spare]
                a = replace(a, reserved=a.reserved + extra)
                plan[port] = a
            reserve = Counter(a.vacant_delay[getattr(a, exit_side) < 0]) + Counter(
                a.reserved
            )


def _validate(m, link, previous):
    if m.duration_s != link.duration_s:
        raise ValueError("成员与射线的段时长不一致")
    endpoints = []
    for rows, groups, present in (
        (m.left_rows, m.left_groups, link.start.present),
        (m.right_rows, m.right_groups, link.stop.present),
    ):
        if any(
            x.shape != present.shape
            or x.dtype.kind not in "iu"
            or np.any(x < -1)
            or not np.array_equal(x >= 0, present)
            for x in (rows, groups)
        ):
            raise ValueError("端点成员、源行和射线覆盖不一致")
        edge = dict(
            zip(
                rows[present],
                zip(link.tracks[present], groups[present], strict=True),
                strict=True,
            )
        )
        if len(edge) != np.count_nonzero(present):
            raise ValueError("端点源行重复")
        endpoints.append(edge)
    first = np.where(link.start.present, m.left_rows, m.right_rows)
    born = ~link.start.present
    continuous = (
        np.array_equal(first, link.tracks)
        if previous is None
        else previous == endpoints[0]
    )
    if not continuous or not np.array_equal(first[born], link.tracks[born]):
        raise ValueError("相邻区段的源行、端口或轨迹归属不一致")
    return endpoints[1]


def build_schedule(model: Conducted, limit: int, *, taps=None, tap_batch_size=1024):
    """先检验每段两端的组数，单端超限不能靠截断生成。"""
    if type(limit) is not int or not 1 <= limit <= 24:
        raise ValueError("动态传导预算必须是 1 至 24 之间的整数")
    records = []
    plans = [{} for _ in model.members]
    previous = {}
    for index, (seg, pairs) in enumerate(
        zip(model.timeline.segments, model.members, strict=True)
    ):
        if seg.links.keys() != pairs.keys() or (
            previous and pairs.keys() != previous.keys()
        ):
            raise ValueError("端口和分组依据不一致")
        for port, members in pairs.items():
            previous[port] = _validate(members, seg.links[port], previous.get(port))
            link = seg.links[port]
            a = _groups(members.left_groups, link.start, seg.left_frame, port, limit)
            b = _groups(members.right_groups, link.stop, seg.right_frame, port, limit)
            if taps is None:
                plans[index][port] = _allocate(members, a, b, _handoff(a, b, limit))
            else:
                records.append(((index, *port), limit, a, b))
    if taps is not None:
        from .mpdb_plugins.taps import decide_taps

        decisions = decide_taps(records, taps, tap_batch_size)
        for ((index, tx, rx), _, a, b), pairs in zip(records, decisions, strict=True):
            port = (tx, rx)
            plans[index][port] = _allocate(model.members[index][port], a, b, pairs)
    for port in previous:
        _reserve(plans, port, limit)
    return Schedule(model.timeline, limit, tuple(plans))
