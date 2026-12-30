"""下行动态传导的 24 槽离线对照。独立计算未压缩参考，各带宽共用同一输出。"""

from dataclasses import dataclass, field

import numpy as np

from .mpdb_clock import SampleBlock
from .mpdb_conducted import Conducted, responses
from .mpdb_plugins import segment_taps as _solver
from .mpdb_plugins.segment_taps import (
    _STEPS,
    BANDS,
    CANDIDATES,
    SLOTS,
    Move,
    SegmentInput,
    check_capacity,
    plan_segment,
    render_segment,
)
from .tap_budget import plan_slot_budgets

VERSION = "mpdb-conducted-trials/1"

# 保留现有研发入口。内部函数仍供数值回归核对。
project_shared = _solver.project_shared
protect_handoffs = _solver.protect_handoffs
_validate = _solver._validate
_end_groups = _solver._end_groups
_pick = _solver._pick
_positions = _solver._positions
_ward = _solver._ward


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


def _blocks(grid, segment, block_rows):
    for start in range(0, len(grid.times_s), block_rows):
        # 校验所用时间网格不能和实际写出块共享可写内存。
        t = grid.times_s[start : start + block_rows].copy()
        yield SampleBlock(
            grid.first_row + start,
            grid.index,
            t,
            {p: segment.links[p].sample(t - grid.start_s) for p in grid.ports},
        )


def segment_inputs(schedule, *, block_rows=32, extra_per_row=0):
    """按真实时钟给出段内规划节点和写出行。两端锚点独立，不重复写入。"""
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError("分块行数须为正整数")
    if type(schedule.tap_limit) is not int or schedule.tap_limit != SLOTS:
        raise ValueError("整段抽头需要 24 槽预算")
    timeline = schedule.timeline
    if not np.isfinite(timeline.bandwidth_hz) or timeline.bandwidth_hz < max(BANDS):
        raise ValueError("双带宽比较需要覆盖 100 MHz 的共同时间轴")
    ports = tuple(timeline.segments[0].links)
    ranges = list(timeline.row_ranges())
    for _, lo, hi in ranges:
        check_capacity(len(ports), hi - lo, extra_per_row)
    for k, lo, hi in ranges:
        segment = timeline.segments[k]
        nodes = np.linspace(0, segment.stop_s - segment.start_s, _STEPS + 1)
        sources = tuple(schedule.allocations[k][p].members for p in ports)
        grid = SegmentInput(
            k,
            (segment.left_frame, segment.right_frame),
            lo,
            timeline.rows,
            segment.start_s,
            segment.stop_s,
            timeline.rate_hz,
            timeline.carrier_hz,
            ports,
            np.arange(lo, hi, dtype=float) / timeline.rate_hz,
            tuple((m.left_rows, m.right_rows) for m in sources),
            tuple(segment.links[p].sample(nodes) for p in ports),
        )
        yield grid, _blocks(grid, segment, block_rows)


def _with_reference(grid, blocks, reference, offsets):
    for block in blocks:
        start = block.first_row - grid.first_row
        for i, p in enumerate(grid.ports):
            sample = block.paths[p]
            reference[i, start : start + len(block.times_s)] = responses(
                sample.coefficients[:, :, 0], sample.delay_s, offsets
            )
        yield block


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
    if dense:
        fixed = fixed.dense()
    offsets = (
        np.array([-50e6, 0, 50e6])
        if spectrum_only
        else np.concatenate([np.linspace(-bw / 2, bw / 2, 41) for bw in BANDS])
    )
    sequence = object()
    for grid, blocks in segment_inputs(
        fixed, block_rows=block_rows, extra_per_row=len(offsets) * 16
    ):
        plan = plan_segment(grid, CANDIDATES, allocations=fixed.allocations[grid.index])
        reference = np.empty(
            (len(grid.ports), len(grid.times_s), len(offsets)), complex
        )
        solved = render_segment(plan, _with_reference(grid, blocks, reference, offsets))
        yield Trial(
            grid.index,
            grid.first_row,
            grid.ports,
            grid.times_s,
            offsets.copy(),
            reference,
            {k: v.rows.columns_ns for k, v in solved.items()},
            {k: v.anchors.columns_ns for k, v in solved.items()},
            solved["guarded_d"].moves,
            sequence,
        )
