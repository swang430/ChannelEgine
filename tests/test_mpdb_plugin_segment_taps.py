"""整段求解只见原始逐径输入。研发对照额外持有独立评分频点和参考频响。"""

from dataclasses import replace

import numpy as np
import pytest

from mimo_ota_simulator import mpdb_candidates as research
from mimo_ota_simulator.mpdb_plugins.segment_taps import plan_segment, render_segment
from mimo_ota_simulator.tap_budget import plan_slot_budgets
from tests.test_mpdb_candidates import NAMES, trial_source
from tests.test_mpdb_conducted import P, R, make, rays, route


def inputs(block=3):
    schedule = plan_slot_budgets(trial_source(), budgets=(24,))[24]
    grid, blocks = next(research.segment_inputs(schedule, block_rows=block))
    return schedule, grid, list(blocks)


@pytest.mark.parametrize("name", NAMES)
def test_standalone_solver_is_independent_of_comparison_grid(name, monkeypatch):

    reference = next(research.iter_trials(trial_source(), block_rows=7))
    monkeypatch.setattr(
        research, "responses", lambda *_: pytest.fail("不许访问评分频点")
    )
    schedule, grid, blocks = inputs()
    assert grid.ports == (P, R)
    assert not {"offsets_hz", "reference", "scores", "allocations"} & vars(grid).keys()
    assert grid.frames == (
        schedule.timeline.segments[0].left_frame,
        schedule.timeline.segments[0].right_frame,
    )
    assert len(grid.nodes[0].delay_s) == 9
    allocation = schedule.allocations[0] if name == "fixed_members" else None
    plan = plan_segment(grid, (name,), allocations=allocation)
    results = render_segment(plan, iter(blocks))
    assert list(results) == [name]
    solution = results[name]
    np.testing.assert_array_equal(solution.rows.columns_ns, reference.rows[name])
    np.testing.assert_array_equal(solution.anchors.columns_ns, reference.anchors[name])
    assert solution.moves == (reference.moves if name == "guarded_d" else ())
    assert solution.dependency == ("shared_a/1" if name == "guarded_d" else None)
    for table in (solution.rows, solution.anchors):
        delay, re, im = np.moveaxis(table.columns_ns, -1, 0)
        np.testing.assert_array_equal(table.delay_s, delay / 1e9)
        np.testing.assert_array_equal(table.re, re)
        np.testing.assert_array_equal(table.im, im)
        np.testing.assert_array_equal(table.valid, (re != 0) | (im != 0))
        if name in ("shared_a", "guarded_d"):
            np.testing.assert_array_equal(delay[0], delay[1])
    pieces = list(solution.blocks(5))
    assert [first for first, _ in pieces] == [0, 5, 10, 15]
    np.testing.assert_array_equal(
        np.concatenate([table.columns_ns for _, table in pieces], axis=1),
        reference.rows[name],
    )
    with pytest.raises(ValueError):
        list(solution.blocks(True))


@pytest.mark.parametrize(
    "mistake", ["gap", "overlap", "tail", "time", "ports", "segment", "ray"]
)
def test_no_partial_output_on_wrong_block(mistake):

    _, grid, blocks = inputs()
    if mistake == "gap":
        del blocks[1]
    elif mistake == "overlap":
        blocks.insert(1, blocks[0])
    elif mistake == "tail":
        blocks.pop()
    elif mistake == "time":
        blocks[1] = replace(blocks[1], times_s=blocks[1].times_s + 1e-8)
    elif mistake == "ports":
        blocks[1] = replace(
            blocks[1], paths=dict(reversed(list(blocks[1].paths.items())))
        )
    elif mistake == "segment":
        blocks[1] = replace(blocks[1], segment_index=1)
    else:
        sample = blocks[1].paths[P]
        blocks[1].paths[P] = replace(sample, coefficients=sample.coefficients[:, :-1])
    plan = plan_segment(grid, ("guarded_d",))
    with pytest.raises(ValueError):
        render_segment(plan, blocks)


def test_scope_limits_before_sampling(monkeypatch):

    schedule, grid, _ = inputs()
    for bad in ((), ("other",), ("shared_a", "shared_a"), ("fixed_members",)):
        with pytest.raises(ValueError):
            plan_segment(grid, bad)
    with pytest.raises(ValueError, match="24"):
        next(research.segment_inputs(replace(schedule, tap_limit=12)))
    with pytest.raises(ValueError, match="100 MHz"):
        next(
            research.segment_inputs(
                replace(
                    schedule, timeline=replace(schedule.timeline, bandwidth_hz=20e6)
                )
            )
        )
    link = schedule.timeline.segments[0].links[P]
    monkeypatch.setattr(type(link), "sample", lambda *_: pytest.fail("不得提前取样"))
    large = replace(schedule.timeline, rate_hz=1e10, rows=2 * 10**10)
    with pytest.raises(ValueError, match="单段"):
        next(research.segment_inputs(replace(schedule, timeline=large)))


def test_split_evidence_refers_to_real_sources_and_fit_has_no_invented_group():

    s, grid, blocks = inputs()
    solved = render_segment(
        plan_segment(grid, NAMES, allocations=s.allocations[0]), blocks
    )
    fixed = solved["fixed_members"].rows
    assert fixed.left_groups.shape == fixed.right_groups.shape == fixed.delay_s.shape
    split = solved["split_12_12"]
    assert split.rows.order.shape == split.rows.delay_s.shape
    for i, (a, b) in enumerate(split.members):
        for groups, source in zip((a, b), grid.sources[i], strict=True):
            rows = sorted(row for group in groups for row in group)
            assert rows and not set(rows).difference(source) and -1 not in rows
    for name in ("shared_a", "guarded_d"):
        fit = solved[name]
        assert (
            fit.members is None
            and fit.rows.order is None
            and fit.rows.left_groups is None
        )
        assert fit.rows.carrier_residual.shape == (2, 16)
        assert np.max(fit.rows.carrier_residual) < 1e-12


def test_silent_port_and_single_ray_never_spend_padding():

    frame = {P: rays([1], [25], [0]), R: rays([0], [25], [0])}
    model = make(route(frame, frame), minimum_rate_hz=16)
    schedule = plan_slot_budgets(model, budgets=(24,))[24]
    grid, blocks = next(research.segment_inputs(schedule, block_rows=1))
    for result in render_segment(
        plan_segment(grid, NAMES, allocations=schedule.allocations[0]), blocks
    ).values():
        assert not result.rows.valid[1].any()
        assert np.max(result.rows.valid[0].sum(axis=1)) <= 2
        np.testing.assert_allclose(result.rows.re[0].sum(axis=-1), 1)


def test_grid_cannot_be_shortened_by_truncating_the_last_segment():

    schedule, _, _ = inputs()
    (_, _), (g, _) = research.segment_inputs(schedule)
    shortened = replace(g, times_s=g.times_s[:-1], total_rows=g.total_rows - 1)
    with pytest.raises(ValueError):
        plan_segment(shortened, ("shared_a",))
    with pytest.raises(ValueError):
        next(research.segment_inputs(schedule, extra_per_row=-1))


@pytest.mark.parametrize(
    "bad", ["source", "time", "anchor", "nonfinite", "port_id", "frame_id"]
)
def test_legal_grid_and_actual_samples_do_not_diverge(bad):

    _, g, blocks = inputs()
    if bad == "source":
        left, right = g.sources[0]
        g = replace(g, sources=((np.zeros_like(left), right), g.sources[1]))
    if bad == "time":
        blocks[1].times_s[0] += 1e-7
    if bad == "anchor":
        blocks[0].paths[P].coefficients[0, 0, 0] += 1j
    if bad == "nonfinite":
        blocks[1].paths[P].doppler_hz[1, 0, 0] = np.nan
    if bad == "port_id":
        g = replace(g, ports=((-1, 1), R))
        for b in blocks:
            b.paths[(-1, 1)] = b.paths.pop(P)
            b.paths[R] = b.paths.pop(R)
    if bad == "frame_id":
        g = replace(g, frames=(3, 3))
    with pytest.raises(ValueError):
        render_segment(plan_segment(g, ("split_12_12",)), blocks)


def test_after_planning_time_column_cannot_change_the_expected_grid():

    _, grid, blocks = inputs()
    plan = plan_segment(grid, ("guarded_d",))
    original = grid.times_s.copy()
    blocks[1].times_s[0] += 1e-7
    np.testing.assert_array_equal(original, grid.times_s)
    with pytest.raises(ValueError):
        render_segment(plan, blocks)


def test_sampling_overlap_must_match_all_plan_nodes():

    _, grid, blocks = inputs()
    plan = plan_segment(grid, ("guarded_d",))
    blocks[0].paths[R].delay_s[2, 0] += 1e-8
    with pytest.raises(ValueError):
        render_segment(plan, blocks)


def test_handoffs_across_adjacent_input_blocks_use_global_rows():
    # 第二段第 3→4 行之间出现更早的弱峰，原先两个强槽随排序换位。
    a, b = [
        {port: rays(h, delays, [0, 1, 2]) for port in (P, R)}
        for h, delays in (
            ([0.7, 0.03, 0.95], [120, 115, 145]),
            ([0.7, 0.01, 0.95], [120, 107, 145]),
        )
    ]
    model = make(route(a, a, b, b), minimum_rate_hz=32)
    schedule = plan_slot_budgets(model, budgets=(24,))[24]
    for block_rows in (1, 4, 32):
        _, (grid, blocks), _ = research.segment_inputs(schedule, block_rows=block_rows)
        plan = plan_segment(grid, ("guarded_d", "shared_a"))
        result = render_segment(plan, blocks)
        d, shared = result["guarded_d"], result["shared_a"]
        assert [(m.row, m.keep, m.lo, m.hi) for m in d.moves] == [
            (35, 1, 1, 2),
            (36, 1, 0, 1),
        ]
        assert grid.first_row == 32 and shared.moves == ()
        assert shared.rows.delay_s[0, 4, 0] < 110e-9
        assert d.rows.delay_s[0, 4, 0] == d.rows.delay_s[0, 4, 1] > 119e-9
        assert not d.rows.valid[:, 4, 0].any()
        np.testing.assert_array_equal(d.anchors.columns_ns, shared.anchors.columns_ns)
        np.testing.assert_array_equal(
            d.rows.columns_ns[:, [0, -1]], shared.rows.columns_ns[:, [0, -1]]
        )


def test_column_major_paths_keep_first_anchor_and_all_block_sizes_identical():
    from mimo_ota_simulator.mpdb_plugins.evolution_law import PathSamples, SampleBlock
    from mimo_ota_simulator.mpdb_plugins.segment_taps import SegmentInput

    def paths(n, order):
        return PathSamples(
            np.full((n, 8, 1), 0.1 + 0j, order=order),
            np.full((n, 8), 100e-9, order=order),
            np.zeros((n, 8, 1), order=order),
            np.ones((n, 8), order=order),
        )

    times = np.arange(8) / 8
    methods = ("shared_a", "guarded_d", "split_12_12")
    baseline = {}
    residuals = {}
    for order, size in (("C", 8), ("F", 1), ("F", 8)):
        grid = SegmentInput(
            0,
            (1, 2),
            0,
            8,
            0.0,
            1.0,
            8.0,
            2.565e9,
            (P,),
            times,
            ((np.arange(8), np.arange(8)),),
            (paths(9, order),),
        )
        plan = plan_segment(grid, methods)
        blocks = (
            SampleBlock(k, 0, times[k : k + size], {P: paths(size, order)})
            for k in range(0, 8, size)
        )
        for name, result in render_segment(plan, blocks).items():
            rows = result.rows.columns_ns
            np.testing.assert_array_equal(rows[:, 0], result.anchors.columns_ns[:, 0])
            np.testing.assert_array_equal(rows, baseline.setdefault(name, rows))
            if name != "split_12_12":
                residual = result.rows.carrier_residual
                np.testing.assert_array_equal(
                    residual, residuals.setdefault(name, residual)
                )
                np.testing.assert_array_equal(
                    residual[:, 0], result.anchors.carrier_residual[:, 0]
                )


def test_direct_shared_projection_normalizes_columns_before_coherent_sum():
    x = np.full((8, 1), 100.0)
    d = np.full((8, 8), 100e-9)
    z = np.full((8, 8), 0.1 + 0j)
    actual = research.project_shared(
        x, np.ones_like(x), np.asfortranarray(z), np.asfortranarray(d)
    )
    expected = research.project_shared(x, np.ones_like(x), z, d)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("born", [True, False])
def test_absent_endpoint_cannot_claim_a_source_and_fade_twice(born):
    off = {P: rays([0], [25], [0])}
    on = {P: rays([2j], [25], [0])}
    model = make(route(off, on) if born else route(on, off), minimum_rate_hz=8)
    schedule = plan_slot_budgets(model, budgets=(24,))[24]
    grid, _ = next(research.segment_inputs(schedule))
    pair = tuple(np.where(keys < 0, 999, keys) for keys in grid.sources[0])
    with pytest.raises(ValueError):
        plan_segment(replace(grid, sources=(pair,)), ("split_12_12",))


def test_changing_shared_clock_after_planning_cannot_move_written_row():
    schedule, _, _ = inputs()
    grid, blocks = next(research.segment_inputs(schedule, block_rows=3))
    plan = plan_segment(grid, NAMES, allocations=schedule.allocations[0])
    grid.times_s[1] += 0.03
    with pytest.raises(ValueError):
        render_segment(plan, blocks)


def test_planning_preserves_sources_and_anchors_despite_reused_input_buffers():
    _, grid, blocks = inputs()
    plan = plan_segment(grid, ("split_12_12",))
    expected = render_segment(plan, blocks)["split_12_12"]
    grid.sources[0][0][:] += 5000
    grid.nodes[0].coefficients[-1, 0, 0] *= 3
    result = render_segment(plan, blocks)["split_12_12"]
    assert result.members == expected.members
    np.testing.assert_array_equal(
        result.anchors.columns_ns, expected.anchors.columns_ns
    )


def test_recycled_fixed_member_workspace_cannot_replace_a_plan():
    schedule, grid, blocks = inputs()
    allocations = schedule.allocations[0]
    plan = plan_segment(grid, ("fixed_members",), allocations=allocations)
    before = render_segment(plan, blocks)["fixed_members"].rows
    allocations[P].members.left_groups[:] = 0
    allocations[P].right[:] = 100
    after = render_segment(plan, blocks)["fixed_members"].rows
    np.testing.assert_array_equal(before.columns_ns, after.columns_ns)
    np.testing.assert_array_equal(before.right_groups, after.right_groups)
