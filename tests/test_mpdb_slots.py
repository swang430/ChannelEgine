"""动态预算是逐行上限。槽位编号、非零系数和源簇身份分别核对。"""

import numpy as np
import pytest

from tests.test_mpdb_conducted import P, R, make, rays, route


def allocate(frames, budgets=(24,)):
    from mimo_ota_simulator.tap_budget import plan_slot_budgets

    return plan_slot_budgets(make(frames), budgets=budgets)


def test_two_sides_with_spare_slots_keep_full_groups_and_schedule_zero_placeholders():
    old = {P: rays([1, 1j], [35, 90], [10, 0])}
    new = {P: rays([1, 2], [35, 5], [10, 4])}
    frames = route(old, new)
    models = allocate(frames, (3, 2, 24))
    assert list(models) == [3, 2, 24]
    first = frames[0].links[P].tracks
    last = frames[1].links[P].tracks
    assert first[10] == last[10] and first[0] != last[4]
    t = [0, 0.5, 1]
    for budget in [3, 24]:
        rows = models[budget].sample(0, P, t)
        assert rows.usage.device_slots == budget
        np.testing.assert_array_equal(rows.usage.used_taps, [2, 3, 2])
        np.testing.assert_array_equal(
            rows.usage.zero_slots, [budget - 2, budget - 3, budget - 2]
        )
        np.testing.assert_allclose(rows.delay_s[:, :3] * 1e9, [[5, 35, 90]] * 3)
        np.testing.assert_allclose(
            rows.coefficients[:, :3],
            [[0, 1, 1j], [np.sqrt(2), 1, 1j / np.sqrt(2)], [2, 1, 0]],
            atol=1e-14,
        )
        np.testing.assert_array_equal(
            rows.left_groups[:, :3],
            [[-1, first[10], first[0]], [-1, first[10], first[0]], [-1] * 3],
        )
        np.testing.assert_array_equal(
            rows.right_groups[:, :3],
            [[-1] * 3, [last[4], last[10], -1], [last[4], last[10], -1]],
        )
        assert rows.columns_ns().shape == (len(t), budget * 3)
        np.testing.assert_allclose(
            rows.columns_ns()[0, :9], [5, 0, 0, 35, 1, 0, 90, 0, 1]
        )
        assert (np.diff(rows.delay_s, axis=1) >= 0).all()
    constrained = models[2].sample(0, P, t)
    np.testing.assert_array_equal(constrained.usage.used_taps, [2, 2, 2])
    np.testing.assert_allclose(constrained.delay_s[1] * 1e9, [22, 35])
    np.testing.assert_allclose(
        constrained.coefficients[1], [np.sqrt(2) + 1j / np.sqrt(2), 1]
    )
    assert (
        constrained.left_groups[1, 0] == first[0]
        and constrained.right_groups[1, 0] == last[4]
    )
    np.testing.assert_allclose(
        constrained.coefficients.sum(axis=1), rows.coefficients.sum(axis=1)
    )


def test_disjoint_partial_overlap_minimizes_pairing_cost_without_joining_every_track():
    a = {P: rays([1, 1, 1], [0, 100, 500], [0, 2, 4])}
    b = {P: rays([1, 1, 1], [125, 250, 540], [1, 3, 5])}
    frames = route(a, b)
    m = allocate(frames, (4, 5, 6))
    for budget in m:
        x = m[budget].sample(0, P, [0, 0.5, 1])
        np.testing.assert_array_equal(x.usage.used_taps, [3, budget, 3])
    np.testing.assert_allclose(
        m[5].sample(0, P, [0.5]).delay_s * 1e9, [[0, 112.5, 250, 500, 540]]
    )
    np.testing.assert_allclose(
        m[4].sample(0, P, [0.5]).delay_s * 1e9, [[0, 112.5, 250, 520]]
    )


def test_distant_low_power_pair_is_preferred_to_two_strong_paths():
    a = {P: rays([1, 1e-4], [10, 200], [0, 1])}
    b = {P: rays([1], [50], [8])}
    m = allocate(route(a, b), (2,))[2]
    x = m.sample(0, P, [0.5])
    assert (x.left_groups[0, 0], x.right_groups[0, 0]) == (0, -1)
    assert (x.left_groups[0, 1], x.right_groups[0, 1]) == (1, 2)
    assert (x.delay_s[0, 1] * 1e9) == pytest.approx(50.0000015, abs=1e-9)


def test_entirely_empty_port_and_zero_sum_are_not_active_or_assigned():
    a = {P: rays([], [], []), R: rays([1, -1], [12, 18], [9, 9])}
    m = allocate(route(a, a), (1, 24))
    for budget, plan in m.items():
        for port in (P, R):
            x = plan.sample(0, port, [0, 0.5, 1])
            assert x.coefficients.shape == (3, budget)
            assert (x.usage.used_taps == 0).all() and (
                x.usage.zero_slots == budget
            ).all()
            assert (x.left_groups == -1).all() and (x.right_groups == -1).all()
            assert np.isfinite(x.columns_ns()).all()
            if port == P:
                assert not x.columns_ns().any()


def test_budget_failure_on_late_port_precedes_any_output():
    a = {P: rays([1], [10], [1]), R: rays([], [], [])}
    b = {P: a[P], R: rays([1, -1, 1], [10, 10, 10], [0, 1, 2])}
    with pytest.raises(ValueError, match="9.*3.*2.*3.*2"):
        allocate(route(a, a, b), (24, 2))


@pytest.mark.parametrize(
    "bad", [[], [1, 1], [0], [-1], [True], [1.0], [None], [25], [1, 48]]
)
def test_invalid_device_budget_rejected_even_for_single_ray(bad):
    a = {P: rays([1], [10], [1])}
    with pytest.raises(ValueError, match="预算"):
        allocate(route(a, a), bad)


def test_reordered_equal_delays_keep_members_and_relative_phase():
    data = []
    for k in range(3):
        ix = [1, 0] if k == 1 else [0, 1]
        data.append(
            {
                p: rays(
                    np.array([1 + 2j, 2j])[ix] * z,
                    [12, 12],
                    np.array([5, 9])[ix],
                    aoa=np.array([0, 90])[ix],
                )
                for p, z in ((P, 1), (R, 1j))
            }
        )
    m = allocate(route(*data), (2,))[2]
    for k in range(2):
        x = m.sample(k, P, [0, 0.5, 1])
        y = m.sample(k, R, [0, 0.5, 1])
        np.testing.assert_array_equal(x.usage.used_taps, [2, 2, 2])
        np.testing.assert_allclose(x.coefficients, [[1 + 2j, 2j]] * 3, atol=1e-14)
        np.testing.assert_allclose(y.coefficients, x.coefficients * 1j, atol=1e-14)
        np.testing.assert_array_equal(x.left_groups[1], x.right_groups[1])


def test_segment_seams_crossing_delays_and_block_size_do_not_change_output():
    from mimo_ota_simulator.mpdb_conducted import responses

    data = [
        {P: rays([1, -1j], [d, 40 - d], [3, 8], fd=[-6, 4], aoa=[0, 90])}
        for d in [14, 26, 24, 10]
    ]
    m = allocate(route(*data), (2,))[2]
    x = m.sample(0, P, [0, 0.75, 1])
    assert x.left_groups[0, 0] == 0 and x.left_groups[1, 0] == 1
    assert (np.diff(x.delay_s, axis=1) >= 0).all()
    for k in (1, 2):
        left = m.sample(k - 1, P, [1])
        right = m.sample(k, P, [0])
        f = [-50e6, 0, 50e6]
        np.testing.assert_allclose(
            responses(left.coefficients, left.delay_s, f),
            responses(right.coefficients, right.delay_s, f),
            atol=1e-13,
        )

    def all_rows(schedule, n):
        rows = []
        for block in schedule.blocks(n):
            assert block.source.first_row == sum(len(a) for a in rows)
            s = block.taps[P]
            np.testing.assert_allclose(
                s.coefficients.sum(axis=1),
                block.source.paths[P].coefficients[..., 0].sum(axis=1),
            )
            rows.append(s.columns_ns())
        return np.concatenate(rows)

    standard = all_rows(m, 1)
    assert len(standard) == m.timeline.rows
    np.testing.assert_array_equal(standard, all_rows(m, 100))
    np.testing.assert_array_equal(standard, all_rows(m.dense(), 13)[::2])


def test_exact_same_delay_and_silent_tiny_signal_do_not_consume_extra_slots():
    a = {P: rays([1e-100j, 0], [10, 10], [99, -1])}
    m = allocate(route(a, a), (4,))[4]
    row = m.sample(0, P, [0.4])
    assert row.usage.used_taps.tolist() == [1]
    assert row.usage.zero_slots.tolist() == [3]
    assert row.coefficients[0, 0] == pytest.approx(1e-100j, abs=0, rel=1e-14)
    np.testing.assert_array_equal(row.left_groups[0], [0, -1, -1, -1])


def test_many_members_reduce_in_one_order_regardless_of_block_length():
    rng = np.random.default_rng(1002)
    h = rng.normal(size=1000) + 1j * rng.normal(size=1000)
    x = {P: rays(h, rng.uniform(2, 10, 1000), np.zeros(1000, int), fd=7)}
    s = allocate(route(x, x), (2,))[2]
    t = np.arange(45) / 45
    single = np.vstack([s.sample(0, P, [v]).columns_ns() for v in t])
    np.testing.assert_array_equal(s.sample(0, P, t).columns_ns(), single)


@pytest.mark.parametrize("before", [True, False])
def test_sparse_spare_position_does_not_force_a_strong_path_to_move_at_seam(before):
    solo = {P: rays([1], [80], [3])}
    both = {P: rays([1, 0.01], [80, 10], [3, 1])}
    data = [solo, solo, solo, both]
    if before:
        data.reverse()
    m = allocate(route(*data), (2,))[2]
    for k in range(3):
        row = m.sample(k, P, [0, 0.5, 1])
        np.testing.assert_array_equal(np.argmax(abs(row.coefficients), axis=1), 1)
        np.testing.assert_allclose(row.delay_s[:, 1], 80e-9, rtol=1e-12, atol=0)
        np.testing.assert_allclose(row.delay_s[:, 0], 10e-9, rtol=1e-12, atol=0)


def test_tied_delays_do_not_invert_surviving_groups_at_terminal_frame():
    a = {P: rays([1, 3], [90, 90], [0, 1], aoa=[0, 90])}
    b = {P: rays([3], [90], [1], aoa=[90])}
    m = allocate(route(a, a, b), (2,))[2]
    first = m.sample(0, P, [1])
    second = m.sample(1, P, [0])
    np.testing.assert_array_equal(first.right_groups, second.left_groups)
    np.testing.assert_array_equal(first.coefficients, second.coefficients)


@pytest.mark.parametrize(
    "data,limit",
    [
        ([[1, 0, 0]], 2),
        ([[1]], 25),
        ([[1]], True),
        ([], 2),
        ([[]], 1),
        ([[np.inf]], 1),
        ([[1j * np.nan]], 1),
        ([[True]], 1),
    ],
)
def test_reject_invalid_slot_statistics(data, limit):
    from mimo_ota_simulator.mpdb_slots import slot_usage

    with pytest.raises(ValueError, match="预算"):
        slot_usage(data, tap_limit=limit)


def test_usage_counts_written_columns_separately_from_budget():
    from mimo_ota_simulator.mpdb_slots import slot_usage

    count = slot_usage([[1, 0, 0], [0, 0, 0], [1j, 3, 1e-99]], tap_limit=12)
    assert count.device_slots == 3
    assert count.used_taps.tolist() == [1, 0, 3]
    assert count.zero_slots.tolist() == [2, 3, 0]


@pytest.mark.parametrize(
    "field",
    [
        "duration_s",
        "left_groups",
        "right_rows",
        "right_groups",
        "port",
        "swapped",
        "negative",
    ],
)
def test_mixed_members_rejected_before_streaming(field):
    from dataclasses import replace

    from mimo_ota_simulator.tap_budget import plan_slot_budgets

    a = {P: rays([1, 2], [10, 50], [0, 1]), R: rays([1j, 3j], [15, 55], [0, 1])}
    model = make(route(a, a, a))
    port = model.members[1]
    if field == "port":
        del port[P]
    elif field == "swapped":
        port[P], port[R] = port[R], port[P]
    elif field == "negative":
        port[P].left_groups[0] = -1
    elif field == "duration_s":
        port[P] = replace(port[P], duration_s=2.0)
    elif field == "right_rows":
        port[P].right_rows[1] = -1
    elif field == "right_groups":
        port[P] = replace(port[P], right_groups=np.array([True, False]))
    else:
        port[P].left_groups[0] += 10
    with pytest.raises(ValueError):
        plan_slot_budgets(model)


@pytest.mark.parametrize("index", [-1, True, 1, 1.0])
def test_sample_does_not_silently_wrap_segment_index(index):
    a = {P: rays([1], [10], [0])}
    plan = allocate(route(a, a))[24]
    with pytest.raises(ValueError):
        plan.sample(index, P, [0])


def test_verify_origin_even_for_same_shape_ports_and_one_segment():
    from mimo_ota_simulator.tap_budget import plan_slot_budgets

    a = {P: rays([1, 1j], [10, 50], [1, 0]), R: rays([1j, 3j], [15, 55], [0, 1])}
    model = make(route(a, a))
    pair = model.members[0]
    pair[P], pair[R] = pair[R], pair[P]
    with pytest.raises(ValueError, match="源行"):
        plan_slot_budgets(model)


@pytest.mark.parametrize("ns", [90.0, 90.5, 993.0, 3514.37])
def test_identical_delays_with_unequal_changing_power_keep_tie_order(ns):
    from mimo_ota_simulator.tap_budget import plan_slot_budgets

    a, b = [
        {P: rays(c, [ns] * 3, [0, 1, 1], aoa=[0, 45, 90])}
        for c in ([1, 0.01, 0.03], [0.03, 0.01, 1])
    ]
    m = make(route(a, b), minimum_rate_hz=8)
    plan = plan_slot_budgets(m, budgets=[2])[2]
    block = next(plan.blocks(8))
    x = block.taps[P]
    assert (np.ptp(block.source.paths[P].delay_s, axis=1) == 0).all()
    assert (np.ptp(x.delay_s, axis=1) == 0).all()
    np.testing.assert_array_equal(x.left_groups, np.tile([0, 1], (8, 1)))
    assert np.ptp(plan.allocations[0][P].vacant_delay) == 0


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("swap", [False, True])
def test_reserve_on_both_sides_of_spare_slots_even_when_other_groups_change(n, swap):
    old = {P: rays([0.1, 1], [90, 80], [0, 1], aoa=[45, 90])}
    solo = {P: rays([1], [80], [1], aoa=[90])}
    new = {P: rays([1, 0.2], [80, 10], [1, 2], aoa=[90, 0])}
    inputs = [old] + [solo] * n + [new]
    s = allocate(route(*(inputs[::-1] if swap else inputs)), (3,))[3]
    prev = None
    for k in range(n + 1):
        row = s.sample(k, P, [0, 0.5, 1])
        np.testing.assert_allclose(row.delay_s * 1e9, [[10, 80, 90]] * 3)
        np.testing.assert_array_equal(np.argmax(abs(row.coefficients), axis=1), 1)
        if prev is not None:
            np.testing.assert_array_equal(row.coefficients[0], prev)
        prev = row.coefficients[-1]
