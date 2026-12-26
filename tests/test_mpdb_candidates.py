"""固定成员是共同比较基线，12+12、共享 A 及交接 D 均从同一未压缩射线取样。"""

from itertools import pairwise

import numpy as np
import pytest

from tests.test_mpdb_conducted import FC, P, R, make, rays, route

NAMES = ("fixed_members", "split_12_12", "shared_a", "guarded_d")


def trial_source():
    return make(
        route(
            {
                P: rays([1j, 2], [25, 100], [4, 4], fd=[1, 0]),
                R: rays([1, 0], [25, 100], [0, 1], fd=1),
            },
            {
                P: rays([1j, 2], [26, 99], [9, 9], fd=[1, 0]),
                R: rays([1, 0], [26, 99], [1, 2], fd=1),
            },
            {
                P: rays([1j, 2], [25, 100], [2, 2], fd=[1, 0]),
                R: rays([1, 0], [25, 100], [3, 4], fd=1),
            },
        ),
        minimum_rate_hz=16,
    )


def test_same_rays_and_offsets_full_span_no_cross_port_reuse_of_coefficients():
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.tap_budget import plan_slot_budgets

    model = trial_source()
    base = plan_slot_budgets(model)[24]
    first, second = iter_trials(model, block_rows=3)
    assert first.ports == (P, R)
    grid = np.concatenate(
        [np.linspace(-width / 2, width / 2, 41) for width in (20e6, 100e6)]
    )
    for k, trial in enumerate((first, second)):
        assert trial.index == k and trial.first_row == 16 * k
        np.testing.assert_array_equal(trial.times_s, k + np.arange(16) / 16)
        np.testing.assert_array_equal(trial.offsets_hz, grid)
        assert tuple(trial.rows) == tuple(trial.anchors) == NAMES
        for ip, p in enumerate((P, R)):
            t = trial.times_s - k
            source = model.timeline.segments[k].links[p].sample(t)
            expected = (
                source.coefficients
                * np.exp(-2j * np.pi * source.delay_s[:, :, None] * grid)
            ).sum(1)
            np.testing.assert_allclose(trial.reference[ip], expected, atol=1e-14)
            baseline = base.sample(k, p, t).columns_ns().reshape(16, 24, 3)
            np.testing.assert_array_equal(trial.rows["fixed_members"][ip], baseline)
            for name, x in trial.rows.items():
                assert x.shape == (2, 16, 24, 3) and np.isfinite(x).all()
                assert (x[:, :, :, 0] >= 0).all() and (
                    np.diff(x[:, :, :, 0], axis=-1) >= 0
                ).all()
                assert trial.anchors[name].shape == (2, 2, 24, 3)
                z = x[ip, :, :, 1] + 1j * x[ip, :, :, 2]
                np.testing.assert_allclose(z.sum(1), expected[:, 20], atol=2e-14)
        # 共享位置。第二口的复数响应不能被第一口替代。
        a = trial.rows["shared_a"]
        np.testing.assert_array_equal(a[0, :, :, 0], a[1, :, :, 0])
        assert not np.array_equal(a[0, :, :, 1:], a[1, :, :, 1:])
        assert not trial.moves
        np.testing.assert_array_equal(a, trial.rows["guarded_d"])
    for name in NAMES:
        for rows in [first.anchors[name], second.anchors[name]]:
            assert np.isfinite(rows).all()

        def result(x):
            return (
                (x[:, :, 1] + 1j * x[:, :, 2])[:, :, None]
                * np.exp(-2j * np.pi * grid * x[:, :, 0, None] * 1e-9)
            ).sum(1)

        np.testing.assert_allclose(
            result(first.anchors[name][:, 1]),
            result(second.anchors[name][:, 0]),
            atol=2e-14,
        )


def test_twelve_each_side_shared_normalized_ward_and_group_delay_derivative():
    from mimo_ota_simulator.mpdb_candidates import iter_trials

    # 共 13 个时延。两端都必须合并最近的 20 和 21 ns，余下 11 组独立。
    d = [20, 21] + list(range(120, 1220, 100))
    z = [1, 1j] + [1] * 11
    f = [1, 3] + [0] * 11
    link = rays(z, d, list(range(13)), fd=f, aoa=np.arange(13) * 15)
    model = make(route({P: link}, {P: link}), minimum_rate_hz=32)
    (trial,) = iter_trials(model, block_rows=5)
    x = trial.rows["split_12_12"][0]
    assert np.count_nonzero(x[0, :, 1] + 1j * x[0, :, 2]) == 12
    assert np.count_nonzero(x[16, :, 1] + 1j * x[16, :, 2]) == 24
    np.testing.assert_allclose(x[0, 0], [20.5, 1, 1], atol=1e-13)
    expected = 20.5 + np.array([-1, 1]) * 1e9 / FC
    np.testing.assert_allclose(x[16, :2, 0], expected, atol=1e-12)
    np.testing.assert_allclose(x[16, :2, 1:], np.full((2, 2), -0.5), atol=1e-13)
    assert np.count_nonzero(trial.rows["fixed_members"][0, 0, :, 1:]) == 13


def test_split_birth_and_death_only_fade_once_and_silent_segments_stay_silent():
    from mimo_ota_simulator.mpdb_candidates import iter_trials

    off = {P: rays([0], [25], [0])}
    on = {P: rays([2j], [25], [0])}
    spans = list(iter_trials(make(route(off, off, on, off), minimum_rate_hz=8)))
    for name in NAMES:
        assert not spans[0].rows[name][..., 1:].any()
        for k in (1, 2):
            z = spans[k].rows[name][0, 4, :, 2]
            assert np.sum(z) == pytest.approx(np.sqrt(2))
            assert np.count_nonzero(z) == 1


def test_dense_uses_twice_the_clock_and_positions_not_a_decimated_copy():
    from mimo_ota_simulator.mpdb_candidates import iter_trials

    model = trial_source()
    coarse = list(iter_trials(model, block_rows=1))
    fine = list(iter_trials(model, dense=True, spectrum_only=True, block_rows=50))
    for a, b in zip(coarse, fine, strict=True):
        np.testing.assert_array_equal(b.offsets_hz, [-50e6, 0, 50e6])
        np.testing.assert_array_equal(a.times_s, b.times_s[::2])
        np.testing.assert_allclose(
            a.reference[:, :, [41, 61, 81]], b.reference[:, ::2], atol=1e-14
        )
        for name in NAMES[:3]:
            np.testing.assert_allclose(a.rows[name], b.rows[name][:, ::2], atol=1e-13)
            assert not np.array_equal(b.rows[name][:, ::2], b.rows[name][:, 1::2])
        assert a.first_row * 2 == b.first_row


def test_handoff_uses_pristine_a_and_all_ports_for_cumulative_sacrifice():
    from mimo_ota_simulator.mpdb_candidates import protect_handoffs

    x = np.zeros((2, 6, 3, 3))
    x[:, :, :, 0] = [1, 20, 80]
    x[:, :, 1, 1] = 1
    x[:, 3:, :, 0] = [20, 63, 80]
    x[:, 3:, 0, 1] = 1
    x[:, 3:, 1, 1] = 0
    x[:, :3, 0, 2] = 0.06
    x[:, 3:, 1, 2] = 0.04
    before = x.copy()
    protected, edits = protect_handoffs(
        x, first_row=100, protect_first=True, protect_last=True
    )
    np.testing.assert_array_equal(x, before)
    assert {e.row for e in edits} == {102, 103}
    assert max(e.removed_fraction for e in edits) == pytest.approx(
        0.06**2 / (1 + 0.06**2)
    )
    assert {(e.keep, e.lo, e.hi) for e in edits} == {(0, 0, 1), (1, 0, 1)}
    np.testing.assert_array_equal(protected[:, 2:4, :2, 0], 20)
    assert not protected[:, 2, 0, 1:].any() and not protected[:, 3, 1, 1:].any()
    np.testing.assert_allclose(protected[:, :, :, 1:].sum(2), x[:, :, :, 1:].sum(2))
    # 仅一口超 0.5% 也不允许让位。仍可保护另一行。
    x[1, 2, 0, 2] = 0.08
    changed, edits = protect_handoffs(x)
    assert [e.row for e in edits] == [3]
    np.testing.assert_array_equal(changed[:, :3], x[:, :3])
    # 若跨源帧的两侧首尾行参与换槽，保护不触碰这对行。
    for v in (x[:, 2:], x[:, :4]):
        out, edits = protect_handoffs(v, protect_first=True, protect_last=True)
        assert not edits
        np.testing.assert_array_equal(out, v)


def test_continuous_projection_matches_independent_equality_constrained_normal_equations():
    from mimo_ota_simulator.mpdb_candidates import project_shared

    knots = np.array([[7.0, 31.0, 126.0], [9.0, 42.0, 125.0]])
    weights = np.array([[0.3, 1.0, 1.0], [1.0, 0.0, 1.0]])
    z = np.array([[0.1j, 1.3, -0.3 + 0.5j], [1, 0.3j, 1j]])
    d = np.array([[8.0, 26.0, 125.0], [9.0, 39.0, 155.0]])
    value = project_shared(knots, weights, z, d * 1e-9)
    for i in (0, 1):

        def inner(a, b):
            return sum(
                w * np.sinc((a[:, None] - b) * bw)
                for bw, w in [(0.02, 0.35), (0.1, 0.65)]
            )

        a, u = knots[i], weights[i]
        mat = inner(a, a) * u[:, None] * u + 0.001 * np.eye(3)
        block = np.block([[mat, u[:, None]], [u[None, :], np.zeros((1, 1))]])
        rhs = np.r_[u * (inner(a, d[i]) @ z[i]), z[i].sum()]
        target = np.linalg.solve(block, rhs)[:3] * u
        np.testing.assert_allclose(value[i], target, atol=4e-15, rtol=1e-13)
    assert value[1, 1] == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"block_rows": 0}, {"block_rows": True}, {"dense": 1}, {"spectrum_only": "yes"}],
)
def test_invalid_options_rejected_before_generation(kwargs):
    from mimo_ota_simulator.mpdb_candidates import iter_trials

    with pytest.raises(ValueError):
        list(iter_trials(trial_source(), **kwargs))


def test_shared_movement_and_missing_peaks_at_half_steps():
    from mimo_ota_simulator.mpdb_candidates import _positions

    a = np.tile([5.0, 40.0, np.nan, 155.0], (8, 1))
    b = np.tile([6.0, 120.0, 150.0, np.nan], (8, 1))
    x, u = _positions((a, b), np.array([0.25, 0.5, 0.75]), 8.0)
    np.testing.assert_allclose(
        x, [[5.25, 40, 150, 155], [5.5, 80, 150, 155], [5.75, 120, 150, 155]]
    )
    np.testing.assert_allclose(
        u, [[1, 1, 0.15625, 0.84375], [1, 1, 0.5, 0.5], [1, 1, 0.84375, 0.15625]]
    )


def test_joint_end_groups_take_normalized_port_powers_and_keep_multiplicity():
    from mimo_ota_simulator.mpdb_candidates import _end_groups

    # 第一口最近的一对间隔 1 ns。第二口只有一对 1.5 ns，且绝对功率极低。
    a = rays([10] * 11, [20, 21] + list(range(100, 1000, 100)), np.arange(11))
    b = rays([1e-7] * 2, [41, 42.5], [0, 1])
    source = make(route({P: a, R: b}, {P: a, R: b}))
    links = source.timeline.segments[0].links
    first, second = _end_groups([links[P].start, links[R].start])
    assert len(first) == 10 and len(second) == 2
    assert first[0][1] * 1e9 == pytest.approx(20.5)
    np.testing.assert_array_equal(first[0][0], [0, 1])


def test_ward_small_arrays_match_direct_search_with_stale_neighbor_pairs():
    from mimo_ota_simulator.mpdb_candidates import _ward

    rng = np.random.default_rng(2370)
    for _ in range(60):
        x = rng.integers(0, 800, 21).astype(float)
        x[3] = x[1]
        w = rng.uniform(0.01, 10, len(x))
        limit = int(rng.integers(1, 10))
        bins = [np.flatnonzero(x == value) for value in np.unique(x)]

        def variance(ids, x=x, w=w):
            return (w[ids] * (x[ids] - np.average(x[ids], weights=w[ids])) ** 2).sum()

        while len(bins) > limit:
            cost = [
                variance(np.r_[a, b]) - variance(a) - variance(b)
                for a, b in pairwise(bins)
            ]
            k = int(np.argmin(cost))
            bins[k : k + 2] = [np.r_[bins[k], bins[k + 1]]]
        expected = np.zeros(len(x), int)
        for j, group in enumerate(bins):
            expected[group] = j
        np.testing.assert_array_equal(_ward(x, w, limit), expected)


def test_gaussian_peak_proposals_use_power_and_remaining_projection():
    from mimo_ota_simulator.mpdb_candidates import _pick

    peaks = _pick(
        np.array([0, 1.25, 700.3, 1200.7, 1400.0]),
        np.array([1.0, 0.25, 3.0, 1.0e-20, 0]),
    )
    assert np.isfinite(peaks).sum() == 2
    assert 0 < peaks[0] < 0.25
    assert peaks[1] == pytest.approx(700.3)
    # 跨越大量空 bin 时不可申请无限数组。
    with pytest.raises(ValueError, match="网格"):
        _pick(np.array([1.0, 1.0e15]), np.ones(2))


def test_consecutive_handoffs_respect_combined_power_limit():
    from mimo_ota_simulator.mpdb_candidates import protect_handoffs

    x = np.zeros((1, 2, 4, 3))
    x[0, :, :, 0] = [[1, 20, 50, 70], [20, 40, 70, 90]]
    x[0, :, :, 1] = [[0.08, 1, 0.08, 1], [1, 0.08, 1, 0.08]]
    y, moves = protect_handoffs(x)
    assert len(moves) == 2 and {m.row for m in moves} == {0, 1}
    assert np.all(np.count_nonzero(y[:, :, :, 1], axis=2) == 3)
    np.testing.assert_allclose(y[:, :, :, 1].sum(2), x[:, :, :, 1].sum(2))
    b = np.repeat(x, 2, axis=0)
    b[1, :, :, 0] += 1
    with pytest.raises(ValueError, match="共用"):
        protect_handoffs(b)


def test_strict_span_clock_and_frame_scope_and_sparse_cancellation():
    from dataclasses import replace

    from mimo_ota_simulator.mpdb_candidates import iter_trials

    links = {P: rays([1, -1, 1e-16], [25, 25, 25], [0, 0, 0], aoa=[0, 90, 180])}
    model = make(route(links, links))
    (sample,) = iter_trials(model)
    for name in NAMES:
        x = sample.rows[name][0]
        np.testing.assert_allclose(x[:, :, 1].sum(1), 1e-16, atol=1e-30)
        assert not x[:, :, 2].any()
    with pytest.raises(ValueError, match="100 MHz"):
        list(iter_trials(make(route(links, links), bandwidth_hz=20e6)))
    large = replace(model, timeline=replace(model.timeline, rate_hz=1e10, rows=10**10))
    with pytest.raises(ValueError, match="单段"):
        next(iter_trials(large))


@pytest.mark.parametrize(
    "case",
    ["zero", "negative", "above", "nan", "bad_delay", "complex_delay", "wrong_width"],
)
def test_invalid_projection_never_silently_drops_rays(case):
    from mimo_ota_simulator.mpdb_candidates import project_shared

    pos = np.array([[10.0]])
    z = np.array([[1j]])
    w = np.ones((1, 1))
    d = pos * 1e-9
    if case == "zero":
        w *= 0
    if case == "negative":
        w *= -1
    if case == "above":
        w *= 2
    if case == "nan":
        z *= np.nan
    if case == "bad_delay":
        d *= -1
    if case == "complex_delay":
        d = d + 0j
    if case == "wrong_width":
        pos = w = np.ones((1, 25))
    with pytest.raises(ValueError):
        project_shared(pos, w, z, d)


@pytest.mark.parametrize("weak", [1e-9, 1e-16])
def test_permuted_opposite_rays_keep_weak_signal_with_other_shared_peaks(weak):
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

    def samples(h, angles):
        return {
            P: rays(h, [25] * 3, [0] * 3, aoa=angles),
            R: rays([1], [55], [1]),
        }

    left = samples([1, -1, weak], [0, 90, 180])
    mid = samples([1, weak, -1], [0, 180, 90])
    a, b = iter_trials(make(route(left, mid, left)))
    report = compare_trial(b, b.rows, previous=a)
    for name in NAMES:
        for metrics in report["candidates"][name]["bands"].values():
            p = metrics["ports"][0]
            assert p["seam_status"] == "pass" and p["nmse"] < 1e-5


def test_split_does_not_reject_silent_anchor_but_active_negative_delay_fails():
    from mimo_ota_simulator.mpdb_candidates import iter_trials

    low = {P: rays([1], [1], [0], fd=3)}
    (trial,) = iter_trials(make(route(low, low)))
    assert (trial.anchors["split_12_12"][0, :, :, 0] >= 0).all()
    active = {P: rays([1], [0.95], [0], fd=3)}
    with pytest.raises(ValueError, match="非负"):
        list(iter_trials(make(route(active, active), minimum_rate_hz=64)))


@pytest.mark.parametrize("seed", [13, 29])
def test_tied_power_peaks_keep_positions_when_physical_paths_are_permuted(seed):
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

    d = np.repeat(np.arange(1, 26) * 50, 3)
    z = np.tile([1, 0.1, 0.01], 25)
    az = np.arange(75) * 360.0 / 75

    def sample(indices):
        return {P: rays(z[indices], d[indices], np.zeros(75, int), aoa=az[indices])}

    first = sample(np.arange(75))
    mid = sample(np.random.default_rng(seed).permutation(75))
    a, b = iter_trials(make(route(first, mid, first), minimum_rate_hz=32))
    report = compare_trial(b, b.rows, previous=a)
    for name in NAMES:
        for metrics in report["candidates"][name]["bands"].values():
            assert metrics["ports"][0]["seam_status"] == "pass"
    for name in NAMES[1:]:
        for anchors in (a.anchors[name], b.anchors[name]):
            x, y = anchors[0]

            def active(v):
                return v[np.any(v[:, 1:] != 0, axis=1), 0]

            np.testing.assert_array_equal(active(x), active(y))
