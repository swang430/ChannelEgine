"""逐射线动态参考和同源固定分组共用时间、相位与功率口径。"""

import numpy as np
import pytest

from mimo_ota_simulator.channel_comparison import frequency_response, member_taps
from mimo_ota_simulator.conducted_ray_patterns import project_rays
from mimo_ota_simulator.mpdb_tracks import track_frames

P, R = (0, 2), (3, 2)
FC = 2997924580.0
LIMITS = {"delay_limit_s": 20e-9, "angle_limit_deg": 10.0}


def rays(h, ns, labels, *, fd=0, aoa=0, zoa=90, kinds=None):
    n = len(h)
    a = {"h": h, "delay": np.array(ns) * 1e-9, "labels": labels}
    for name, value in {
        "aoa": aoa,
        "aod": 0,
        "zoa": zoa,
        "zod": 90,
        "doppler": fd,
    }.items():
        a[name] = np.broadcast_to(value, (n,))
    if kinds is not None:
        a["channel_type"] = kinds
    return a


def route(*links, basis="h", grouping="supplied_members"):
    row = 3
    data = []
    for k, block in enumerate(links):
        pair = {}
        for port, cols in block.items():
            rows = np.arange(row, row + len(cols["h"]))
            pair[port] = dict(cols, row_ids=rows)
            row += len(rows)
        data.append((7 + k, pair))
    return list(
        track_frames(
            data, ports=list(links[0]), grouping=grouping, power_basis=basis, **LIMITS
        )
    )


def make(frames, **options):
    from mimo_ota_simulator.mpdb_conducted import plan_conducted

    params = {
        "frame_ids": [f.frame_id for f in frames],
        "times_s": np.arange(len(frames)),
        "clock": "source",
        "environment": "static",
        "carrier_hz": FC,
        "bandwidth_hz": 100e6,
    }
    return plan_conducted(iter(frames), **{**params, **LIMITS, **options})


def test_same_clock_complex_projection_across_all_ports_and_reordered_rows():
    from mimo_ota_simulator.mpdb_conducted import (
        fixed_groups,
        port_phase_errors,
        responses,
    )

    tx = np.array([[1, 1j], [1j, 0]])
    rx = np.array([[1j, 1], [1, -1j]])
    h = project_rays(tx, rx, np.stack([np.eye(2)] * 2), np.array([0.5, 2j]))
    np.testing.assert_array_equal(h, [1j, -2])
    f = np.linspace(-50e6, 50e6, 41)
    data = []
    for k in range(3):
        o = [1, 0] if k % 2 else [0, 1]
        data.append(
            {
                p: rays(
                    h[o] * factor,
                    np.array([5, 26])[o],
                    [8, 8],
                    fd=np.array([-9, 11])[o],
                )
                for p, factor in ((P, 1), (R, 1j))
            }
        )
    frames = route(*data)
    model = make(frames, minimum_rate_hz=50)
    plan = model.timeline
    assert plan.rows == 100 and plan.rate_hz == 50
    assert plan.peak_doppler_hz == pytest.approx(11)
    assert model.members[0][P].left_rows.tolist() == [3, 4]
    assert model.members[0][P].right_rows.tolist() == [8, 7]
    for k, segment in enumerate(plan.segments):
        actual = []
        for port, factor in ((P, 1), (R, 1j)):
            t = np.array([0, 0.37, 1])
            path = segment.links[port].sample(t)
            ref = responses(path.coefficients[..., 0], path.delay_s, f)
            expected = [
                frequency_response(
                    factor * h * np.exp(2j * np.pi * s * np.array([-9, 11])),
                    [5e-9, 26e-9],
                    f,
                )
                for s in t
            ]
            np.testing.assert_allclose(ref, expected, atol=5e-14)
            actual.append(ref)
            group = fixed_groups(path, model.members[k][port], t)
            assert group.coefficients.shape == (3, 1)
            np.testing.assert_allclose(
                group.coefficients.sum(axis=1), ref[:, 20], atol=1e-14
            )
            np.testing.assert_allclose(group.delay_s * 1e9, 21.8)
            for j in [0, -1]:
                row = frames[k + (j == -1)].links[port].rays
                base = member_taps(row["h"], row["delay"], row["labels"])
                np.testing.assert_allclose(group.coefficients[j], base["coefficients"])
        error = port_phase_errors(np.array([actual[0], 1j * actual[0]]), actual)
        assert error.shape == (1, 3, 41)
        np.testing.assert_allclose(error, 0, atol=1e-10)
    assert frames[0].links[P].rays["h"].tolist() == [1j, -2]


def test_cancelled_cluster_cannot_hide_fast_rays_or_phase_change():
    a = {P: rays([1, -1], [10, 25], [4, 4], fd=[55, -55])}
    plan = make(route(a, a)).timeline
    assert plan.rate_hz == pytest.approx(220)
    block = next(plan.blocks(3))
    np.testing.assert_allclose(
        block.paths[P].coefficients[:, :, 0].sum(axis=1), [0, 2j, 0], atol=1e-14
    )


def test_different_groups_at_the_two_ends_transfer_once_including_birth_and_loss():
    from mimo_ota_simulator.mpdb_conducted import fixed_groups

    a = {P: rays([1, 2, 0], [10, 80, 3], [20, 30, -1], kinds=[2, 10, 0])}
    b = {P: rays([1, 3j], [10, 170], [99, 99], kinds=[2, 6])}
    model = make(route(a, b))
    members = model.members[0][P]
    np.testing.assert_array_equal(members.left_rows, [3, 4, -1])
    np.testing.assert_array_equal(members.right_rows, [6, -1, 7])
    tr = model.timeline.segments[0].links[P]
    assert tr.events["previous_fraction"] == pytest.approx(0.2)
    assert tr.events["current_fraction"] == pytest.approx(0.1)
    assert tr.events["same_type_required"]
    t = np.array([0, 0.25, 0.5, 1])
    values = tr.sample(t)
    groups = fixed_groups(values, members, t)
    np.testing.assert_allclose(
        groups.coefficients.sum(axis=1), values.coefficients[:, :, 0].sum(axis=1)
    )
    assert groups.coefficients.shape == (4, 3)
    assert groups.coefficients[1, 0] == pytest.approx(1 - 0.15625)
    np.testing.assert_allclose(
        groups.coefficients[[0, -1]], [[1, 2, 0], [0, 0, 1 + 3j]]
    )
    assert groups.delay_s[-1, 2] == pytest.approx(154e-9, abs=1e-15)
    assert np.isfinite(groups.delay_s).all()


def test_projection_applies_per_direction_without_overwriting_original():
    a = {P: rays([1, 1], [20, 25], [0, 0], fd=1, aoa=[0, 180])}
    frames = route(a, a)
    model = make(
        frames,
        clock="operator_constant_speed",
        positions_m=[[0, 0, 0], [4, 0, 0]],
        speed_m_s=4,
    )
    p = model.timeline
    assert p.rate_hz == pytest.approx(160)
    np.testing.assert_allclose(p.segments[0].links[P].start.doppler_hz, [40, -40])
    np.testing.assert_array_equal(frames[0].links[P].rays["doppler"], [1, 1])
    assert p.dense().rows == 320


def test_empty_port_tied_directions_and_zero_input_stay_explicit():
    from mimo_ota_simulator.mpdb_conducted import fixed_groups, responses

    empty = rays([], [], [])
    tied = rays([1, -1], [80, 80], [5, 5])
    frames = route({P: empty, R: empty}, {P: tied, R: empty}, {P: tied, R: empty})
    model = make(frames)
    assert model.members[1][P].left_rows.tolist() == [3, 4, -1, -1]
    for k, seg in enumerate(model.timeline.segments):
        assert seg.links[R].events["previous_fraction"] is None
        t = [0, 0.5, 1]
        r = fixed_groups(seg.links[R].sample(t), model.members[k][R], t)
        assert r.coefficients.shape == (3, 0)
        np.testing.assert_array_equal(
            responses(r.coefficients, r.delay_s, [0, 2]), np.zeros((3, 2))
        )


def test_dwell_detects_hidden_change_inside_one_group():
    a = {P: rays([1, 2], [10, 25], [2, 2])}
    b = {P: rays([1, 2], [14, 24], [2, 2])}
    with pytest.raises(ValueError, match="停留"):
        make(
            route(a, b),
            clock="operator_segment_durations",
            positions_m=np.zeros((2, 3)),
        )


def test_incident_and_mixed_sources_rejected():
    a = {P: dict(rays([1], [4], [0]), incident=[[1, 0]])}
    with pytest.raises(ValueError, match="传导"):
        make(route(a, a, basis="incident"))
    with pytest.raises(ValueError, match="同一次"):
        make([route(a, a)[0], route(a, a)[1]])


def test_port_pair_mask_uses_pointwise_reference_floor_and_counts_missing_signal():
    from mimo_ota_simulator.mpdb_conducted import port_phase_errors

    ref = np.array([[1, 0, 1, 100], [1j, 0, 1, 1j], [np.sqrt(0.001), 0, 0.01, 1]])
    test = ref.astype(complex)
    test[0, 0] *= np.exp(1j * np.deg2rad(359))
    test[1, 2] = 0
    errors = port_phase_errors(ref, test)
    assert errors.shape == (3, 4)
    np.testing.assert_allclose(errors[:, 0], [1, 1, 0], atol=1e-10)
    assert np.isnan(errors[:, [1, 3]]).all()
    assert errors[0, 2] == 180
    assert np.isnan(errors[1:, 2]).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_responses_cannot_enter_metrics(bad):
    from mimo_ota_simulator.mpdb_conducted import port_phase_errors, responses

    with pytest.raises(ValueError):
        port_phase_errors([[1], [2]], [[1], [bad]])
    with pytest.raises(ValueError):
        responses([[1]], [[bad]], [0])


def test_ray_track_id_survives_new_source_rows_through_birth_and_reordering():
    a = {P: rays([1], [90], [0])}
    b = {P: rays([4, 1], [15, 90], [4, 0])}
    c = {P: rays([1, 4], [90, 15], [0, 4])}
    m = make(route(a, b, c, c))
    np.testing.assert_array_equal(m.timeline.segments[0].links[P].tracks, [3, 4])
    np.testing.assert_array_equal(m.timeline.segments[1].links[P].tracks, [4, 3])
    np.testing.assert_array_equal(m.timeline.segments[2].links[P].tracks, [3, 4])


def test_dwell_of_repeated_rays_and_permuted_cancellation_preserves_every_term():
    from mimo_ota_simulator.mpdb_conducted import fixed_groups, responses

    tiny = 1e-18 + 1e-18j
    a = {P: rays([1, tiny, -1], [10] * 3, [5] * 3)}
    b = {P: rays([tiny, -1, 1], [10] * 3, [5] * 3)}
    plan = make(
        route(a, b), clock="operator_segment_durations", positions_m=np.zeros((2, 3))
    )
    tr = plan.timeline.segments[0].links[P]
    assert tr.events["matched"] == 3
    t = [0, 0.25, 0.5, np.nextafter(1.0, 0), 1]
    h = tr.sample(t)
    np.testing.assert_allclose(
        responses(h.coefficients[..., 0], h.delay_s, [0]), tiny, atol=0, rtol=1e-10
    )
    np.testing.assert_allclose(
        fixed_groups(h, plan.members[0][P], t).coefficients, tiny, atol=0, rtol=1e-10
    )


def test_unchanged_carrier_cancellation_in_source_time_preserves_weak_component():
    from mimo_ota_simulator.mpdb_conducted import responses

    x = {P: rays([1, 1e-18, -1], [15] * 3, [1, 1, 1], aoa=[0, 45, 90])}
    tr = make(route(x, x)).timeline.segments[0].links[P]
    h = tr.sample([0.5])
    np.testing.assert_allclose(
        responses(h.coefficients[..., 0], h.delay_s, [0]), 1e-18, atol=0, rtol=1e-10
    )


def test_same_delay_type_change_stays_separate_and_zero_carrier_is_valid():
    a = {P: rays([1], [10], [1], kinds=[10])}
    b = {P: rays([-1], [10], [1], kinds=[2])}
    model = make(route(a, b))
    link = model.timeline.segments[0].links[P]
    assert link.events["matched"] == 0 and link.events["needs_denser_input"]
    assert link.events["born"] == link.events["ended"] == 1
    assert model.members[0][P].right_rows.tolist() == [-1, 4]


def test_exact_ninety_percent_threshold_is_inclusive():
    a = {P: rays([0.3, 0.1], [20, 100], [0, 1])}
    b = {P: rays([0.3, 0.1], [20, 200], [0, 1])}
    link = make(route(a, b)).timeline.segments[0].links[P]
    assert link.events["matched_floor"] == pytest.approx(0.9)
    assert not link.events["needs_denser_input"]


def test_fractional_ns_preserves_complex_carrier_and_absolute_delay_on_both_sides():
    from mimo_ota_simulator.mpdb_conducted import responses

    # 只用整 ns 和整 GHz 会把错误重复施加的载频相位恰好绕回一圈。
    freq = np.array([-50e6, -3.1e6, 0, 25e6])
    delay = np.array([[7.25e-9], [4.75e-9]])
    z = np.array([[1 - 2j], [1j]])
    np.testing.assert_allclose(
        responses(z, delay, freq), z * np.exp(-2j * np.pi * delay * freq), atol=2e-15
    )


@pytest.mark.parametrize("matrix", [[[2]], [[2], [3], [1]]])
def test_cross_port_shape_mismatch_is_an_error(matrix):
    from mimo_ota_simulator.mpdb_conducted import port_phase_errors

    with pytest.raises(ValueError):
        port_phase_errors([[1], [2]], matrix)


@pytest.mark.parametrize(
    "delay,freq",
    [([[-1]], [0]), ([[0]], []), ([[1, 2]], [0]), ([[1j]], [2]), ([[0]], [1j])],
)
def test_invalid_response_axes(delay, freq):
    from mimo_ota_simulator.mpdb_conducted import responses

    with pytest.raises(ValueError):
        responses([[1]], delay, freq)


@pytest.mark.parametrize("rotation", [1, 1j, -0.6 + 0.8j, np.exp(1j * 1.2345)])
@pytest.mark.parametrize("fd", [40.0, 40.3, -25.55])
def test_cancelling_carrier_keeps_weak_moving_signal_at_the_seam(rotation, fd):
    from mimo_ota_simulator.mpdb_conducted import fixed_groups, responses

    h = np.array([1.0, 1e-12, -1.0]) * rotation
    frames = [
        {
            P: rays(
                h * np.exp(2j * np.pi * fd * k),
                [10] * 3,
                [0] * 3,
                aoa=[0, 40, 80],
                fd=fd,
            )
        }
        for k in range(3)
    ]
    m = make(route(*frames))
    for k, segment in enumerate(m.timeline.segments):
        t = np.array([0, 0.1, 0.5, np.nextafter(1.0, 0), 1])
        paths = segment.links[P].sample(t)
        raw = responses(paths.coefficients[..., 0], paths.delay_s, [0])
        base = fixed_groups(paths, m.members[k][P], t)
        for values in [raw, base.coefficients]:
            expected = 1e-12 * rotation * np.exp(2j * np.pi * fd * (k + t))
            np.testing.assert_allclose(values[:, 0], expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "environment,end,fd,expected",
    [
        ("static", 0, 0, 2),
        ("moving_scatterers", 0, 0, 0),
        ("static", 1, 0, 0),
        ("static", 0, 1, 0),
    ],
)
def test_source_dwell_preserves_duplicates_only_if_motion_and_frequency_confirm_it(
    environment, end, fd, expected
):
    a = {P: rays([1, 1], [30, 30], [0, 0], fd=fd)}
    m = make(route(a, a), environment=environment, positions_m=[[0, 0, 0], [0, end, 0]])
    tr = m.timeline.segments[0].links[P]
    assert tr.events["matched"] == expected
    if expected:
        np.testing.assert_array_equal(
            tr.sample([0, 0.5, 1]).coefficients.sum(axis=1), 2
        )


@pytest.mark.parametrize("zen,a,b", [(90, 0, 360), (0, 10, 80), (180, 0, 90)])
def test_stationary_duplicate_comparison_respects_poles_and_azimuth_period(zen, a, b):
    frames = route(
        *[{P: rays([1, 1], [5, 5], [0, 0], zoa=zen, aoa=angle)} for angle in [a, b]]
    )
    m = make(frames, positions_m=np.zeros((2, 3)))
    assert m.timeline.segments[0].links[P].events["matched"] == 2


def test_old_cluster_preview_keeps_its_archived_absolute_phase_convention():
    from mimo_ota_simulator.mpdb_evolution import connect_frames

    a = {P: rays([-1, 1e-9, 1], [30, 30, 30], [0, 1, 2], aoa=[0, 40, 90])}
    old = connect_frames(*route(a, a), duration_s=1)[P]
    z = old.sample([0.5]).coefficients
    assert z[0, 0, 0] == np.exp(1j * np.pi)
