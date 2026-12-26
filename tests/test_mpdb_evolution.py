"""先以两帧解析例验证相位和生灭，再验证路线。"""

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_tracks import track_frames

PORT = (0, 0)


def link(row, delays, h, hz, *, aoa=None, fields=None, labels=None):
    n = len(h)
    a = np.asarray(aoa if aoa is not None else np.zeros(n))
    rays = {
        "row_ids": np.arange(row, row + n),
        "labels": np.arange(n) if labels is None else labels,
        "h": np.asarray(h, dtype=complex),
        "delay": np.asarray(delays) * 1e-9,
        "doppler": np.broadcast_to(hz, (n,)),
        "aoa": a,
        "aod": a + 180,
        "zoa": np.full(n, 90),
        "zod": np.full(n, 90),
    }
    if fields is not None:
        rays["incident"] = np.asarray(fields, dtype=complex)
    return rays


def tracks(*frames, basis="h"):
    return list(
        track_frames(
            [(k + 7, {PORT: value}) for k, value in enumerate(frames)],
            ports=[PORT],
            grouping="reference_members",
            power_basis=basis,
            delay_limit_s=20e-9,
            angle_limit_deg=10,
        )
    )


def single(*frames, duration=1.0, basis="h"):
    from mimo_ota_simulator.mpdb_evolution import connect_frames

    a, b = tracks(*frames, basis=basis)
    return connect_frames(a, b, duration_s=duration)[PORT]


@pytest.mark.parametrize("hz", [2.5, -2.5, 0.0])
def test_signed_carrier_not_double_counted_and_no_false_null_at_half_turn(hz):
    a = link(0, [100], [1j], hz)
    b = link(1, [100 - hz], [1j * np.exp(2j * np.pi * hz)], hz, labels=[5])
    plan = single(a, b)
    t = np.linspace(0.0, 1.0, 41)
    out = plan.sample(t)
    assert out.coefficients.shape == (41, 1, 1)
    np.testing.assert_allclose(
        out.coefficients[:, 0, 0], 1j * np.exp(2j * np.pi * hz * t), atol=2e-14
    )
    np.testing.assert_allclose(
        out.delay_s[:, 0], (100 - hz * t) * 1e-9, atol=1e-22, rtol=1e-14
    )
    np.testing.assert_allclose(out.doppler_hz, hz, atol=1e-14)
    np.testing.assert_allclose(out.envelope, 1)
    np.testing.assert_allclose(plan.residual_rad, 0.0, atol=2e-14)
    assert plan.phase_observed.all()


def test_endpoint_mismatch_is_audited_and_instantaneous_frequency_includes_it():
    # 2 s 线性扫频 1 → 3 Hz 共 4 周，终点另有 1/4 周。
    plan = single(link(0, [0], [1], 1), link(1, [0], [2j], 3), duration=2.0)
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    out = plan.sample(t)
    assert plan.residual_rad[0, 0] == pytest.approx(np.pi / 2)
    u = t / 2
    cycles = t + 0.5 * t * t + 0.25 * (3 * u * u - 2 * u**3)
    expected = np.exp(2j * np.pi * cycles)
    actual = out.coefficients[:, 0, 0]
    np.testing.assert_allclose(actual / abs(actual), expected, atol=2e-14)
    np.testing.assert_allclose(out.doppler_hz[:, 0, 0], 1 + t + 0.75 * u * (1 - u))
    assert actual[0] == 1 and actual[-1] == 2j
    assert abs(actual[2]) ** 2 == pytest.approx(2.5)


def test_birth_death_share_power_but_do_not_link_phases():
    plan = single(link(0, [10], [2], 0.5), link(1, [120], [-2j], -0.25))
    t = np.array([0.0, 0.5, 1.0])
    out = plan.sample(t)
    assert plan.tracks.tolist() == [0, 1]
    assert not plan.phase_observed.any()
    assert plan.events["born"] == [1] and plan.events["ended"] == [0]
    np.testing.assert_allclose(
        out.envelope, [[1, 0], [2**-0.5] * 2, [0, 1]], atol=1e-14
    )
    np.testing.assert_allclose(np.sum(abs(out.coefficients) ** 2, axis=(1, 2)), 4.0)
    np.testing.assert_allclose(
        out.coefficients[:, 0, 0],
        2 * out.envelope[:, 0] * np.exp(1j * np.pi * t),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        out.coefficients[:, 1, 0],
        -2j * out.envelope[:, 1] * np.exp(-0.5j * np.pi * (t - 1)),
        atol=1e-14,
    )
    np.testing.assert_allclose(out.delay_s, np.tile([1e-8, 1.2e-7], (3, 1)))


def test_two_components_and_zero_endpoint_use_correct_anchor():
    a = link(10, [20], [0], 1, fields=[[1, 0]])
    b = link(11, [20], [0], 1, fields=[[0, -1j]])
    plan = single(a, b, basis="incident")
    v = plan.sample([0, 0.5, 1]).coefficients[:, 0]
    assert not plan.phase_observed.any()
    np.testing.assert_allclose(
        v, [[1, 0], [-(2**-0.5), 1j * 2**-0.5], [0, -1j]], atol=1e-14
    )
    np.testing.assert_allclose(np.sum(abs(v) ** 2, axis=1), 1)


def test_coherent_cancellation_is_not_converted_to_random_phase():
    a = link(0, [10, 10], [1, -1], 2, labels=[0, 0])
    b = link(2, [10], [1j], 2)
    p = single(a, b)
    assert p.tracks.tolist() == [0]
    assert not p.phase_observed.any()
    np.testing.assert_allclose(
        p.sample([0, 0.5, 1]).coefficients[:, 0, 0],
        [0, 1j / np.sqrt(2), 1j],
        atol=1e-14,
    )


@pytest.mark.parametrize("duration", [0, -1, True, np.nan, np.inf, 1e300])
def test_duration_must_represent_phase_and_time(duration):
    with pytest.raises(ValueError):
        single(link(0, [10], [1], 1), link(1, [10], [1], 1), duration=duration)


@pytest.mark.parametrize(
    "times", [[1.1], [-0.001], [np.inf], [0, 0], [1, 0.5], [True], [0.1, True], [[0.0]]]
)
def test_reject_bad_sample_times(times):
    plan = single(link(0, [10], [1], 1), link(1, [10], [1], 1))
    with pytest.raises(ValueError):
        plan.sample(times)


def test_neighbouring_ids_from_different_tracking_runs_are_not_continuity():
    from mimo_ota_simulator.mpdb_evolution import connect_frames

    first = link(0, [1], [1], 0)
    second = link(1, [1], [1], 0)
    a, b = tracks(first, second)
    _, other = tracks(link(0, [90], [1], 0), second)
    with pytest.raises(ValueError):
        connect_frames(a, other, duration_s=1)
    with pytest.raises(ValueError):
        connect_frames(b, a, duration_s=1)


def test_route_closes_from_either_side_and_samples_are_block_invariant():
    from mimo_ota_simulator.mpdb_evolution import iter_evolution

    a = link(0, [100, 200], [1, 1j], [1, -3])
    b = link(2, [103, 300], [2j, 3], [2, 4])
    c = link(4, [305, 4], [3j, -1], [5, -1])
    frames = tracks(a, b, c)
    segments = list(iter_evolution(iter(frames), [3, 3.5, 4.5]))
    assert [(s.left_frame, s.right_frame, s.start_s, s.stop_s) for s in segments] == [
        (7, 8, 3, 3.5),
        (8, 9, 3.5, 4.5),
    ]
    x, y = (s.links[PORT] for s in segments)

    def response(v, t):
        out = v.sample(t)
        offsets = np.linspace(-50e6, 50e6, 41)
        return (
            np.exp(-2j * np.pi * out.delay_s[:, None, :] * offsets[None, :, None])
            @ out.coefficients
        )[:, :, 0]

    ref = 2j * np.exp(-2j * np.pi * 103e-9 * np.linspace(-50e6, 50e6, 41)) + 3 * np.exp(
        -2j * np.pi * 300e-9 * np.linspace(-50e6, 50e6, 41)
    )
    for values in [response(x, [0.5 - 1e-12, 0.5]), response(y, [0.0, 1e-12])]:
        for row in values:
            assert np.linalg.norm(row - ref) / np.linalg.norm(ref) < 1e-8
    times = np.arange(1024) / 2048
    baseline = x.sample(times)
    for key in ("coefficients", "doppler_hz", "delay_s", "envelope"):
        merged = np.concatenate(
            [getattr(x.sample(part), key) for part in np.array_split(times, 7)]
        )
        np.testing.assert_array_equal(merged, getattr(baseline, key))


@pytest.mark.parametrize(
    "times", [[1.0], [0.0, 2.0, 3.0], [0.0, 0.0], [2.0, 1.0], [0.0, np.inf]]
)
def test_route_requires_one_finite_timestamp_per_frame(times):
    from mimo_ota_simulator.mpdb_evolution import iter_evolution

    frames = tracks(link(0, [10], [1], 0), link(1, [10], [2], 0))
    with pytest.raises(ValueError):
        list(iter_evolution(frames, times))
    with pytest.raises(ValueError):
        list(iter_evolution(frames[:1], [0.0]))


def compare(a, b, **kw):
    from mimo_ota_simulator.mpdb_evolution import compare_ray_tracks

    left, right = tracks(a, b, **kw)
    return compare_ray_tracks(
        left, right, PORT, delay_limit_s=20e-9, angle_limit_deg=10
    )


def test_only_low_coverage_is_compared_without_changing_the_default_wave():
    from mimo_ota_simulator.mpdb_evolution import compare_ray_tracks, connect_frames

    a = link(0, [10, 100], [1, 1], 0, labels=[0, 0], aoa=[359, 2])
    b = link(2, [101, 11], [3, 1], 0, aoa=[2, 1])
    left, right = tracks(a, b)
    old = connect_frames(left, right, duration_s=1)[PORT].sample([0.25, 0.5])
    result = compare_ray_tracks(
        left, right, PORT, delay_limit_s=20e-9, angle_limit_deg=10
    )
    assert result["cluster_floor"] == 0
    assert result["ray_floor"] == 1
    assert result["pairs"] == [(0, 3), (1, 2)]
    new = connect_frames(left, right, duration_s=1)[PORT].sample([0.25, 0.5])
    np.testing.assert_array_equal(old.coefficients, new.coefficients)
    b["labels"] = [1, 1]
    b["h"][:] = 1
    assert compare(a, b) is None


def test_competing_rays_can_be_worse_than_clusters_and_ties_do_not_reuse_ids():
    a = link(0, [5, 5, 100], [1, 1, 1], 0, labels=[0, 0, 1])
    b = link(3, [5, 5, 200], [1, 1, 1], 0, labels=[0, 0, 1])
    result = compare(a, b)
    assert result["ray_floor"] == 0
    assert result["coverage_change"] == pytest.approx(-2 / 3)
    assert not result["pairs"]
    assert compare(a, link(6, [], [], 0)) is None


def test_ray_comparison_preserves_type_and_full_arrival_departure_geometry():
    a = link(10, [10, 300], [0, 0], 0, labels=[0, 0], fields=[[3, 0], [0, 1]])
    b = link(12, [10, 300], [0, 0], 0, fields=[[1, 0], [0, 1]])
    a["channel_type"] = [0, 10]
    b["channel_type"] = [2, 10]
    result = compare(a, b, basis="incident")
    assert result["pairs"] == [(11, 13)]
    assert result["previous_fraction"] == pytest.approx(0.1)
    assert result["current_fraction"] == pytest.approx(0.5)
    assert result["coverage_change"] == pytest.approx(0.1)
    for field in ("zoa", "zod", "aod"):
        bad = {**b, field: np.asarray(b[field]) + 40}
        assert not compare(a, bad, basis="incident")["pairs"]


def test_exact_half_turn_has_same_branch_across_transmit_ports():
    data = []
    for frame, sgn in enumerate([1, -1]):
        data.append(
            (
                frame,
                {
                    (k, 0): link(2 * frame + k, [10], [sgn * offset], 0)
                    for k, offset in enumerate([1, 1j])
                },
            )
        )
    tracked = track_frames(
        data,
        ports=[(0, 0), (1, 0)],
        grouping="delay_bins",
        delay_limit_s=20e-9,
        angle_limit_deg=10.0,
    )
    from mimo_ota_simulator.mpdb_evolution import iter_evolution

    plans = next(iter_evolution(tracked, [0.0, 1.0])).links
    x, y = [p.sample(np.linspace(0, 1, 51)).coefficients for p in plans.values()]
    np.testing.assert_allclose(1j * x, y, atol=1e-14)


def test_no_nonfinite_coefficients_from_large_finite_frequency_and_short_time():
    plan = single(link(0, [10], [1], 1e308), link(1, [10], [1], 1e308), duration=1e-308)
    with np.errstate(over="raise", invalid="raise"):
        out = plan.sample([0.0, 0.5e-308, 1e-308])
    np.testing.assert_allclose(out.coefficients[:, 0, 0], [1, -1, 1], atol=1e-13)


def test_no_double_claim_when_two_left_rays_compete_for_one_on_the_right():
    a = link(0, [10, 11, 110], [1, 2, 2], 0, labels=[0, 0, 0])
    b = link(3, [10], [1], 0)
    result = compare(a, b)
    assert result["pairs"] == [(0, 3)]
    assert result["ray_floor"] == pytest.approx(1 / 9)


def test_half_turn_residual_uses_positive_branch_and_zero_power_keeps_shape():
    a = link(0, [30], [1], 0)
    b = link(1, [30], [-1], 0)
    p = single(a, b)
    assert p.residual_rad[0, 0] == pytest.approx(np.pi)
    assert p.sample([0.5]).coefficients.item() == pytest.approx(1j)
    v = single(link(0, [], [], 0), link(0, [], [], 0)).sample([0.0, 0.9])
    assert v.coefficients.shape == (2, 0, 1)
    assert v.delay_s.shape == (2, 0)


@pytest.mark.parametrize(
    "hz,amplitudes",
    [
        (16.0, [2, 1]),
        (-16.0, [2, 1]),
        (128.0, [2, 1]),
        (-1024.0, [2, 1]),
        ([-16.0, 36.0], [3, 2]),  # 加权平均为零，舍入尺度仍应包含正、负频移。
    ],
)
def test_integral_roundoff_cannot_invert_proportional_transmit_ports(hz, amplitudes):
    from mimo_ota_simulator.mpdb_evolution import connect_frames

    data = []
    for k, s in enumerate([1, -1]):
        h = s * np.array(amplitudes) * 1e-5
        data.append(
            (
                k,
                {
                    (i, 0): link(4 * k + 2 * i, [50, 51], ratio * h, hz, labels=[0, 0])
                    for i, ratio in enumerate([1, 0.7])
                },
            )
        )
    frames = track_frames(
        data,
        ports=[(0, 0), (1, 0)],
        grouping="supplied_members",
        delay_limit_s=20e-9,
        angle_limit_deg=10,
    )
    a, b = connect_frames(*frames, duration_s=1).values()
    t = np.linspace(0, 1, 17)
    assert a.residual_rad[0, 0] > 0 and b.residual_rad[0, 0] > 0
    np.testing.assert_allclose(
        b.sample(t).coefficients / a.sample(t).coefficients, 0.7, atol=1e-10, rtol=0
    )


def test_genuine_negative_turn_keeps_its_direction_outside_roundoff():
    angle = -np.pi + 1e-6
    a = link(0, [50], [1], 16)
    b = link(1, [50], [np.exp(1j * angle)], 16)
    p = single(a, b)
    assert p.residual_rad.item() == pytest.approx(angle, abs=1e-12)


@pytest.mark.parametrize(
    "angles,zenith", [([-180.0, 180.0, 0.0], 90.0), ([0.0, 180.0, 0.0], 180.0)]
)
def test_same_direction_representation_cannot_break_a_ray_tie(angles, zenith):
    from mimo_ota_simulator.mpdb_evolution import compare_ray_tracks

    a = link(0, [10, 10, 110], [1, 1, 1], 0, aoa=angles, labels=[0, 0, 0])
    b = link(3, [10], [1], 0, aoa=[angles[0]])
    for rows in (a, b):
        rows["aod"][:] = 0
        rows["zoa"][:] = zenith
    output = compare_ray_tracks(
        *tracks(a, b), PORT, delay_limit_s=20e-9, angle_limit_deg=0.01
    )
    assert output["pairs"] == []
    assert output["ray_floor"] == 0
