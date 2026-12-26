"""物理时间优先，静止环境下的速度重算，整段与分块共享同一采样网格。"""

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_tracks import track_frames

C = 299792458.0
PORT = (0, 0)
SPEED = "operator_constant_speed"
SEGMENTS = "operator_segment_durations"


def rayset(
    h, delay=100e-9, doppler=1.0, *, aoa=0.0, zoa=90.0, labels=None, incident=None
):
    h = np.atleast_1d(np.asarray(h, complex))
    n = len(h)

    def arr(a):
        return np.broadcast_to(a, (n,))

    values = {
        "h": h,
        "delay": arr(delay),
        "doppler": arr(doppler),
        "aoa": arr(aoa),
        "zoa": arr(zoa),
        "aod": arr(0),
        "zod": arr(90),
        "labels": np.arange(n) if labels is None else labels,
    }
    if incident is not None:
        values["incident"] = np.asarray(incident, complex)
    return values


def route(*links, basis="h"):
    data = []
    row = 0
    for k, v in enumerate(links):
        ids = np.arange(row, row + len(v["h"]))
        data.append((k + 4, {PORT: {**v, "row_ids": ids}}))
        row += len(ids)
    return list(
        track_frames(
            data,
            ports=[PORT],
            grouping="supplied_members",
            delay_limit_s=20e-9,
            angle_limit_deg=10,
            power_basis=basis,
        )
    )


def clock(frames, **opts):
    from mimo_ota_simulator.mpdb_clock import plan_timeline

    kwargs = {
        "frame_ids": [f.frame_id for f in frames],
        "times_s": list(range(len(frames))),
        "clock": "source",
        "environment": "unknown",
        "carrier_hz": 3 * C,
        "bandwidth_hz": 20e6,
    }
    return plan_timeline(iter(frames), **{**kwargs, **opts})


def arrays(plan, n):
    chunks = list(plan.blocks(n))
    assert sum(len(c.times_s) for c in chunks) == plan.rows
    assert all(
        c.first_row == sum(len(b.times_s) for b in chunks[:j]) and len(c.times_s) <= n
        for j, c in enumerate(chunks)
    )
    return np.concatenate([v.times_s for v in chunks]), np.concatenate(
        [v.paths[PORT].coefficients[:, 0, 0] for v in chunks]
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_static_speed_scales_frequency_time_and_rate_with_identical_distance_samples(
    direction,
):
    # 原列 1 Hz 与重算值不同。真实时延在每段改变 5/c 秒。
    frames = route(*[rayset(1, 100e-9 - direction * k * 5 / C) for k in range(3)])
    settings = {
        "clock": SPEED,
        "positions_m": [[0, 0, 0], [direction * 5, 0, 0], [direction * 10, 0, 0]],
        "environment": "static",
    }
    slow = clock(frames, speed_m_s=5, **settings)
    fast = clock(frames, speed_m_s=10, times_s=[0, 0.5, 1], **settings)
    assert slow.duration_s == 2 * fast.duration_s == 2
    assert slow.peak_doppler_hz == pytest.approx(15.0)
    assert fast.peak_doppler_hz == pytest.approx(30.0)
    assert slow.segments[0].links[PORT].start.doppler_hz.item() == pytest.approx(
        direction * 15
    )
    assert slow.peak_band_hz == pytest.approx(15 + 5 / C * 10e6)
    assert slow.rate_hz >= 4 * slow.peak_band_hz and fast.rate_hz == 2 * slow.rate_hz
    assert slow.rows == fast.rows
    assert frames[0].links[PORT].clusters[0]["doppler_mean_hz"] == 1
    t, a = arrays(slow, 7)
    u, b = arrays(fast, 11)
    np.testing.assert_allclose(a, np.exp(2j * np.pi * 15 * direction * t), atol=3e-14)
    np.testing.assert_array_equal(t, 2 * u)
    np.testing.assert_array_equal(a, b)
    assert t[-1] < slow.duration_s


def test_power_weighted_projection_is_per_ray_not_cluster_centre_or_response_phase():
    a = rayset(
        [1, -1], [80e-9, 80e-9], aoa=[0, 90], labels=[0, 0], incident=[[3, 0], [0, 1]]
    )
    settings = {
        "environment": "static",
        "clock": SPEED,
        "speed_m_s": 4,
        "positions_m": [[0, 0, 0], [4, 0, 0]],
    }
    h = clock(route(a, a), **settings)
    e = clock(route(a, a, basis="incident"), **settings)
    assert h.segments[0].links[PORT].start.doppler_hz.item() == pytest.approx(6)
    assert e.segments[0].links[PORT].start.doppler_hz.item() == pytest.approx(10.8)
    assert e.peak_doppler_hz > 10.8


def test_3d_direction_uses_current_segment_and_handles_turns_and_stops():
    a = rayset(1, doppler=19, zoa=0)
    p = clock(
        route(a, a, a, a),
        clock=SEGMENTS,
        environment="static",
        times_s=[0, 1, 1.1, 3.1],
        positions_m=[[0, 0, 0], [0, 0, 2], [0, 0, 2], [2, 0, 2]],
    )
    assert [s.motion for s in p.segments] == ["projected", "dwell", "projected"]
    assert [s.links[PORT].start.doppler_hz.item() for s in p.segments] == pytest.approx(
        [6, 0, 0]
    )
    assert [s.links[PORT].stop.doppler_hz.item() for s in p.segments] == pytest.approx(
        [6, 0, 0]
    )
    assert p.rate_hz >= 4 / 0.10000000000001
    assert "operator_time" in p.limitations
    assert p.segments[1].velocity_m_s == (0.0, 0.0, 0.0)
    assert not p.segments[1].links[PORT].residual_rad.any()


def test_static_dwell_may_not_fabricate_carrier_motion():
    with pytest.raises(ValueError, match="停留"):
        clock(
            route(rayset(1), rayset(1j)),
            clock=SEGMENTS,
            environment="static",
            positions_m=np.zeros((2, 3)),
        )


@pytest.mark.parametrize("basis", ["h", "incident"])
def test_static_dwell_is_invariant_to_roundoff_from_reordered_rays(basis):
    def group(x):
        return rayset(
            x,
            (100 + x) * 1e-9,
            0.0,
            aoa=4 * x,
            labels=[3, 3, 3],
            incident=np.column_stack((x, 1j * x)),
        )

    x = np.array([0.1, 0.2, 0.3])
    p = clock(
        route(group(x), group(x[::-1]), basis=basis),
        clock=SEGMENTS,
        environment="static",
        positions_m=np.zeros((2, 3)),
    )
    assert p.segments[0].motion == "dwell" and p.peak_doppler_hz == 0


@pytest.mark.parametrize("basis", ["h", "incident"])
@pytest.mark.parametrize(
    "values",
    [
        np.array([-7 + 8j, 2 + 5j, -1 - 5j]) / 10,
        np.array([1, -1, 1e-18]),
    ],
)
def test_dwell_has_no_artificial_phase_slew_when_identical_rays_are_reordered(
    basis, values
):
    def group(v):
        return rayset(v, labels=[0] * 3, incident=np.column_stack((v, 1j * v)))

    p = clock(
        route(group(values), group(values[::-1]), basis=basis),
        clock=SEGMENTS,
        environment="static",
        positions_m=np.zeros((2, 3)),
    )
    assert p.peak_doppler_hz == 0 and "above_static_ray_limit" not in p.limitations


def test_dwell_never_turns_rounding_into_frequency():
    a, b = -0.6 + 0.8j, -0.6000000000000001 + 0.8j
    p = clock(
        route(rayset(a), rayset(b)),
        clock=SEGMENTS,
        environment="static",
        positions_m=np.zeros((2, 3)),
    )
    assert p.peak_doppler_hz == 0 and "above_static_ray_limit" not in p.limitations
    z = p.segments[0].links[PORT].sample([0, 1])
    np.testing.assert_array_equal(z.coefficients[:, 0, 0], [a, b])


@pytest.mark.parametrize("basis", ["h", "incident"])
def test_dwell_keeps_the_exact_same_anchor_as_adjacent_moving_segments(basis):
    h = np.array([1.0, 1e-9, -1.0])
    a = rayset(h, labels=[0] * 3, incident=np.column_stack((h, 1j * h)))
    frames = route(a, a, a, a, basis=basis)
    p = clock(
        frames,
        clock=SEGMENTS,
        environment="static",
        positions_m=[[0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 2, 0]],
    )
    for index in [1, 2]:
        anchor = np.atleast_1d(frames[index].links[PORT].clusters[0]["coefficient"])
        left = p.segments[index - 1].links[PORT].sample([1]).coefficients[0, 0]
        right = p.segments[index].links[PORT].sample([0]).coefficients[0, 0]
        np.testing.assert_array_equal(left, anchor)
        np.testing.assert_array_equal(right, anchor)


@pytest.mark.parametrize("basis", ["h", "incident"])
@pytest.mark.parametrize("weak", [1e-9 + 1e-9j, 1e-12 + 1e-12j, 1e-18 + 1e-18j])
def test_cancellation_at_dwell_keeps_true_weak_ray_up_to_the_last_interior_sample(
    basis, weak
):
    h = np.array([1, weak, -1])

    def group(v):
        return rayset(v, labels=[0] * 3, incident=np.column_stack((v, 1j * v)))

    frames = route(group(h), group(h[::-1]), group(h[::-1]), basis=basis)
    p = clock(
        frames,
        clock=SEGMENTS,
        environment="static",
        positions_m=[[0, 0, 0], [0, 0, 0], [0, 1, 0]],
    )
    last = p.segments[0].links[PORT].sample([np.nextafter(1.0, 0)]).coefficients[0, 0]
    start = p.segments[1].links[PORT].sample([0]).coefficients[0, 0]
    assert np.linalg.norm(last - start) / np.linalg.norm(start) <= 1e-8
    expected = np.asarray([weak] if basis == "h" else [weak, 1j * weak])
    for frame in frames:
        np.testing.assert_array_equal(
            np.atleast_1d(frame.links[PORT].clusters[0]["coefficient"]), expected
        )
    np.testing.assert_array_equal(start, expected)
    assert p.segments[0].peak_doppler_hz == 0


@pytest.mark.parametrize("h,delay", [(1.00001e-12, 100e-9), (1e-12, 100.00001e-9)])
def test_static_dwell_does_not_hide_small_physical_changes(h, delay):
    with pytest.raises(ValueError, match="停留"):
        clock(
            route(rayset(1e-12), rayset(h, delay)),
            clock=SEGMENTS,
            environment="static",
            positions_m=np.zeros((2, 3)),
        )


def test_source_clock_retains_moving_scatterer_at_stationary_receiver():
    a = rayset(1, doppler=-9.0)
    p = clock(
        route(a, a), positions_m=np.zeros((2, 3)), environment="moving_scatterers"
    )
    assert p.segments[0].motion == "source"
    assert p.peak_doppler_hz == 9
    t, z = arrays(p, 20)
    np.testing.assert_allclose(z, np.exp(-18j * np.pi * t), atol=1e-13)
    with pytest.raises(ValueError, match="静态"):
        clock(
            route(a, a),
            clock=SPEED,
            speed_m_s=1,
            positions_m=[[0, 0, 0], [1, 0, 0]],
            environment="moving_scatterers",
        )


@pytest.mark.parametrize(
    "environment,positions",
    [
        ("moving_scatterers", [[0, 0, 0], [1, 0, 0]]),
        ("unknown", [[0, 0, 0], [1, 0, 0]]),
        ("static", None),
    ],
)
def test_duration_alone_is_not_evidence_of_motion(environment, positions):
    a = rayset(1, doppler=19)
    p = clock(
        route(a, a), clock=SEGMENTS, environment=environment, positions_m=positions
    )
    assert p.segments[0].motion == "unretimed"
    assert "source_doppler_preview" in p.limitations
    assert p.peak_doppler_hz == 19


def test_interior_quadratic_peak_includes_residual_and_wideband_delay_slope():
    # f(u) = 0.25 + 0.5u + 1.5u(1-u)，峰值在 u=2/3。
    a = rayset(1, doppler=0.25)
    b = rayset(-1j, doppler=0.75, delay=110e-9)
    p = clock(route(a, b), bandwidth_hz=100e6)
    assert p.peak_doppler_hz == pytest.approx(0.25 + 2 / 3)
    assert p.peak_band_hz == pytest.approx(0.75 + 2 / 3)
    assert p.rate_hz >= 4 * p.peak_band_hz
    assert p.rows == 6


def test_grid_is_half_open_follows_source_frames_and_is_exactly_nested():
    a = rayset(1, doppler=0.0)
    p = clock(route(a, a, a, a), times_s=[0, 0.1, 0.3, 1], minimum_rate_hz=100.0)
    assert p.rate_hz == 100 and p.rows == 100
    assert p.dense().rate_hz == 200 and p.dense().rows == 200
    assert p.segments[1].left_frame == 5
    assert [b.first_row for b in p.blocks(500)] == [0, 10, 30]
    chunks = list(p.blocks(6))
    assert [b.segment_index for b in chunks if b.first_row in (0, 10, 30)] == [0, 1, 2]
    t, a = arrays(p, 3)
    u, b = arrays(p.dense(), 7)
    np.testing.assert_array_equal(t, np.arange(100) / 100)
    np.testing.assert_array_equal(t, u[::2])
    np.testing.assert_array_equal(a, b[::2])
    for size in (0, -2, 1.5, True):
        with pytest.raises(ValueError):
            list(p.blocks(size))


@pytest.mark.parametrize("times", [[0, 0.195, 0.255, 0.315], [0, 0.042, 0.063, 0.693]])
def test_each_interval_has_four_written_samples_even_at_floating_point_boundaries(
    times,
):
    a = rayset(1, doppler=0)
    p = clock(route(a, a, a, a), times_s=times)
    assert p.rate_hz >= 4 / p.shortest_interval_s
    for plan in [p, p.dense()]:
        blocks = list(plan.blocks(999))
        assert min(len(b.times_s) for b in blocks) >= 4
        assert list(plan.row_ranges()) == [
            (b.segment_index, b.first_row, b.first_row + len(b.times_s)) for b in blocks
        ]
        for b in blocks:
            assert (
                times[b.segment_index]
                <= b.times_s[0]
                <= b.times_s[-1]
                < times[b.segment_index + 1]
            )
    np.testing.assert_array_equal(arrays(p, 19)[0], arrays(p.dense(), 5)[0][::2])


def test_row_ranges_use_actual_seconds_even_when_product_rounds_up():
    a = rayset(1, doppler=0)
    p = clock(route(a, a, a), times_s=[0, 0.07, 1], minimum_rate_hz=100)
    assert list(p.row_ranges()) == [(0, 0, 7), (1, 7, 100)]
    assert list(p.blocks(999))[1].times_s[0] == 0.07


def test_requested_rate_is_a_lower_bound_after_division():
    a = rayset(1, doppler=0)
    minimum = 7666.666666666667
    p = clock(route(a, a), times_s=[0, 0.003], minimum_rate_hz=minimum)
    assert p.rate_hz >= minimum and p.rows == 24


def test_four_rows_alone_cannot_waive_the_shortest_interval_rate():
    a = rayset(1, doppler=0)
    p = clock(route(a, a, a), times_s=[0, 0.28, 1])
    assert p.rate_hz >= 4 / 0.28


@pytest.mark.parametrize(
    "bad",
    [
        {"clock": "unknown"},
        {"clock": SPEED},
        {"environment": "moving"},
        {"speed_m_s": 1},
        {"frame_ids": [0, 1]},
        {"frame_ids": [4.0, 5.0]},
        {"times_s": [1, 2]},
        {"times_s": [0, True]},
        {"times_s": [0, 0]},
        {"times_s": [0, 1e-320]},
        {"positions_m": [[0, 0, 0], [True, 0, 1]]},
        {"positions_m": [[0, 0], [0, 1]]},
        {"positions_m": [[0, 0, 0], [0, np.nan, 0]]},
        {"positions_m": [[0, 0, 0]]},
        {"minimum_rate_hz": 0},
        {"minimum_rate_hz": True},
        {"minimum_rate_hz": np.inf},
        {"minimum_rate_hz": 1e30},
        {"carrier_hz": False},
        {"bandwidth_hz": 0},
        {"bandwidth_hz": np.nan},
    ],
)
def test_inconsistent_clock_and_resources_fail_before_sampling(bad):
    with pytest.raises(ValueError):
        clock(route(rayset(1), rayset(1)), **bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"speed_m_s": True},
        {"speed_m_s": 1.1},
        {"speed_m_s": 0.0},
        {"positions_m": None},
        {"positions_m": [[0, 0, 0], [0, 0, 0]]},
        {"environment": "unknown"},
    ],
)
def test_constant_speed_requires_complete_nonzero_matching_motion(bad):
    params = {
        "clock": SPEED,
        "environment": "static",
        "speed_m_s": 1.0,
        "positions_m": [[0, 0, 0], [1, 0, 0]],
    }
    with pytest.raises(ValueError):
        clock(route(rayset(1), rayset(1)), **{**params, **bad})


def test_phase_slew_above_static_ray_limit_is_reported_not_clipped():
    p = clock(
        route(rayset(1), rayset(1j)),
        clock=SPEED,
        environment="static",
        speed_m_s=1,
        positions_m=[[0, 0, 0], [1, 0, 0]],
    )
    s = p.segments[0]
    assert s.static_ray_limit_hz == pytest.approx(3.0)
    assert s.peak_doppler_hz == pytest.approx(3.375)
    assert s.exceeds_static_ray_limit
    assert "above_static_ray_limit" in p.limitations
    assert p.rate_hz >= 13.5
    steady = clock(
        route(rayset(1), rayset(1)),
        clock=SPEED,
        environment="static",
        speed_m_s=1,
        positions_m=[[0, 0, 0], [1, 0, 0]],
    )
    assert not steady.segments[0].exceeds_static_ray_limit
    assert "above_static_ray_limit" not in steady.limitations
    moving = clock(
        route(rayset(1), rayset(1j)),
        environment="moving_scatterers",
        positions_m=np.zeros((2, 3)),
    )
    assert moving.segments[0].static_ray_limit_hz is None
    assert moving.segments[0].exceeds_static_ray_limit is None


def test_static_geometry_contradiction_never_overrides_supplied_time_and_frequency():
    p = clock(
        route(rayset(1, doppler=8), rayset(1, doppler=8)),
        environment="static",
        positions_m=np.zeros((2, 3)),
    )
    assert p.peak_doppler_hz == 8.0
    assert p.segments[0].motion == "source"
    assert p.segments[0].static_ray_limit_hz == 0
    assert "above_static_ray_limit" in p.limitations
