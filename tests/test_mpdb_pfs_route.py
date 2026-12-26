"""动态 PFS 的源行、跨发射关系、初相连续性和运动时钟。"""

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_incident import incident_target
from mimo_ota_simulator.mpdb_pfs import synthesize_frame
from mimo_ota_simulator.mpdb_tracks import track_frames
from tests.test_mpdb_pfs import chamber

LINK = {"delay_limit_s": 20e-9, "angle_limit_deg": 10}
PORT = {"delay_limit_s": 0.3e-9, "angle_limit_deg": 1}


def ray(row, delay=100, az=0, field=(1, 2j), hz=0, kind=2, label=0):
    return {
        "row_ids": row,
        "delay": delay * 1e-9,
        "aoa": az,
        "zoa": 90,
        "aod": 0,
        "zod": 90,
        "doppler": hz,
        "incident": field,
        "h": 999j,
        "channel_type": kind,
        "labels": label,
    }


def sequence(frames, basis="incident"):
    def cols(rows):
        return {k: [row[k] for row in rows] for k in ray(0)}

    data = [
        (i, {(k, 0): cols(rows) for k, rows in enumerate(f)})
        for i, f in enumerate(frames)
    ]
    return list(
        track_frames(
            data, ports=data[0][1], grouping="delay_bins", power_basis=basis, **LINK
        )
    )


def plan(frames, ch=None, **kw):
    from mimo_ota_simulator.mpdb_pfs_route import plan_pfs

    defaults = dict(
        transmitters=sorted({a for a, _ in frames[0].links}),
        receiver=0,
        tx_delay_limit_s=PORT["delay_limit_s"],
        tx_angle_limit_deg=PORT["angle_limit_deg"],
        frame_ids=range(len(frames)),
        times_s=np.arange(len(frames)),
        clock="source",
        environment="unknown",
        carrier_hz=2997924580,
        bandwidth_hz=100e6,
        minimum_rate_hz=64,
        **LINK,
    )
    return plan_pfs(iter(frames), ch or chamber(8), **(defaults | kw))


def collect(realization, port, p, chunk=23):
    seq = []
    for block in realization.blocks(chunk):
        assert len(block.sample.times_s) <= chunk
        seq.append(block.coefficients(port, p).sum(axis=1))
    return np.concatenate(seq, axis=0)


def moving():
    data = []
    for k in range(3):
        phase = np.exp(2j * np.pi * 5.25 * k)
        data.append(
            [
                [
                    ray(
                        k * 10 + 5,
                        delay=100 - k,
                        az=13,
                        field=(phase, 2j * phase),
                        hz=5.25,
                    )
                ],
                [
                    ray(
                        k * 10 + 1,
                        delay=100 - k,
                        az=13,
                        field=(-1j * phase, 2 * phase),
                        hz=5.25,
                    )
                ],
            ]
        )
    return sequence(data)


def test_source_doppler_only_once_and_original_cross_port_vector():
    frames = moving()
    path = plan(frames)
    assert path.method == "mpdb_strict_pfs/1" and path.track_count == 1
    assert path.timeline.peak_doppler_hz == pytest.approx(5.25)
    assert path.timeline.peak_band_hz == pytest.approx(5.30)
    x = path.realize(1200)
    t = np.arange(128) / 64
    unit = incident_target(frames[0], transmitters=[0, 1], receiver=0, **PORT)
    ref = synthesize_frame(unit, chamber(8), seed=1200)
    np.testing.assert_array_equal(x.phase_rad, ref.phase_rad)
    for p in range(8):
        a = collect(x, (0, 0), p, 15)
        b = collect(x, (1, 0), p, 64)
        np.testing.assert_allclose(
            a,
            ref.coefficients[1, p] * np.exp(2j * np.pi * 5.25 * t[:, None]),
            atol=3e-14,
        )
        np.testing.assert_allclose(b, -1j * a, atol=2e-14)
        np.testing.assert_allclose(a[:, 1], 2j * a[:, 0], atol=2e-14)
    assert not np.array_equal(x.phase_rad, path.realize(1201).phase_rad)


def test_births_reordering_reappearance_and_consecutive_random_draws():
    frames = sequence(
        [
            [[ray(4), ray(1, delay=300)]],
            [[ray(7, delay=300, label=1), ray(5, label=1), ray(6, delay=190)]],
            [[ray(10), ray(11, delay=190)]],
            [[ray(15, delay=300), ray(14)]],
        ]
    )
    route = plan(frames)
    assert route.track_count == 4
    x = route.realize(1200)
    np.testing.assert_array_equal(
        x.phase_rad, 2 * np.pi * np.random.default_rng(1200).random((4, 8))
    )
    for k, expected in enumerate(
        [
            ([1, 4, -1], [7, 5, 6]),
            ([7, 5, 6], [-1, 10, 11]),
            ([10, 11, -1], [14, -1, 15]),
        ]
    ):
        pair = route.mappings[k][0, 0]
        np.testing.assert_array_equal(pair.left_rows, expected[0])
        np.testing.assert_array_equal(pair.right_rows, expected[1])
    np.testing.assert_array_equal(
        route.timeline.segments[-1].links[0, 0].tracks, [1, 2, 3]
    )
    np.testing.assert_array_equal(route.mappings[0][0, 0].left_labels, [0, 0, -1])
    np.testing.assert_array_equal(route.mappings[0][0, 0].right_labels, [1, 1, 0])
    y = collect(x, (0, 0), 0, 1)
    np.testing.assert_array_equal(y, collect(x, (0, 0), 0, 130))
    np.testing.assert_array_equal(
        y, collect(route.dense().realize(1200), (0, 0), 0, 7)[::2]
    )
    # 同一条轨迹即使换列，接力处仍使用相同源场和随机相位。
    for j in [0, 1]:
        np.testing.assert_allclose(
            x.sample(j, (0, 0), 0, [1]).sum(axis=1),
            x.sample(j + 1, (0, 0), 0, [0]).sum(axis=1),
            atol=1e-15,
        )


def test_partial_port_birth_reuses_a_surviving_track():
    route = plan(sequence([[[ray(0)], []], [[ray(1)], [ray(2)]], [[], [ray(3)]]]))
    assert route.track_count == 1
    x = route.realize(100)
    y = np.hstack([collect(x, (i, 0), 0)[:, 0:1] for i in range(2)])
    np.testing.assert_allclose(y[64, 0], y[64, 1])
    assert y[0, 1] == 0 and 0 < abs(y[32, 1]) < abs(y[64, 1])
    assert 0 < abs(y[96, 0]) < abs(y[64, 0])
    assert route.timeline.segments[0].links[1, 0].events["born"] == 1
    assert route.timeline.segments[1].links[0, 0].events["ended"] == 1


def test_nonuniform_time_and_support_change_are_smooth_and_conserve_power():
    route = plan(
        sequence([[[ray(0, az=355)]], [[ray(1, az=4)]], [[ray(2, az=8)]]]),
        chamber(16),
        times_s=[0, 0.55, 1.75],
    )
    assert route.track_count == 1
    x = route.realize(8)
    u = np.array([0, 0.001, 0.5, 0.999, 1.0]) * 0.55
    z = np.stack([x.sample(0, (0, 0), j, u)[:, 0] for j in range(16)], axis=1)
    np.testing.assert_allclose((abs(z) ** 2).sum(axis=1), np.tile([1, 4], (5, 1)))
    assert not np.array_equal(z[0] != 0, z[-1] != 0)
    assert np.linalg.norm(z[1] - z[0]) < 1e-5
    assert np.linalg.norm(z[-2] - z[-1]) < 1e-5
    for p in range(16):
        np.testing.assert_array_equal(z[-1, p], x.sample(1, (0, 0), p, [0])[0, 0])
    active = z[..., 0] != 0
    np.testing.assert_allclose(
        (z[..., 0] / np.exp(1j * x.phase_rad)).imag[active], 0, atol=1e-15
    )
    np.testing.assert_array_equal(collect(x, (0, 0), 0, 5), collect(x, (0, 0), 0, 64))


def test_temporal_split_and_merge_never_leak_one_phase_to_two_components():
    route = plan(
        sequence(
            [
                [[ray(0)], [ray(1)]],
                [[ray(2)], [ray(3, delay=101)]],
                [[ray(4)], [ray(5)]],
            ]
        )
    )
    assert route.track_count == 4
    for seg in route.timeline.segments:
        for link in seg.links.values():
            assert link.events["matched"] == 0 and link.events["conflicts"] == 1
            assert (
                link.events["matched_floor"] == 0 and link.events["needs_denser_input"]
            )
    x = route.realize(1200)
    for tx in range(2):
        a = x.sample(0, (tx, 0), 0, [1]).sum(axis=1)
        b = x.sample(1, (tx, 0), 0, [0]).sum(axis=1)
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(collect(x, (0, 0), 0)[64], collect(x, (1, 0), 0)[64])


def test_same_type_is_required_and_silence_does_not_draw():
    frames = sequence([[[ray(0)]], [[ray(1, kind=10)]], [[]], [[ray(2, field=(0, 0))]]])
    route = plan(frames)
    assert route.track_count == 2
    assert route.timeline.segments[0].links[0, 0].events["same_type_required"]
    z = collect(route.realize(1), (0, 0), 0)
    assert not z[128:].any() and z[64].any()
    empty = plan(sequence([[[]], [[]]])).realize(1)
    assert empty.phase_rad.shape == (0, 8) and not collect(empty, (0, 0), 0).any()


def test_identical_stationary_duplicates_can_change_order_without_reseeding():
    rows = [[[ray(0), ray(1, field=(3j, 2))]], [[ray(3, field=(3j, 2)), ray(2)]]]
    assert plan(sequence(rows)).track_count == 4  # 移动依据未知时几何并列按生灭
    kwargs = {
        "clock": "operator_segment_durations",
        "environment": "static",
        "positions_m": np.zeros((2, 3)),
    }
    route = plan(sequence(rows), **kwargs)
    assert route.track_count == 2
    z = collect(route.realize(1), (0, 0), 0)
    np.testing.assert_allclose(z, np.tile(z[0], (len(z), 1)))
    with pytest.raises(ValueError, match="停留"):
        plan(sequence([[[ray(0)]], [[ray(1, az=3)]]]), **kwargs)


def test_conflicting_one_port_rejects_a_partial_match_of_the_same_two_ports():
    # 发射口 0 连续，口 1 跨帧超差但本帧内仍有对应。不能复用同一个初相叠加两条不同轨迹。
    route = plan(
        sequence([[[ray(0)], [ray(1, delay=99.8)]], [[ray(2)], [ray(3, delay=100.2)]]]),
        delay_limit_s=0.1e-9,
    )
    assert route.track_count == 2
    assert all(
        t.events["matched"] == 0 for t in route.timeline.segments[0].links.values()
    )


def test_user_clock_retimes_every_port_but_never_offsets_a_probe():
    f = sequence([[[ray(0, hz=8)]], [[ray(1, hz=8)]]])
    for v in [1, 2]:
        path = plan(
            f,
            clock="operator_constant_speed",
            environment="static",
            speed_m_s=v,
            positions_m=[[0, 0, 0], [1, 0, 0]],
            times_s=[0, 1 / v],
        )
        x = path.realize(0)
        assert path.timeline.peak_doppler_hz == pytest.approx(10 * v)
        assert path.timeline.rate_hz >= 40 * v
        z = collect(x, (0, 0), 0)
        np.testing.assert_allclose(
            z / z[0],
            np.broadcast_to(
                np.exp(2j * np.pi * 10 * v * np.arange(len(z)) / path.timeline.rate_hz)[
                    :, None
                ],
                z.shape,
            ),
            atol=2e-14,
        )


def test_wrong_source_clock_and_invalid_probes_are_rejected():
    f = moving()
    with pytest.raises(ValueError, match="同一次"):
        plan([f[0], moving()[1]])
    with pytest.raises(ValueError, match="入射场"):
        plan(sequence([[[ray(0)]], [[ray(1)]]], basis="h"))
    for kw in (
        {"transmitters": [0]},
        {"receiver": 2},
        {"tx_delay_limit_s": 0},
        {"angle_limit_deg": 0},
    ):
        with pytest.raises(ValueError):
            plan(f, **kw)
    route = plan(f)
    with pytest.raises(ValueError):
        route.realize(True)
    x = route.realize(1)
    for i in [-1, True, 8, 0.5]:
        with pytest.raises(ValueError):
            x.sample(0, (0, 0), i, [0.0])
    with pytest.raises(ValueError):
        x.sample(0, (0, 0), 0, [2])
    with pytest.raises(ValueError):
        list(x.blocks(0))


def test_reported_opposite_dopplers_do_not_break_a_geometric_tie():
    frames = sequence(
        [[[ray(0, hz=7), ray(1, hz=-7)]], [[ray(2, hz=-7), ray(3, hz=7)]]]
    )
    # 位置相同不代表真实时间下重复射线的运动已经消失。不能按源行号续接。
    route = plan(frames, environment="static", positions_m=np.zeros((2, 3)))
    assert route.timeline.segments[0].links[0, 0].events["matched"] == 0
    assert route.track_count == 4 and route.timeline.peak_doppler_hz == 7


def test_unchanged_probe_power_alone_cannot_establish_a_static_direction():
    f = sequence([[[ray(0)]], [[ray(1) | {"zoa": 88}]]])
    with pytest.raises(ValueError, match="停留"):
        plan(
            f,
            chamber(1),
            clock="operator_segment_durations",
            environment="static",
            positions_m=np.zeros((2, 3)),
        )


def test_dwell_checks_the_actual_feeds_near_a_pole():
    f = sequence(
        [[[ray(0, az=0) | {"zoa": 1e-13}]], [[ray(1, az=180) | {"zoa": 1e-13}]]]
    )
    with pytest.raises(ValueError, match="停留"):
        plan(
            f,
            clock="operator_segment_durations",
            environment="static",
            positions_m=np.zeros((2, 3)),
        )


@pytest.mark.parametrize("angle", [4, 14])
def test_source_clock_preserves_changed_rays_at_the_same_position(angle):
    f = sequence([[[ray(0, hz=3)]], [[ray(1, az=angle, hz=3)]]])
    route = plan(f, environment="static", positions_m=np.zeros((2, 3)))
    assert route.timeline.segments[0].motion == "source"
    assert route.timeline.peak_doppler_hz == pytest.approx(3)
    assert route.track_count == (1 if angle == 4 else 2)


def test_frequency_follows_its_own_source_row_and_changes_at_a_turn():
    t = sequence(
        [
            [[ray(5, delay=10, hz=4), ray(1, delay=50, hz=-3)]],
            [[ray(7, delay=50, hz=-3), ray(9, delay=10, hz=4)]],
        ]
    )
    route = plan(t)
    link = route.timeline.segments[0].links[0, 0]
    np.testing.assert_array_equal(link.start.doppler_hz, [-3, 4])
    np.testing.assert_array_equal(link.stop.doppler_hz, [-3, 4])
    x = route.realize(7)
    z = x.sample(0, (0, 0), 0, [0, 0.02])
    np.testing.assert_allclose(
        z[1, :, 0] / z[0, :, 0], np.exp(2j * np.pi * 0.02 * np.array([-3, 4]))
    )
    frames = sequence([[[ray(0)]], [[ray(1)]], [[ray(2)]]])
    turn = plan(
        frames,
        environment="static",
        clock="operator_constant_speed",
        speed_m_s=1,
        positions_m=[[0, 0, 0], [1, 0, 0], [1, 1, 0]],
    )
    before, after = turn.timeline.segments
    assert before.links[0, 0].stop.doppler_hz[0] == pytest.approx(10)
    assert after.links[0, 0].start.doppler_hz[0] == pytest.approx(0)
    y = turn.realize(7)
    np.testing.assert_array_equal(
        y.sample(0, (0, 0), 0, [1]), y.sample(1, (0, 0), 0, [0])
    )
