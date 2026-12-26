"""接收前入射场目标。使用真实的轨迹入口，接收复响应故意与入射场不一致。"""

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_tracks import track_frames


def link(rows, field, angles, *, labels=None, times=None, types=None, **kwargs):
    size = len(rows)
    val = dict(
        row_ids=rows,
        h=np.zeros(size, complex),
        incident=field,
        labels=[4] * size if labels is None else labels,
        delay=np.full(size, 1e-9) if times is None else np.asarray(times) * 1e-9,
        aoa=angles,
        zoa=np.full(size, 90),
        aod=np.full(size, 33),
        zod=np.full(size, 90),
        doppler=np.full(size, 2),
        **({} if types is None else {"channel_type": types}),
    )
    return {**val, **kwargs}


def frame(links, basis="incident"):
    return next(
        track_frames(
            [(5, links)],
            ports=links,
            grouping="delay_bins",
            power_basis=basis,
            delay_limit_s=20e-9,
            angle_limit_deg=10,
        )
    )


def target(data, **values):
    from mimo_ota_simulator.mpdb_incident import incident_target

    options = {
        "transmitters": [1, 3],
        "receiver": 7,
        "delay_limit_s": 6e-9,
        "angle_limit_deg": 3,
    }
    return incident_target(data, **(options | values))


def two():
    return frame(
        {
            (1, 7): link([12, 5], [[1j, 2], [-1j, -2]], [0, 18], types=[2, 10]),
            (3, 7): link(
                [11, 22],
                [[2, -1j], [-1, 0]],
                [18, 360],
                labels=[2, 5],
                times=[1, 6],
                types=[10, 2],
            ),
            (1, 8): link([4], [[1000, 1000]], [90]),
            (3, 8): link([3], [[-1000, 1000]], [50]),
        }
    )


def test_power_stays_at_each_angle_no_receive_pattern_or_coherent_cluster_sum():
    t = target(two())
    assert t.frame_id == 5 and t.transmitters == (1, 3) and t.receiver == 7
    assert t.association == "geometry" and t.physical_identity == "unverified"
    assert t.row_ids.tolist() == [5, 11, 12, 22]
    assert t.tx_index.tolist() == [0, 1, 0, 1]
    assert t.labels.tolist() == [4, 2, 4, 5]
    assert t.component.tolist() == [0, 0, 1, 1]
    assert t.singletons.tolist() == []
    np.testing.assert_array_equal(t.field, [[-1j, -2], [2, -1j], [1j, 2], [-1, 0]])
    np.testing.assert_array_equal(t.angular_power, [[1, 4], [4, 1], [1, 4], [1, 0]])
    np.testing.assert_allclose(
        t.direction,
        [[np.cos(np.pi / 10), np.sin(np.pi / 10), 0]] * 2 + [[1, 0, 0]] * 2,
        atol=1e-14,
    )
    np.testing.assert_allclose(t.delay_s, [1e-9, 1e-9, 1e-9, 6e-9], atol=1e-18)
    assert t.silent_rows.tolist() == []


def test_covariance_conjugate_and_sign_at_both_band_edges():
    t = target(two())
    offsets = [-50e6, 0, 50e6]
    cov = t.tx_covariance(offsets)
    # 18° 的跨口项为 -4j，0° 的 -1j 在 5 ns 时延差上旋转。
    for item, v in zip(cov, [-1 - 4j, -5j, 1 - 4j], strict=True):
        np.testing.assert_allclose(item, [[10, v], [v.conjugate(), 6]], atol=2e-14)
    np.testing.assert_allclose(
        t.polarization_covariance(), [[[2, 4j], [-4j, 8]], [[5, 2j], [-2j, 1]]]
    )


def test_silence_missing_and_disjoint_paths_are_not_fabricated():
    t = target(
        frame(
            {
                (3, 7): link(
                    [10, 11], [[1, 0], [0, 0]], [0, 30], labels=[1, -1], types=[10, 2]
                ),
                (1, 7): link([4], [[0, 3]], [0], types=[2]),
            }
        )
    )
    assert t.singletons.tolist() == [4, 10]
    assert t.silent_rows.tolist() == [11]
    np.testing.assert_array_equal(t.tx_covariance([0]), [np.diag([9, 1])])
    t = target(frame({(3, 7): link([], [], []), (1, 7): link([22], [[0, 0]], [0])}))
    assert t.angular_power.shape == (0, 2)
    assert t.direction.shape == (0, 3)
    np.testing.assert_array_equal(t.tx_covariance([0]), np.zeros((1, 2, 2)))
    np.testing.assert_array_equal(t.polarization_covariance(), np.zeros((2, 2, 2)))


def test_ties_do_not_take_first_and_explicit_identity_keeps_distinct_duplicates():
    data = frame(
        {
            (1, 7): link([80, 81], [[1, 0], [-1, 0]], [17, 17]),
            (3, 7): link([22, 21], [[1, 0], [-1, 0]], [17, 17]),
        }
    )
    t = target(data)
    assert t.singletons.tolist() == [21, 22, 80, 81]
    np.testing.assert_array_equal(t.tx_covariance([0]), [np.diag([2, 2])])
    v = target(data, component_by_row={80: 99, 81: 98, 22: 98, 21: 99})
    assert v.association == "declared" and v.physical_identity == "unverified"
    assert v.component.tolist() == [0, 1, 0, 1]
    np.testing.assert_array_equal(v.tx_covariance([0]), [[[2, -2], [-2, 2]]])


def test_pairwise_chain_cannot_join_two_unrelated_rays():
    t = target(
        frame(
            {
                (1, 7): link([12], [[1, 0]], [0]),
                (3, 7): link([13], [[1, 0]], [2]),
                (6, 7): link([14], [[1, 0]], [4]),
            }
        ),
        transmitters=[1, 3, 6],
    )
    assert t.singletons.tolist() == [12, 13, 14]
    np.testing.assert_array_equal(t.tx_covariance([0]), [np.eye(3)])


@pytest.mark.parametrize(
    "column,value",
    [("aoa", [20]), ("zoa", [80]), ("aod", [39]), ("zod", [94]), ("times", [8])],
)
def test_geometry_limits_and_poles(column, value):
    other = link([1], [[2, 1]], [0], zoa=[0])
    ray = link([4], [[1, 1]], [120], zoa=[0])

    def check():
        return target(frame({(1, 7): ray, (3, 7): other}))

    np.testing.assert_array_equal(check().direction, [[0, 0, 1], [0, 0, 1]])
    if column == "aoa":
        ray["zoa"] = other["zoa"] = [90]
    if column == "times":
        other["delay"] = [value[0] * 1e-9]
    else:
        other[column] = value
    assert check().singletons.tolist() == [1, 4]


@pytest.mark.parametrize(
    "update",
    [
        {"transmitters": [1]},
        {"transmitters": [3, 1]},
        {"transmitters": [1, 3, 3]},
        {"transmitters": [True, 3]},
        {"receiver": True},
        {"receiver": 9},
        {"angle_limit_deg": 181},
        {"delay_limit_s": 0},
        {"angle_limit_deg": np.nan},
        {"component_by_row": {5: 1}},
        {"component_by_row": {5: 1, 11: 1, 12: 1, 22: 2}},
        {"component_by_row": {5: 1, 11: 1, 12: 2, 22: 2, 99: 3}},
        {"component_by_row": {5: -1, 11: 1, 12: 2, 22: 2}},
        {"component_by_row": {5: 1, 11: 2, 12: 2, 22: 1}},
        {"component_by_row": {5: True, 11: 1, 12: 2, 22: 2}},
    ],
)
def test_reject_invalid_ports_evidence_and_limits(update):
    with pytest.raises(ValueError):
        target(two(), **update)


def test_no_partial_reference_plane_and_no_h_input():
    a = link([2], [[1, 1]], [0])
    b = link([3], [[1j, 1]], [0])
    with pytest.raises(ValueError, match="端口"):
        target(frame({(1, 7): a, (3, 8): b}))
    with pytest.raises(ValueError, match="入射场"):
        target(frame({(1, 7): a, (3, 7): b}, "h"))
    with pytest.raises(ValueError, match="类型"):
        target(frame({(1, 7): a, (3, 7): dict(b, channel_type=[2])}))


@pytest.mark.parametrize("f", [[], np.nan, [np.inf], [[1]], [1j], [True]])
def test_malformed_offsets(f):
    with pytest.raises(ValueError):
        target(two()).tx_covariance(f)


def test_field_is_the_only_source_and_row_order_cannot_change_pairing():
    def example(order):
        a = [complex(3, 4), 2j, 0]
        b = [[0, 1], [1j, 2], [0, 0]]
        rows = np.asarray([5, 2, 13])
        return target(
            frame(
                {
                    (1, 7): link(
                        rows[order],
                        np.asarray(b)[order],
                        np.asarray([0, 90, 135])[order],
                        h=np.asarray(a)[order],
                    ),
                    (3, 7): link([6, 9], [[1, 1], [0, 1]], [0, 90]),
                }
            )
        )

    first = example([0, 1, 2])
    again = example([2, 0, 1])
    assert first.singletons.size == 0
    np.testing.assert_array_equal(first.row_ids, [2, 5, 6, 9])
    np.testing.assert_array_equal(first.angular_power, [[1, 4], [0, 1], [1, 1], [0, 1]])
    np.testing.assert_array_equal(first.tx_covariance([0]), again.tx_covariance([0]))
    assert first.physical_identity == again.physical_identity == "unverified"


def test_unequal_height_arrival_keeps_full_spherical_direction():
    data = frame({(2, 4): link([1], [[0, 1]], [90], zoa=[30])})
    one = target(data, transmitters=[2], receiver=4)
    np.testing.assert_allclose(one.direction, [[0, 0.5, np.sqrt(3) / 2]], atol=1e-15)
    np.testing.assert_array_equal(one.tx_covariance([0]), [[[1]]])
    with pytest.raises(ValueError):
        one.tx_covariance([0, True])
    with pytest.raises(ValueError):
        one.tx_covariance([1e308])


def test_explicit_collision_at_one_port_cannot_overwrite_a_ray():
    data = frame(
        {
            (1, 7): link([5, 12], [[1, 1], [1, 1]], [10, 10]),
            (3, 7): link([6], [[1, 1]], [10]),
        }
    )
    with pytest.raises(ValueError, match="同一发射口"):
        target(data, component_by_row={5: 0, 12: 0, 6: 0})
