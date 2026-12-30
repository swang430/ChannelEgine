"""真实接收端口、入射场与成员依据分别核对。"""

import json

import numpy as np
import pytest

from mimo_ota_simulator.joint_cluster_response import associate_frames


def link(row, labels, delays, *, h=None, aoa=None, **changes):
    n = len(labels)
    a = np.zeros(n) if aoa is None else np.asarray(aoa)
    return dict(
        row_ids=np.arange(row, row + n, dtype=int),
        labels=np.asarray(labels, dtype=int),
        h=np.asarray(h if h is not None else np.ones(n), dtype=complex),
        delay=np.asarray(delays) * 1e-9,
        aoa=a,
        zoa=np.full(n, 90),
        aod=a + 180,
        zod=np.full(n, 90),
        doppler=np.zeros(n),
        **changes,
    )


def track(frames, ports=((0, 0),), **kw):
    from mimo_ota_simulator.mpdb_tracks import track_frames

    return list(
        track_frames(
            frames,
            ports=ports,
            grouping=kw.pop("grouping", "reference_members"),
            delay_limit_s=kw.pop("delay_limit_s", 20e-9),
            angle_limit_deg=kw.pop("angle_limit_deg", 10),
            **kw,
        )
    )


def one(*links):
    return [(i, {(0, 0): v}) for i, v in enumerate(links, 3)]


def test_original_association_shape_is_stable():
    one = {7: {"path_power": 1, "delay_s": 0, "azimuth_deg": 0}}
    assert associate_frames(one, one, delay_limit_s=1, angle_limit_deg=1) == {
        "previous_by_current": {7: 7},
        "unmatched_power_fraction": 0,
    }


def test_both_ends_use_ray_power_and_not_coherent_power_or_rank():
    # 0 号簇相干抵消，消失的是强簇。新生簇沿用旧编号。
    a = link(0, [0, 0, 8], [80, 82, 10], h=[1, -1, 3], aoa=[359, 1, 0])
    b = link(3, [5, 8], [82, 180], h=[2j, 1], aoa=[2, 45])
    c = link(5, [7], [83], h=[-3j])
    first, mid, last = [f.links[0, 0] for f in track(one(a, b, c))]
    assert first.clusters[0]["coefficient"] == 0
    assert first.clusters[0]["delay_s"] == pytest.approx(81e-9, abs=1e-20)
    assert first.clusters[0]["row_ids"] == [0, 1]
    assert first.events is None
    old = first.tracks[0]
    assert mid.tracks[5] == last.tracks[7] == old
    assert mid.tracks[8] not in first.tracks.values()
    e = mid.events
    assert e["continued"] == [old]
    assert e["born"] == [mid.tracks[8]]
    assert e["ended"] == [first.tracks[8]]
    assert e["previous"]["unmatched_power"] == pytest.approx(9)
    assert e["previous"]["unmatched_fraction"] == pytest.approx(9 / 11)
    assert e["current"]["unmatched_fraction"] == pytest.approx(1 / 5)
    assert e["matched_floor"] == pytest.approx(2 / 11)
    assert e["needs_denser_input"] is True
    json.dumps(e, allow_nan=False)


def test_tie_or_competition_starts_new_tracks_and_reports_power_on_each_side():
    a = link(0, [3], [50])
    b = link(1, [3, 4, 9], [49, 51, 180], h=[1, 2, 3])
    c = link(4, [1], [49])
    first, mid, last = [f.links[0, 0] for f in track(one(a, b, c))]
    assert set(first.tracks.values()).isdisjoint(mid.tracks.values())
    assert mid.events["previous"]["ambiguous"] == [3]
    assert mid.events["current"]["ambiguous"] == [3, 4]
    assert mid.events["current"]["ambiguous_fraction"] == pytest.approx(5 / 14)
    assert mid.events["matched_floor"] == 0
    assert last.tracks[1] == mid.tracks[3]
    assert last.events["previous"]["ambiguous"] == [4]
    assert last.events["previous"]["unmatched_power"] == 13


def test_undefined_direction_and_known_empty_port_keep_their_meaning():
    a = link(0, [5, 5], [51, 51], aoa=[0, 180], h=[1, -1])
    b = link(2, [5], [51])
    c = link(3, [], [])
    d = link(3, [5], [51])
    f, g, empty, end = [f.links[0, 0] for f in track(one(a, b, c, d))]
    assert g.events["previous"]["unknown_direction"] == [5]
    assert g.events["previous"]["unmatched_power"] == 2
    assert g.tracks[5] != f.tracks[5]
    assert empty.events["previous"]["unmatched_fraction"] == 1
    assert empty.events["current"]["unmatched_fraction"] is None
    assert empty.events["matched_floor"] is None
    assert empty.events["needs_denser_input"] is True
    assert end.tracks[5] != g.tracks[5]


def test_port_evidence_checks_all_axes_and_keeps_port_specific_phases():
    ref = link(0, [0, 1], [20, 100], aoa=[0, 90])
    other = link(
        2,
        [1, 1, 1, 3, 1],
        [100, 21, 100, 20, 300],
        h=[1j, -2, 1, 2, -2j],
        aoa=[90, 0, 90, 0, 90],
    )
    other["zod"][2] = 5
    frames = [(9, {(1, 0): other, (0, 0): ref})]
    frame = track(frames, [(1, 0), (0, 0)])[0]
    right = frame.links[1, 0]
    assert frame.frame_id == 9
    assert right.clusters[1]["coefficient"] == -1 - 1j
    assert frame.links[0, 0].tracks[1] != right.tracks[1]
    assert right.support["reference_port"] == (0, 0)
    assert right.support["physical_identity"] == "unverified"
    assert right.support["consistent"] == [2]
    assert right.support["conflict"] == [3]
    assert right.support["outside_limits"] == [4, 6]
    assert right.support["missing_reference"] == [5]
    assert (
        track(frames, [(0, 0), (1, 0)], grouping="delay_bins")[0]
        .links[1, 0]
        .support["grouping"]
        == "delay_bins"
    )


def test_port_evidence_tie_and_disagreeing_nearest_axes_are_not_support():
    ref = link(0, [0, 1], [20, 22], aoa=[0, 2])
    other = link(2, [0, 1], [21, 20], aoa=[1, 2])
    frame = track([(7, {(0, 0): ref, (1, 0): other})], [(0, 0), (1, 0)])[0]
    assert frame.links[1, 0].support["ambiguous"] == [2, 3]
    assert frame.links[1, 0].support["consistent"] == []


def test_zero_response_does_not_discard_incident_rays_or_reuse_their_group():
    src = link(
        12,
        [-1, 2, 2],
        [1, 2, 3],
        h=[0, 1, 1],
        incident=np.array([[1j, 0], [0, -1], [1, 1]], complex),
        channel_type=np.array([10, 2, 2]),
    )
    response = track(one(src))[0].links[0, 0]
    assert response.support["unassigned_incident"] == [12]
    assert response.rays["channel_type"].tolist() == [10, 2, 2]
    assert response.rays["incident"][0, 0] == 1j
    assert set(response.clusters) == {2}
    with pytest.raises(ValueError, match="成员"):
        track(one(src), power_basis="incident")
    src["labels"][0] = 0
    inc = track(one(src), power_basis="incident")[0].links[0, 0]
    assert inc.clusters[2]["path_power"] == pytest.approx(3)
    assert inc.clusters[2]["delay_s"] == pytest.approx(8e-9 / 3, abs=1e-20)
    np.testing.assert_array_equal(inc.clusters[2]["coefficient"], [1, 0])
    assert inc.clusters[0]["row_ids"] == [12]
    src["incident"][2, 0] = 5
    assert inc.rays["incident"][2, 0] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"labels": [-1]},
        {"labels": [True]},
        {"labels": [1.1]},
        {"labels": [2**64 - 1]},
        {"aoa": [np.nan]},
        {"zoa": [181]},
        {"zod": [-1]},
        {"h": [np.inf]},
        {"h": [1e-250]},
        {"delay": [-1e-7]},
        {"delay": [1j]},
        {"doppler": [np.nan]},
        {"row_ids": [-1]},
        {"row_ids": [False]},
        {"row_ids": []},
        {"incident": [[1, np.nan]]},
        {"incident": [1j]},
        {"channel_type": [0.1]},
    ],
)
def test_bad_rays_are_rejected(change):
    with pytest.raises(ValueError):
        track(one({**link(0, [0], [1]), **change}))


def test_require_complete_ordered_input_and_unique_source_rows():
    a = link(0, [0], [1])
    b = link(1, [0], [1])
    with pytest.raises(ValueError, match="端口"):
        track(one(a), [(0, 0), (1, 0)])
    with pytest.raises(ValueError, match="行"):
        track(one(a, a))
    with pytest.raises(ValueError, match="行"):
        track([(0, {(0, 0): a, (1, 0): a})], [(0, 0), (1, 0)])
    with pytest.raises(ValueError, match="帧"):
        track([(0, {(0, 0): a}), (2, {(0, 0): b})])
    with pytest.raises(ValueError, match="帧"):
        track([])
    with pytest.raises(ValueError):
        track(one(a), grouping="physical_identity")
    with pytest.raises(ValueError):
        track(one(a), power_basis="incident")
    with pytest.raises(ValueError):
        track(one(a), delay_limit_s=True)
    with pytest.raises(ValueError):
        track(one(a), [(0, 0), (0, 0)])


def test_low_matched_fraction_is_directly_measured_and_boundary_is_inclusive():
    first = link(0, [0, 1], [1, 80], h=[1e-11, 1])
    second = link(2, [0], [1])
    event = track(one(first, second))[1].links[0, 0].events
    assert event["matched_floor"] == pytest.approx(1e-22, abs=1e-34)
    first["h"][:] = [3, 1]
    event = track(one(first, second))[1].links[0, 0].events
    assert event["matched_floor"] == 0.9
    assert not event["needs_denser_input"]


def test_missing_or_empty_reference_cannot_endorse_another_port():
    frames = [(0, {(3, 2): link(0, [], []), (3, 5): link(0, [2], [1])})]
    result = track(frames, [(3, 2), (3, 5)])[0]
    assert result.links[3, 5].support["missing_reference"] == [0]
    assert result.links[3, 5].support["consistent"] == []
    assert result.links[3, 5].support["unassigned_incident"] is None


def test_round_off_at_ninety_percent_must_not_create_a_warning():
    left = link(0, [0, 1], [1, 100], h=[3 + 15j, 1 + 5j])
    right = link(2, [0], [1])
    event = track(one(left, right))[1].links[0, 0].events
    assert not event["needs_denser_input"]
    left["h"][0] *= 1 - 1e-9
    assert track(one(left, right))[1].links[0, 0].events["needs_denser_input"]


@pytest.mark.parametrize(
    "a,b,d,e", [(0, 10, 20, 20), (271, 281, 20, 20), (5, 5, 100, 120)]
)
def test_limits_include_exact_geometry_but_not_a_real_excess(a, b, d, e):
    ref = link(0, [0], [d], aoa=[float(a)])
    other = link(1, [0], [e], aoa=[float(b)])

    def both():
        port = track([(0, {(0, 0): ref, (1, 0): other})], [(0, 0), (1, 0)])[0]
        step = track(one(ref, other))[1].links[0, 0]
        return bool(port.links[1, 0].support["consistent"]), bool(
            step.events["continued"]
        )

    assert both() == (True, True)
    if a == b:
        other["delay"] += 1e-15
    else:
        other["aoa"] += 1e-6
    assert both() == (False, False)


def test_unassigned_sentinels_cannot_agree_even_at_the_same_geometry():
    from mimo_ota_simulator.port_evidence import _compare_active_members

    a = link(0, [-1], [0])
    with pytest.raises(ValueError, match="成员"):
        _compare_active_members(a, a, delay_limit_s=20e-9, angle_limit_deg=10)


@pytest.mark.parametrize("key", ["labels", "row_ids", "channel_type", "delay", "h"])
def test_boolean_inside_numeric_list_is_not_a_ray_value(key):
    a = link(0, [0, 1], [1, 2])
    a[key] = [0, True]
    with pytest.raises(ValueError):
        track(one(a))


@pytest.mark.parametrize("basis", ["h", "incident"])
def test_empty_python_columns_keep_known_empty_link(basis):
    a = {k: [] for k in link(0, [], [])}
    a["incident"] = []
    out = track(one(a), power_basis=basis)[0].links[0, 0]
    assert not out.clusters and out.rays["incident"].shape == (0, 2)


@pytest.mark.parametrize(
    "duration,a,b,limit",
    [
        (False, 0.0, 0.001, 0.001),
        (True, 750.0, 750.01, 0.01),
        (False, 0.0, 179.999, 179.999),
        (False, 0.0, 179.999999, 179.999999),
    ],
)
def test_small_separations_use_roundoff_at_input_precision(duration, a, b, limit):
    def check(excess):
        begin = link(0, [0], [a if duration else 0.0], aoa=[0.0])
        finish = link(
            1,
            [0],
            [b + excess if duration else 0.0],
            aoa=[0.0 if duration else b + excess],
        )
        limits = (
            {"delay_limit_s": limit * 1e-9} if duration else {"angle_limit_deg": limit}
        )
        different = track(
            [(0, {(0, 0): begin, (1, 0): finish})], [(0, 0), (1, 0)], **limits
        )[0]
        follow = track(one(begin, finish), **limits)[1]
        return bool(different.links[1, 0].support["consistent"]), bool(
            follow.links[0, 0].events["continued"]
        )

    assert check(0.0) == (True, True)
    assert check(1e-7) == (False, False)


def test_mixed_label_sentinels_cannot_correlate_across_ports():
    from mimo_ota_simulator.port_evidence import _compare_active_members

    a = link(0, [0, 1], [1, 20], aoa=[0, 80])
    b = link(2, [0, 1], [1, 20], aoa=[0, 80])
    b["labels"] = [0, True]
    with pytest.raises(ValueError, match="成员"):
        _compare_active_members(a, b, delay_limit_s=20e-9, angle_limit_deg=10)


def test_near_antipodal_members_do_not_depend_on_source_row_order():
    for angles in ([180.0, 179.999999], [179.999999, 180.0]):
        ref = link(0, [0, 0], [0, 0], aoa=angles)
        other = link(2, [0], [0], aoa=[0.0])
        result = track(
            [(0, {(0, 0): ref, (1, 0): other})],
            [(0, 0), (1, 0)],
            angle_limit_deg=179.999999,
        )
        assert result[0].links[1, 0].support["consistent"] == [2]


@pytest.mark.parametrize("angle,expected", [(10.0, True), (10.0000001, False)])
def test_float32_limit_does_not_reduce_comparison_precision(angle, expected):
    ref = link(0, [0], [0], aoa=[0.0])
    other = link(1, [0], [0], aoa=[angle])
    pair = track(
        [(0, {(0, 0): ref, (1, 0): other})],
        [(0, 0), (1, 0)],
        angle_limit_deg=np.float32(10),
    )
    step = track(one(ref, other), angle_limit_deg=np.float32(10))
    assert bool(pair[0].links[1, 0].support["consistent"]) == expected
    assert bool(step[1].links[0, 0].events["continued"]) == expected


@pytest.mark.parametrize("b,d", [(4e-13, 1e-6), (0, 1.0000000000000002e-6)])
def test_unresolvably_small_gate_does_not_accept_distinct_measurements_or_overflow(
    b, d
):
    def ray(bearing, delay):
        return {0: {"azimuth_deg": bearing, "delay_s": delay, "path_power": 1}}

    outcome = associate_frames(
        ray(0, 1e-6), ray(b, d), delay_limit_s=1e-210, angle_limit_deg=1e-210
    )
    assert not outcome["previous_by_current"]


@pytest.mark.parametrize("basis", ["h", "incident"])
@pytest.mark.parametrize(
    "grouping", ["reference_members", "supplied_members", "delay_bins"]
)
def test_skip_unused_port_diagnostics_keeps_model_and_evidence(
    monkeypatch, basis, grouping
):
    from mimo_ota_simulator import port_evidence

    def sample(first, offset):
        return link(
            first,
            [0, 1],
            [21, 100 + offset],
            h=[1j, -2],
            incident=np.array([[1j, 0], [-2, 1]], complex),
            aoa=[0, 90],
        )

    ports = [(0, 0), (1, 0)]
    frames = [
        (k, {ports[0]: sample(4 * k, k), ports[1]: sample(4 * k + 2, k)})
        for k in range(2)
    ]
    options = {"grouping": grouping, "power_basis": basis}
    full = track(frames, ports, **options)
    assert full[0].links[1, 0].support["consistent"] == [2, 3]

    with monkeypatch.context() as patch:

        def unexpected(*args, **kwargs):
            pytest.fail("仅用于规划时不应执行跨口最近邻诊断")

        patch.setattr(port_evidence, "_compare", unexpected)
        slim = track(frames, ports, port_diagnostics=False, **options)

    for k, (a, b) in enumerate(zip(full, slim, strict=True)):
        assert a.frame_id == b.frame_id == k
        for p in ports:
            x, y = a.links[p], b.links[p]
            np.testing.assert_equal(x.rays, y.rays)
            np.testing.assert_equal(x.clusters, y.clusters)
            np.testing.assert_equal(x.events, y.events)
            assert x.tracks == y.tracks
            assert y.support["physical_identity"] == "unverified"
            if p == ports[0]:
                assert x.support == y.support
            else:
                assert y.support["port_comparison"] == "not_requested"
                assert not (
                    {
                        "missing_reference",
                        "outside_limits",
                        "ambiguous",
                        "consistent",
                        "conflict",
                    }
                    & y.support.keys()
                )
    again = track(frames, ports, port_diagnostics=True, **options)
    assert again[1].links[1, 0].support == full[1].links[1, 0].support


@pytest.mark.parametrize("bad", [None, 0, 1, "false", np.bool_(False)])
def test_port_diagnostics_requires_explicit_boolean(bad):
    with pytest.raises(ValueError, match="跨端口"):
        track(one(link(0, [0], [10])), port_diagnostics=bad)


def test_omitted_diagnostics_keep_geometry_and_row_validation():
    p, q = (0, 0), (1, 0)
    for key, value, reason in [
        ("labels", [-1], "成员"),
        ("row_ids", [0], "重复"),
        ("zoa", [189], "天顶角"),
        ("delay", [np.nan], "非有限"),
    ]:
        other = link(1, [0], [1])
        other[key] = np.asarray(value)
        with pytest.raises(ValueError, match=reason):
            track(
                [(0, {p: link(0, [0], [1]), q: other})], (p, q), port_diagnostics=False
            )


@pytest.mark.parametrize("affected", [0, 2])
@pytest.mark.parametrize(
    "key,broken,message",
    [("labels", [-1, 0], "成员"), ("delay", [1e-9, np.nan], "有限")],
)
def test_model_rechecks_selected_rays_before_omitting_diagnostics(
    monkeypatch, affected, key, broken, message
):
    from mimo_ota_simulator import mpdb_tracks

    # 在原件通过校验后，模拟筛选出的参考口或待核口列损坏。
    original = mpdb_tracks._clusters

    def corrupt(*args):
        groups, selected = original(*args)
        if selected["row_ids"][0] == affected:
            selected[key] = np.asarray(broken)
        return groups, selected

    monkeypatch.setattr(mpdb_tracks, "_clusters", corrupt)
    pair = {(i, 0): link(2 * i, [0, 1], [10, 21]) for i in range(2)}
    with pytest.raises(ValueError, match=message):
        track([(4, pair)], list(pair), port_diagnostics=False)
