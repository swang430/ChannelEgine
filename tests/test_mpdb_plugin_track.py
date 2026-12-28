"""逐链路提议，宿主按两种不同参考面独立核对和分配长期轨迹。"""

import json
from hashlib import sha256

import numpy as np
import pytest

from mimo_ota_simulator import mpdb_plugins as sdk
from tests.test_mpdb_conducted import P, make, rays, route
from tests.test_mpdb_pfs_route import collect, moving, plan, ray, sequence


def crossing():
    return route(
        *[
            {P: rays([2, 1], [10, 24], [0, 1], aoa=[0, 30])},
            {P: rays([1, 2], [11, 23], [0, 1], aoa=[30, 0])},
            {P: rays([1, 2], [13, 22], [1, 0], aoa=[30, 0])},
        ]
    )


def test_crossed_delays_keep_previous_host_identity_across_segments_and_blocks():
    from mimo_ota_simulator.mpdb_plugins import track

    packets = []

    def decide(p):
        b = track.track_input(p)
        assert b.header["profile"] == "conducted_dynamic"
        a = b.arrays
        assert not set(a) & {
            "h",
            "incident",
            "probe_direction",
            "phase",
            "score",
            "seed",
        }
        assert a["left_count"].tolist() == [2]
        assert a["local_group"].tolist() == (
            [0, 1, 0, 1] if not packets else [0, 1, 1, 0]
        )
        assert a["previous_track"].tolist() == (
            [3, 4, -1, -1] if not packets else [4, 3, -1, -1]
        )
        assert not a["source_rows"].flags.writeable
        packets.append(p)
        return track.mutual(p)

    frames = crossing()
    timeline = make(frames, track=decide, minimum_rate_hz=33)
    first, second = [s.links[P] for s in timeline.timeline.segments]
    assert [track.track_input(p).arrays["port_keys"][0].tolist() for p in packets] == [
        [7, *P],
        [8, *P],
    ]
    assert first.tracks.tolist() == [3, 4] and second.tracks.tolist() == [4, 3]
    assert timeline.members[0][P].right_rows.tolist() == [6, 5]
    assert first.tracking.proposed_peer.tolist() == [6, 5, 4, 3]
    assert first.tracking.status.tolist() == [track.MATCHED] * 4
    assert first.events["matched_floor"] == 1 and first.events["matched"] == 2
    ordinary = make(frames, minimum_rate_hz=33)

    def samples(model, block):
        return np.concatenate(
            [b.paths[P].coefficients for b in model.timeline.blocks(block)]
        )

    for size in (1, 17, 128):
        np.testing.assert_array_equal(samples(timeline, size), samples(ordinary, 11))
    again = make(frames, track=track.mutual, minimum_rate_hz=33)
    for a, b in zip(timeline.timeline.segments, again.timeline.segments, strict=True):
        assert (
            a.links[P].tracking.decision_sha256 == b.links[P].tracking.decision_sha256
        )
        assert a.links[P].tracking.input_sha256 == b.links[P].tracking.input_sha256
    assert len(packets) == 2


def test_one_side_silence_ambiguity_and_power_are_preserved_for_all_intervals():
    from mimo_ota_simulator.mpdb_plugins import track

    quiet = {P: rays([], [], [])}
    left = {P: rays([1, 2, 2], [1, 40, 40], [0, 1, 1])}
    right = {P: rays([1, 3], [1, 40], [0, 1])}
    frames = route(quiet, quiet, left, right, quiet)
    links = [s.links[P] for s in make(frames, track=track.mutual).timeline.segments]
    assert len(links) == 4 and links[0].tracking.source_rows.size == 0
    assert links[0].events["matched_floor"] is None
    assert links[1].tracking.status.tolist() == [track.BORN] * 3
    middle = links[2]
    assert middle.tracking.status.tolist() == [
        track.MATCHED,
        track.AMBIGUOUS,
        track.AMBIGUOUS,
        track.MATCHED,
        track.AMBIGUOUS,
    ]
    assert middle.events["previous_fraction"] == pytest.approx(1 / 9)
    assert middle.events["matched_floor"] == pytest.approx(0.1)
    assert middle.events["needs_denser_input"]
    assert middle.events["born"] == 1 and middle.events["ended"] == 2
    assert links[-1].tracking.status.tolist() == [track.ENDED] * 2


def test_strategy_can_redirect_a_pair_without_claiming_track_or_rewriting_clusters():
    from mimo_ota_simulator.mpdb_plugins import track

    frames = route({P: rays([1, 3], [5, 8], [0, 1])}, {P: rays([2, 1], [6, 9], [0, 1])})

    def swap(p):
        return track.propose(p, np.array([6, 5, 4, 3], dtype="<i8"), np.full(4, 0.1))

    model = make(frames, track=swap)
    other = make(frames, track=track.mutual)
    assert model.members[0][P].right_rows.tolist() == [6, 5]
    assert other.members[0][P].right_rows.tolist() == [5, 6]
    assert (
        model.members[0][P].right_groups.tolist()
        == other.members[0][P].right_groups[::-1].tolist()
    )
    first = model.timeline.segments[0].links[P]
    alt = other.timeline.segments[0].links[P]
    assert (
        first.events["matched_floor"] == 1
        and first.tracking.confidence.tolist() == [0.1] * 4
    )
    assert first.tracking.decision_sha256 != alt.tracking.decision_sha256
    assert first.tracking.input_sha256 == alt.tracking.input_sha256
    assert not np.allclose(
        first.sample([0.5]).coefficients, alt.sample([0.5]).coefficients
    )


def test_stricter_strategy_changes_actual_matches_and_preserves_low_power_segment():
    from mimo_ota_simulator.mpdb_plugins import track

    frames = crossing()
    baseline = make(frames, track=track.mutual)
    alternate = make(frames, track=track.narrow)
    assert baseline.timeline.segments[0].links[P].events["matched"] == 2
    one, two = [seg.links[P] for seg in alternate.timeline.segments]
    assert one.events["matched"] == 0 and one.events["matched_floor"] == 0
    assert one.events["needs_denser_input"] and len(alternate.timeline.segments) == 2
    assert one.tracking.status.tolist() == [track.ENDED] * 2 + [track.BORN] * 2
    assert two.tracks.tolist() == [5, 6] and two.events["matched"] == 2


def test_pfs_uses_one_component_identity_per_transmitter_and_never_resets_phase():
    from mimo_ota_simulator.mpdb_plugins import track

    requests = []

    def match(p):
        b = track.track_input(p)
        assert b.header["profile"] == "ota_pfs"
        a = b.arrays
        assert a["component"].tolist() == [0, 0]
        assert a["previous_track"].tolist() == [0, -1]
        assert a["power"].tolist() == pytest.approx([5, 5])
        assert not set(a) & {"phase", "probe", "weight", "h", "field"}
        requests.append(a["port_keys"][0].tolist())
        return track.mutual(p)

    frames = moving()
    got = plan(frames, track=match)
    assert got.track_count == 1
    assert requests == [[k, tx, 0] for k in range(2) for tx in range(2)]
    original = plan(frames).realize(1200)
    x = got.realize(1200)
    for size in (1, 17, 128):
        a = collect(x, (0, 0), 0, size)
        b = collect(x, (1, 0), 0, size)
        np.testing.assert_array_equal(a, collect(original, (0, 0), 0))
        np.testing.assert_allclose(b, -1j * a, atol=2e-14)
    for segment in got.timeline.segments:
        for link in segment.links.values():
            assert link.tracks.tolist() == [0]
            assert link.tracking.status.tolist() == [track.MATCHED, track.MATCHED]


def test_one_tx_disagrees_host_marks_conflict_and_recomputes_e_power():
    from mimo_ota_simulator.mpdb_plugins import track

    def inconsistent(p):
        a = track.track_input(p).arrays
        if a["port_keys"][0, 1] == 1:
            return track.propose(p, np.array([-1, -1], dtype="<i8"), np.zeros(2))
        return track.mutual(p)

    got = plan(moving()[:2], track=inconsistent)
    first, second = got.timeline.segments[0].links.values()
    assert got.track_count == 2
    assert first.tracking.status.tolist() == [track.TX_CONFLICT] * 2
    assert first.tracking.proposed_peer.tolist() == [15, 5]
    assert second.tracking.status.tolist() == [track.ENDED, track.BORN]
    for link in (first, second):
        assert link.events["matched_floor"] == 0 and link.events["needs_denser_input"]
        assert (
            link.events["matched"] == 0
            and link.events["born"] == link.events["ended"] == 1
        )
        assert link.tracks.tolist() == [0, 1]


def test_new_tx_joins_surviving_pfs_component_even_when_h_is_zero():
    from mimo_ota_simulator.mpdb_plugins import track

    def e(row):
        return dict(ray(row, field=(0, 1j)), h=0)

    frames = sequence([[[e(1)], []], [[e(2)], [e(3)]], [[], [e(4)]]])
    got = plan(frames, track=track.mutual)
    assert got.track_count == 1
    s, t = got.timeline.segments
    assert s.links[1, 0].tracking.status.tolist() == [track.BORN]
    assert t.links[0, 0].tracking.status.tolist() == [track.ENDED]
    assert t.links[1, 0].tracks.tolist() == [0]
    assert t.links[1, 0].events["matched_floor"] == 1


@pytest.mark.parametrize("profile", ["conducted_dynamic", "ota_pfs"])
def test_walk_stop_walk_keeps_distinct_clock_and_stationary_reordering(profile):
    from mimo_ota_simulator.mpdb_plugins import track

    requests = []

    def watch(p):
        a = track.track_input(p).arrays
        requests.append((a["stationary"][0], a["duration_s"][0]))
        return track.narrow(p)

    opts = dict(
        clock="operator_segment_durations",
        environment="static",
        times_s=[0, 1, 3, 4],
        positions_m=[[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]],
        track=watch,
    )
    if profile == "conducted_dynamic":
        frames = route(
            *[{P: rays(h, [10, 10], [0, 0])} for h in ([1, 2], [1, 2], [2, 1], [2, 1])]
        )
        model = make(frames, **opts)
        port = P
    else:
        frames = sequence(
            [
                [[ray(10 * k + j, field=(field, 0)) for j, field in enumerate(h)]]
                for k, h in enumerate(([1, 2], [1, 2], [2, 1], [2, 1]))
            ]
        )
        model = plan(frames, **opts)
        port = (0, 0)
    assert requests == [(0, 1), (1, 2), (0, 1)]
    t = model.timeline.segments[1].links[port]
    assert t.events["matched"] == 2
    assert t.tracking.proposed_peer.tolist() == (
        [8, 7, 6, 5] if port == P else [21, 20, 11, 10]
    )
    a, b = t.sample([0, 2]).coefficients
    np.testing.assert_array_equal(a, b)


def packet(*, types=None, delays=(10, 20), stationary=False):
    from mimo_ota_simulator.mpdb_plugins import track

    calls = []

    def collect_request(p):
        calls.append(p)
        return track.mutual(p)

    left = {P: rays([1, 3], delays, [0, 1], kinds=types)}
    make(
        route(left, left),
        track=collect_request,
        positions_m=np.zeros((2, 3)) if stationary else None,
    )
    return calls[0]


def forged(p, **changes):
    doc = json.loads(p.control)
    blobs = dict(p.buffers)
    for key, change in changes.items():
        d = doc["arrays"][key]
        a = np.frombuffer(blobs[key], dtype=d["dtype"]).reshape(d["shape"]).copy()
        a[...] = change
        blobs[key] = a.tobytes()
        d["sha256"] = sha256(blobs[key]).hexdigest()
    return sdk.Packet(json.dumps(doc).encode(), blobs)


@pytest.mark.parametrize(
    "key,values",
    [
        ("source_rows", [3, 4, 3, 6]),
        ("left_count", [-1]),
        ("left_count", [5]),
        ("right_frame", [9]),
        ("duration_s", [0]),
        ("stationary", [2]),
        ("local_group", [-1, 2, 0, 0]),
        ("component", [1, 1, 1, 2]),
        ("previous_track", [4, 4, -1, -1]),
        ("previous_track", [3, 4, 5, 6]),
        ("suggested_peer", [6, 6, 3, 4]),
        ("ambiguous", [1, 0, 0, 0]),
        ("channel_type", [-1, 2, 3, 4]),
        ("power", [1, 0, 1, 1]),
        ("delay_s", [-1, 2, 3, 4]),
        ("delay_limit_s", [0]),
        ("angle_limit_deg", [181]),
        ("geometry", 0),
    ],
)
def test_reject_invalid_tracking_input(key, values):
    p = packet()
    with pytest.raises(ValueError):
        sdk.read_request(forged(p, **{key: values}))


@pytest.mark.parametrize(
    "key,values",
    [
        ("source_rows", [4, 3, 5, 6]),
        ("peer_rows", [5, 5, 3, 4]),
        ("peer_rows", [4, 3, 6, 5]),
        ("peer_rows", [5, 6, 4, 3]),
        ("peer_rows", [8, 6, 3, 4]),
        ("peer_rows", [-2, 6, 3, 4]),
        ("status", [2, 1, 1, 1]),
        ("confidence", [0.8, 1, 0.3, 1]),
        ("confidence", [1.2, 1, 1.2, 1]),
        ("confidence", [0, 1, 0, 1]),
    ],
)
def test_forged_tracking_reply_is_rejected_inside_actual_plan(key, values):
    from mimo_ota_simulator.mpdb_plugins import track

    def corrupt(p):
        valid = track.mutual(p)
        reply = forged(valid, **{key: values})
        # 同时查 SDK 和实际规划。后续列回查也会拦截行号调换，不能掩盖接口层漏验。
        with pytest.raises(ValueError):
            sdk.read_response(p, reply)
        return reply

    left = {P: rays([1, 2], [10, 20], [0, 1])}
    with pytest.raises(ValueError):
        make(route(left, left), track=corrupt)


def test_geometry_gate_type_and_stationary_anchors_are_enforced_independently():
    from mimo_ota_simulator.mpdb_plugins import track

    for p in (packet(types=[2, 10]), packet(delays=(1, 200)), packet(stationary=True)):
        with pytest.raises(ValueError):
            track.propose(p, np.array([6, 5, 4, 3], dtype="<i8"), np.ones(4))
    assert sdk.validate_sequence([(p, track.mutual(p))]) == 1
    with pytest.raises(ValueError):
        sdk.buffer_lengths(json.dumps(dict(json.loads(p.control), total=2)).encode())
    with pytest.raises(ValueError):
        make(crossing(), track=lambda p: None)
    with pytest.raises(ValueError):
        make(crossing(), track=False)
    held = track.mutual(packet())
    with pytest.raises(ValueError):
        make(crossing(), track=lambda p: held)
    with pytest.raises(ValueError):
        plan(moving(), track=False)


def test_joint_pfs_tracks_survive_component_reindex_and_preserve_both_polarizations():
    from mimo_ota_simulator.mpdb_plugins import track

    # 中间帧改变两条路径的源行顺序。帧内分量号随之互换，长期号和数字初相不能换。
    data = []
    for k in range(3):
        ports = []
        for tx in range(2):
            ports.append(
                [
                    ray(
                        k * 10 + tx * 2 + j,
                        delay=10 + 50 * path,
                        az=path * 40,
                        field=((1 + path) * (1 + tx), 1j * (1 + tx)),
                        label=1 - path,
                    )
                    for j, path in enumerate([1, 0] if k == 1 else [0, 1])
                ]
            )
        data.append(ports)
    frames = sequence(data)
    seen = []

    def choose(p):
        a = track.track_input(p).arrays
        seen.append(a["previous_track"].tolist())
        return track.mutual(p)

    candidate = plan(frames, track=choose)
    assert seen == [[0, 1, -1, -1]] * 2 + [[1, 0, -1, -1]] * 2
    assert candidate.track_count == 2
    playback = candidate.realize(510)
    for port in ((0, 0), (1, 0)):
        m, n = [span[port] for span in candidate.mappings]
        assert m.right_rows.tolist() == n.left_rows.tolist()
        assert m.tracks.tolist() == n.tracks.tolist() == [0, 1]
        np.testing.assert_array_equal(
            playback.sample(0, port, 0, [1]), playback.sample(1, port, 0, [0])
        )
    np.testing.assert_allclose(
        collect(playback, (1, 0), 0, 1),
        2 * collect(playback, (0, 0), 0, 17),
        atol=1e-14,
    )


def test_host_detects_lost_repeated_or_reset_accepted_rows():
    from dataclasses import replace

    from mimo_ota_simulator.mpdb_plugins import track
    from mimo_ota_simulator.mpdb_tracking import attach_tracking

    model = make(crossing(), track=track.mutual)
    link = model.timeline.segments[1].links[P]
    m = model.members[1][P]
    with pytest.raises(ValueError):
        attach_tracking(
            replace(link, tracks=m.left_rows), link.tracking, m.left_rows, m.right_rows
        )
    for wrong in ([5, 5], [5, -1], [5, 7], [5, 6, 6]):
        with pytest.raises(ValueError):
            attach_tracking(link, link.tracking, np.array(wrong), m.right_rows)
    with pytest.raises(ValueError):
        attach_tracking(link, link.tracking, m.left_rows, m.right_rows[::-1])


def test_no_frame_or_path_is_skipped_when_there_is_no_energy():
    from mimo_ota_simulator.mpdb_plugins import track

    path = plan(sequence([[[], []], [[], []], [[], []]]), track=track.mutual)
    assert path.track_count == 0
    assert len(path.timeline.segments) == 2
    for s in path.timeline.segments:
        assert len(s.links) == 2
        for link in s.links.values():
            assert link.tracking.source_rows.size == 0
            assert link.events["matched_floor"] is None
            assert link.events["needs_denser_input"]


def test_strict_duplicate_matching_cannot_change_status_event_or_claim_success():
    from mimo_ota_simulator.mpdb_plugins import track

    p = packet()
    for peers, scores in [
        ([-1, 6, -1, 4], [1, 1, 1, 1]),
        ([5, -1, 3, -1], [1, 0, 0.9, 0]),
        ([6, 5, 4, 3], [0, -1, -1, 0]),
    ]:
        with pytest.raises(ValueError):
            track.propose(
                p, np.array(peers, dtype="<i8"), np.array(scores, dtype="<f8")
            )
    response = track.propose(p, np.full(4, -1, dtype="<i8"), np.zeros(4))
    with pytest.raises(ValueError):
        sdk.read_response(p, forged(response, status=[track.BORN] * 4))
