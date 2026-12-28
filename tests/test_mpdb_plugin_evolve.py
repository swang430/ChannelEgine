"""演进只接受有解析上界、端点可核对且状态与时钟逐块衔接的原始逐径结果。"""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from mimo_ota_simulator import mpdb_plugins as sdk
from mimo_ota_simulator.mpdb_plugins.contracts import EMPTY_STATE
from tests.test_mpdb_conducted import P, make, rays, route
from tests.test_mpdb_pfs_route import collect, moving, plan, ray, sequence


def wave(*, fd=(3.0, -4.0), **kw):
    frames = route(
        *[
            {P: rays(h, ns, [2, 7], fd=fd)}
            for h, ns in [
                ([1, 2j], [8, 60]),
                ([1j, 0.5], [20, 50]),
                ([-1, -0.25j], [12, 58]),
            ]
        ]
    )
    return make(frames, times_s=[0.0, 0.75, 2.0], **kw).timeline


def blocks(clock, size):
    seq = list(clock.blocks(size))
    assert sum(len(b.times_s) for b in seq) == clock.rows
    return [
        np.concatenate([getattr(b.paths[P], field) for b in seq])
        for field in ("coefficients", "delay_s", "doppler_hz", "envelope")
    ]


@pytest.mark.parametrize("kind", ["original", "smooth"])
def test_bounded_evolution_matches_direct_endpoints_and_chunked_dense_time(kind):
    from mimo_ota_simulator.mpdb_plugins import evolve

    policy = getattr(evolve, kind)
    params = dict(minimum_rate_hz=38)
    native = wave(**params)
    a = wave(evolve=policy, evolve_block_rows=17, **params)
    b = wave(evolve=policy, evolve_block_rows=1, **params)
    assert a.rows == b.rows and a.peak_band_hz == b.peak_band_hz
    assert a.evolution_clock_sha256 == b.evolution_clock_sha256
    assert a.evolution_clock_sha256 != a.dense().evolution_clock_sha256
    expected = blocks(a, 128)
    for x, y, z, d in zip(
        expected, blocks(a, 1), blocks(b, 9), blocks(a.dense(), 33), strict=True
    ):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, z)
        np.testing.assert_array_equal(x, d[::2])
    for k, seg in enumerate(a.segments):
        link = seg.links[P]
        opposite = b.segments[k].links[P]
        law = link.evolution
        assert law.input_sha256 == opposite.evolution.input_sha256
        assert law.decision_sha256 == opposite.evolution.decision_sha256
        assert law.blend.shape == (2, 3) and not law.blend.flags.writeable
        assert np.all(law.blend == int(kind == "smooth"))
        duration = link.duration_s
        anchors = link.sample([0, duration])
        np.testing.assert_array_equal(
            anchors.coefficients, [link.start.coefficients, link.stop.coefficients]
        )
        np.testing.assert_array_equal(
            anchors.delay_s, [link.start.delay_s, link.stop.delay_s]
        )
        assert (
            law.peak_band_hz == seg.peak_band_hz
            and law.peak_doppler_hz == seg.peak_doppler_hz
        )
        assert seg.peak_band_hz >= seg.peak_doppler_hz
        assert a.rate_hz >= 4 * seg.peak_band_hz
        t = np.linspace(0, duration, 301)
        y = link.sample(t)
        assert y.doppler_hz.min() < 0 < y.doppler_hz.max()
        assert np.max(abs(y.doppler_hz)) <= seg.peak_doppler_hz + 1e-12
        angle_delta = np.angle(y.coefficients[1:] * y.coefficients[:-1].conj()) / (
            2 * np.pi * np.diff(t)[:, None, None]
        )
        np.testing.assert_allclose(
            angle_delta, 0.5 * (y.doppler_hz[1:] + y.doppler_hz[:-1]), atol=1e-4, rtol=0
        )
        for sign in (-1, 1):
            f = (
                angle_delta[:, :, 0]
                + sign
                * 0.5
                * a.bandwidth_hz
                * np.diff(y.delay_s, axis=0)
                / np.diff(t)[:, None]
            )
            assert abs(f).max() < seg.peak_band_hz + 1e-10
    x, y = [s.links[P] for s in a.segments]
    np.testing.assert_allclose(
        x.sample([x.duration_s - 1e-11]).coefficients,
        y.sample([1e-11]).coefficients,
        rtol=1e-8,
        atol=0,
    )
    if kind == "original":
        for actual, fixed in zip(expected, blocks(native, 9), strict=True):
            np.testing.assert_array_equal(actual, fixed)
    else:
        assert a.peak_band_hz > native.peak_band_hz
        assert not np.allclose(expected[0], blocks(native, 9)[0])


def test_smooth_bound_increases_rows_and_unlocks_no_unverified_frequency():
    from mimo_ota_simulator.mpdb_plugins import evolve

    # 1/4 周相位残差。时延变化 12 ns 时，100 MHz 带内边缘还有 0.6 周的变化。
    f = route({P: rays([1], [8], [0], fd=10)}, {P: rays([1j], [20], [0], fd=10)})
    a, b = [
        make(f, evolve=policy).timeline for policy in (evolve.original, evolve.smooth)
    ]
    assert a.peak_doppler_hz == pytest.approx(10.375)
    assert a.peak_band_hz == pytest.approx(10.975)
    assert b.peak_doppler_hz == pytest.approx(10 + 1.875 / 4)
    assert b.peak_band_hz == pytest.approx(10 + 1.875 / 4 + 0.90)
    assert b.rows > a.rows and b.rate_hz >= b.peak_band_hz * 4
    assert (
        b.segments[0].links[P].evolution.decision_sha256
        != a.segments[0].links[P].evolution.decision_sha256
    )


def test_different_blends_per_ray_change_the_field_without_altering_source():
    from mimo_ota_simulator.mpdb_plugins import evolve

    def choose(p):
        a = evolve.evolve_input(p).arrays
        assert a["edge_re"].shape == (2, 2, 1) and "phase" not in a and "probe" not in a
        return evolve.respond(p, np.array([[0.0, 0.0, 0.0], [0.25, 0.5, 1.0]]))

    a = wave(evolve=choose).segments[0].links[P]
    n = wave().segments[0].links[P]
    t = [0.1875]
    x, y = a.sample(t), n.sample(t)
    np.testing.assert_array_equal(x.coefficients[:, 0], y.coefficients[:, 0])
    assert abs(x.coefficients[0, 1, 0] - y.coefficients[0, 1, 0]) > 1e-4
    assert (
        x.delay_s[0, 1] != y.delay_s[0, 1]
        and x.doppler_hz[0, 1, 0] != y.doppler_hz[0, 1, 0]
    )
    np.testing.assert_array_equal(n.start.coefficients, a.start.coefficients)


def test_pfs_only_evolves_incident_polarizations_preserving_digital_phase_per_track():
    from mimo_ota_simulator.mpdb_plugins import evolve, track

    seen = []

    def decide(p):
        b = evolve.evolve_input(p)
        assert b.header["profile"] == "ota_pfs"
        assert b.arrays["edge_re"].shape[2] == 2
        assert not set(b.arrays) & {
            "probe",
            "power_share",
            "phase_rad",
            "seed",
            "compensation",
            "carrier_hz",
        }
        seen.append(len(b.arrays["elapsed_s"]))
        return evolve.original(p)

    native = plan(moving()).realize(1200)
    x = plan(moving(), track=track.mutual, evolve=decide, evolve_block_rows=17).realize(
        1200
    )
    np.testing.assert_array_equal(native.phase_rad, x.phase_rad)
    for size in [1, 17, 128]:
        a = collect(x, (0, 0), 0, size)
        b = collect(x, (1, 0), 0, size)
        np.testing.assert_array_equal(a, collect(native, (0, 0), 0, 9))
        np.testing.assert_allclose(b, -1j * a, atol=1e-14)
        np.testing.assert_allclose(a[:, 1], 2j * a[:, 0], atol=1e-14)
    assert seen.count(0) == 4 and min(seen) == 0 and max(seen) == 17


def test_silent_links_birth_death_zero_polarization_and_stationary():
    from mimo_ota_simulator.mpdb_plugins import evolve

    frames = sequence([[[]], [[]], [[dict(ray(2, field=(1j, 0)), h=0)]], [[]]])
    m = plan(frames, evolve=evolve.smooth)
    quiet, birth, end = [s.links[0, 0] for s in m.timeline.segments]
    assert quiet.sample([0.0, 0.8]).coefficients.shape == (2, 0, 2)
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    x, y = birth.sample(t), end.sample(t)
    assert not x.coefficients[..., 1].any() and not y.coefficients[..., 1].any()
    np.testing.assert_allclose(x.envelope**2 + y.envelope**2, 1, atol=1e-14)
    np.testing.assert_array_equal(x.coefficients[-1], y.coefficients[0])
    assert not x.coefficients[0].any() and not y.coefficients[-1].any()
    r = {P: rays([2j], [3], [0], fd=-99)}
    held = make(
        route(r, r),
        clock="operator_segment_durations",
        positions_m=np.zeros((2, 3)),
        evolve=evolve.smooth,
    ).timeline
    assert held.peak_band_hz == 0 and held.peak_doppler_hz == 0
    np.testing.assert_allclose(blocks(held, 1)[0], 2j, atol=1e-14)


def test_every_chunk_has_a_continuous_request_identity_clock_and_end_cursor():
    from mimo_ota_simulator.mpdb_plugins import evolve

    records = []

    def observe(p):
        result = evolve.smooth(p)
        records.append((p, result))
        return result

    a = wave(evolve=observe, evolve_block_rows=17, minimum_rate_hz=73)
    records.clear()
    blocks(a, 128)
    for seg, first, stop in a.row_ranges():
        s = a.segments[seg]
        group = [
            (p, r)
            for p, r in records
            if sdk.read_request(p).arrays["port_keys"][0, 0] == s.left_frame
        ]
        assert len(group) > 2 and sdk.validate_sequence(group) == stop - first
        elapsed = []
        state = EMPTY_STATE
        for p, r in group:
            b = sdk.read_request(p)
            res = sdk.read_response(p, r)
            assert b.header["state_in_sha256"] == state
            state = res.header["state_out_sha256"]
            assert state != EMPTY_STATE
            elapsed.extend(b.arrays["elapsed_s"])
        np.testing.assert_array_equal(
            elapsed, np.arange(first, stop) / a.rate_hz - s.start_s
        )
        for wrong in (
            group[:-1],
            group[::-1],
            group[:1] + group,
            group[1:],
            group + [group[-1]],
        ):
            with pytest.raises(ValueError):
                sdk.validate_sequence(wrong)
        with pytest.raises(ValueError):
            sdk.read_response(group[1][0], group[0][1])
        with pytest.raises(ValueError):
            sdk.read_request(header(group[1][0], state_in_sha256=EMPTY_STATE))


def header(packet, **update):
    return sdk.Packet(
        json.dumps(dict(json.loads(packet.control), **update)).encode(), packet.buffers
    )


def forged(packet, name, edit):
    meta = json.loads(packet.control)
    buffers = dict(packet.buffers)
    d = meta["arrays"][name]
    arr = np.frombuffer(buffers[name], dtype=d["dtype"]).reshape(d["shape"]).copy()
    edit(arr)
    buffers[name] = arr.tobytes()
    d["sha256"] = sha256(buffers[name]).hexdigest()
    return sdk.Packet(json.dumps(meta).encode(), buffers)


@pytest.mark.parametrize(
    "name,change",
    [
        ("bound_hz", lambda x: x.__setitem__(0, 0.0)),
        ("bound_hz", lambda x: x.__setitem__(1, 1.0)),
        ("bound_hz", lambda x: x.__setitem__(1, 1e130)),
        ("bound_hz", lambda x: x.fill(np.inf)),
        ("blend", lambda x: x.fill(1.01)),
        ("blend", lambda x: x.fill(-0.01)),
        ("track_ids", lambda x: x.__setitem__(1, x[0])),
    ],
)
def test_planning_rejects_misleading_bounds_and_invalid_proof(name, change):
    from mimo_ota_simulator.mpdb_plugins import evolve

    def fake(p):
        assert not len(evolve.evolve_input(p).arrays["elapsed_s"])
        return forged(evolve.smooth(p), name, change)

    with pytest.raises(ValueError):
        wave(evolve=fake)


@pytest.mark.parametrize(
    "name,change",
    [
        ("elapsed_s", lambda x: x.sort() or x.__setitem__(1, x[0])),
        ("elapsed_s", lambda x: x.__setitem__(slice(None), x[::-1].copy())),
        ("elapsed_s", lambda x: x.__setitem__(1, x[1] + 1e-10)),
        ("delay_s", lambda x: x.__setitem__((1, 1), 0.0)),
        ("envelope", lambda x: x.__setitem__((1, 0), 0.2)),
        ("doppler_hz", lambda x: x.__setitem__((1, 0, 0), -1.0)),
        ("re", lambda x: x.__setitem__((1, 0, 0), x[1, 0, 0] + 0.03)),
        ("im", lambda x: x.__setitem__((0, 0, 0), 1.0)),
        ("blend", lambda x: x.fill(0.7)),
        ("track_ids", lambda x: x.__setitem__(0, 10)),
    ],
)
def test_interval_and_endpoint_falsification_stops_before_sampling(name, change):
    from mimo_ota_simulator.mpdb_plugins import evolve

    def fake(p):
        a = evolve.evolve_input(p).arrays
        output = evolve.original(p)
        return forged(output, name, change) if len(a["elapsed_s"]) else output

    with pytest.raises(ValueError):
        wave(evolve=fake)


@pytest.mark.parametrize(
    "fault",
    ["block_phase", "double_carrier", "state", "late_clock", "repeat", "no_reply"],
)
def test_unseen_chunks_cannot_reset_phase_repeat_carrier_or_move_time(fault):
    from mimo_ota_simulator.mpdb_plugins import evolve

    live = []

    def alter(p):
        out = evolve.original(p)
        if not live:
            return out
        a = evolve.evolve_input(p)
        if not a.header["sequence"]:
            live.append(out)
            return out
        if fault == "state":
            return header(out, state_out_sha256=EMPTY_STATE)
        if fault == "repeat":
            return live[1]
        if fault == "no_reply":
            return None
        if fault == "late_clock":
            return forged(out, "elapsed_s", lambda x: x.__iadd__(1e-12))
        data = sdk.read_response(p, out).arrays
        field = data["re"] + 1j * data["im"]
        # 既可能在块首重置初相，也可能把端点已经包含的载波相位重复计算。
        rotation = (
            -np.angle(field[:1])
            if fault == "block_phase"
            else -2 * np.pi * 2.55e9 * data["delay_s"][..., None]
        )
        z = field * np.exp(1j * rotation)
        out = forged(out, "re", lambda x: x.__setitem__(Ellipsis, z.real))
        return forged(out, "im", lambda x: x.__setitem__(Ellipsis, z.imag))

    clock = wave(evolve=alter, evolve_block_rows=3)
    live.append(True)
    with pytest.raises(ValueError):
        blocks(clock, 13)


def test_frozen_grid_and_endpoint_identity_checked_again_during_use():
    from mimo_ota_simulator.mpdb_plugins import evolve

    a = wave(evolve=evolve.original)
    for wrong in (
        replace(a, rate_hz=a.rate_hz + 1),
        replace(a, rows=a.rows - 1),
        replace(a, bandwidth_hz=2e8),
        replace(a, segments=a.segments[:-1]),
    ):
        with pytest.raises(ValueError):
            list(wrong.blocks(17))
        with pytest.raises(ValueError):
            wrong.dense()
    l = a.segments[0].links[P]
    for wrong in (
        replace(l, tracks=l.tracks[::-1]),
        replace(l, stop=replace(l.stop, coefficients=l.stop.coefficients * 1j)),
        replace(l, duration_s=1.0),
    ):
        with pytest.raises(ValueError):
            wrong.sample([0.0])
    for times in ([0.3, 0.2], [0.2, 0.2], [0.0, 1.0], [-1.0], [], [True]):
        with pytest.raises(ValueError):
            l.sample(times)
    for block in (0, 1.5, True, 65537):
        with pytest.raises(ValueError):
            wave(evolve=evolve.original, evolve_block_rows=block)
    with pytest.raises(ValueError):
        wave(evolve=False)
    with pytest.raises(ValueError):
        wave(evolve_block_rows=8)


def test_evolve_header_shapes_and_invalid_payloads_checked_before_decode():
    from mimo_ota_simulator.mpdb_plugins import evolve

    calls = []

    def see(p):
        calls.append(p)
        return evolve.original(p)

    wave(evolve=see)
    p = calls[1]
    for name, edit in [
        ("duration_s", lambda x: x.fill(0.0)),
        ("bandwidth_hz", lambda x: x.fill(-1.0)),
        ("elapsed_s", lambda x: x.fill(0.0)),
        ("elapsed_s", lambda x: x.__setitem__(0, -0.1)),
        ("elapsed_s", lambda x: x.__setitem__(-1, 3.0)),
        ("present", lambda x: x.fill(0)),
        ("edge_delay_s", lambda x: x.fill(-1.0)),
        ("track_ids", lambda x: x.fill(1)),
        ("residual_rad", lambda x: x.fill(10.0)),
    ]:
        with pytest.raises(ValueError):
            sdk.read_request(forged(p, name, edit))
    with pytest.raises(ValueError):
        sdk.buffer_lengths(header(p, profile="ota_pfs").control)
    with pytest.raises(ValueError):
        sdk.buffer_lengths(header(p, total=6, stop=6).control)
    with pytest.raises(ValueError):
        sdk.read_request(header(calls[0], total=2))
    with pytest.raises(ValueError):
        sdk.read_request(forged(calls[0], "blend", lambda x: x.fill(0.1)))


def test_pfs_tap_contract_separates_profile_and_binds_prior_tx_pairing():
    from mimo_ota_simulator.mpdb_plugins.taps import decide_taps
    from mimo_ota_simulator.mpdb_slots import weighted

    seen = []

    def capture(p):
        seen.append((p, weighted(p)))
        return seen[-1][1]

    records = [((2, 3, 0), 2, {1: (1.0, 1e-8), 11: (0.01, 5e-8)}, {7: (1.0, 2e-8)})]
    h = decide_taps(records, capture, 1)
    e = decide_taps(records, capture, 1, profile="ota_pfs")
    assert e == h
    a, b = [sdk.read_request(r[0]).header for r in seen]
    assert a["profile"] == "conducted_dynamic" and b["profile"] == "ota_pfs"
    assert a["input_sha256"] != b["input_sha256"]
    with pytest.raises(ValueError):
        sdk.read_response(seen[1][0], seen[0][1])
    with pytest.raises(ValueError):
        decide_taps(records, capture, 1, profile="other")
    with pytest.raises(ValueError, match="^端口预算"):
        decide_taps([((2, 3, 0), 25, {}, {})], capture, 1, profile="ota_pfs")


@pytest.mark.parametrize("fault", ["omit", "repeat", "short_tail", "wrong_boundary"])
def test_writer_cannot_lose_a_segment_or_tail_even_with_valid_replies(
    monkeypatch, fault
):
    from mimo_ota_simulator.mpdb_clock import Timeline
    from mimo_ota_simulator.mpdb_plugins import evolve

    model = wave(evolve=evolve.original)
    spans = list(model.row_ranges())
    a, b = spans
    bad = {
        "omit": [a],
        "repeat": [a, a, b],
        "short_tail": [a, (1, b[1], b[2] - 1)],
        "wrong_boundary": [(0, 0, a[2] + 1), (1, b[1] + 1, b[2])],
    }[fault]
    monkeypatch.setattr(Timeline, "row_ranges", lambda self: iter(bad))
    with pytest.raises(ValueError):
        blocks(model, 17)


def test_plan_rejects_joined_tracks_with_inconsistent_anchor_on_adjacent_segments(
    monkeypatch,
):
    from mimo_ota_simulator import mpdb_conducted as cond
    from mimo_ota_simulator.mpdb_plugins import evolve

    original = cond._connect

    def reset(*args, **kw):
        link, members = original(*args, **kw)
        if kw["frame"] == 8:
            # 一整段统一转相后本段内相位积分仍正确，只有跨段原始锚点能查出。
            link = replace(
                link,
                start=replace(link.start, coefficients=link.start.coefficients * 1j),
                stop=replace(link.stop, coefficients=link.stop.coefficients * 1j),
            )
        return link, members

    monkeypatch.setattr(cond, "_connect", reset)
    with pytest.raises(ValueError, match="交界"):
        wave(evolve=evolve.original)


def test_wrong_residual_cannot_hide_behind_endpoint_assignment(monkeypatch):
    from mimo_ota_simulator import mpdb_conducted as cond
    from mimo_ota_simulator.mpdb_plugins import evolve

    original = cond._connect

    def wrong(*args, **kw):
        link, members = original(*args, **kw)
        return replace(link, residual_rad=np.zeros_like(link.residual_rad)), members

    monkeypatch.setattr(cond, "_connect", wrong)
    with pytest.raises(ValueError, match="极限"):
        wave(evolve=evolve.original)


def test_cross_block_inputs_rechecked_even_when_reply_matches_each_local_request():
    from mimo_ota_simulator.mpdb_plugins import evolve

    calls = []

    def see(p):
        out = evolve.original(p)
        calls.append((p, out))
        return out

    model = wave(evolve=see, minimum_rate_hz=80, evolve_block_rows=3)
    calls.clear()
    blocks(model, 17)
    first = [
        pair
        for pair in calls
        if sdk.read_request(pair[0]).arrays["port_keys"][0, 0] == 7
    ]
    assert sdk.validate_sequence(first) == 60
    original = first[1][0]
    for name, edit in [
        ("elapsed_s", lambda a: a.__isub__(3 / 80)),
        ("track_ids", lambda a: a.__iadd__(100)),
        ("port_keys", lambda a: a.__iadd__(1)),
    ]:
        replacement = forged(original, name, edit)
        # 单独看时刻仍合法递增。放回整段后必须检查跨块时间和端口。
        ack = evolve.original(replacement)
        sdk.read_response(replacement, ack)
        with pytest.raises(ValueError):
            sdk.validate_sequence([first[0], (replacement, ack), *first[2:]])


def test_oversize_output_preflight_does_not_accept_an_unrenderable_chunk():
    from mimo_ota_simulator.mpdb_plugins import evolve
    from mimo_ota_simulator.mpdb_plugins.evolve_checks import render_limit

    calls = []

    def watch(p):
        calls.append(p)
        return evolve.original(p)

    wave(evolve=watch)
    dims = sdk.fields("evolve/1")
    p = calls[1]

    def sized(paths, rows):
        doc = json.loads(p.control)
        doc.update(stop=rows, total=rows)
        for name, descriptor in doc["arrays"].items():
            axes = dims[name][2]
            if axes[0] in ("paths", "samples"):
                descriptor["shape"][0] = paths if axes[0] == "paths" else rows
                descriptor["nbytes"] = 8 * int(np.prod(descriptor["shape"]))
        return json.dumps(doc).encode()

    width = 8192
    cap = render_limit(width, 1)
    assert 0 < cap < 128
    assert sdk.buffer_lengths(sized(width, cap))["elapsed_s"] == cap * 8
    with pytest.raises(ValueError):
        sdk.buffer_lengths(sized(width, cap + 1))


@pytest.mark.parametrize("drift", ["re", "delay_s", "doppler_hz", "envelope"])
def test_accepted_roundoff_cannot_change_vacancies_weak_rays_or_tied_slots(drift):
    from mimo_ota_simulator.mpdb_plugins import evolve
    from mimo_ota_simulator.mpdb_slots import build_schedule

    def rounded(p):
        b = evolve.evolve_input(p)
        out = evolve.original(p)
        if b.header["sequence"] == 0 or b.arrays["elapsed_s"][0] == 1.0:
            return out

        def perturb(x):
            if drift == "delay_s":
                x[0, 0] = np.nextafter(x[0, 0], np.inf)
            elif drift == "envelope":
                x[0, 0] *= 1.0 - 1e-12
            else:
                x[0, 0, 0] *= 1.0 + 1e-12

        return forged(out, drift, perturb)

    if drift == "delay_s":
        a = {P: rays([1, 2j], [10, 10], [4, 5], aoa=[0, 30])}
    else:
        a = {
            P: rays(
                [1, -1, 1e-15], [8, 12, 18], [4, 4, 4], fd=int(drift == "doppler_hz")
            )
        }

    def run(count):
        m = make(
            route(a, a), minimum_rate_hz=8, evolve=rounded, evolve_block_rows=count
        )
        (b,) = build_schedule(m, 2).blocks(8)
        v = b.source.paths[P]
        return (
            m.timeline.evolution_clock_sha256,
            b.taps[P].coefficients,
            b.taps[P].delay_s,
            v.envelope,
            v.doppler_hz,
            v.coefficients,
        )

    expected = run(8)
    actual = run(1)
    assert expected[0] == actual[0]
    for a, b in zip(expected[1:], actual[1:], strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "key",
    [
        "residual_rad",
        "tracks",
        "coefficients",
        "delay_s",
        "doppler_hz",
        "present",
        "blend",
        "future",
    ],
)
def test_stream_identity_cannot_be_replaced_between_yields(key):
    from mimo_ota_simulator.mpdb_plugins import evolve

    a = {P: rays([1], [10], [4])}
    model = make(route(a, a, a), evolve=evolve.smooth).timeline
    iterator = model.blocks(1)
    first = next(iterator)
    assert first.paths[P].coefficients[0, 0, 0] == 1
    link = model.segments[0].links[P]
    if key == "future":
        b = {P: rays([1], [10], [4], fd=4)}
        other = make(route(b, b, b), evolve=evolve.smooth).timeline
        with pytest.raises(TypeError):
            model.segments[1].links[P] = other.segments[1].links[P]
    else:
        origin = (
            link
            if key in ("tracks", "residual_rad")
            else link.evolution
            if key == "blend"
            else link.stop
        )
        values = getattr(origin, key)
        with pytest.raises(ValueError):
            values[:] = np.pi
        with pytest.raises(ValueError):
            values.setflags(write=True)
    for block in iterator:
        assert np.max(abs(block.paths[P].doppler_hz)) == model.peak_band_hz == 0.0
        np.testing.assert_allclose(block.paths[P].coefficients, 1, atol=1e-14)


def test_grid_uses_numerical_frame_and_port_identity_across_integer_types():
    from mimo_ota_simulator.mpdb_plugins import evolve

    observed = []
    for cls in (int, np.int64, np.uint32):
        port = tuple(map(cls, P))
        a = {port: rays([1j], [5], [2])}
        frames = route(a, a)
        for frame in frames:
            frame.frame_id = cls(frame.frame_id)
        tl = make(frames, evolve=evolve.original).timeline
        observed.append(
            (
                tl.evolution_clock_sha256,
                tl.segments[0].links[P].evolution.decision_sha256,
            )
        )
    assert len(set(observed)) == 1


@pytest.mark.parametrize(
    "target", ["tracks", "phase", "mapping", "shares", "member", "port"]
)
def test_playback_cannot_change_anchors_or_random_state_via_shared_mapping(target):
    from mimo_ota_simulator.mpdb_plugins import evolve

    if target in ("member", "port"):
        m = {P: rays([1, 1j], [8, 65], [3, 7])}
        model = make(route(m, m), evolve=evolve.original)
        if target == "port":
            with pytest.raises(TypeError):
                model.members[0][P] = model.members[0][P]
        else:
            with pytest.raises(ValueError):
                model.members[0][P].left_groups[:] = 7
        return
    frames = sequence(
        [[[ray(2 * i), ray(2 * i + 1, delay=132, az=5)]] for i in range(2)]
    )
    playback = plan(frames, minimum_rate_hz=8, evolve=evolve.smooth).realize(1200)
    p = (0, 0)
    baseline = collect(playback, p, 0, 8)
    blocks = playback.blocks(1)
    first = next(blocks)
    if target == "mapping":
        with pytest.raises(TypeError):
            first.mappings[p] = first.mappings[p]
    else:
        values = {
            "tracks": first.mappings[p].tracks,
            "phase": first.phase_rad,
            "shares": first.mappings[p].start_power,
        }[target]
        with pytest.raises(ValueError):
            values.setflags(write=True)
        with pytest.raises(ValueError):
            values[:] = 0
    assert (
        first.mappings[p].tracks is playback.route.timeline.segments[0].links[p].tracks
    )
    rest = np.concatenate([block.coefficients(p, 0).sum(axis=1) for block in blocks])
    np.testing.assert_array_equal(rest, baseline[1:])
    np.testing.assert_array_equal(collect(playback, p, 0, 3), baseline)
