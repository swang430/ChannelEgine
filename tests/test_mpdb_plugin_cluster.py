"""按原件行键和参考面核对帧内聚簇。"""

import json
from hashlib import sha256

import numpy as np
import pytest

from mimo_ota_simulator import mpdb_plugins as sdk
from mimo_ota_simulator.mpdb_tracks import track_frames


def link(start=0):
    return dict(
        row_ids=[start + 3, start + 1, start + 2, start],
        labels=[9, 7, 9, -1],
        h=[1j, 0, -1j, 0],
        incident=[[1, 0], [0, 2j], [-1, 0], [0, 0]],
        channel_type=[10, 77, 10, 0],
        delay=[1e-9, 5e-9, 2e-9, 200e-9],
        aoa=[360, 15, 0, -1],
        zoa=[90, 80, 90, 0],
        aod=[180, -10, 180, 1],
        zod=[90, 90, 90, 180],
        doppler=[1, 2, 3, 4],
    )


def build(policy, frames=None, *, basis="h", grouping="reference_members", limit=24):
    if frames is None:
        frames = [(4, {(0, 0): link()})]
    return list(
        track_frames(
            frames,
            ports=frames[0][1].keys(),
            grouping=grouping,
            delay_limit_s=20e-9,
            angle_limit_deg=10.0,
            power_basis=basis,
            cluster=policy,
            cluster_limit=limit,
        )
    )


@pytest.mark.parametrize(
    "basis,profile,expected,active,silent",
    [
        ("h", "conducted_dynamic", [1.0, 0.0, 1.0, 0.0], [3, 2], [1, 0]),
        ("incident", "ota_pfs", [1.0, 4.0, 1.0, 0.0], [3, 1, 2], [0]),
    ],
)
def test_coverage_uses_selected_reference_and_keeps_original_rows(
    basis, profile, expected, active, silent
):
    from mimo_ota_simulator.mpdb_plugins.cluster import retain_groups

    source = link()
    calls = []

    def decide(packet):
        b = sdk.read_request(packet)
        calls.append(b.header["input_sha256"])
        assert b.header["profile"] == profile and b.header["stage"] == "cluster/1"
        a = b.arrays
        assert a["port_keys"].tolist() == [[4, 0, 0]]
        assert a["source_rows"].tolist() == source["row_ids"]
        assert a["channel_type"].tolist() == [10, 77, 10, 0]
        assert a["power"].tolist() == expected
        assert a["source_group"].tolist() == source["labels"]
        assert a["arrival_deg"][0].tolist() == [0, 90]
        assert a["departure_deg"][1].tolist() == [350, 90]
        assert not a["power"].flags.writeable
        assert "h" not in a and "incident" not in a and "probe_direction" not in a
        return retain_groups(packet)

    frame = build(decide, [(4, {(0, 0): source})], basis=basis)[0]
    result = frame.links[0, 0]
    assert result.clusters[9]["path_power"] == pytest.approx(2)
    assert result.clusters[9]["row_ids"] == [3, 2]
    if basis == "incident":
        assert result.clusters[7]["row_ids"] == [1]
        assert result.clusters[7]["path_power"] == 4
        np.testing.assert_array_equal(result.clusters[7]["coefficient"], [0, 2j])
    else:
        assert result.clusters[9]["coefficient"] == 0
        assert 7 not in result.clusters
    proof = result.support["membership"]
    assert proof["basis"] == basis and proof["source_grouping"] == "reference_members"
    assert proof["active_rows"] == active and proof["silent_rows"] == silent
    assert proof["source_labels"] == source["labels"]
    assert proof["reference_coverage"] == "complete"
    assert calls == [proof["input_sha256"]]
    assert source == link() and not result.rays["labels"].flags.writeable
    assert len(proof["decision_sha256"]) == 64
    json.dumps(result.support, allow_nan=False)


def test_label_scope_is_local_to_link_and_frame_and_not_a_track():
    from mimo_ota_simulator.mpdb_plugins.cluster import delay_groups

    a, b = link(), link(10)
    frames = [(4, {(0, 0): a, (1, 0): b}), (5, {(0, 0): link(20), (1, 0): link(30)})]
    frames[1][1][0, 0]["delay"] = [1, 1, 1, 1]
    calls = []

    def policy(p):
        a = sdk.read_request(p).arrays
        calls.append(a["row_offsets"].tolist())
        return delay_groups(p)

    first, second = build(policy, frames, limit=1)
    assert calls == [[0, 4, 8], [0, 4, 8]]
    one = first.links[0, 0]
    two = first.links[1, 0]
    assert one.rays["labels"].tolist() == [0, -1, 0, -1]
    assert two.clusters[0]["row_ids"] == [13, 12]
    assert one.tracks[0] != two.tracks[0]
    assert second.links[0, 0].tracks[0] not in (one.tracks[0], two.tracks[0])
    assert second.links[1, 0].tracks[0] == two.tracks[0]
    assert one.support["grouping"] == "cluster/1"
    assert one.support["physical_identity"] == "unverified"
    assert a["labels"] == b["labels"] == [9, 7, 9, -1]


def test_shared_delay_axis_ignores_silence_and_accepts_raw_source_rows():
    from mimo_ota_simulator.mpdb_plugins.cluster import delay_groups, retain_groups

    links = {(0, 0): link(), (1, 0): link(10)}
    for p in links.values():
        del p["labels"]
        del p["channel_type"]
    links[1, 0]["delay"] = [6e-9, 0.0, 7e-9, 3.0]

    def policy(p):
        data = sdk.read_request(p).arrays
        assert (data["channel_type"] == -1).all()
        assert (data["source_group"] == -1).all()
        return delay_groups(p)

    frames = [(4, links)]
    frame = build(policy, frames, grouping="source_rows", limit=2)[0]
    assert set(frame.links[0, 0].clusters) == {0}
    assert set(frame.links[1, 0].clusters) == {1}
    assert frame.links[1, 0].support["membership"]["reference_coverage"] == "unverified"
    assert frame.links[1, 0].support["missing_reference"] == [13, 12]
    assert frame.links[1, 0].support["consistent"] == []
    with pytest.raises(ValueError):
        build(retain_groups, frames, grouping="source_rows")
    with pytest.raises(ValueError):
        build(policy, frames)
    with pytest.raises(ValueError):
        build(None, frames, grouping="source_rows")


def test_silent_or_empty_link_is_accounted_for_without_creating_members():
    from mimo_ota_simulator.mpdb_plugins.cluster import delay_groups

    silent = link()
    silent["h"] = [0] * 4
    empty = {k: [] for k in silent}
    first = build(delay_groups, [(4, {(0, 0): empty, (1, 0): silent})])[0]
    for obj in first.links.values():
        assert not obj.tracks and not obj.clusters
        assert obj.support["membership"]["reference_coverage"] == "unverified"
        assert not obj.support["membership"]["active_rows"]
    assert first.links[1, 0].support["membership"]["silent_rows"] == [3, 1, 2, 0]
    assert first.links[1, 0].rays["labels"].tolist() == [-1] * 4
    assert (
        build(delay_groups, [(2, {(0, 0): empty})])[0].links[0, 0].rays["labels"].size
        == 0
    )


def test_missing_reference_or_duplicate_row_stops_before_strategy():
    bad = link()
    bad["labels"][1] = -1
    wrong = link()
    wrong["row_ids"][0] = wrong["row_ids"][1]
    calls = []

    def forbidden(p):
        calls.append(p)
        raise ValueError

    for frames in [
        [(1, {(0, 0): bad})],
        [(1, {(0, 0): wrong})],
        [(1, {(0, 0): link(), (1, 0): link()})],
    ]:
        with pytest.raises(ValueError):
            build(forbidden, frames, basis="incident")
    assert not calls


def packet():
    from mimo_ota_simulator.mpdb_plugins.cluster import retain_groups

    calls = []
    build(
        lambda p: calls.append(p) or retain_groups(p),
        [(4, {(0, 0): link(), (1, 0): link(10)})],
    )
    return calls[0]


@pytest.mark.parametrize(
    "fault",
    [
        "drop",
        "repeat",
        "swap",
        "across_links",
        "missing",
        "silent",
        "excess",
        "budget",
        "below",
    ],
)
def test_untrusted_output_is_checked_again_by_host(fault):
    from mimo_ota_simulator.mpdb_plugins.cluster import retain_groups

    def strategy(p):
        valid = retain_groups(p)
        blobs = dict(valid.buffers)
        doc = json.loads(valid.control)
        name = (
            "source_rows"
            if fault in ("drop", "repeat", "swap", "across_links")
            else "local_group"
        )
        a = np.frombuffer(blobs[name], dtype="<i8").copy()
        if fault == "drop":
            a = a[:-1]
        if fault == "repeat":
            a[1] = a[0]
        if fault == "swap":
            a[0], a[1] = a[1], a[0]
        if fault == "across_links":
            a[0], a[4] = a[4], a[0]
        if fault == "missing":
            a[0] = -1
        if fault == "silent":
            a[1] = 9  # 复用已有簇，不能让组数限额代替静默校验。
        if fault == "excess":
            a[0] = 24
        if fault == "budget":
            a[2] = 10
        if fault == "below":
            a[1] = -2
        blobs[name] = a.tobytes()
        doc["arrays"][name].update(
            shape=list(a.shape), nbytes=a.nbytes, sha256=sha256(a.tobytes()).hexdigest()
        )
        forged = sdk.Packet(json.dumps(doc).encode(), blobs)
        with pytest.raises(ValueError):
            sdk.read_response(p, forged)
        return forged

    with pytest.raises(ValueError):
        build(strategy, [(4, {(0, 0): link(), (1, 0): link(10)})], limit=1)


@pytest.mark.parametrize(
    "key,index,bad",
    [
        ("source_rows", 0, -1),
        ("source_rows", 1, 3),
        ("source_group", 2, -1),
        ("row_offsets", 0, 1),
        ("row_offsets", 1, -1),
        ("row_offsets", 2, 6),
        ("channel_type", 0, -2),
        ("source_kind", 0, 3),
        ("port_keys", (0, 0), 5),
        ("delay_s", 2, -1.0),
        ("arrival_deg", (2, 0), 360.0),
        ("departure_deg", (2, 1), 180.001),
        ("power", 0, -1.0),
        ("power", 0, np.inf),
        ("group_limit", 1, 0),
        ("group_limit", 1, 4),
    ],
)
def test_stage_input_rejects_invalid_rows_before_calculation(key, index, bad):
    raw = packet()
    doc = json.loads(raw.control)
    blobs = dict(raw.buffers)
    a = sdk.read_request(raw).arrays[key].copy()
    a[index] = bad
    blobs[key] = a.tobytes()
    doc["arrays"][key]["sha256"] = sha256(blobs[key]).hexdigest()
    with pytest.raises(ValueError):
        sdk.read_request(sdk.Packet(json.dumps(doc).encode(), blobs))


def test_stage_rejects_truncation_and_excessive_ray_count_in_control():
    raw = packet()
    doc = json.loads(raw.control)
    with pytest.raises(ValueError):
        sdk.buffer_lengths(json.dumps(dict(doc, total=3)).encode())
    for desc in doc["arrays"].values():
        if desc["shape"][0] == 8:
            desc["shape"][0] = 65537
            desc["nbytes"] = 8 * int(np.prod(desc["shape"]))
    with pytest.raises(ValueError):
        sdk.buffer_lengths(json.dumps(doc).encode())


def test_group_input_and_output_have_distinct_repeatable_identities():
    from mimo_ota_simulator.mpdb_plugins.cluster import delay_groups, retain_groups

    def proof(policy, **kwargs):
        return build(policy, **kwargs)[0].links[0, 0].support["membership"]

    first = proof(retain_groups)
    assert first == proof(retain_groups)
    alternate = proof(delay_groups)
    assert alternate["input_sha256"] == first["input_sha256"]
    assert alternate["decision_sha256"] != first["decision_sha256"]
    for args in [
        dict(basis="incident"),
        dict(limit=23),
        dict(grouping="supplied_members"),
        dict(frames=[(5, {(0, 0): link()})]),
    ]:
        assert proof(retain_groups, **args)["input_sha256"] != first["input_sha256"]
    other = packet()
    with pytest.raises(ValueError):
        build(lambda p: retain_groups(other))
    with pytest.raises(ValueError):
        build(lambda p: sdk.read_request(p).arrays)


def test_cluster_source_and_power_are_checked_without_fallback():
    from mimo_ota_simulator.mpdb_plugins.cluster import delay_groups

    for limit in (True, 1.5, 0, 25):
        with pytest.raises(ValueError):
            build(delay_groups, limit=limit)
    for field in (1e200, 1e-200):
        ray = link()
        ray["h"][1] = field
        with pytest.raises(ValueError, match="功率"):
            build(delay_groups, [(4, {(0, 0): ray})])
    with pytest.raises(ValueError):
        build(delay_groups, [(1 << 64, {(0, 0): link()})])
    with pytest.raises(ValueError):
        build(delay_groups, grouping="source_rows")
    with pytest.raises(ValueError):
        build(delay_groups, [(4, {(0, 0): {}})], grouping="source_rows")
    with pytest.raises(ValueError):
        build(None, limit=2)
    with pytest.raises(ValueError):
        build("module.function")


def test_no_member_claim_when_recomputing_delay_bins():
    from mimo_ota_simulator.mpdb_plugins.cluster import delay_groups

    result = build(delay_groups, grouping="delay_bins", basis="incident", limit=2)[
        0
    ].links[0, 0]
    assert result.rays["labels"].tolist() == [0, 1, 0, -1]
    assert result.support["membership"]["reference_coverage"] == "unverified"
    assert result.support["membership"]["source_grouping"] == "delay_bins"
    assert result.support["membership"]["source_labels"] == [9, 7, 9, -1]


@pytest.mark.parametrize("basis", ["h", "incident"])
@pytest.mark.parametrize(
    "grouping", ["reference_members", "supplied_members", "delay_bins", "source_rows"]
)
def test_cross_port_evidence_does_not_compare_local_ids(basis, grouping):
    links = {(0, 0): link(), (1, 0): link(10)}
    for rays in links.values():
        rays["labels"] = [5, 7, 3, -1]
        rays["aoa"][2] = rays["aod"][2] = 60
        if grouping == "source_rows":
            del rays["labels"]

    def decide(p):
        rows = sdk.read_request(p).arrays
        a = np.array([5, 7, 3, -1, 3, 7, 5, -1], dtype="<i8")
        a[rows["power"] == 0] = -1
        return sdk.make_response(
            p, dict(source_rows=rows["source_rows"], local_group=a)
        )

    b = build(decide, [(4, links)], basis=basis, grouping=grouping)[0].links[1, 0]
    assert b.clusters[3]["row_ids"] == [13] and b.clusters[5]["row_ids"] == [12]
    expected = [13, 11, 12] if basis == "incident" else [13, 12]
    raw = grouping == "source_rows"
    assert b.support["missing_reference"] == (expected if raw else [])
    assert b.support["consistent"] == ([] if raw else expected)
    assert not (
        b.support["ambiguous"] or b.support["conflict"] or b.support["outside_limits"]
    )


def test_retain_large_labels_per_link_keeps_partition_and_source_proof():
    from mimo_ota_simulator.mpdb_plugins.cluster import retain_groups

    huge = 2**63 - 1
    links = {(0, 0): link(), (1, 0): link(10)}
    for port, labels in zip(
        links, ([huge, 0, huge, 1], [24, huge, 24, 0]), strict=True
    ):
        links[port]["labels"] = labels
    frame = build(retain_groups, [(4, links)], basis="incident", limit=2)[0]
    for i, (port, source) in enumerate(links.items()):
        item = frame.links[port]
        assert item.support["membership"]["source_labels"] == source["labels"]
        assert item.rays["labels"].tolist() == (
            [1, 0, 1, -1] if i == 0 else [0, 1, 0, -1]
        )
        assert sorted(c["row_ids"] for c in item.clusters.values()) == [
            [10 * i + 1],
            [10 * i + 3, 10 * i + 2],
        ]
    assert frame.links[1, 0].support["missing_reference"] == [13, 12]
    with pytest.raises(ValueError):
        build(retain_groups, [(4, links)], basis="incident", limit=1)


@pytest.mark.parametrize("basis", ["h", "incident"])
@pytest.mark.parametrize(
    "grouping", ["reference_members", "supplied_members", "delay_bins", "source_rows"]
)
def test_model_only_preserves_membership_proof_and_original_labels(basis, grouping):
    pair = {(0, 0): link(), (1, 0): link(10)}
    if grouping == "source_rows":
        for rows in pair.values():
            del rows["labels"]

    def decide(p):
        rows = sdk.read_request(p).arrays
        local = np.where(rows["power"] > 0, 7, -1).astype("<i8")
        return sdk.make_response(
            p, {"source_rows": rows["source_rows"], "local_group": local}
        )

    args = {
        "grouping": grouping,
        "ports": list(pair),
        "delay_limit_s": 20e-9,
        "angle_limit_deg": 10,
        "power_basis": basis,
        "cluster": decide,
    }

    def run(**kw):
        return next(track_frames([(4, pair)], **args, **kw)).links[1, 0]

    full = run()
    slim = run(port_diagnostics=False)
    np.testing.assert_equal(full.rays, slim.rays)
    np.testing.assert_equal(full.clusters, slim.clusters)
    assert full.support["membership"] == slim.support["membership"]
    assert full.support["unassigned_incident"] == slim.support["unassigned_incident"]
    if grouping == "source_rows":
        assert slim.support == full.support
    else:
        assert slim.support["port_comparison"] == "not_requested"
        pair[1, 0]["labels"] = [-1, -1, -1, -1]
        with pytest.raises(ValueError, match="成员"):
            run(port_diagnostics=False)
