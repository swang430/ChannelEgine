"""阶段契约只传批量决策数据。以传导和统计 PFS 的小例固定各项边界。"""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_plugins import (
    ENABLED,
    PROFILES,
    STAGE_CONTRACTS,
    Packet,
    make_request,
    make_response,
    read_request,
    read_response,
    validate_sequence,
)


def ids(values):
    return np.array(values, dtype="<i8")


def real(values):
    return np.array(values, dtype="<f8")


def taps():
    # 第二条链路可以复用另一端口的组号。两侧都出现的 1 必须保持。
    return {
        "port_keys": ids([[0, 0, 0], [0, 0, 1]]),
        "tap_limit": ids([2, 3]),
        "left_offsets": ids([0, 2, 3]),
        "right_offsets": ids([0, 1, 3]),
        "left_group_id": ids([1, 2, 1]),
        "right_group_id": ids([3, 1, 4]),
        "left_amplitude": real([1, 0.01, 1]),
        "right_amplitude": real([1, 0.3, 0]),
        "left_delay_s": real([1e-8, 1.1e-7, 2e-8]),
        "right_delay_s": real([3e-8, 2e-8, 2e-8]),
    }


def paired():
    return {
        "pair_offsets": ids([0, 2, 4]),
        "pairs": ids([[1, 3], [2, -1], [1, 1], [-1, 4]]),
    }


def weights():
    return {
        "row_keys": ids([42, 7]),
        "direction": real([[1, 0, 0], [0, 1, 0]]),
        "probe_direction": real([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    }


def shares():
    return {"row_keys": ids([42, 7]), "power_share": real([[0.6, 0.4, 0], [0, 0, 1]])}


def request(arrays=None, *, pfs=False, **overrides):
    inputs = weights if pfs else taps
    options = {
        "stage": "pfs_weights/1" if pfs else "taps/1",
        "profile": "ota_pfs" if pfs else "conducted_dynamic",
        "task_id": "b1" * 16,
        "input_sha256": "ab" * 32,
        "sequence": 0,
        "start": 0,
        "stop": 2,
        "total": 2,
        "array_type": "custom" if pfs else None,
        "arrays": inputs() if arrays is None else arrays,
    }
    return make_request(**(options | overrides))


def test_capabilities_and_stage_versions_are_closed():
    assert dict(STAGE_CONTRACTS) == {
        s: s + "/1" for s in ("cluster", "track", "taps", "pfs_weights", "evolve")
    }
    assert set(PROFILES) == {"conducted_dynamic", "ota_pfs"}
    assert set(PROFILES["conducted_dynamic"]) == set(STAGE_CONTRACTS) - {"pfs_weights"}
    assert set(PROFILES["ota_pfs"]) == set(STAGE_CONTRACTS)
    assert set(ENABLED) == {
        ("conducted_dynamic", "cluster/1"),
        ("ota_pfs", "cluster/1"),
        ("conducted_dynamic", "track/1"),
        ("ota_pfs", "track/1"),
        ("conducted_dynamic", "taps/1"),
        ("ota_pfs", "taps/1"),
        ("conducted_dynamic", "evolve/1"),
        ("ota_pfs", "evolve/1"),
        ("ota_pfs", "pfs_weights/1"),
    }
    for p in PROFILES:
        for stage in (*STAGE_CONTRACTS.values(), "taps/2", "extra/1"):
            if (p, stage) not in ENABLED:
                with pytest.raises(ValueError):
                    request(profile=p, stage=stage)


@pytest.mark.parametrize("pfs", [True, False])
def test_packets_round_trip_without_aliases(pfs):
    raw = weights() if pfs else taps()
    outputs = shares() if pfs else paired()
    req = request(raw, pfs=pfs)
    reply = make_response(req, outputs)
    assert type(req.control) is bytes and len(req.control) < 16384
    for packet, data, decoded in [
        (req, raw, read_request(req)),
        (reply, outputs, read_response(req, reply)),
    ]:
        assert set(data) == set(decoded.arrays) == set(packet.buffers)
        for key, arr in decoded.arrays.items():
            assert arr.dtype == data[key].dtype and not arr.flags.writeable
            np.testing.assert_array_equal(arr, data[key])
            assert packet.buffers[key] == arr.tobytes()
            assert (
                decoded.header["arrays"][key]["sha256"]
                == sha256(arr.tobytes()).hexdigest()
            )
            data[key].fill(0)
            assert not np.shares_memory(arr, data[key])
    assert validate_sequence([(req, reply)]) == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("left_group_id", ids([1, 1, 1])),
        ("right_group_id", ids([-1, 1, 4])),
        ("left_amplitude", real([-1, 0, 1])),
        ("left_delay_s", real([0, np.nan, 1])),
        ("right_delay_s", real([1, np.inf, 2])),
        ("right_amplitude", real([0.4, 0.5])),
        ("left_offsets", ids([1, 2, 3])),
        ("right_offsets", ids([0, 2, 1])),
        ("right_offsets", ids([0, 1, 2])),
        ("tap_limit", ids([1, 2])),
        ("tap_limit", ids([2, 25])),
        ("tap_limit", ids([2, 0])),
        ("port_keys", ids([[1, 2, 3], [1, 2, 3]])),
        ("port_keys", ids([[0, -1, 0], [1, 0, 0]])),
        ("port_keys", ids([[0, 1], [0, 2]])),
        ("phase", real([0, 0])),
    ],
)
def test_invalid_tap_input(key, value):
    with pytest.raises(ValueError):
        request(taps() | {key: value})


@pytest.mark.parametrize(
    "delta",
    [
        {"pairs": ids([[-1, -1], [1, 3], [1, 1], [-1, 4]])},
        {"pairs": ids([[1, 3], [2, -2], [1, 1], [-1, 4]])},
        {"pairs": ids([[1, 3], [1, -1], [1, 1], [-1, 4]])},
        {"pairs": ids([[1, 3], [2, 3], [1, 1], [-1, 4]])},
        {"pairs": ids([[1, 4], [2, -1], [1, 1], [-1, 3]])},
        {"pairs": ids([[1, 3], [2, -1], [1, 4], [-1, 1]])},
        {"pairs": ids([[1, 3], [2, -1], [1, 1]]), "pair_offsets": ids([0, 2, 3])},
        {
            "pairs": ids([[1, -1], [2, -1], [-1, 3], [1, 1], [-1, 4]]),
            "pair_offsets": ids([0, 3, 5]),
        },
        {"pair_offsets": ids([0, 1, 4])},
        {"pair_offsets": ids([1, 2, 4])},
        {"pair_offsets": ids([0, 2, 3])},
        {"pairs": ids([1, 2])},
        {"clock": real([1])},
    ],
)
def test_bad_pairs_cannot_change_identity_or_budget(delta):
    with pytest.raises(ValueError):
        make_response(request(), paired() | delta)


def test_one_sided_segments_and_silence_need_no_fake_pair():
    data = taps()
    for side in ("left", "right"):
        data[side + "_offsets"] = ids([0, 0, 0])
        for name in ("_group_id", "_amplitude", "_delay_s"):
            data[side + name] = data[side + name][:0]
        if side == "left":
            make_response(
                request(data),
                {
                    "pair_offsets": ids([0, 1, 3]),
                    "pairs": ids([[-1, 3], [-1, 1], [-1, 4]]),
                },
            )
    empty = request(data)
    make_response(
        empty, {"pair_offsets": ids([0, 0, 0]), "pairs": ids([]).reshape(0, 2)}
    )
    with pytest.raises(ValueError, match="只允许一侧"):
        make_response(empty, {"pair_offsets": ids([0, 1, 1]), "pairs": ids([[-1, -1]])})


@pytest.mark.parametrize(
    "delta",
    [
        {"direction": real([[1, 0], [0, 1]])},
        {"direction": real([[1, 0, 0], [0, 0, 0.99]])},
        {"probe_direction": real([[0, 0, 0]])},
        {"probe_direction": real([]).reshape((0, 3))},
        {"row_keys": ids([42, 42])},
        {"row_keys": ids([-1, 7])},
        {"direction": real([[1, 0, 0], [np.nan, 0, 0]])},
        {"probe_phase": real([0, 0, 0])},
    ],
)
def test_invalid_pfs_inputs(delta):
    with pytest.raises(ValueError):
        request(weights() | delta, pfs=True)


def test_reordered_rows_are_rejected_even_with_correct_shares():
    with pytest.raises(ValueError, match="行键"):
        make_response(request(pfs=True), shares() | {"row_keys": ids([7, 42])})


@pytest.mark.parametrize(
    "delta",
    [
        {"power_share": real([[-0.1, 1.1, 0], [1, 0, 0]])},
        {"power_share": real([[0, 1, 0], [0, 0, 0]])},
        {"power_share": real([[1, 0, 0], [0, 1, 2e-12]])},
        {"power_share": real([[1, 0, 0], [0, 1, np.nan]])},
        {"power_share": real([[1, 0, 0]])},
        {"power_share": real([[1, 0], [1, 0]])},
        {"power_share": np.ones((2, 3), complex)},
        {"fixed_phase": real([1, 2, 3])},
        {"gain_db": real([0])},
    ],
)
def test_invalid_pfs_decisions(delta):
    with pytest.raises(ValueError):
        make_response(request(pfs=True), shares() | delta)


def test_power_tolerance_never_renormalizes():
    req = request(pfs=True)
    out = shares()
    out["power_share"][1, 0] = 5e-13
    value = read_response(req, make_response(req, out)).arrays["power_share"]
    np.testing.assert_array_equal(value, out["power_share"])


@pytest.mark.parametrize(
    "value",
    [
        np.ones((2, 3), dtype=object),
        np.ones((2, 3), dtype=">f8"),
        np.ones((2, 3), dtype=bool),
        np.ones((2, 3), dtype=np.float32),
        np.asfortranarray(real([[1, 0, 0], [0, 1, 0]])),
        [[1, 0, 0], [0, 1, 0]],
    ],
)
def test_raw_array_types_are_not_coerced(value):
    with pytest.raises(ValueError):
        request(weights() | {"direction": value}, pfs=True)


def changed(packet, **updates):
    header = json.loads(packet.control)
    return replace(packet, control=json.dumps(header | updates).encode())


@pytest.mark.parametrize(
    "bad",
    [
        {"sequence": False},
        {"sequence": -1},
        {"start": 1.0},
        {"stop": 0},
        {"stop": 3},
        {"total": 1},
        {"input_sha256": "a" * 63},
        {"task_id": "x" * 32},
        {"profile": "unknown"},
        {"array_type": "ring"},
        {"start": -1},
        {"total": 2**63},
    ],
)
def test_invalid_request_fields(bad):
    with pytest.raises(ValueError):
        request(**bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"protocol": "mpdb-stage/2"},
        {"array_type": "missing"},
        {"task_id": "0" * 32},
        {"input_sha256": "0" * 64},
        {"start": False},
        {"sequence": True},
        {"stop": 1},
        {"state_out_sha256": "0" * 64},
        {"request_sha256": "0" * 64},
        {"output_file": "no"},
    ],
)
def test_decoder_checks_identity_and_rejects_unknown_fields(bad):
    req = request(pfs=True)
    with pytest.raises(ValueError):
        read_response(req, changed(make_response(req, shares()), **bad))


@pytest.mark.parametrize(
    "bad",
    [
        {"shape": [2**62, 4]},
        {"shape": [True, 3]},
        {"shape": [2, 3, 0]},
        {"nbytes": 1},
        {"nbytes": 48.0},
        {"unit": "dB"},
        {"dtype": "|O"},
        {"dtype": ">f8"},
        {"sha256": "0" * 64},
        {"path": "no"},
    ],
)
def test_untrusted_array_metadata_is_checked_before_read(bad, monkeypatch):
    req = request(pfs=True)
    arrays = json.loads(req.control)["arrays"]
    arrays["direction"].update(bad)

    def premature(*args, **kwargs):
        pytest.fail("描述符无效时不允许打开任何数值数组")

    monkeypatch.setattr(np, "frombuffer", premature)
    with pytest.raises(ValueError):
        read_request(changed(req, arrays=arrays))


def test_control_encoding_and_payload_are_closed():
    p = request(pfs=True)
    raw = p.buffers["direction"]
    for broken in (
        b"[]",
        b"\xff",
        b"{}" + b" " * 16384,
        b'{"x":NaN}',
        b"[" * 1800,
        p.control.replace(b'"start":', b'"start":0,"start":', 1),
    ):
        with pytest.raises(ValueError):
            read_request(replace(p, control=broken))
    for buffers in (
        {},
        dict(p.buffers, unknown=b""),
        dict(p.buffers, direction=raw + b"\0"),
        dict(p.buffers, direction=bytes(len(raw))),
        # 仍是两个合法单位向量，只有原始字节的摘要能检测互换。
        dict(p.buffers, direction=raw[24:] + raw[:24]),
        dict(p.buffers, direction=bytearray(raw)),
    ):
        with pytest.raises(ValueError):
            read_request(Packet(p.control, buffers))


def test_untrusted_response_is_checked_even_when_checksums_match():
    req = request(pfs=True)
    p = make_response(req, shares())
    data = real([[0.75, -0.25, 0.5], [0, 0, 1]]).tobytes()
    arrays = json.loads(p.control)["arrays"]
    arrays["power_share"]["sha256"] = sha256(data).hexdigest()
    tampered = replace(
        changed(p, arrays=arrays), buffers=dict(p.buffers, power_share=data)
    )
    with pytest.raises(ValueError, match="份额"):
        read_response(req, tampered)
    # 同一任务同一行键，宿主改变输入后也不能复用旧回包。
    different = request(
        weights() | {"direction": real([[0, 1, 0], [1, 0, 0]])}, pfs=True
    )
    with pytest.raises(ValueError):
        read_response(different, p)


def block(start, stop, seq, total=147, **changes):
    n = stop - start
    key = np.arange(start, stop, dtype="<i8")
    params = {
        "pfs": True,
        "sequence": seq,
        "total": total,
        "start": start,
        "stop": stop,
    }
    a = {
        "row_keys": key,
        "direction": np.tile(real([[1, 0, 0]]), (n, 1)),
        "probe_direction": real([[1, 0, 0]]),
    }
    a.update(changes.pop("data", {}))
    req = request(a, **(params | changes))
    return req, make_response(
        req, {"row_keys": a["row_keys"], "power_share": np.ones((n, 1), dtype="<f8")}
    )


def test_sequence_is_bound_complete_and_ordered():
    a, b, c, d = block(0, 1, 0), block(1, 18, 1), block(18, 146, 2), block(146, 147, 3)
    assert validate_sequence(iter([a, b, c, d])) == 147
    for blocks in (
        [],
        [b, c, d],
        [a, b, c],
        [a, b, b, c, d],
        [a, c, b, d],
        [a, b, c, block(145, 147, 3)],
        [a, b, c, block(146, 147, 4)],
        [a, b, c, block(146, 147, 3, task_id="ab" * 16)],
        [a, b, c, block(146, 147, 3, input_sha256="1" * 64)],
        [a, b, c, block(146, 147, 3, data={"probe_direction": real([[0, 0, 1]])})],
    ):
        with pytest.raises(ValueError):
            validate_sequence(iter(blocks))


def test_nonlocal_duplicate_key_and_array_type():
    a = block(0, 1, 0, total=2)
    for tail in (
        block(1, 2, 1, total=2, data={"row_keys": ids([0])}),
        block(1, 2, 1, total=2, array_type="ring"),
    ):
        with pytest.raises(ValueError):
            validate_sequence([a, tail])
    for layout in (None, "device", "multi", ""):
        with pytest.raises(ValueError):
            request(pfs=True, array_type=layout)


def test_payload_limits_do_not_depend_on_free_memory():
    with pytest.raises(ValueError):
        request(
            weights() | {"probe_direction": np.tile(real([[1, 0, 0]]), (257, 1))},
            pfs=True,
        )
    with pytest.raises(ValueError):
        block(0, 65537, 0, total=65537)


def test_preflight_validates_the_entire_header_before_io(monkeypatch):
    import mimo_ota_simulator.mpdb_plugins as sdk
    from mimo_ota_simulator.mpdb_plugins import codec

    p = request(pfs=True)
    rep = make_response(p, shares())
    assert sdk.buffer_lengths(p.control) == {
        "direction": 48,
        "probe_direction": 72,
        "row_keys": 16,
    }
    assert sdk.buffer_lengths(rep.control, request=p) == {
        "row_keys": 16,
        "power_share": 48,
    }
    with pytest.raises(ValueError):
        sdk.buffer_lengths(rep.control)
    with pytest.raises(ValueError):
        sdk.buffer_lengths(changed(rep, task_id="1" * 32).control, request=p)
    # 每个独立数组都能装下，合计超过配额的包仍需在读数前拒绝。
    monkeypatch.setattr(codec, "MAX_BYTES", 135)
    with pytest.raises(ValueError):
        sdk.buffer_lengths(p.control)
    with pytest.raises(ValueError):
        request(pfs=True)


def test_declared_sizes_must_include_every_buffer_before_decoding(monkeypatch):
    p = request(pfs=True)
    buffers = dict(p.buffers)
    buffers["row_keys"] += b"!"

    def premature(*args, **kwargs):
        pytest.fail("末个数据区长度不符时也须在转换前拒绝")

    monkeypatch.setattr(np, "frombuffer", premature)
    with pytest.raises(ValueError):
        read_request(replace(p, buffers=buffers))


def test_multiple_segments_can_use_the_same_port():
    a = request(total=4)
    b = request(
        taps() | {"port_keys": ids([[1, 0, 0], [1, 0, 1]])},
        start=2,
        stop=4,
        sequence=1,
        total=4,
    )
    assert validate_sequence([(x, make_response(x, paired())) for x in (a, b)]) == 4
    duplicate = request(start=2, stop=4, sequence=1, total=4)
    with pytest.raises(ValueError):
        validate_sequence([(x, make_response(x, paired())) for x in (a, duplicate)])


def test_zero_power_still_counts_as_a_group_when_present():
    p = request()
    with pytest.raises(ValueError):
        make_response(
            p, {"pairs": ids([[1, 3], [2, -1], [1, 1]]), "pair_offsets": ids([0, 2, 3])}
        )


def test_full_width_integer_and_multiple_probes():
    a = weights() | {
        "row_keys": ids([2**63 - 1, 1]),
        "probe_direction": np.tile(real([[0, 0, 1]]), (256, 1)),
    }
    req = request(a, pfs=True)
    out = make_response(
        req,
        {
            "row_keys": a["row_keys"],
            "power_share": np.full((2, 256), 1 / 256, dtype="<f8"),
        },
    )
    assert validate_sequence([(req, out)]) == 2


def test_pfs_preflight_reserves_enough_room_for_the_reply():
    from mimo_ota_simulator.mpdb_plugins import buffer_lengths

    def batch(n):
        return request(
            {
                "row_keys": np.arange(n, dtype="<i8"),
                "direction": np.tile(real([[1, 0, 0]]), (n, 1)),
                "probe_direction": np.tile(real([[1, 0, 0]]), (128, 1)),
            },
            pfs=True,
            stop=n,
            total=n,
        )

    # 回包要包含原行键。再加一行时，单算权重仍能放下，加上行键就会超出 8 字节。
    n = 16256
    p = batch(n)
    reply = make_response(
        p,
        {
            "row_keys": np.arange(n, dtype="<i8"),
            "power_share": np.full((n, 128), 1 / 128, dtype="<f8"),
        },
    )
    assert sum(buffer_lengths(reply.control, request=p).values()) == n * 129 * 8
    with pytest.raises(ValueError, match="缩小"):
        batch(n + 1)
    h = json.loads(p.control)
    for name in ("row_keys", "direction"):
        d = h["arrays"][name]
        d["shape"][0] += 1
        d["nbytes"] += 8 if name == "row_keys" else 24
    with pytest.raises(ValueError, match="缩小"):
        buffer_lengths(changed(p, arrays=h["arrays"], total=n + 1, stop=n + 1).control)


def test_prior_block_cannot_exceed_fixed_probe_limit():
    arrays = weights() | {"probe_direction": np.tile(real([[0, 0, 1]]), (128, 1))}
    request(arrays, pfs=True, sequence=1, start=16256, stop=16258, total=16258)
    with pytest.raises(ValueError, match="序号"):
        request(arrays, pfs=True, sequence=1, start=16257, stop=16259, total=16259)
