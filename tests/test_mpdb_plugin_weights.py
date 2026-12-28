"""统计 PFS 只开放每个有效源行的功率分配。"""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_pfs import synthesize_frame
from mimo_ota_simulator.mpdb_plugins import read_request, read_response
from tests.test_mpdb_pfs import chamber, target
from tests.test_mpdb_pfs_route import collect, moving, plan, ray, sequence


def test_eight_degrees_distinguishes_actual_power_preserves_complex_field():
    from mimo_ota_simulator.mpdb_pfs import gaussian
    from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

    t = target([8])
    ch = chamber()
    old = synthesize_frame(t, ch, seed=1200)
    original = synthesize_frame(t, ch, seed=1200, weights=gaussian(ch))
    demo = synthesize_frame(t, ch, seed=1200, weights=two_nearest)
    np.testing.assert_array_equal(original.power_share, old.power_share)
    np.testing.assert_array_equal(original.coefficients, old.coefficients)
    assert np.flatnonzero(original.power_share[0]).tolist() == [0, 1, 2, 15]
    w = np.zeros((2, 16))
    w[:, :2] = [1 - 8 / 22.5, 8 / 22.5]
    np.testing.assert_allclose(demo.power_share, w, atol=1e-15)
    np.testing.assert_array_equal(demo.phase_rad, original.phase_rad)
    np.testing.assert_allclose(abs(demo.coefficients[0, :, 0]) ** 2, w[0])
    np.testing.assert_allclose(demo.coefficients[1], -1j * demo.coefficients[0])
    np.testing.assert_allclose(
        demo.coefficients[..., 1], 2j * demo.coefficients[..., 0]
    )
    np.testing.assert_allclose(
        (abs(demo.coefficients) ** 2).sum(axis=1), t.angular_power
    )
    assert not np.array_equal(original.coefficients, demo.coefficients)


@pytest.mark.parametrize("layout", ["ring", "custom", "multi-ring"])
def test_block_identity_and_exact_original_positions(layout):
    from mimo_ota_simulator.mpdb_pfs import gaussian
    from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

    ch = (
        chamber()
        if layout == "ring"
        else chamber(
            positions=[
                (-355, 60),
                (31.7, -23.9),
                (5.0, 0.0),
                (185.0, 60.0),
                (5.0, 90.0),
            ],
            distribution=layout,
        )
    )
    az = [-355.0, 5.0, 365.0, 16.3, 87.2, -66.0, 181.0, 273.3] * 13
    t = target(az, [0, 180, 30, 61, 17, 139, 79, 91] * 13)
    original = synthesize_frame(t, ch, seed=2)
    for policy in [gaussian(ch), two_nearest]:
        for size in (1, 17, 128):
            history = []

            def monitor(req):
                history.append(read_request(req))
                return policy(req)

            x = synthesize_frame(t, ch, seed=2, weights=monitor, weight_batch_size=size)
            assert {r.header["array_type"] for r in history} == {layout}
            assert [r.header["start"] for r in history] == list(
                range(0, len(t.row_ids), size)
            )
            assert all(
                r.arrays.keys() == {"row_keys", "direction", "probe_direction"}
                for r in history
            )
            np.testing.assert_array_equal(
                np.concatenate([r.arrays["row_keys"] for r in history]), t.row_ids
            )
            assert len({r.header["task_id"] for r in history}) == 1
            if size == 1:
                expected = x
                source = history[0].header["input_sha256"]
            assert {r.header["input_sha256"] for r in history} == {source}
            assert x.power_share.tobytes() == expected.power_share.tobytes()
            assert x.coefficients.tobytes() == expected.coefficients.tobytes()
            if policy is not two_nearest:
                assert x.power_share.tobytes() == original.power_share.tobytes()
            np.testing.assert_allclose(x.power_share.sum(axis=1), 1, atol=1e-12, rtol=0)


def test_vertical_probes_wrap_silence_and_single_probe():
    from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

    ch = chamber(positions=[(0, 80), (0, 0), (120, 0), (-10, 0), (140, 85)])
    t = target([355, 0, 140], [90, 10, 5])
    w = synthesize_frame(t, ch, seed=1, weights=two_nearest).power_share
    np.testing.assert_allclose(w[0], [0, 0.5, 0, 0.5, 0], atol=1e-14)
    assert np.argmax(w[2]) == 0 and np.argmax(w[4]) == 4
    assert (
        synthesize_frame(t, chamber(1), seed=1, weights=two_nearest).power_share == 1
    ).all()
    silent = target(fields=[[[0, 0]]])
    z = synthesize_frame(
        silent, ch, seed=11, weights=lambda req: pytest.fail("静默不应调度")
    )
    assert z.power_share.shape == (0, 5) and not z.feed_power.any()


def test_route_applies_actual_policy_on_every_source_frame_and_keeps_phase():
    from mimo_ota_simulator.mpdb_pfs import gaussian
    from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

    frames = sequence(
        [
            [[ray(10 * i + 7, az=a)], [ray(10 * i + 9, az=a, field=(-1j, 2.0))]]
            for i, a in enumerate((8, 12, 9))
        ]
    )
    ch = chamber()
    seen = []

    def other(req):
        seen.append(read_request(req))
        return two_nearest(req)

    old = plan(frames, ch).realize(1200)
    original = plan(frames, ch, weights=gaussian(ch), weight_batch_size=1).realize(1200)
    new = plan(frames, ch, weights=other, weight_batch_size=1).realize(1200)
    assert [r.arrays["row_keys"].tolist() for r in seen] == [
        [7],
        [9],
        [17],
        [19],
        [27],
        [29],
    ]
    assert len({r.header["task_id"] for r in seen}) == 3
    np.testing.assert_array_equal(new.phase_rad, old.phase_rad)
    for p in range(16):
        np.testing.assert_array_equal(
            collect(old, (0, 0), p), collect(original, (0, 0), p)
        )
        x = collect(new, (0, 0), p, 1)
        np.testing.assert_allclose(collect(new, (1, 0), p, 17), -1j * x, atol=2e-15)
        if p > 1:
            assert not x.any()
    assert np.any(collect(old, (0, 0), 15))
    # 中点按两侧功率的平均开方，再乘同一个数字初相。
    h = collect(new, (0, 0), 1)
    np.testing.assert_allclose(
        abs(h[[0, 32, 64], 0]) ** 2, np.array([8, 10, 12]) / 22.5
    )


def test_moving_phase_cross_port_and_clock_keep_original_blocks():
    from mimo_ota_simulator.mpdb_pfs import gaussian

    ch = chamber(8)
    frames = moving()
    old = plan(frames, ch).realize(1200)
    x = plan(frames, ch, weights=gaussian(ch)).realize(1200)
    assert x.route.track_count == old.route.track_count
    for port in [(0, 0), (1, 0)]:
        for p in range(8):
            np.testing.assert_array_equal(
                collect(old, port, p, 17), collect(x, port, p, 17)
            )


@pytest.mark.parametrize(
    "kind",
    ["negative", "complex", "sum", "nan", "order", "shape", "other", "none", "phase"],
)
def test_reject_invalid_shares_even_with_new_digest(kind):
    from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

    def bad(req):
        packet = two_nearest(req)
        h = json.loads(packet.control)
        arrays = read_response(req, packet).arrays
        values = {k: a.copy() for k, a in arrays.items()}
        w = values["power_share"]
        if kind == "negative":
            w[0, :2] = [1.1, -0.1]
        if kind == "complex":
            values["power_share"] = w.astype("<c16")
        if kind == "sum":
            w[0, 0] += 2e-12
        if kind == "nan":
            w[0, 0] = np.nan
        if kind == "order":
            values["row_keys"] = values["row_keys"][::-1]
        if kind == "shape":
            values["power_share"] = w[:, :-1]
        if kind == "other":
            h["task_id"] = "ff" * 16
        if kind == "none":
            return None
        if kind == "phase":
            h["probe_phase"] = 0.7
        buffers = {}
        for k, v in values.items():
            buffers[k] = v.tobytes()
            h["arrays"][k].update(
                dtype=v.dtype.str,
                nbytes=v.nbytes,
                shape=list(v.shape),
                sha256=hashlib.sha256(buffers[k]).hexdigest(),
            )
        return replace(packet, control=json.dumps(h).encode(), buffers=buffers)

    with pytest.raises(ValueError):
        synthesize_frame(target([8]), chamber(), weights=bad, seed=0)


def test_physical_phase_blocked_even_for_silent_input_before_call():
    from mimo_ota_simulator.mpdb_pfs import gaussian

    ch = chamber(calibration_vector=np.ones(16, complex))
    with pytest.raises(ValueError, match="校准"):
        gaussian(ch)
    with pytest.raises(ValueError, match="校准"):
        synthesize_frame(
            target(fields=[[[0, 0]]]),
            ch,
            seed=1,
            weights=lambda _: pytest.fail("不可见固定相位"),
        )


@pytest.mark.parametrize("size", [False, 0, -1, 1.5, 8193])
def test_preflight_output_quota_includes_row_keys(size):
    t = target([8])
    with pytest.raises(ValueError, match="分块"):
        synthesize_frame(
            t,
            chamber(256),
            seed=42,
            weights=lambda _: pytest.fail("配额外"),
            weight_batch_size=size,
        )


def test_geometry_mismatch_and_invalid_strategy_not_silently_accepted():
    from mimo_ota_simulator.mpdb_pfs import gaussian

    t = target([8])
    with pytest.raises(ValueError, match="几何"):
        synthesize_frame(
            t,
            chamber(positions=[(0, 0), (10, 3)]),
            seed=42,
            weights=gaussian(chamber(positions=[(0, 0), (11, 3)])),
        )
    with pytest.raises(ValueError, match="策略"):
        synthesize_frame(t, chamber(), seed=42, weights=False)


def test_equivalent_angles_keep_correlated_transmitters_on_the_same_probes():
    from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

    t = target(fields=[[[1, 0]], [[1, 0]]], tx_angles=[[0.1], [-359.9]])
    assert t.component.tolist() == [0, 0]
    for positions, expected in (
        ([0.6, -0.9, 1.1, -14.9, 15.1], [2 / 3, 1 / 3, 0, 0, 0]),
        ([0.1, -359.9, 10, 30, 60], [0.5, 0.5, 0, 0, 0]),
        ([-0.9, 1.1, 0.6, 10, 30], [1 / 3, 0, 2 / 3, 0, 0]),
    ):
        ch = chamber(positions=[(angle, 0) for angle in positions])
        result = synthesize_frame(
            t, ch, seed=12, weights=two_nearest, weight_batch_size=1
        )
        np.testing.assert_allclose(result.power_share, [expected, expected], atol=1e-14)
        h = result.coefficients[:, :, 0]
        np.testing.assert_allclose(h @ h.conj().T, np.ones((2, 2)), atol=2e-15)
