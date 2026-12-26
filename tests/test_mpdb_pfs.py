"""同一组三维点源和不同的相位、功率口径，覆盖真实入射场到数字馈口。"""

import numpy as np
import pytest

from mimo_ota_simulator.data_models import ChamberConfig
from mimo_ota_simulator.mpdb_incident import incident_target
from mimo_ota_simulator.mpdb_tracks import track_frames


def chamber(n=16, positions=None, **changes):
    config = {
        "num_probes": n if positions is None else len(positions),
        "radius_m": 5,
        "distribution": "ring" if positions is None else "custom",
        "dual_polarized": True,
        "probe_positions": None
        if positions is None
        else [{"azimuth_deg": a, "elevation_deg": b} for a, b in positions],
    }
    return ChamberConfig(**(config | changes))


def target(angles=(0,), zeniths=None, fields=None, delays=None, tx_angles=None):
    n = len(angles)
    if fields is None:
        a = np.tile([1, 2j], (n, 1))
        fields = [a, -1j * a]
    links = {}
    for tx, field in enumerate(fields):
        links[tx, 0] = {
            "row_ids": np.arange(n) * len(fields) + tx,
            "labels": np.zeros(n, int),
            "h": np.full(n, 100 + 10j),
            "delay": np.arange(n) * 10e-9 if delays is None else delays,
            "aoa": angles if tx_angles is None else tx_angles[tx],
            "zoa": np.full(n, 90) if zeniths is None else zeniths,
            "aod": np.zeros(n),
            "zod": np.full(n, 90),
            "doppler": np.arange(n) * 1.0,
            "incident": field,
        }
    limits = {"angle_limit_deg": 1, "delay_limit_s": 1e-9}
    frame = next(
        track_frames(
            [(0, links)],
            ports=links,
            grouping="delay_bins",
            power_basis="incident",
            **limits,
        )
    )
    return incident_target(
        frame, transmitters=tuple(range(len(fields))), receiver=0, **limits
    )


def run(t, ch=None, seed=1200):
    from mimo_ota_simulator.mpdb_pfs import synthesize_frame

    return synthesize_frame(t, ch or chamber(), seed=seed)


@pytest.mark.parametrize("angle", [0, 11.25])
def test_power_share_has_square_root_amplitude_and_no_fan(angle):
    t = target([angle])
    x = run(t)
    assert x.method == "mpdb_strict_pfs/1" and x.seed == 1200
    assert x.target is t and x.coefficients.shape == (2, 16, 2)
    assert x.phase_rad.shape == (1, 16)
    a = np.array([0, 22.5, 22.5, 45] if not angle else [11.25, 11.25, 33.75, 33.75])
    weights = np.exp(-0.5 * (a / 15) ** 2)
    weights /= weights.sum()
    np.testing.assert_allclose(
        np.sort(x.power_share[0])[::-1], np.pad(weights, (0, 12))
    )
    np.testing.assert_allclose(
        np.sum(abs(x.coefficients) ** 2, axis=1), t.angular_power
    )
    np.testing.assert_allclose(abs(x.coefficients[0, :, 0]) ** 2, x.power_share[0])
    if not angle:
        assert x.power_share[0, 0] == pytest.approx(0.60225946)
    expected = np.random.Generator(np.random.PCG64(1200)).random((1, 16)) * 2 * np.pi
    np.testing.assert_array_equal(x.phase_rad, expected)
    z = (
        t.field[:, None, :]
        * np.sqrt(x.power_share)[:, :, None]
        * np.exp(1j * expected)[:, :, None]
    )
    np.testing.assert_allclose(x.coefficients, z, atol=1e-15)
    np.testing.assert_allclose(x.coefficients[0] * -1j, x.coefficients[1], atol=1e-15)
    np.testing.assert_allclose(
        2j * x.coefficients[..., 0], x.coefficients[..., 1], atol=1e-15
    )


def test_native_directions_power_and_seeds_survive_one_cluster():
    t = target([0, 90, 180])
    prev = np.random.get_state()
    x = run(t)
    saved = np.random.get_state()
    np.testing.assert_array_equal(prev[1], saved[1])
    assert prev[2:] == saved[2:]
    assert x.power_share.shape == (6, 16)
    np.testing.assert_array_equal(x.power_share.argmax(axis=1), [0, 0, 4, 4, 8, 8])
    expected = np.random.Generator(np.random.PCG64(1200)).random((3, 16)) * 2 * np.pi
    np.testing.assert_array_equal(x.phase_rad, expected)
    np.testing.assert_array_equal(x.coefficients, run(t).coefficients)
    assert np.any(x.coefficients != run(t, seed=1201).coefficients)
    assert len(np.unique(x.phase_rad)) == 48
    np.testing.assert_allclose(x.feed_power.sum(axis=1), [[3, 12], [3, 12]])
    for k in range(2):
        np.testing.assert_allclose(
            x.feed_power[k], (abs(x.coefficients[t.tx_index == k]) ** 2).sum(axis=0)
        )
    # 几何相同但无唯一对应时各自抽样。不能因为同簇而共用相位。
    tied = run(target([0, 0], delays=[0, 0]))
    assert tied.phase_rad.shape == (4, 16)
    assert np.unique(tied.coefficients[:, 0, 0]).size == 4
    assert not np.allclose(
        abs(tied.coefficients[[0, 2]].sum(axis=0)) ** 2, tied.feed_power[0]
    )


def test_sparse_custom_directions_and_global_wrap():
    ch = chamber(positions=[(-355.0, 60), (5.0, -60), (5, 0), (185, 60), (5, 90)])
    t = target([5, -355, 365, 185], [30, 90, 150, 30])
    x = run(t, ch)
    assert x.power_share.shape == (8, 5)
    np.testing.assert_array_equal(
        x.power_share.argmax(axis=1), [0, 0, 2, 2, 1, 1, 3, 3]
    )
    np.testing.assert_allclose(x.power_share.sum(axis=1), 1)
    assert x.power_share[0, 0] > x.power_share[0, 2] > x.power_share[0, 1]
    assert x.power_share[4, 1] > x.power_share[4, 2] > x.power_share[4, 0]


def test_poles_have_no_preferred_azimuth_and_weak_support_preserves_power():
    x = run(target([32, 90], [0, 180]))
    np.testing.assert_allclose(x.power_share, np.full((4, 16), 1 / 16))
    # 64 探头间距下，垂直入射远离水平环。不能用极小的未归一权重吞掉能量。
    near = run(target([13], [0.5]), chamber(64))
    np.testing.assert_allclose(near.feed_power.sum(axis=1), [[1, 4], [1, 4]])
    assert np.argmax(near.power_share[0]) == 2


def test_silent_components_and_one_port_do_not_require_placeholder_rays():
    z = run(target(fields=[[[0, 0]]]), chamber(1), seed=0)
    assert z.phase_rad.shape == (0, 1)
    assert z.coefficients.shape == (0, 1, 2)
    np.testing.assert_array_equal(z.feed_power, np.zeros((1, 1, 2)))
    active = run(target(fields=[[[1j, 0]]]), chamber(1), seed=0)
    np.testing.assert_allclose(active.feed_power, [[[1, 0]]])


@pytest.mark.parametrize("sign", [1, -1])
def test_polarization_is_a_complex_vector_not_two_power_budgets(sign):
    ray = np.asarray([[1, sign]]) / np.sqrt(2)
    x = run(target(fields=[ray]))
    a = x.coefficients[0]
    np.testing.assert_allclose(a.T @ a.conj(), [[0.5, sign * 0.5], [sign * 0.5, 0.5]])


def test_unequal_transmit_power_and_a_silent_port_are_not_replicated():
    t = target(fields=[[[1j, 2]], [[-3, 4j]], [[0, 0]]])
    x = run(t)
    np.testing.assert_allclose(x.feed_power.sum(axis=1), [[1, 4], [9, 16], [0, 0]])
    np.testing.assert_allclose(x.coefficients[1, :, 0], 3j * x.coefficients[0, :, 0])


def test_equivalent_directions_at_a_candidate_tie_retain_tx_covariance():
    t = target(fields=[[[1, 0]], [[1, 0]]], tx_angles=[[0.1], [-359.9]])
    x = run(t, chamber(positions=[(a, 0) for a in (0.1, -0.9, 1.1, -1.9, 2.1)]))
    np.testing.assert_array_equal(t.component, [0, 0])
    np.testing.assert_array_equal(x.power_share > 0, [[True] * 4 + [False]] * 2)
    h = x.coefficients[:, :, 0]
    np.testing.assert_allclose(h @ h.conj().T, t.tx_covariance([0])[0])


def test_strict_pfs_deterministic_rays_preserve_next_clusters_random_stream():
    from mimo_ota_simulator.simulator import MIMO_OTA_Simulator
    from tests.test_b1_cluster_subrays import _cluster, _rays_of, _setup, _sub

    def draw(annotated):
        args = _setup([_cluster(power=0.6), _cluster(power=0.4, aoa=105)])
        np.random.seed(2024)
        result = MIMO_OTA_Simulator().synthesize_ota(
            *args, synthesis_method="strict_pfs", cluster_subrays=annotated
        )
        if annotated:
            assert _rays_of(result, 0)[0]["phi_init"] == 0.23
        return np.stack(
            [r["phi_init"] for r in _rays_of(result, 1)]
        ), np.random.uniform(size=30)

    state = np.random.get_state()
    try:
        before, random_before = draw(None)
        after, random_after = draw({0: [_sub(7, 17, 1, 0.23)]})
        assert before.shape == (20, 8)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(random_before, random_after)
    finally:
        np.random.set_state(state)


def test_angular_wrap_does_not_change_the_fourth_probe():
    x = run(target([180, -180, 540, -540, 0, 360, -360, 720]))
    for block in np.split(x.power_share, 2):
        np.testing.assert_allclose(
            block, np.tile(block[0], (len(block), 1)), atol=1e-14
        )


@pytest.mark.parametrize("seed", [True, 2.2, -1, 1j, None])
def test_explicit_seed_required(seed):
    with pytest.raises(ValueError, match="种子"):
        run(target(), seed=seed)


@pytest.mark.parametrize(
    "options",
    [
        {"dual_polarized": False},
        {"calibration_vector": np.array([1j] * 32)},
        {"num_probes": 0},
        {"radius_m": 0},
        {"radius_m": float("nan")},
    ],
)
def test_dual_only_no_fixed_phase_and_valid_geometry(options):
    data = chamber(**options)
    with pytest.raises(ValueError):
        run(target(), data)
