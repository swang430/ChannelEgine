"""跨端口联合选时延。用独立频点验算，求解器只收到逐径样点。"""

from dataclasses import replace

import numpy as np
import pytest

from mimo_ota_simulator import mpdb_candidates as research
from mimo_ota_simulator.mpdb_plugins import segment_taps as st
from mimo_ota_simulator.mpdb_plugins.evolution_law import PathSamples, SampleBlock
from mimo_ota_simulator.tap_budget import plan_slot_budgets
from tests.test_mpdb_candidates import NAMES, trial_source

JOINT = ("joint_band",)
HZ = np.array([-48.72, -22.82, -9.765, 0, 2.535, 6.245, 30.12, 49.63]) * 1e6


def static(*ports):
    keys = tuple((i, 0) for i in range(len(ports)))

    def part(n, z, d):
        x = np.tile(np.array(z, dtype=complex)[None, :, None], (n, 1, 1))
        delays = np.tile(np.array(d, dtype=float) * 1e-9, (n, 1))
        return PathSamples(x, delays, np.zeros_like(x.real), np.ones_like(delays))

    grid = st.SegmentInput(
        0,
        (7, 8),
        0,
        16,
        0.0,
        1.0,
        16.0,
        2.6e9,
        keys,
        np.arange(16) / 16,
        tuple((np.arange(len(z)), np.arange(len(z)) + 200) for z, d in ports),
        tuple(part(9, z, d) for z, d in ports),
    )
    return grid, [
        SampleBlock(
            0,
            0,
            grid.times_s,
            {k: part(16, *p) for k, p in zip(keys, ports, strict=True)},
        )
    ]


def solve(grid, blocks, methods=JOINT):
    sol = st.render_segment(st.plan_segment(grid, methods), blocks)
    assert tuple(sol) == methods
    return sol[methods[0]]


def response(table):
    return np.sum(
        (table.re + 1j * table.im)[..., None]
        * np.exp(-2j * np.pi * table.delay_s[..., None] * HZ),
        axis=2,
    )


def test_cancelling_pairs_cannot_hide_weak_port_or_late_path(monkeypatch):
    monkeypatch.setattr(
        research, "responses", lambda *_: pytest.fail("不可读取研发评分")
    )
    # 24 个延时各有两条强径，相位相反。剩余两条弱径分属功率悬殊的两端口。
    delays = np.repeat(np.arange(24) * 30 + 30.0, 2)
    z = np.tile([1.0, -1.0], 24)
    data = static(
        (np.r_[z, 0.01j], np.r_[delays, 820.0]),
        (np.r_[z, -0.0001], np.r_[delays, 890.0]),
    )
    old = solve(*data, methods=("shared_a",))
    joint = solve(*data)
    ref = np.array([0.01j, -0.0001])[:, None, None] * np.exp(
        -2j * np.pi * np.array([820.0, 890.0])[:, None, None] * 1e-9 * HZ
    )
    ref = np.repeat(ref, 16, axis=1)
    assert np.max(abs(response(old.rows) - ref)) > 1e-3
    for table in (joint.rows, joint.anchors):
        np.testing.assert_allclose(
            response(table), ref[:, : len(table.re[0])], rtol=0.02, atol=1e-12
        )
        np.testing.assert_allclose(table.delay_s[0], table.delay_s[1], atol=0, rtol=0)
        assert np.max(table.carrier_residual) < 1e-14
        assert table.left_groups is table.right_groups is table.order is None
    assert joint.members is None


def test_sparse_exact_delays_silent_port_and_empty_segment():
    for quiet in [False, True]:
        port = ([], []) if quiet else ([1j], [103.375])
        answer = solve(*static(port, ([], [])))
        for table in (answer.rows, answer.anchors):
            assert not table.valid[1].any()
            assert (table.valid[0].sum(1) == int(not quiet)).all()
            if not quiet:
                np.testing.assert_allclose(
                    table.delay_s[0][table.valid[0]], 103.375e-9, rtol=1e-14, atol=0
                )
                np.testing.assert_allclose(table.im[0].sum(1), 1.0)


def test_actual_timeline_cannot_change_with_blocks_or_replace_old_methods():
    schedule = plan_slot_budgets(trial_source(), budgets=(24,))[24]
    assert st.CANDIDATES == NAMES
    assert tuple(next(research.iter_trials(trial_source())).rows) == NAMES

    def run(size):
        out = []
        for g, b in research.segment_inputs(schedule, block_rows=size):
            with pytest.raises(ValueError, match="方案"):
                st.plan_segment(g, ("shared_a", *JOINT))
            s = solve(g, b)
            assert s.first_row == g.first_row
            assert s.rows.columns_ns.shape == (2, len(g.times_s), 24, 3)
            np.testing.assert_array_equal(
                s.rows.columns_ns[:, 0], s.anchors.columns_ns[:, 0]
            )
            assert np.all(np.diff(s.rows.delay_s, axis=2) >= 0)
            assert np.max(s.rows.carrier_residual) < 1e-13
            out.append(s)
        np.testing.assert_allclose(
            response(out[0].anchors)[:, 1], response(out[1].anchors)[:, 0], atol=1e-12
        )
        return np.concatenate([s.rows.columns_ns for s in out], axis=1)

    np.testing.assert_array_equal(run(1), run(7))


def test_shared_snapshot_uses_frame_itself_even_if_evolution_or_path_order_changes():
    n = 47
    z = np.exp(0.77j * np.arange(n))
    d = 100 + np.arange(n) * 8.154
    g, _ = static((z, d))
    sample = g.nodes[0]
    alt = replace(
        sample,
        coefficients=sample.coefficients[:, ::-1].copy(),
        delay_s=sample.delay_s[:, ::-1].copy(),
        doppler_hz=np.arange(9 * n, dtype=float).reshape(9, n, 1),
    )
    alt.coefficients[1:-1] *= np.exp(2j * np.pi * np.arange(n)[None, :, None] / 13)
    a = st.plan_segment(g, JOINT).knots
    b = st.plan_segment(replace(g, nodes=(alt,)), JOINT).knots
    np.testing.assert_array_equal(a[0][0], b[0][0])
    np.testing.assert_array_equal(np.sort(a[1][-1]), np.sort(b[1][-1]))
    assert not np.array_equal(a[0][4], b[0][4])
    assert np.all(np.isfinite(a[0]))


def test_position_dictionary_agrees_with_direct_band_integrals():
    from mimo_ota_simulator.mpdb_plugins import joint_band

    paths = [
        (np.array([0.0, 2.25, 47.5]), np.array([1j, 2.0, -3.0]), 2.0),
        (np.array([0.0, 0.0, 47.0]), np.array([3.0, -3.0, 5j]), 1.0),
    ]
    origin, h, corr = joint_band._dictionary(paths, st._kernel)

    def band(x):
        return 0.65 * np.sinc(0.1 * x) + 0.35 * np.sinc(0.02 * x)

    grid = origin + np.arange(h.shape[1])
    for j, (d, z, w) in enumerate(paths):
        energy = np.vdot(z, band(d[:, None] - d) @ z).real
        expected = z @ band(d[:, None] - grid) * np.sqrt(w / energy)
        np.testing.assert_allclose(corr[j], expected, atol=5e-13, rtol=1e-12)
        np.testing.assert_allclose(np.vdot(h[j], corr[j]), w, atol=1e-13)


@pytest.mark.parametrize("width,ports", [(35000, 1), (20000, 9)])
def test_dense_proposal_limits_before_fft(monkeypatch, width, ports):
    z, d = np.ones(25), np.linspace(0, width, 25)
    g, _ = static(*([(z, d)] * ports))
    monkeypatch.setattr(
        np.fft, "fft", lambda *_a, **_k: pytest.fail("超限后仍分配了卷积")
    )
    with pytest.raises(ValueError, match="工作区"):
        st.plan_segment(g, JOINT)


def test_support_limit_also_applies_to_sparse_input():
    g, _ = static(([1.0], [2.0**53]))
    with pytest.raises(ValueError, match="时延"):
        st.plan_segment(g, JOINT)


def test_joint_handoff_is_traced_and_zeroed_not_billed_as_live():
    g, bs = static(([1, 0.01j], [100.0, 150.0]))
    g.nodes[0].delay_s[4:, 1] = 50.0e-9
    bs[0].paths[(0, 0)].delay_s[8:, 1] = 50.0e-9
    answer = solve(g, bs)
    assert answer.dependency is None
    (m,) = answer.moves
    assert (m.row, m.keep, m.lo, m.hi) == (
        8,
        1,
        0,
        1,
    ) and 0 < m.removed_fraction <= 0.005
    assert answer.rows.valid[0, m.row].sum() == 1
    assert answer.rows.delay_s[0, m.row, 0] == answer.rows.delay_s[0, m.row, m.keep]
    np.testing.assert_allclose(
        answer.rows.re[0].sum(1) + 1j * answer.rows.im[0].sum(1),
        1 + 0.01j,
        atol=1e-14,
        rtol=0,
    )


def test_intermediate_nodes_use_adjacent_fields_but_never_mix_port_phases():
    n = 48
    d = np.arange(n) * 19.375
    z = np.exp(0.334j * np.arange(n))
    g, _ = static((z, d), (z[::-1], d + 3.5))
    ordinary = st.plan_segment(g, JOINT).knots[0]
    # 独立改变另一个口的绝对相位和功率，不改变联合时延。
    g.nodes[1].coefficients[:] *= 128j
    np.testing.assert_array_equal(ordinary, st.plan_segment(g, JOINT).knots[0])
    g.nodes[1].coefficients[3, :, 0] *= np.geomspace(0.001, 1.0, n)
    changed = st.plan_segment(g, JOINT).knots[0]
    for j in range(len(changed)):
        assert np.array_equal(ordinary[j], changed[j]) == (j not in (2, 3, 4))


def test_zero_discrete_field_does_not_invent_a_location():
    z = np.tile([1.0, -1.0], 25)
    g, _ = static((z, np.repeat(np.arange(25) * 15.0, 2)))
    with pytest.raises(ValueError, match="离散场"):
        st.plan_segment(g, JOINT)


@pytest.mark.parametrize("other", [False, True])
def test_sub_ns_path_comb_does_not_disappear_when_the_carrier_cancels(other):
    d = np.repeat(np.arange(9) * 20.0, 3) + np.tile([0.0, 0.5, 1.0], 9) + 100
    z = np.tile([1.0, -2.0, 1.0], 9)
    data = [(z, d)]
    if other:
        data.append(([1.0], [700.0]))
    result = solve(*static(*data))
    # 采用独立密网格检查带内响应，三径组在载频相消，±50 MHz 均非零。
    hz = np.linspace(-50e6, 50e6, 601)
    expected = z @ np.exp(-2j * np.pi * d[:, None] * 1e-9 * hz)
    assert abs(expected[-1]) > 0.22
    for table in (result.rows, result.anchors):
        assert table.valid[0].any(axis=1).all()
        received = np.sum(
            (table.re[0] + 1j * table.im[0])[..., None]
            * np.exp(-2j * np.pi * table.delay_s[0, ..., None] * hz),
            axis=1,
        )
        error = np.linalg.norm(received - expected, axis=1) / np.linalg.norm(expected)
        assert np.max(error) < 0.1
        if other:
            assert table.valid[1].any(axis=1).all()


def test_work_area_rejects_excess_path_copies_before_collection(monkeypatch):
    from mimo_ota_simulator.mpdb_plugins import joint_band

    g, _ = static(([1.0], [0.0]))
    sample = g.nodes[0]
    n = 65537
    large = replace(
        sample,
        delay_s=np.broadcast_to(sample.delay_s, (9, n)),
        coefficients=np.broadcast_to(sample.coefficients, (9, n, 1)),
    )
    monkeypatch.setattr(
        joint_band, "_paths", lambda *_: pytest.fail("超限后仍然复制了逐径列")
    )
    with pytest.raises(ValueError, match="工作区"):
        joint_band.propose((large,), 3, 24, st._kernel, st.REGULARIZATION)


def test_opposite_coincident_rays_retain_a_weak_field_before_normalization():
    d = np.arange(25) * 20.0 + 10.0
    plain, _ = static((np.ones(25), d))
    strong = np.tile([1.0, -1.0e17, 1.0e17], 25)
    mixed, _ = static((strong, np.repeat(d, 3)))
    p = st.plan_segment(plain, JOINT)
    q = st.plan_segment(mixed, JOINT)
    np.testing.assert_array_equal(p.knots, q.knots)


def test_public_plan_rejects_excess_columns_before_snapshot(monkeypatch):
    n = 65537
    g, _ = static((np.ones(n), np.ones(n)))
    monkeypatch.setattr(
        st, "_snapshot", lambda *_: pytest.fail("规划超限仍复制了 9 节点快照")
    )
    with pytest.raises(ValueError, match="工作区"):
        st.plan_segment(g, JOINT)
