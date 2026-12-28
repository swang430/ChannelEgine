"""从传导预算入口验证交接决策、端口归属及真实带内响应。"""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from mimo_ota_simulator.mpdb_conducted import responses
from mimo_ota_simulator.mpdb_plugins import read_request
from mimo_ota_simulator.tap_budget import plan_slot_budgets
from tests.test_mpdb_conducted import P, R, make, rays, route


def example():
    a = {P: rays([1, 0.01], [10, 110], [1, 2])}
    # 用不同方向保证端点轨迹不重合。交接不能倒过来改变轨迹匹配。
    b = {P: rays([1], [30], [3], aoa=90)}
    return make(route(a, b), minimum_rate_hz=8)


def test_two_slots_change_midband_response_only_after_decision():
    from mimo_ota_simulator.mpdb_slots import delay_only, weighted

    m = example()
    w = plan_slot_budgets(m, budgets=[2], taps=weighted)[2]
    d = plan_slot_budgets(m, budgets=[2], taps=delay_only)[2]
    assert w.timeline is d.timeline is m.timeline
    x, y = [s.sample(0, P, [0, 0.5, 1]) for s in (w, d)]
    assert x.left_groups[1].tolist() == [0, 1] and x.right_groups[1].tolist() == [-1, 2]
    assert y.left_groups[1].tolist() == [0, 1] and y.right_groups[1].tolist() == [2, -1]
    np.testing.assert_allclose(x.delay_s[1] * 1e9, [10, (30 + 110 * 1e-4) / (1 + 1e-4)])
    np.testing.assert_allclose(y.delay_s[1] * 1e9, [20, 110])
    h, g = [responses(z.coefficients, z.delay_s, [-12e6, 0, 12e6]) for z in (x, y)]
    np.testing.assert_allclose(h[[0, 2]], g[[0, 2]], atol=1e-14)
    np.testing.assert_allclose(h[:, 1], g[:, 1])
    assert abs(h[1, 0] - g[1, 0]) > 0.03
    np.testing.assert_array_equal(
        w.sample(0, P, [0.5]).columns_ns(),
        plan_slot_budgets(m, budgets=[2])[2].sample(0, P, [0.5]).columns_ns(),
    )


@pytest.mark.parametrize("limit", [1, 2, 16, 24])
def test_budget_exhausted_before_first_decision_and_valid_at_limit(limit):
    from mimo_ota_simulator.mpdb_slots import weighted

    def links(n):
        return {P: rays(np.ones(n), np.arange(n) * 40, np.arange(n))}

    called = []

    def observe(packet):
        called.append(read_request(packet))
        return weighted(packet)

    bad = make(route(links(limit), links(limit), links(limit + 1)))
    with pytest.raises(ValueError, match="超过预算"):
        plan_slot_budgets(bad, budgets=[limit], taps=observe, tap_batch_size=1)
    assert not called
    good = make(route(links(limit), links(limit)))
    s = plan_slot_budgets(good, budgets=[limit], taps=observe)[limit]
    assert len(called) == 1
    np.testing.assert_array_equal(called[0].arrays["tap_limit"], [limit])
    assert s.sample(0, P, [0.5]).usage.used_taps.tolist() == [limit]


def test_blocking_does_not_change_spares_mixed_ports_or_silence():
    from mimo_ota_simulator.mpdb_slots import weighted

    a = {P: rays([1, 0.01], [80, 10], [1, 3]), R: rays([], [], [])}
    b = {P: rays([1], [80], [1]), R: rays([1, -1], [12, 12], [9, 9])}
    c = {P: rays([1, 0.4], [80, 80], [1, 4], aoa=[0, 60]), R: rays([], [], [])}
    m = make(route(a, b, b, c), minimum_rate_hz=8)
    legacy = plan_slot_budgets(m, budgets=[3])[3]
    calls = []

    def record(packet):
        calls.append(read_request(packet))
        return weighted(packet)

    for chunk in [1, 4, 1024]:
        calls.clear()
        plan = plan_slot_budgets(m, budgets=[3], taps=record, tap_batch_size=chunk)[3]
        assert [r.header["start"] for r in calls] == list(range(0, 6, chunk))
        assert len({r.header["task_id"] for r in calls}) == 1
        assert calls[0].header["total"] == 6
        keys = np.vstack([r.arrays["port_keys"] for r in calls]).tolist()
        assert keys == [[k, *p] for k in range(3) for p in [P, R]]
        if chunk == 1:
            source = calls[0].header["input_sha256"]
        assert {r.header["input_sha256"] for r in calls} == {source}
        for ref, actual in zip(legacy.blocks(5), plan.blocks(5), strict=True):
            for port in (P, R):
                x, y = ref.taps[port], actual.taps[port]
                for name in ("coefficients", "delay_s", "left_groups", "right_groups"):
                    np.testing.assert_array_equal(getattr(x, name), getattr(y, name))
        assert plan.sample(1, P, [0.5]).usage.used_taps.tolist() == [1]
        assert plan.sample(1, R, [0.5]).usage.used_taps.tolist() == [0]
        np.testing.assert_allclose(
            plan.sample(1, P, [0.5]).delay_s[0, 0], 10e-9, atol=1e-15
        )


@pytest.mark.parametrize("size", [0, -1, True, 1.0, 2**20])
def test_invalid_chunk_rejected(size):
    from mimo_ota_simulator.mpdb_slots import weighted

    with pytest.raises(ValueError, match="分块"):
        plan_slot_budgets(example(), taps=weighted, tap_batch_size=size)


def corrupt(reply, values):
    # 重新声明摘要，使错误必须由宿主按原请求的组和预算发现。
    buffers = dict(reply.buffers)
    h = json.loads(reply.control)
    for name, a in values.items():
        x = np.asarray(a, dtype="<i8")
        buffers[name] = x.tobytes()
        h["arrays"][name].update(
            sha256=hashlib.sha256(buffers[name]).hexdigest(),
            shape=list(x.shape),
            nbytes=x.nbytes,
        )
    return replace(reply, buffers=buffers, control=json.dumps(h).encode())


@pytest.mark.parametrize(
    "bad",
    [
        [[0, -1]],
        [[1, -1], [1, 2]],
        [[5, -1], [1, 2]],
        [[0, -1], [1, -1], [-1, 2]],
        [[0, -1], [-1, -1]],
    ],
)
def test_host_rejects_missing_repeat_foreign_extra_or_empty_pair(bad):
    from mimo_ota_simulator.mpdb_slots import weighted

    def wrong(packet):
        return corrupt(weighted(packet), {"pairs": bad, "pair_offsets": [0, len(bad)]})

    with pytest.raises(ValueError):
        plan_slot_budgets(example(), budgets=[2], taps=wrong)


def test_wrong_port_replay_with_identical_groups_is_rejected():
    from mimo_ota_simulator.mpdb_slots import weighted

    side = {p: rays([1], [10], [0]) for p in (P, R)}
    m = make(route(side, side))
    seen = []

    def replay(packet):
        seen.append(weighted(packet))
        return seen[0]

    with pytest.raises(ValueError, match="回包"):
        plan_slot_budgets(m, taps=replay, tap_batch_size=1)
    assert len(seen) == 2


def test_surviving_groups_cannot_cross():
    from mimo_ota_simulator.mpdb_slots import weighted

    side = {P: rays([1, 1], [10, 90], [0, 1])}
    m = make(route(side, side))

    def wrong(packet):
        return corrupt(weighted(packet), {"pairs": [[1, 0], [0, 1]]})

    with pytest.raises(ValueError, match="共同组"):
        plan_slot_budgets(m, taps=wrong)


def test_weighted_legal_zero_amplitude_and_spare_identity():
    from mimo_ota_simulator.mpdb_plugins import make_request, read_response
    from mimo_ota_simulator.mpdb_slots import weighted

    for left, right in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0)):
        a = {"port_keys": np.array([[0, 0, 0]]), "tap_limit": np.array([1])}
        for side, amp, k in [("left", left, 1), ("right", right, 2)]:
            a[side + "_offsets"] = np.array([0, 1])
            a[side + "_group_id"] = np.array([k])
            a[side + "_amplitude"] = np.array([amp])
            a[side + "_delay_s"] = np.array([0.0])
        req = make_request(
            stage="taps/1",
            profile="conducted_dynamic",
            task_id="ab" * 16,
            input_sha256="cd" * 32,
            sequence=0,
            start=0,
            stop=1,
            total=1,
            arrays=a,
        )
        with np.errstate(all="raise"):
            assert read_response(req, weighted(req)).arrays["pairs"].tolist() == [
                [1, 2]
            ]


@pytest.mark.parametrize("bad", [False, 0, "", object()])
def test_invalid_strategy_is_never_downgraded(bad):
    with pytest.raises(ValueError, match="交接"):
        plan_slot_budgets(example(), taps=bad)


def test_compare_budgets_rejects_smallest_before_dispatching_other_budgets():
    from mimo_ota_simulator.mpdb_slots import weighted

    seen = []

    def record(packet):
        seen.append(packet)
        return weighted(packet)

    with pytest.raises(ValueError, match="超过预算"):
        plan_slot_budgets(example(), budgets=[24, 1], taps=record)
    assert seen == []
    assert list(plan_slot_budgets(example(), budgets=[24, 2, 16], taps=record)) == [
        24,
        2,
        16,
    ]


def test_invalid_response_does_not_select_an_implicit_decision():
    with pytest.raises(ValueError, match="数据包"):
        plan_slot_budgets(example(), taps=lambda packet: None)


def test_label_outside_signed_int64_cannot_become_the_absent_group():
    from mimo_ota_simulator.mpdb_slots import weighted

    # 选取两端都存在的例子，避免被缺侧检查先拦截。
    x = {P: rays([1], [10], [0])}
    m = make(route(x, x))
    m.members[0][P] = replace(
        m.members[0][P], left_groups=np.array([2**64 - 1], np.uint64)
    )
    with pytest.raises(ValueError, match="范围"):
        plan_slot_budgets(m, taps=weighted)


def test_pair_order_cannot_choose_spare_delay_or_move_surviving_path():
    from mimo_ota_simulator.mpdb_plugins import make_response, read_response
    from mimo_ota_simulator.mpdb_slots import weighted

    first = {P: rays([0.01, 1, 0.02], [10, 80, 120], [0, 1, 2], aoa=[0, 60, 120])}
    middle = {P: rays([1], [80], [1], aoa=60)}
    last = {P: rays([1, 0.05], [80, 160], [1, 3], aoa=[60, 180])}

    def reverse(req):
        a = read_response(req, weighted(req)).arrays
        data = a["pairs"].copy()
        for i, j in zip(a["pair_offsets"][:-1], a["pair_offsets"][1:], strict=True):
            data[i:j] = data[i:j][::-1].copy()
        return make_response(req, dict(a, pairs=data))

    for rows in [(first, middle, last), (last, middle, first)]:
        model = make(route(*rows))
        w, r = [
            plan_slot_budgets(model, budgets=[3], taps=fn)[3]
            for fn in (weighted, reverse)
        ]
        for k in [0, 1]:
            x, y = [p.sample(k, P, [0, 0.5, 1]) for p in (w, r)]
            np.testing.assert_array_equal(x.columns_ns(), y.columns_ns())
        for k in [0, 1]:
            a, b = [p.allocations[k][P] for p in (w, r)]
            np.testing.assert_array_equal(a.reserved, b.reserved)
            np.testing.assert_array_equal(a.left, b.left)
            np.testing.assert_array_equal(a.right, b.right)
