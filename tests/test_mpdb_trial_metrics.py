"""冻结 MPDB-005 的逐点归一、端口对最近秩、两种带宽与换槽风险。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from tests.test_mpdb_candidates import NAMES, trial_source
from tests.test_mpdb_conducted import P, R, make, rays, route


def test_per_point_row_energy_ties_deteriorations_and_zero_reference():
    from mimo_ota_simulator.mpdb_trial_metrics import band_metrics

    ref = np.array([[[0, 2], [0, 0], [4, 4]], [[1, 1], [1, 1], [1, 1]]], complex)
    baseline = ref.copy()
    baseline[0, 0] = [2, 2]
    candidate = ref.copy()
    candidate[0, 0] = [1, 3]
    candidate[0, 2] = [4 + 3e-6, 4 + 5e-6]
    report = band_metrics(ref, candidate, baseline)
    first, second = report["ports"]
    assert first["vs_fixed"] == {
        "improved": 1,
        "tied": 1,
        "degraded": 2,
        "unverified": 2,
    }
    assert first["nmse"] == pytest.approx((2 + 34e-12) / 36, abs=1e-15)
    assert first["nmse_db"] == pytest.approx(10 * np.log10((2 + 34e-12) / 36))
    assert first["status"] == "fail"
    assert (
        second["status"] == "pass" and second["nmse"] == 0 and second["nmse_db"] is None
    )
    assert report["phase_valid"] == 3 and report["phase_excluded"] == 3
    assert report["phase_p95_deg"] == 0 and report["phase_status"] == "pass"
    json.dumps(report, allow_nan=False)
    trial = band_metrics(ref * 0, candidate, baseline)
    assert all(p["status"] == "fail" and p["nmse"] is None for p in trial["ports"])
    assert trial["phase_status"] == "unverified"
    null = band_metrics(ref * 0, ref * 0, ref * 0)
    assert all(
        p["status"] == "unverified" and p["extra_points"] == 0 for p in null["ports"]
    )
    extra = candidate.copy()
    extra[1, 0, 0] = 1
    refs = ref.copy()
    refs[1, 0] = 0
    test = band_metrics(refs, extra, baseline)
    assert test["ports"][1]["extra_points"] == 2
    assert test["ports"][1]["status"] == "fail"


def test_phase_nearest_rank_and_thresholds_preserve_active_lost_port():
    from mimo_ota_simulator.mpdb_trial_metrics import band_metrics

    ref = np.ones((2, 2, 10), complex)
    z = ref.copy()
    z[0, 1, -1] = 0
    z[0, 1, -2] = np.exp(1j * np.deg2rad(4))
    summary = band_metrics(ref, z, ref)
    assert summary["phase_valid"] == 20 and summary["phase_excluded"] == 0
    assert summary["phase_p95_deg"] == pytest.approx(4)
    assert summary["phase_status"] == "pass"
    z[0, 1, -2] = 0
    assert band_metrics(ref, z, ref)["phase_p95_deg"] == 180
    z[0] = 1 + 0.1j
    data = band_metrics(ref, z, ref)
    assert data["phase_status"] == "fail"
    assert data["ports"][0]["nmse"] == pytest.approx(0.01)


def test_point_tie_uses_mean_row_energy_even_at_deep_notches():
    from mimo_ota_simulator.mpdb_trial_metrics import band_metrics

    ref = np.array([[[2, 0, 0, 0]]], complex)
    x = ref.copy()
    x[0, 0, 1:] = [0.8e-6, 1.2e-6, 1.8e-6]
    out = band_metrics(ref, x, ref)
    assert out["ports"][0]["vs_fixed"] == {
        "improved": 0,
        "degraded": 2,
        "tied": 2,
        "unverified": 0,
    }


def test_risk_uses_strict_delay_and_power_and_charges_the_right_row():
    from mimo_ota_simulator.mpdb_trial_metrics import slot_diagnostics

    v = np.zeros((4, 3, 3))
    v[:, :, 0] = [[1, 20, 100], [11, 20, 100], [11, 40, 100], [11, 60, 100]]
    v[:, :, 1] = [3, 1, 0]
    v[-1, 1, 1] = 2
    out = slot_diagnostics(v, first_row=31)
    assert out["risk_rows"] == [34] and out["intervals"] == 3
    assert out["peak_moved_fraction"] == pytest.approx(5 / 23)
    assert out["used_histogram"] == {2: 4}
    assert out["device_slots"] == 3 and out["used_taps"] == 8 and out["zero_slots"] == 4
    out = slot_diagnostics(v[3:], first_row=34, previous=v[2])
    assert out["risk_rows"] == [34] and out["intervals"] == 1 and out["zero_slots"] == 1
    assert slot_diagnostics(v * 0, first_row=0)["risk_rows"] == []


def test_score_actual_roundtrip_with_complete_point_counts_and_boundaries():
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

    first, second = iter_trials(trial_source())
    old = None
    for trial in (first, second):
        observed = {k: v.copy() for k, v in trial.rows.items()}
        data = compare_trial(trial, observed, previous=old)
        assert data["index"] == trial.index and data["rows"] == 16
        assert tuple(data["candidates"]) == NAMES
        for name, row in data["candidates"].items():
            assert (
                len(row["slots"]) == 2
                and row["slots"][0]["intervals"] == 15 + trial.index
            )
            assert set(row["bands"]) == {20000000, 100000000}
            for band in row["bands"].values():
                assert band["phase_valid"] + band["phase_excluded"] == 16 * 41
                for p in band["ports"]:
                    c = p["vs_fixed"]
                    assert sum(c.values()) == 16 * 41
                    assert (p["seam_relative"] is None) == (trial.index == 0)
                    if old is not None:
                        assert p["seam_relative"] < 1e-8
                    if name == "fixed_members":
                        assert c["tied"] == 16 * 41
                    if name == "shared_a" and p is band["ports"][0]:
                        assert c["improved"] > 0
                    if name == "split_12_12":
                        assert p["vs_split"]["tied"] == 16 * 41
                    if name == "guarded_d":
                        assert p["vs_shared"]["tied"] == 16 * 41
        json.dumps(data, allow_nan=False)
        old = trial
    with pytest.raises(ValueError, match="相邻"):
        compare_trial(second, second.rows)
    with pytest.raises(ValueError, match="相邻"):
        compare_trial(second, second.rows, previous=replace(first, first_row=1))
    alien = next(iter_trials(trial_source()))
    with pytest.raises(ValueError, match="相邻"):
        compare_trial(second, second.rows, previous=alien)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_link",
        "too_many",
        "wrong_name",
        "missing",
        "non_finite",
        "single_bit",
        "swap",
        "grid",
        "dense",
    ],
)
def test_rejects_incomplete_or_changed_candidates_before_scoring(fault):
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

    piece = next(iter_trials(trial_source(), spectrum_only=fault == "dense"))
    rows = {k: v.copy() for k, v in piece.rows.items()}
    if fault == "wrong_link":
        rows["shared_a"] = rows["shared_a"][::-1]
    if fault == "too_many":
        rows["guarded_d"] = np.pad(rows["guarded_d"], [(0, 0), (0, 0), (0, 1), (0, 0)])
    if fault == "wrong_name":
        rows["unknown"] = rows.pop("shared_a")
    if fault == "missing":
        del rows["fixed_members"]
    if fault == "non_finite":
        rows["shared_a"][0, 0, 0, 1] = np.nan
    if fault == "single_bit":
        rows["shared_a"][0, 0, 0, 1] = np.nextafter(
            rows["shared_a"][0, 0, 0, 1], np.inf
        )
    if fault == "swap":
        rows["fixed_members"] = rows["split_12_12"]
    if fault == "grid":
        piece.offsets_hz[1] += 1
    with pytest.raises(ValueError):
        compare_trial(piece, rows)


def test_missing_reference_is_not_a_pass_or_a_false_deterioration():
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

    link = {P: rays([1], [40], [1]), R: rays([0], [45], [1])}
    a, b = iter_trials(make(route(link, link, link)))
    data = compare_trial(b, b.rows, previous=a)
    for report in data["candidates"].values():
        for band in report["bands"].values():
            assert band["phase_status"] == "unverified"
            x = band["ports"][1]
            assert x["status"] == "unverified" and x["nmse"] is None
            assert x["vs_fixed"]["unverified"] == 41 * len(b.times_s)
            assert x["seam_relative"] is None and x["seam_status"] == "unverified"


def test_nearest_rank_not_interpolated_and_nonfinite_or_unshaped_values_are_invalid():
    from mimo_ota_simulator.mpdb_trial_metrics import band_metrics, slot_diagnostics

    z = np.ones((2, 1, 19), complex)
    value = z.copy()
    value[1, 0, 1] = np.exp(1j * np.deg2rad(65))
    m = band_metrics(z, value, z)
    assert m["phase_p95_deg"] == pytest.approx(65)
    for invalid in [z[0], z[..., :-1], z * np.nan]:
        with pytest.raises(ValueError):
            band_metrics(z, invalid, z)
    x = np.zeros((2, 3, 3))
    x[1, :, 0] = [0, 1, 2]
    for invalid in [x[:, ::-1], x * np.nan, x - 1, np.zeros((1, 25, 3))]:
        with pytest.raises(ValueError):
            slot_diagnostics(invalid, first_row=0)
    with pytest.raises(ValueError):
        slot_diagnostics(x, first_row=1, previous=x)


def test_same_anchor_jump_is_separate_from_waveform_and_adjacent_row_metrics():
    from mimo_ota_simulator.mpdb_candidates import iter_trials
    from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

    first, second = iter_trials(trial_source())
    second.anchors["guarded_d"][0, 0, :, 1:] *= -1
    data = compare_trial(second, second.rows, previous=first)
    for band in data["candidates"]["guarded_d"]["bands"].values():
        assert band["ports"][0]["seam_status"] == "fail"
        assert band["ports"][0]["seam_relative"] == pytest.approx(2)
        assert band["ports"][1]["seam_status"] == "pass"
        assert band["ports"][0]["vs_shared"]["degraded"] == 0
    # 跨段只把上一段最后一行作为前邻，不能抬高本段用量。
    for m in data["candidates"].values():
        assert sum(p["intervals"] for p in m["slots"]) == 32
        assert sum(p["used_taps"] + p["zero_slots"] for p in m["slots"]) == 32 * 24


def test_zero_delay_group_sort_and_frequency_unit_from_handwritten_file():
    from mimo_ota_simulator.mpdb_trial_metrics import tap_responses

    v = np.array([[[[0, 0, 1], [25, 1, 0]]]])
    y = tap_responses(v, [-10e6, 0, 10e6])
    np.testing.assert_allclose(y, [[[2j, 1 + 1j, 0]]], atol=2e-15)
