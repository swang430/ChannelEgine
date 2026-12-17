import hashlib
import json
import zipfile

import numpy as np
import pytest

from mimo_ota_simulator.chamber_field import C, jones, metrics, response
from mimo_ota_simulator.chamber_study import generate


def feed(p, pol="H", **kw):
    return dict(position_m=p, polarization=pol, **kw)


def test_centre_reference_and_spherical_propagation():
    f = C / 0.4
    # +X source, phi=+Y. 10 cm towards either feed leads by 90 degrees.
    m = response([feed([1, 0, 0]), feed([3, 0, 0])], [[0, 0, 0], [0.1, 0, 0]], f)
    np.testing.assert_allclose(m[0, 1, :], [1, 1], atol=1e-12)
    np.testing.assert_allclose(m[1, 1, :], [1j / 0.9, 3j / 2.9], atol=1e-12)
    assert abs(np.vdot(jones("RHCP"), jones("LHCP"))) < 1e-12
    assert abs(np.vdot(jones("+45"), jones("-45"))) < 1e-12


def test_pattern_is_relative_and_never_extrapolated():
    p = feed([1, 0, 0], bearing=180, tilt=0, pattern="0,12\n45,6\n90,0")
    m = response([p], [[0, 0, 0], [0, 1, 0]], 3.5e9)
    assert np.linalg.norm(m[0]) == pytest.approx(1)
    assert np.linalg.norm(m[1]) == pytest.approx(10 ** (-6 / 20) / np.sqrt(2))
    with pytest.raises(ValueError, match="覆盖"):
        response([dict(p, pattern="0,0\n1,0")], [[0, 1, 0]], 3.5e9)


def test_independent_field_and_nulls():
    r = np.array([[1, 0, 0]], complex)
    assert metrics(r, 1j * r)["phase_p95_deg"] == pytest.approx(90)
    assert metrics(r, np.roll(r, 1))["polarization_error"] == pytest.approx(1)
    assert metrics(r, 0 * r)["phase_p95_deg"] is None
    assert not metrics(0 * r, r)["verified"]


@pytest.mark.parametrize("source,n", [("wave", 1), ("wave", 65), ("CDL-C", 6)])
def test_file_roundtrip(tmp_path, source, n):
    feeds = [
        feed(
            [2 + i * 0.01, i % 2, i % 3],
            ["V", "H", "+45", "-45", "RHCP", "LHCP"][i % 6],
        )
        for i in range(n)
    ]
    cfg = dict(
        source=source,
        feeds=feeds,
        frequency_mhz=3500,
        bandwidth_mhz=100,
        radius_m=0.1,
        speed_mps=5,
        spread_ns=100,
        polarization="V",
        azimuth=0,
        elevation=0,
    )
    generate(cfg, tmp_path)
    with zipfile.ZipFile(tmp_path / "study.zip") as z:
        m = json.loads(z.read("manifest.json"))
        assert m["offline_only"] and m["formal_verdict"] is None
        assert len(m["files"]) == n * (4 if source == "CDL-C" else 1)
        assert [r["frequency_mhz"] for r in m["results"]] == [3450, 3500, 3550]
        assert all(
            r["margin_db"] is None and len(r["feed_power"]) == n for r in m["results"]
        )
        assert sum(m["results"][1]["feed_power"]) > 0
        if source == "CDL-C":
            row = z.read(m["files"][0]["file"]).splitlines()[12]
            assert max(map(float, row.split()[::3])) == pytest.approx(865.23)
        for row in m["files"]:
            data = z.read(row["file"])
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
            assert len(data.splitlines()) == 12 + m["frames"]
        assert set(map(tuple, m["fit_m"])).isdisjoint(map(tuple, m["check_m"]))
    with pytest.raises(ValueError, match="位于所有"):
        generate(dict(cfg, radius_m=2.1), tmp_path)


def test_mpdb_weak_field_and_short_column(tmp_path, monkeypatch):
    data = {
        ("LINK", k): np.array([int(k == "FREQUENCY") * 3500000000])
        for k in ["FRAME_ID", "TX_ANT", "RX_ANT", "LINK_ID", "FREQUENCY"]
    }
    data.update(
        {("CHANNEL", k): np.zeros((2, 1), np.float32) for k in ["AOA", "DELAY", "ZOA"]}
    )
    data["CHANNEL", "ZOA"][:] = 90
    data["CHANNEL", "LINK_ID"] = np.zeros(2, dtype=int)
    data["CHANNEL", "POLAR"] = np.array([[np.eye(2)]] * 2, np.complex64)
    data["CHANNEL", "JONES_T"] = np.array([[[[1], [0]]]] * 2, np.complex64)
    data["CHANNEL", "FADE_L"] = np.full((2, 1), 1e-23, np.float32)
    data["CHANNEL", "PHASE"] = np.ones((2, 1), np.complex64)
    monkeypatch.setattr(
        "mimo_ota_simulator.chamber_study.read_columns", lambda _: (data, "offline")
    )
    cfg = dict(
        source="MPDB",
        feeds=[feed([2, 0, 0], "V")],
        frequency_mhz=3500,
        bandwidth_mhz=100,
        radius_m=0.01,
    )
    generate(cfg, tmp_path)
    with zipfile.ZipFile(tmp_path / "study.zip") as z:
        m = json.loads(z.read("manifest.json"))
        assert 3.9e-46 < m["results"][1]["feed_power"][0] < 4.1e-46
    data["CHANNEL", "LINK_ID"] = np.zeros(1, dtype=int)
    with pytest.raises(ValueError, match="行数"):
        generate(cfg, tmp_path)
