"""Offline, centre-referenced 3D chamber field. Never applies RF-chain calibration."""

import numpy as np

from .imt_probe_bundle import C, directions, polar_basis

# exp(+jwt), antenna looking inward. Jones components in the local theta, phi
# basis of the direction pointing from the sample towards the source.
POL = {
    "V": (1, 0),
    "H": (0, 1),
    "+45": (1, 1),
    "-45": (1, -1),
    "RHCP": (1, 1j),
    "LHCP": (1, -1j),
}


def jones(name):
    if name not in POL:
        raise ValueError("极化未定义")
    v = np.asarray(POL[name], complex)
    return v / np.linalg.norm(v)


def _pattern(feed, look, toward):
    """Rotationally symmetric co-pol power pattern, dB relative to centre."""
    table = feed.get("pattern", "").strip()
    if not table:
        return np.ones(len(look))
    if feed.get("bearing") is None or feed.get("tilt") is None:
        raise ValueError("提供方向图时必须同时填写指向方位和仰角")
    if abs(feed["tilt"]) > 90 or abs(feed["bearing"]) > 360:
        raise ValueError("请核对天线指向方位和仰角")
    try:
        axis, db = np.asarray([line.split(",") for line in table.splitlines()], float).T
    except (ValueError, TypeError) as exc:
        raise ValueError("方向图每行填写离轴角和相对增益，用英文逗号分隔") from exc
    if (
        len(axis) < 2
        or not np.isfinite([axis, db]).all()
        or np.any(np.diff(axis) <= 0)
        or axis[0] < 0
        or axis[-1] > 180
        or np.max(abs(db)) > 200
    ):
        raise ValueError(
            "方向图需至少两行，离轴角在 0 至 180 度间严格递增，增益在 ±200 dB 内"
        )
    bore = directions([feed["bearing"]], [90 - feed["tilt"]])[0]
    angle = np.degrees(np.arccos(np.clip(np.vstack([toward, look]) @ bore, -1, 1)))
    if angle.min() < axis[0] - 1e-6 or angle.max() > axis[-1] + 1e-6:
        raise ValueError("方向图未覆盖测试区和中心的全部离轴角，不外推")
    gain = np.interp(angle, axis, db)
    return 10 ** ((gain[1:] - gain[0]) / 20)


def response(feeds, points, frequency_hz):
    """E[x,xyz,port], transverse far-zone radiation with spherical spreading.

    Project a fixed centre Jones vector onto the local transverse plane.
    The scalar pattern and propagation phase are referenced to the DUT
    centre. This is not an electromagnetic near-field or chamber wall solver.
    """
    points = np.asarray(points, float)
    if (
        not feeds
        or points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not np.isfinite(frequency_hz)
        or frequency_hz <= 0
    ):
        raise ValueError("馈口、采样点或频率无效")
    result = []
    for feed in feeds:
        p = np.asarray(feed["position_m"], float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("需要每支天线相对于测试中心的三维坐标")
        r = np.linalg.norm(p)
        v = points - p
        dist = np.linalg.norm(v, axis=1)
        if r < 1e-6 or np.any(dist < 1e-6):
            raise ValueError("相位中心与采样点重合")
        az = np.degrees(np.arctan2(p[1], p[0]))
        zen = np.degrees(np.arccos(np.clip(p[2] / r, -1, 1)))
        basis = jones(feed["polarization"]) @ polar_basis([az], [zen])[0]
        look = v / dist[:, None]
        normal = basis - (look @ basis)[:, None] * look
        norm = np.linalg.norm(normal, axis=1)
        if np.any(norm < 1e-9):
            raise ValueError("局部极化轴退化，请核对位置")
        gain = _pattern(feed, look, -p / r)
        phase = np.exp(-2j * np.pi * frequency_hz / C * (dist - r))
        result.append((gain * r / dist * phase / norm)[:, None] * normal)
    return np.stack(result, axis=-1)


def grid(radius):
    # Independent inner and outer validation points, not used to obtain weights.
    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    ) / np.sqrt(3)
    fit = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]) * radius * 0.7
    return fit, np.vstack([corners * 0.5, corners]) * radius


def metrics(reference, recovered):
    """Input rows per (frame, tx); columns are point-major XYZ field samples."""
    a, b = (v.reshape(len(v), -1, 3) for v in (reference, recovered))
    energy = np.sum(abs(a) ** 2)
    if energy <= 0:
        return {"verified": False}
    power = np.sum(abs(b) ** 2)
    # Polarization error is the power outside the target Jones direction.
    ra, rb = (np.sum(abs(v) ** 2, axis=2) for v in (a, b))
    inner = np.sum(a.conj() * b, axis=2)
    valid = (ra > ra.max() * 1e-12) & (rb > rb.max() * 1e-12)
    mask = valid & (abs(inner) > 1e-12 * np.sqrt(ra * rb))
    phase = np.abs(np.angle(inner[mask], deg=True))
    pol = 1 - abs(inner[valid]) ** 2 / (ra[valid] * rb[valid])

    # Spatial Gram matrix across points, averaged over XYZ, frames and ports.
    def gram(v):
        return np.einsum("tij,tkj->ik", v, v.conj()) / np.sum(abs(v) ** 2)

    return dict(
        verified=True,
        field_nmse=float(np.sum(abs(a - b) ** 2) / energy),
        amplitude_rms_relative=float(
            np.sqrt(np.sum((np.sqrt(ra) - np.sqrt(rb)) ** 2) / energy)
        ),
        energy_ratio=float(power / energy),
        phase_valid=int(len(phase)),
        samples=int(ra.size),
        phase_p95_deg=float(np.percentile(phase, 95)) if phase.size else None,
        polarization_error=float(np.mean(np.clip(pol, 0, 1))) if len(pol) else None,
        correlation_error=float(np.linalg.norm(gram(a) - gram(b))) if power else None,
    )
