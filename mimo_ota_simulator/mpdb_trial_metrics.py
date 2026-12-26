"""按端口区段和实际输出行核对动态传导候选。指标遵循 mpdb-evaluation-rules/1。"""

from dataclasses import asdict

import numpy as np

from .channel_comparison import _real
from .mpdb_candidates import BANDS, CANDIDATES, SLOTS, Trial, _validate
from .mpdb_conducted import port_phase_errors, responses
from .mpdb_slots import slot_usage


def tap_responses(rows, offsets_hz):
    """由纳秒、实部、虚部三列直接还原各端口复频响，不校正时间或功率。"""
    v = _real(rows, "抽头")
    _validate(v)
    return np.stack(
        [
            responses(
                taps[:, :, 1] + 1j * taps[:, :, 2], taps[:, :, 0] * 1e-9, offsets_hz
            )
            for taps in v
        ]
    )


def _changes(ref, test, baseline):
    # 各行独立归一。某频点相消时该点仍可比较，整行零功率则不进入胜负统计。
    scale = abs(ref).max(axis=1, keepdims=True)
    active = scale[:, 0] > 0
    valid = ref[active]
    norm = scale[active]
    with np.errstate(over="ignore", invalid="ignore"):
        target = (abs(valid) / norm) ** 2
        current = (abs(test[active] - valid) / norm) ** 2
        prior = (abs(baseline[active] - valid) / norm) ** 2
        diff = (current - prior) / target.mean(axis=1, keepdims=True)
    if not np.isfinite(diff).all():
        raise ValueError("逐点评价超出可表示范围")
    return {
        "improved": int(np.count_nonzero(diff < -1e-12)),
        "tied": int(np.count_nonzero(abs(diff) <= 1e-12)),
        "degraded": int(np.count_nonzero(diff > 1e-12)),
        "unverified": ref.size - diff.size,
    }


def _error(ref, test):
    scale = abs(ref).max()
    extra = int(np.count_nonzero(test[~ref.any(axis=1)]))
    if scale == 0:
        return {
            "nmse": None,
            "nmse_db": None,
            "extra_points": extra,
            "status": "fail" if extra else "unverified",
        }
    with np.errstate(over="ignore", invalid="ignore"):
        numerator = np.sum((abs(test - ref) / scale) ** 2)
        ratio = float(numerator / np.sum((abs(ref) / scale) ** 2))
    if not np.isfinite(ratio):
        raise ValueError("带内复响应误差超出可表示范围")
    db = float(10 * np.log10(ratio)) if ratio else None
    return {
        "nmse": ratio,
        "nmse_db": db,
        "extra_points": extra,
        "status": "fail" if extra or (db is not None and db > -20) else "pass",
    }


def band_metrics(reference, candidate, fixed):
    """参考、当前和固定基线均为（端口、时刻、频点）。按最近秩报告整段相位。"""
    ref, test, base = (
        np.asarray(x, dtype=complex) for x in (reference, candidate, fixed)
    )
    if (
        ref.ndim != 3
        or not ref.size
        or any(
            x.shape != ref.shape or not np.isfinite(x).all() for x in (ref, test, base)
        )
    ):
        raise ValueError("三种带内响应必须同形、非空且有限")
    phase = port_phase_errors(ref, test)
    valid = phase[np.isfinite(phase)]
    p95 = None
    if len(valid):
        rank = (95 * len(valid) + 99) // 100 - 1
        p95 = float(np.partition(valid, rank)[rank])
    return {
        "phase_valid": len(valid),
        "phase_excluded": phase.size - len(valid),
        "phase_p95_deg": p95,
        "phase_status": "unverified" if p95 is None else "pass" if p95 <= 5 else "fail",
        "ports": [
            {**_error(r, x), "vs_fixed": _changes(r, x, b)}
            for r, x, b in zip(ref, test, base, strict=True)
        ],
    }


def slot_diagnostics(rows, *, first_row, previous=None):
    """同序槽移动超过 10 ns 且其两端功率占全部两端功率超过 10%，记右端全局行号。"""
    v = _real(rows, "抽头")
    _validate(v[None])
    use = slot_usage(v[:, :, 1] + 1j * v[:, :, 2])
    counts, n = np.unique(use.used_taps, return_counts=True)
    if previous is not None:
        prev = _real(previous, "前段末行")
        if prev.shape != v.shape[1:]:
            raise ValueError("前段末行宽度不符")
        _validate(prev[None, None])
        v = np.concatenate([prev[None], v])
    moved = abs(np.diff(v[:, :, 0], axis=0)) > 10
    amp = np.hypot(v[:, :, 1], v[:, :, 2])
    # 两行必须使用同一功率尺度。
    scale = amp.max(axis=1, keepdims=True)
    scale = np.maximum(scale[:-1], scale[1:])
    scale[scale == 0] = 1
    energy = (amp[:-1] / scale) ** 2 + (amp[1:] / scale) ** 2
    total = energy.sum(axis=1)
    part = (energy * moved).sum(axis=1)
    ratio = np.divide(part, total, out=np.zeros_like(part), where=total > 0)
    start = first_row + int(previous is None)
    return {
        "device_slots": use.device_slots,
        "used_histogram": dict(zip(counts.tolist(), n.tolist(), strict=True)),
        "used_taps": int(use.used_taps.sum()),
        "zero_slots": int(use.zero_slots.sum()),
        "intervals": len(ratio),
        "peak_moved_fraction": float(ratio.max(initial=0.0)),
        "risk_rows": (np.flatnonzero(ratio > 0.10) + start).tolist(),
    }


def _seam(left, right):
    scale = abs(left).max()
    if not scale:
        return None, "fail" if right.any() else "unverified"
    diff = float(np.linalg.norm((right - left) / scale) / np.linalg.norm(left / scale))
    if not np.isfinite(diff):
        raise ValueError("交界相对误差超出可表示范围")
    return diff, "pass" if diff <= 1e-8 else "fail"


def compare_trial(trial: Trial, readback, *, previous=None):
    """与同一次迭代的前段连接。仅接受写入 17 位有效数字后精确还原的四种候选表。"""
    if (previous is None and trial.index != 0) or (
        previous is not None
        and (
            trial.sequence is not previous.sequence
            or previous.ports != trial.ports
            or trial.index != previous.index + 1
            or trial.first_row != previous.first_row + len(previous.times_s)
        )
    ):
        raise ValueError("需要同一轮试验的相邻区段")
    grid = np.concatenate([np.linspace(-bw / 2, bw / 2, 41) for bw in BANDS])
    shape = (len(trial.ports), len(trial.times_s))
    if (
        not np.array_equal(grid, trial.offsets_hz)
        or trial.reference.shape != (*shape, len(grid))
        or set(readback) != set(CANDIDATES)
    ):
        raise ValueError("双带宽参考、候选列表或频率网格不完整")
    observed = {}
    for name in CANDIDATES:
        data = _real(readback[name], "抽头回读")
        if data.shape != (*shape, SLOTS, 3) or not np.array_equal(
            data, trial.rows[name]
        ):
            raise ValueError(f"{name} 的端口、行、槽位或数值与本次写出前不同")
        observed[name] = tap_responses(data, grid)
    by_method = {}
    for name, values in observed.items():
        prev = None if previous is None else previous.rows[name][:, -1]
        slots = [
            slot_diagnostics(
                rows,
                first_row=trial.first_row,
                previous=None if prev is None else prev[i],
            )
            for i, rows in enumerate(readback[name])
        ]
        seam = None
        if previous is not None:
            seam = tap_responses(
                np.stack(
                    (previous.anchors[name][:, 1], trial.anchors[name][:, 0]), axis=1
                ),
                grid,
            )
        bands = {}
        for j, bw in enumerate(BANDS):
            region = slice(j * 41, (j + 1) * 41)
            ref = trial.reference[:, :, region]
            test = values[:, :, region]
            metrics = band_metrics(ref, test, observed["fixed_members"][:, :, region])
            for i, m in enumerate(metrics["ports"]):
                m["vs_split"] = _changes(
                    ref[i], test[i], observed["split_12_12"][i, :, region]
                )
                if name == "guarded_d":
                    m["vs_shared"] = _changes(
                        ref[i], test[i], observed["shared_a"][i, :, region]
                    )
                m["seam_relative"], m["seam_status"] = (
                    (None, "start") if seam is None else _seam(*seam[i, :, region])
                )
            bands[bw] = metrics
        by_method[name] = {"slots": slots, "bands": bands}
    return {
        "index": trial.index,
        "first_row": trial.first_row,
        "rows": len(trial.times_s),
        "ports": trial.ports,
        "moves": [asdict(m) for m in trial.moves],
        "candidates": by_method,
    }
