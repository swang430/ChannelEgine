"""Offline chamber study worker. No hardware loading or path compensation."""

import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from .chamber_field import grid, response, jones, metrics
from .imt_probe_bundle import read_columns, field, port_layout


def _mpdb(path, fc):
    raw, digest = read_columns(path)

    def link(key):
        return raw["LINK", key].ravel()

    def rays(key):
        return raw["CHANNEL", key]

    for table in ("LINK", "CHANNEL"):
        length = len(raw[table, "LINK_ID"])
        for (owner, key), column in raw.items():
            if owner != table:
                continue
            shape = {"POLAR": (1, 2, 2), "JONES_T": (1, 2, 1)}.get(key)
            allowed = [shape] if shape else [(), (1,)]
            if len(column) != length or column.shape[1:] not in allowed:
                raise ValueError(f"{table}.{key} 行数或维度不一致")
            if key.endswith("_ID") and column.dtype.kind not in "iu":
                raise ValueError(f"{table}.{key} 编号应为整数")
    frames = np.unique(link("FRAME_ID"))
    if (
        not len(frames)
        or len(frames) > 2048
        or link("FRAME_ID").dtype.kind not in "iu"
        or not np.array_equal(frames, np.arange(len(frames)))
    ):
        raise ValueError("源帧需从零连续编号，单次离线分析最多 2048 帧")
    if np.any(abs(link("FREQUENCY").astype(float) - fc) > 0.01):
        raise ValueError(f"源载频 {link('FREQUENCY')[0] / 1e6:g} MHz 与本次设置不一致")
    if len(link("LINK_ID")) > 100000 or len(rays("DELAY")) > 3000000:
        raise ValueError("本次离线分析超过链路或射线容量")
    txs, rxs = port_layout(link)
    ids = link("LINK_ID")
    paths = rays("LINK_ID").ravel()
    if len(set(ids)) != len(ids) or not np.isin(paths, ids).all():
        raise ValueError("射线与链路编号不一致")
    if np.any(rays("DELAY") < 0) or np.any((rays("ZOA") < 0) | (rays("ZOA") > 180)):
        raise ValueError("时延或天顶角越界")
    order = np.argsort(paths, kind="stable")
    keys = {
        (f, t): lid
        for f, t, r, lid in zip(link("FRAME_ID"), link("TX_ANT"), link("RX_ANT"), ids)
        if r == rxs[0]
    }

    def sample(frame, tx):
        lid = keys[frame, tx]
        i = order[
            np.searchsorted(paths, lid, sorter=order) : np.searchsorted(
                paths, lid, side="right", sorter=order
            )
        ]
        if not len(i) or len(i) > 100000:
            raise ValueError(f"帧 {frame} 发射端口 {tx} 参考接收位置射线缺失或过多")
        values = (
            rays("POLAR")[i].astype(complex) @ rays("JONES_T")[i].astype(complex)
        ).reshape(-1, 2)
        values *= (
            rays("FADE_L")[i].ravel().astype(complex)
            * rays("PHASE")[i].ravel().astype(complex)
        ).reshape(-1, 1)
        tau = rays("DELAY")[i].ravel().astype(float)
        p = np.sum(abs(values) ** 2, axis=1)
        if not p.sum():
            raise ValueError(f"帧 {frame} 发射端口 {tx} 无有效入射场")
        idx = np.argsort(tau, kind="stable")
        # Match the existing offline equal-energy delay compression. Never
        # reconstruct a terminal power or insert the RX antenna pattern here.
        p = p[idx]
        groups = np.minimum(((np.cumsum(p) - p / 2) / p.sum() * 24).astype(int), 23)
        return (
            rays("AOA")[i].ravel()[idx],
            rays("ZOA")[i].ravel()[idx],
            values[idx],
            tau[idx],
            groups,
        )

    return (
        txs,
        len(frames),
        1,
        24,
        sample,
        dict(
            mpdb_sha256=digest,
            reference_rx=rxs[0],
            clock="仅源帧。1 Hz 为顺序检查占位，不复现运动或多普勒，禁止作为动态播放工程。",
        ),
    )


def _cdl(cfg, fc):
    from channel_model_38901.simulator import ChannelSimulator

    # The generator uses numpy's legacy RNG. Run in the dedicated worker.
    np.random.seed(130)
    sim = ChannelSimulator("UMa", fc, "CDL-C", scale_to_scenario=False)
    sim.set_antenna_config(
        1, 4, 1, 1, tx_element_pattern="Isotropic", rx_element_pattern="Isotropic"
    )
    sim.set_velocities(np.array([[cfg["speed_mps"], 0, 0]]))
    model = sim.params.get_cdl_model_params("CDL-C")
    if hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest() != (
        "ea6d1d9ab2c1b7434b8fb622f45916e2c17fdd5b493240c1fca3e0e28951e73f"
    ):
        raise ValueError("CDL-C 时延表版本不匹配")
    delays = (
        np.asarray([c["delay_ns"] for c in model["clusters"]])
        * cfg["spread_ns"]
        * 1e-12
    )
    rays = sim.generator.export_sos_parameters(include_arrival=True)
    rate = max(100, int(np.ceil(4 * max(abs(r["Doppler_Hz"]) for r in rays))))
    table = {}
    for tx in range(4):
        rows = [r for r in rays if r["Tx_Ant_ID"] == tx]
        if {(r["Cluster_ID"], r["Ray_ID"]) for r in rows} != set(
            np.ndindex(24, 20)
        ) or len(rows) != 480:
            raise ValueError("CDL-C 子径不完整")
        groups = np.array([r["Cluster_ID"] for r in rows])
        weights = np.array([complex(r["Weight_Real"], r["Weight_Imag"]) for r in rows])
        az, zen, fd = (
            np.array([r[k] for r in rows])
            for k in ("Arrival_Azimuth_deg", "Arrival_Zenith_deg", "Doppler_Hz")
        )
        table[tx] = az, zen, weights, fd, groups

    def sample(frame, tx):
        az, zen, weights, fd, groups = table[tx]
        e = (weights * np.exp(2j * np.pi * fd * frame / rate))[:, None] * jones(
            cfg["polarization"]
        )
        return az, zen, e, delays[groups], groups

    return (
        list(range(4)),
        21,
        rate,
        24,
        sample,
        dict(
            seed=130,
            clock="21 个等间隔样本，速度沿 +X，四发单参考点，同极化子径投影，不含交叉极化随机矩阵",
        ),
    )


def _source(cfg, root, fc):
    if cfg["source"] == "MPDB":
        return _mpdb(root / "source.zip", fc)
    if cfg["source"] == "CDL-C":
        return _cdl(cfg, fc)
    if cfg["source"] != "wave":
        raise ValueError("未知目标")

    def sample(frame, tx):
        return (
            np.array([cfg["azimuth"]]),
            np.array([90 - cfg["elevation"]]),
            jones(cfg["polarization"])[None, :],
            np.zeros(1),
            np.zeros(1, dtype=int),
        )

    return [0], 1, 1, 1, sample, dict(clock="静态参考平面波")


def _asc(v, delays, fc, rate):
    n, taps = v.shape
    values = np.stack([delays * 1e9, v.real, v.imag], axis=-1).reshape(n, -1)
    header = (
        f"***** Header *****\n{n} CIRs\n{taps} Taps/CIR\n{fc} Carrier_Frequency\nRoute_Open\n"
        f"CIRUpdateRate_Locked\nCarrierFrequency_Locked\n5 Delay_Resolution\n2 Sample_Density\n{rate} CIR_Update_Rate\n***** Tap data *****\n"
        + "\t".join(["Delay\tRe\tIm"] * taps)
    )
    text = io.StringIO()
    np.savetxt(text, values, header=header, comments="", delimiter="\t", fmt="%.17g")
    text.seek(0)
    got = np.loadtxt(text, skiprows=12, ndmin=2)
    if not np.isfinite(got).all() or not np.array_equal(values, got):
        raise ValueError("ASC 回读不一致")
    return text.getvalue().encode(), got[:, 1::3] + 1j * got[:, 2::3]


def generate(cfg, root):
    fc = cfg["frequency_mhz"] * 1e6
    half = cfg["bandwidth_mhz"] * 5e5
    offsets = [-half, 0.0, half]
    feeds = cfg["feeds"]
    radius = cfg["radius_m"]
    if not (0 < half < fc and 0 < radius <= 20 and 1 <= len(feeds) <= 512):
        raise ValueError("请检查工作点和测试区；单次离线计算支持 1 至 512 个独立馈口")
    if any(np.linalg.norm(f["position_m"]) <= radius for f in feeds):
        raise ValueError("测试区必须位于所有参与天线以内")
    txs, frames, rate, taps, sample, info = _source(cfg, root, fc)
    count = len(txs) * frames
    nf = len(feeds)
    if count * nf * taps > 2000000 or count > 4096 or nf * len(txs) > 4096:
        raise ValueError("计算量超出单次离线分析范围，请缩小分组或分段")
    fit, check = grid(radius)
    train = response(feeds, fit, fc).reshape(-1, nf)
    u, s, vh = np.linalg.svd(train, full_matrices=False)
    # Tikhonov regularization, relative to largest singular value.
    inverse = (vh.conj().T * (s / (s * s + (s[0] * 1e-4) ** 2))) @ u.conj().T
    weights = np.zeros((count, taps, nf), complex)
    delays = np.zeros((count, taps))
    reference = np.empty((3, count, len(check) * 3), complex)
    for row in range(count):
        f, ti = divmod(row, len(txs))
        az, zen, e, tau, groups = sample(f, txs[ti])
        power = np.sum(abs(e) ** 2, axis=1)
        for k in np.unique(groups):
            mask = groups == k
            if not power[mask].sum():
                continue
            delays[row, k] = np.average(tau[mask], weights=power[mask])
            target = field(fit, az[mask], zen[mask], e[mask], fc)
            weights[row, k] = inverse @ target.ravel()
        order = np.argsort(delays[row], kind="stable")
        delays[row] = delays[row, order]
        weights[row] = weights[row, order]
        for j, off in enumerate(offsets):
            reference[j, row] = field(
                check, az, zen, e * np.exp(-2j * np.pi * off * tau[:, None]), fc + off
            ).ravel()

    files, results = [], []
    with zipfile.ZipFile(
        root / "study.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for i, tx in enumerate(txs):
            for k in range(nf):
                name = f"TX{tx}_FEED{k:03d}.asc"
                data, values = _asc(
                    weights[i :: len(txs), :, k], delays[i :: len(txs)], fc, rate
                )
                weights[i :: len(txs), :, k] = values
                archive.writestr(name, data)
                files.append(
                    dict(
                        file=name,
                        tx=tx,
                        feed=k,
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
        for j, off in enumerate(offsets):
            basis = response(feeds, check, fc + off).reshape(-1, nf)
            out = np.einsum("ntf,nt->nf", weights, np.exp(-2j * np.pi * off * delays))
            recovered = out @ basis.T
            p = np.sum(abs(out.reshape(frames, len(txs), nf)) ** 2, axis=1)
            row = dict(
                frequency_mhz=(fc + off) / 1e6,
                feed_power=p.mean(axis=0).tolist(),
                feed_peak=p.max(axis=0).tolist(),
                absolute_dbm=None,
                margin_db=None,
                zones=[],
            )
            for i, r in enumerate([radius / 2, radius]):
                section = slice(24 * i, 24 * (i + 1))
                row["zones"].append(
                    dict(
                        radius_m=r,
                        **metrics(reference[j, :, section], recovered[:, section]),
                    )
                )
            results.append(row)
        manifest = dict(
            format="meta3d.field.v1",
            offline_only=True,
            formal_verdict=None,
            reference="测试中心相对复场，球面传播，标量共极化方向图。空方向图按等向近似，未施加路径校准。",
            power="各发射口单位功率且互不相关，平均值与源帧最大值相对中心单位参考，非调制包络峰值。缺实测转换和设备限值，绝对功率与余量未核验。",
            settings=cfg,
            source_info=info,
            frames=frames,
            tx_ports=txs,
            rate_hz=rate,
            taps=taps,
            files=files,
            results=results,
            fit_m=fit.tolist(),
            check_m=check.tolist(),
            rank=int(np.linalg.matrix_rank(train)),
            regularization_relative=1e-4,
        )
        archive.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2),
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        generate(
            json.loads((folder / "request.json").read_text(encoding="utf-8")), folder
        )
    except (ValueError, KeyError, IndexError, TypeError, zipfile.BadZipFile) as exc:
        (folder / "reason.txt").write_text(
            f"请核对模型和源数据 · {exc}", encoding="utf-8"
        )
        sys.exit(2)
