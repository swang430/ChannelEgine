"""标准模型与逐射线 PFS 共用的三维探头权重和独立相位。"""

import numpy as np


def independent_phases(stream, size, *, start):
    """标准模型按有效馈口取样，MPDB 按独立分量和物理探头取样。"""
    return stream.uniform(start, start + 2 * np.pi, size=size)


def rotate_probes(field, phases):
    """倒数第二轴为探头，末轴保留同一初相下的复向量。"""
    return field * np.exp(1j * phases)[..., None]


def angular_weights(
    chamber,
    azimuth_deg,
    zenith_deg,
    spread_az_deg,
    spread_zenith_deg,
    count=4,
    *,
    incident=False,
):
    """物理探头上的高斯权重。标准模型逐簇调用，入射场按真实射线批量调用。"""
    return _angular_weights(
        *probe_angles(chamber),
        azimuth_deg,
        zenith_deg,
        spread_az_deg,
        spread_zenith_deg,
        count,
        incident=incident,
    )


def probe_angles(chamber):
    """保留原始角度精度，供标准模型和 MPDB 统计 PFS 共用。"""
    n = chamber.num_probes
    if chamber.probe_positions is not None:
        az = np.deg2rad([p.azimuth_deg for p in chamber.probe_positions])
        el = np.deg2rad([p.elevation_deg for p in chamber.probe_positions])
    else:
        az = np.linspace(0, 2 * np.pi, n, endpoint=False)
        el = np.zeros(n)
    return az, el


def _angular_weights(
    az,
    el,
    azimuth_deg,
    zenith_deg,
    spread_az_deg,
    spread_zenith_deg,
    count,
    *,
    incident,
):
    n = len(az)
    # 两个方向均保留原有的平均探头间距下限，水平环阵无需额外展开子径。
    floor = 2 * np.pi / n / 1.5
    sigma_az = max(np.deg2rad(spread_az_deg), floor)
    sigma_el = max(np.deg2rad(spread_zenith_deg), floor)
    a = np.deg2rad(azimuth_deg)
    e = np.deg2rad(90.0 - zenith_deg)
    if incident:
        a, e = a[:, None], e[:, None]
    da = np.abs(az - a)
    da = np.minimum(da, 2 * np.pi - da)
    if incident:
        # 球极处方位无定义，高仰角和方位跨周均不能隐藏真实的来波功率。
        da = np.where((abs(e) == np.pi / 2) | (abs(el) == np.pi / 2), 0, da)
    d2 = (da / sigma_az) ** 2 + ((el - e) / sigma_el) ** 2
    candidates = np.argsort(d2, axis=-1)[..., :count]
    if not incident:
        # 保持已有模型的逐值计算、极弱支持时的归一化阈值及候选顺序。
        weights = np.zeros(n)
        for idx in candidates:
            weights[idx] = np.exp(-0.5 * d2[idx])
        total = weights.sum()
        if total > 1e-9:
            weights /= total
        return weights

    # 平移指数仅用于防止下溢。极点等距的探头共同分摊，避免人为选取一个方位。
    # 全周等价写法经方向向量转换后可能相差几个舍入单位。
    # 先选严格更近的探头，再按物理探头序号填满边界并列项。
    limit = np.take_along_axis(d2, candidates[:, -1:], axis=1)
    tied = np.isclose(d2, limit, rtol=1e-12, atol=1e-12)
    closer = (d2 < limit) & ~tied
    remaining = count - closer.sum(axis=1, keepdims=True)
    polar = abs(e) == np.pi / 2
    keep = closer | (tied & (polar | (tied.cumsum(axis=1) <= remaining)))
    weights = np.where(keep, np.exp(-0.5 * (d2 - d2.min(axis=1, keepdims=True))), 0.0)
    return weights / weights.sum(axis=1, keepdims=True)
