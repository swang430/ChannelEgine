"""下行统计 PFS 的源帧目标。仅取同一接收参考位置的天线前入射场。"""

import math
from dataclasses import dataclass
from itertools import combinations
from numbers import Real

import numpy as np

from .channel_comparison import _real
from .mpdb_evolution import _ray_match
from .mpdb_tracks import TrackedFrame, _identifier
from .port_evidence import _directions


@dataclass(frozen=True)
class IncidentTarget:
    frame_id: int
    transmitters: tuple[int, ...]
    receiver: int
    association: str
    physical_identity: str
    # 按非零入射场的源行号升序。component 只在本帧有效，不是簇号或轨迹号。
    row_ids: np.ndarray
    tx_index: np.ndarray
    labels: np.ndarray
    component: np.ndarray
    field: np.ndarray
    direction: np.ndarray
    delay_s: np.ndarray
    silent_rows: np.ndarray

    @property
    def angular_power(self):
        """每一来波方向的 θ、φ 线性功率。相消射线仍各占一行。"""
        return abs(self.field) ** 2

    @property
    def singletons(self):
        """仅在一个发射口出现、或没有足够依据对应的源行。"""
        counts = np.bincount(self.component)
        return self.row_ids[counts[self.component] == 1]

    def polarization_covariance(self):
        """每发射口独立求和，返回 (发射口, θ/φ, θ/φ)。"""
        out = np.zeros((len(self.transmitters), 2, 2), complex)
        for k in range(len(out)):
            z = self.field[self.tx_index == k]
            out[k] = z.T @ z.conj()
        return out

    def tx_covariance(self, offsets_hz):
        """逐频偏、同分量做复外积，跨分量和极化相加。只叠加相对载频的时延相位。"""
        frequency = _real(offsets_hz, "频偏")
        if (
            frequency.ndim != 1
            or not len(frequency)
            or any(isinstance(v, (bool, np.bool_)) for v in offsets_hz)
        ):
            raise ValueError("需要非空一维频偏")
        n = len(self.transmitters)
        result = np.empty((len(frequency), n, n), complex)
        paths = np.zeros((self.component.max(initial=-1) + 1, n, 2), complex)
        with np.errstate(over="ignore", invalid="ignore"):
            for i, hz in enumerate(frequency):
                shift = np.exp(-2j * np.pi * hz * self.delay_s)
                paths[self.component, self.tx_index] = self.field * shift[:, None]
                result[i] = np.einsum("ctq,csq->ts", paths, paths.conj())
        if not np.isfinite(result).all():
            raise ValueError("频偏或发射协方差超出可表示范围")
        return result


def _geometric_labels(links, rows, delay_limit_s, angle_limit_deg):
    # 跨口两两互为唯一近邻。只合并每一对都有直接依据的分量，拒绝链式猜测。
    neighbors = {int(row): {int(row)} for row in rows}
    for a, b in combinations(links, 2):
        x, y, i, j, _ = _ray_match(a, b, "incident", delay_limit_s, angle_limit_deg)
        for u, v in zip(x[2][i].tolist(), y[2][j].tolist(), strict=True):
            neighbors[u].add(v)
            neighbors[v].add(u)
    return [
        min(group) if all(neighbors[v] == group for v in group) else row
        for row, group in neighbors.items()
    ]


def _components(ids):
    # 按最早源行编号。外部编号可以不连续或远大于实际射线数。
    lookup = {}
    return np.fromiter(
        (lookup.setdefault(key, len(lookup)) for key in ids), dtype=np.int64
    )


def incident_target(
    frame: TrackedFrame,
    *,
    transmitters,
    receiver,
    delay_limit_s,
    angle_limit_deg,
    component_by_row=None,
) -> IncidentTarget:
    """消费 track_frames 的一个入射场帧。调用方先确认坐标、同一物理接收位置和发射方向图。

    可提供当前参考位置全部有效源行到物理分量的对应表。来源由调用端核对。
    无表时仅用时延、出入射方向和可用的类型码推定，不把推定当成物理确认。
    """
    if frame.power_basis != "incident":
        raise ValueError("PFS 需要接收天线前的双极化入射场")
    tx = tuple(transmitters)
    if (
        not tx
        or not all(map(_identifier, tx))
        or not _identifier(receiver)
        or tx != tuple(sorted({a for a, _ in frame.links}))
        or any((a, receiver) not in frame.links for a in tx)
    ):
        raise ValueError("发射端口须完整且升序，所有端口使用同一接收参考位置")
    if (
        not all(
            isinstance(v, Real)
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
            for v in (delay_limit_s, angle_limit_deg)
        )
        or angle_limit_deg > 180
    ):
        raise ValueError("时延容差须为有限正数，角度容差须在 (0,180] 度")
    links = [frame.links[a, receiver] for a in tx]
    typed = {"channel_type" in link.rays for link in links}
    if len(typed) != 1:
        raise ValueError("各发射口的类型码须同时存在或同时缺失")
    rows = np.concatenate([link.rays["row_ids"] for link in links])
    field = np.concatenate([link.rays["incident"] for link in links])
    active = (field != 0).any(axis=1)
    order = np.flatnonzero(active)
    order = order[np.argsort(rows[order])]
    ids = rows[order]
    ports = np.repeat(
        np.arange(len(tx)), [len(link.rays["row_ids"]) for link in links]
    )[order]

    def column(key):
        return np.concatenate([link.rays[key] for link in links])[order]

    if component_by_row is None:
        association = "geometry"
        groups = _geometric_labels(links, ids, delay_limit_s, angle_limit_deg)
    else:
        association = "declared"
        if (
            not isinstance(component_by_row, dict)
            or not all(map(_identifier, component_by_row))
            or not all(map(_identifier, component_by_row.values()))
            or component_by_row.keys() != set(ids.tolist())
        ):
            raise ValueError("跨口对应表须逐一覆盖当前参考位置的非零入射行")
        groups = [component_by_row[int(k)] for k in ids]
        if len(set(zip(groups, ports, strict=True))) != len(ids):
            raise ValueError("每个分量在同一发射口只能有一条射线")
        if True in typed:
            types = column("channel_type")
            if len(set(zip(groups, types, strict=True))) != len(set(groups)):
                raise ValueError("跨口对应表将不同类型的射线并为一个分量")

    z = column("zoa")
    direction = _directions(column("aoa") % 360, z)
    direction[(z == 0) | (z == 180), :2] = 0
    return IncidentTarget(
        frame.frame_id,
        tx,
        receiver,
        association,
        "unverified",
        ids,
        ports,
        column("labels"),
        _components(groups),
        field[order],
        direction,
        column("delay"),
        np.sort(rows[~active]),
    )
