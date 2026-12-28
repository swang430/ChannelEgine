"""真实入射射线的统计 PFS。每个分量按物理探头抽取初相，不输入探头固定相位。"""

import math
from dataclasses import dataclass

import numpy as np

from .data_models import ChamberConfig
from .mpdb_incident import IncidentTarget
from .mpdb_plugins import make_response
from .mpdb_plugins.weights import decide_weights, weight_input
from .mpdb_tracks import _identifier
from .probe_mapping import (
    _angular_weights,
    independent_phases,
    probe_angles,
    rotate_probes,
)

METHOD = "mpdb_strict_pfs/1"


@dataclass(frozen=True)
class PfsFrame:
    target: IncidentTarget
    seed: int
    power_share: np.ndarray  # 有效源行 × 物理探头
    phase_rad: np.ndarray  # 独立分量 × 物理探头
    method = METHOD

    @property
    def coefficients(self):
        """有效源行 × 物理探头 × (θ,φ)。源场已含发射端响应和传播相位。"""
        field = self.target.field[:, None, :] * np.sqrt(self.power_share)[:, :, None]
        return rotate_probes(field, self.phase_rad[self.target.component])

    @property
    def feed_power(self):
        """逐发射口各探头两极化的非相干功率和，单次复数叠加的功率需另算。"""
        power = self.target.angular_power
        return np.stack(
            [
                self.power_share[mask].T @ power[mask]
                for mask in (
                    self.target.tx_index == k
                    for k in range(len(self.target.transmitters))
                )
            ]
        )


def _check_chamber(chamber):
    if (
        not chamber.dual_polarized
        or chamber.num_probes < 1
        or not math.isfinite(chamber.radius_m)
        or chamber.radius_m <= 0
    ):
        raise ValueError("需要正半径、至少一个双极化探头的暗室")
    if chamber.calibration_vector is not None:
        raise ValueError("统计 PFS 不接收探头复数校准向量，路径功率补偿请单独登记")


def _original(direction, angles):
    x, y, z = direction.T
    az = np.rad2deg(np.arctan2(y, x))
    zenith = np.rad2deg(np.arctan2(np.hypot(x, y), z))
    return _angular_weights(*angles, az, zenith, 2.0, 2.0, 4, incident=True)


def _vectors(angles):
    az, el = angles
    return np.column_stack(
        (np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el))
    )


def gaussian(chamber: ChamberConfig):
    """将原始四候选高斯分配包装成受信策略，只绑定几何，避免角度往返舍入。"""
    _check_chamber(chamber)
    angles = probe_angles(chamber)
    probes = _vectors(angles)
    layout = chamber.distribution

    def decide(packet):
        batch = weight_input(packet)
        a = batch.arrays
        if batch.header["array_type"] != layout or not np.array_equal(
            a["probe_direction"], probes
        ):
            raise ValueError("功率策略绑定的探头几何不一致")
        return make_response(
            packet,
            {
                "row_keys": a["row_keys"],
                "power_share": _original(a["direction"], angles),
            },
        )

    return decide


def power_shares(
    target: IncidentTarget,
    chamber: ChamberConfig,
    *,
    weights=None,
    weight_batch_size=2048,
):
    """逐源行分配功率。未指定策略时沿用原先的 2° 高斯映射。"""
    _check_chamber(chamber)
    angles = probe_angles(chamber)
    if weights is None:
        return _original(target.direction, angles)
    return decide_weights(
        target.frame_id,
        target.row_ids,
        target.direction,
        chamber.distribution,
        _vectors(angles),
        weights,
        weight_batch_size,
    )


def phase_stream(seed):
    if not _identifier(seed):
        raise ValueError("PFS 种子须为非负整数")
    return np.random.Generator(np.random.PCG64(int(seed)))


def synthesize_frame(
    target: IncidentTarget,
    chamber: ChamberConfig,
    *,
    seed: int,
    weights=None,
    weight_batch_size=2048,
) -> PfsFrame:
    """单个独立场景的源帧。沿路线不可逐帧重新播种。"""
    shares = power_shares(
        target, chamber, weights=weights, weight_batch_size=weight_batch_size
    )
    components = target.component.max(initial=-1) + 1
    phases = independent_phases(
        phase_stream(seed), (components, chamber.num_probes), start=0.0
    )
    return PfsFrame(target, int(seed), shares, phases)
