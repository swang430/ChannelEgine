"""P2-212。固定方向，分别锁定坐标、发射相位、探头到接收端及最终响应。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from channel_model_38901.common.data_models import EngineCluster
from channel_model_38901.common.geometry import get_antenna_positions
from channel_model_38901.simulator import ChannelSimulator
from mimo_ota_simulator.data_models import (
    AntennaArrayConfig,
    ChamberConfig,
    ProbePosition,
    TargetChannelConfig,
    UniversalChannelProfile,
)
from mimo_ota_simulator.simulator import MIMO_OTA_Simulator


_FREQ = 3.5e9
_WL = 3e8 / _FREQ


@pytest.mark.parametrize("kind,rows", [("ULA", 1), ("URA", 2)])
@pytest.mark.parametrize("angles", [(0, 0, 0), (30, 0, 0), (90, 0, 0), (-32, 17, 23)])
def test_element_positions_differ_only_by_translation(kind, rows, angles):
    bearing, tilt, slant = angles
    antenna = AntennaArrayConfig(
        array_type=kind, num_rows=rows, num_cols=4, spacing_h=0.5, spacing_v=0.7,
        bearing_deg=bearing, downtilt_deg=tilt, slant_deg=slant,
    )
    # 独立按面板列沿 +y、行沿 +z 编号。不能只验证两个入口碰巧相同。
    local = [[0, 0.5 * c, 0.7 * r] for r in range(rows) for c in range(4)]
    expected = Rotation.from_euler("ZYX", angles, degrees=True).apply(local) * _WL
    target = get_antenna_positions(kind, rows, 4, 0.5 * _WL, 0.7 * _WL, *angles)
    ota = MIMO_OTA_Simulator._calculate_dut_antenna_positions(antenna, _WL)
    np.testing.assert_allclose(target, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(ota, expected - expected.mean(axis=0), atol=1e-14, rtol=0)
    np.testing.assert_allclose(ota - ota[0], target, atol=1e-14, rtol=0)


def _direction(azimuth):
    phi = np.deg2rad(azimuth)
    return np.array([np.cos(phi), np.sin(phi), 0.0])


def _unit(value):
    assert np.all(np.abs(value) > 1e-14)
    return value / np.abs(value)


@pytest.mark.parametrize("method", ["ray", "strict_pfs"])
@pytest.mark.parametrize(
    "aoa,aod,bearing",
    # AOD=45° 时两种基准的发射投影相同，单独暴露接收通路的错误。
    [(0, 90, 0), (90, 0, 0), (0, 45, 0), (0, 30, 90), (50, -25, 30)],
)
def test_fixed_wave_matches_target_across_tx_probe_rx(method, aoa, aod, bearing):
    # 单束、单探头隔离几何响应。相位比消去公共初相，不需要实测探头相位。
    # 512 λ 的仿真半径使两阵元间球面波与平面波的相位差误差小于 1e-6 rad。
    chamber = ChamberConfig(
        num_probes=1, distribution="custom", radius_m=512 * 299792458.0 / _FREQ,
        probe_positions=[ProbePosition(azimuth_deg=aoa, elevation_deg=0.0)],
    )
    tx = AntennaArrayConfig(num_cols=2, bearing_deg=-bearing)
    rx = AntennaArrayConfig(num_cols=2, bearing_deg=bearing)
    channel = TargetChannelConfig(
        center_frequency_hz=_FREQ, tx_antenna=tx, rx_antenna=rx, input_mode="custom",
    )
    profile = UniversalChannelProfile(
        center_frequency_hz=_FREQ, pathloss_db=0.0, ue_velocity=np.zeros(3),
        clusters=[EngineCluster(power=1.0, aoa_phi=aoa, aod_phi=aod)],
    )
    model = ChannelSimulator("UMa", _FREQ)
    model.set_antenna_config(1, 2, 1, 2, tx_bearing_deg=-bearing, rx_bearing_deg=bearing)
    target = model.generator._synthesize_plane_wave(_direction(aoa), _direction(aod), _WL)
    # 半波长的线阵，列间相位差为 π·sin(方位角−朝向)。
    rx_step = np.exp(1j * np.pi * np.sin(np.deg2rad(aoa - bearing)))
    tx_step = np.exp(1j * np.pi * np.sin(np.deg2rad(aod + bearing)))
    np.testing.assert_allclose(target, np.outer([1, rx_step], [1, tx_step]), atol=1e-12, rtol=0)

    state = np.random.get_state()
    try:
        np.random.seed(42)
        result = MIMO_OTA_Simulator().synthesize_ota(chamber, channel, profile, method)
    finally:
        np.random.set_state(state)
    a = result["transmit_mapping_matrix_A"]
    b = result["B_matrix"]
    h = result["effective_H_matrix"]
    np.testing.assert_allclose(_unit(a[0]) / _unit(a[0, 0]), target[0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(_unit(b[:, 0]) / _unit(b[0, 0]), target[:, 0], atol=1e-6, rtol=0)
    np.testing.assert_allclose(_unit(h) / _unit(h[0, 0]), target, atol=1e-6, rtol=0)


def test_wifi_spatial_taps_use_same_columns_and_rows():
    chamber = ChamberConfig(num_probes=4, distribution="ring", radius_m=1.5)
    channel = TargetChannelConfig(
        standard="wifi", model_name="Model-B", center_frequency_hz=2.4e9,
        bandwidth_hz=20e6, random_seed=42,
        tx_antenna=AntennaArrayConfig(num_cols=2),
        rx_antenna=AntennaArrayConfig(array_type="URA", num_rows=2, num_cols=2),
    )
    state = np.random.get_state()
    try:
        result = MIMO_OTA_Simulator().run(chamber, channel)
    finally:
        np.random.set_state(state)
    assert result["clusters"]
    for c in result["clusters"]:
        phi_r, theta_r, phi_t, theta_t = np.deg2rad(
            [c.aoa_phi, c.zoa_theta, c.aod_phi, c.zod_theta]
        )
        y_r = np.sin(theta_r) * np.sin(phi_r)
        z_r = np.cos(theta_r)
        y_t = np.sin(theta_t) * np.sin(phi_t)
        response = np.exp(1j * np.pi * np.add.outer([0, y_r, z_r, y_r + z_r], [0, y_t]))
        np.testing.assert_allclose(c.h_matrix / c.h_matrix[0, 0], response, atol=1e-12, rtol=0)
