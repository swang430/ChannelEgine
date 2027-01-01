
import pytest
import numpy as np
import os
from unittest.mock import patch
from mimo_ota_simulator.data_models import ChamberConfig, TargetChannelConfig, AntennaArrayConfig
from mimo_ota_simulator.simulator import MIMO_OTA_Simulator
from channel_model_38901.common.data_models import EngineCluster

class TestCoreAlgorithms:
    @pytest.fixture
    def simulator(self):
        return MIMO_OTA_Simulator()

    def test_calculate_weights_for_cluster(self, simulator):
        """
        Tests the new weight calculation based on Gaussian distribution for Angle Spread.
        """
        chamber_config = ChamberConfig(num_probes=16, dual_polarized=False, distribution='ring', radius_m=1)
        # A cluster with a clear direction and some spread
        cluster = EngineCluster(aoa_phi=45.0, as_aoa=10.0) # AoA=45 deg, AS=10 deg

        weights = simulator._calculate_weights_for_cluster(cluster, chamber_config, num_candidate_probes=4)
        
        # Probe 2 is at 360/16 * 2 = 45 degrees, so it should have the highest weight
        probe_2_weight = weights[2, 0]
        # Probes 1 and 3 are neighbors
        probe_1_weight = weights[1, 0]
        probe_3_weight = weights[3, 0]
        
        assert weights.shape == (16, 1)
        assert np.isclose(np.sum(weights), 1.0) # Weights should be normalized
        assert probe_2_weight > probe_1_weight
        assert probe_2_weight > probe_3_weight
        assert np.count_nonzero(weights) == 4 # Exactly 4 probes should have weight

    def test_get_g_tx_from_h_matrix(self, simulator):
        h_matrix = np.array([[1+1j, 2+2j, 3+3j], [4+4j, 5+5j, 6+6j]])
        g_tx = simulator._get_g_tx_from_h_matrix(h_matrix)
        assert g_tx.shape == (1, 3)
        assert np.array_equal(g_tx, np.array([[1+1j, 2+2j, 3+3j]]))

class TestFullSimulation:
    @pytest.fixture
    def default_configs(self):
        chamber_config = ChamberConfig(
            num_probes=16,
            dual_polarized=True,
            distribution='ring',
            radius_m=1.5
        )
        channel_config = TargetChannelConfig(
            tx_antenna=AntennaArrayConfig(num_cols=4),
            rx_antenna=AntennaArrayConfig(num_cols=2)
        )
        return chamber_config, channel_config

    @patch("mimo_ota_simulator.channel_builders.ChannelSimulator")
    def test_pinv_synthesis_and_config_passing(self, mock_sim_class, default_configs):
        """固定一束来波，核对标准信道构建器和 OTA 重建使用的收发朝向。"""
        chamber_config, channel_config = default_configs
        channel_config.tx_antenna.bearing_deg = 90.0
        channel_config.rx_antenna.bearing_deg = -30.0
        mock_sim = mock_sim_class.return_value
        mock_sim.run.return_value = {
            "clusters": [EngineCluster(aoa_phi=0, aod_phi=0, power=1.0)],
            "lsps": None,
            "pathloss_db": 0.0,
            "is_los": True,
        }

        with pytest.warns(DeprecationWarning, match="pinv"):
            results = MIMO_OTA_Simulator().run(chamber_config, channel_config, synthesis_method="pinv")
        assert results["transmit_mapping_matrix_A"].shape == (32, 4)
        target = results["target_H_matrix"]
        # 线阵列间距 0.5 λ，发射侧相差 -π，接收侧相差 π/2。
        np.testing.assert_allclose(
            target / target[0, 0], np.outer([1, 1j], [1, -1, 1, -1]), rtol=0, atol=1e-12,
        )

        mock_sim_class.assert_called_once_with(
            scenario_name=channel_config.model_name,
            center_frequency_hz=channel_config.center_frequency_hz,
            cluster_model_name=channel_config.cluster_model_name,
            use_median_lsps=channel_config.use_median_lsps,
            scale_to_scenario=channel_config.scale_to_scenario,
            split_subclusters=channel_config.split_subclusters,
            c_ds_ns=channel_config.c_ds_ns,
        )
        mock_sim.set_bs_ue_positions.assert_called_once()
        mock_sim.set_velocities.assert_called_once()
        mock_sim.set_antenna_config.assert_called_once()

        fields = mock_sim.set_antenna_config.call_args.kwargs
        assert fields["tx_bearing_deg"] == 90.0
        assert fields["rx_bearing_deg"] == -30.0

    @patch("mimo_ota_simulator.channel_builders.ChannelSimulator")
    def test_cluster_synthesis(self, mock_sim_class, default_configs):
        chamber_config, channel_config = default_configs
        # Add as_aoa to the mock clusters
        mock_clusters = [
            EngineCluster(aoa_phi=45, as_aoa=5.0, power=1.0, h_matrix=np.ones((2, 4), dtype=complex)),
            EngineCluster(aoa_phi=90, as_aoa=8.0, power=1.0, h_matrix=np.ones((2, 4), dtype=complex) * 2)
        ]
        mock_sim = mock_sim_class.return_value
        mock_sim.run.return_value = {
            'channel_matrix': np.ones((2, 4)),
            'clusters': mock_clusters,
            'lsps': None,
            'pathloss_db': 0.0,
            'is_los': True
        }
        simulator = MIMO_OTA_Simulator()
        with pytest.warns(DeprecationWarning, match="cluster"):
            results = simulator.run(chamber_config, channel_config, synthesis_method='cluster')
        mock_sim.set_antenna_config.assert_called_once()
        assert len(results["clusters"]) == 2
        A = results['transmit_mapping_matrix_A']
        assert A.shape == (32, 4)
        assert np.iscomplexobj(A)

def test_regression_against_golden_file():
    """
    Regression Test: Compares the current output against a pre-computed 'golden' file.
    """
    # 1. Load the golden results
    golden_file_path = 'tests/golden_mimo_ota_results.npz'
    assert os.path.exists(golden_file_path), "Golden file not found. Please generate it first."
    golden_data = np.load(golden_file_path)
    golden_A = golden_data['golden_A']

    # 2. Define the exact same configuration used to generate the golden file
    chamber_config = ChamberConfig(
        num_probes=8,
        dual_polarized=False,
        distribution='ring',
        radius_m=1.0
    )
    channel_config = TargetChannelConfig(
        model_name='UMi-StreetCanyon',
        cluster_model_name='CDL-A',
        center_frequency_hz=3.5e9,
        tx_antenna=AntennaArrayConfig(num_cols=4, array_type='ULA'),
        rx_antenna=AntennaArrayConfig(num_cols=2, array_type='ULA'),
        random_seed=42
    )

    # 3. Run the simulation with the current code
    simulator = MIMO_OTA_Simulator()
    results = simulator.run(chamber_config, channel_config, synthesis_method='cluster')
    current_A = results['transmit_mapping_matrix_A']

    # 4. Assert that the current output matches the golden file
    np.testing.assert_allclose(current_A, golden_A, rtol=1e-6, atol=1e-6)
