"""
4-Modality Unit & Integration Tests (RGB, LiDAR, mmWave Radar, 4-Channel Audio).

Verifies:
- 4-slot `[rgb, lidar_360, radar, audio]` packet contract & zero-leakage masking
- mmWave Radar front-end (Doppler + static background + DBSCAN) & Model 2 Radar-Only baseline
- 4-channel Audio front-end (rotor-harmonic presence discrimination + GCC-PHAT DoA) & Model 3 baseline
- 4-modality Strategy A (Bayesian spatial fusion + Audio log-odds corroboration & silence veto)
- 4-modality Strategy B (4-token Cross-Modal Attention strict bit-for-bit `-inf` mask isolation)
"""

from __future__ import annotations

from pathlib import Path
import unittest
import numpy as np

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.synchronizer import MasterClockSynchronizer
from src.evaluation.benchmark_4mod import evaluate_audio_presence
from src.evaluation.leica_evaluator import evaluate_predictions
from src.modalities.audio_detector import AudioFrontEnd
from src.modalities.radar_detector import RadarFrontEnd
from src.models.model2_radar_baseline import Model2RadarBaselinePipeline
from src.models.model3_audio_baseline import Model3AudioBaselinePipeline
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline, bayesian_information_fuse
from src.models.strategy_b_feature_fusion import (
    CrossModalAttentionNet,
    MODALITY_FEAT_DIM,
    NUM_MODALITIES,
    StrategyBFeatureFusionPipeline,
)
from src.schemas.sensor_packet import (
    AudioPayload,
    CANONICAL_MODALITIES,
    ModalityDetection3D,
    RadarPayload,
    SynchronizedSensorPacket,
)


class TestFourModalitySuite(unittest.TestCase):
    def test_four_modality_packet_contract_and_sync(self) -> None:
        self.assertEqual(CANONICAL_MODALITIES, ("rgb", "lidar_360", "radar", "audio"))
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(
            duration_sec=4.0, include_radar=True, include_audio=True, seed=42
        )
        packets, summary = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)
        self.assertEqual(len(packets), 41)
        for mod in CANONICAL_MODALITIES:
            self.assertGreater(summary["modalities"][mod]["available_ticks"], 30)
        dropped = packets[0].with_dropped_modalities(["radar", "audio"])
        self.assertEqual(dropped.mask_tuple[2:], (0, 0))
        self.assertIsNone(dropped.radar)
        self.assertIsNone(dropped.audio)

    def test_radar_frontend_and_unimodal_baseline(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(
            duration_sec=20.0, include_radar=True, include_audio=False, seed=42
        )
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)
        pipe = Model2RadarBaselinePipeline(registry=loader.registry)
        states, diags = pipe.process_packets(packets)
        metrics, _ = evaluate_predictions(states, diags, loader.gt_df)
        self.assertGreaterEqual(metrics["detection_precision"], 0.95)
        self.assertGreaterEqual(metrics["detection_recall"], 0.85)
        self.assertLess(metrics["rmse_3d_m"], 0.35)

    def test_audio_frontend_harmonic_presence_and_gcc_phat_doa(self) -> None:
        fe = AudioFrontEnd(mic_aperture_m=0.20, presence_threshold=0.50)
        fs = 16000
        n = 1600
        t = np.arange(n, dtype=np.float64) / fs
        rng = np.random.default_rng(7)

        # 1. Pure ambient white noise -> low presence confidence (suppressed)
        noise_wf = rng.normal(0.0, 0.03, size=(4, n)).astype(np.float32)
        det_noise = fe.analyze_window(AudioPayload(timestamp=0.0, frame_idx=0, waveform=noise_wf, sample_rate=fs))
        self.assertIsNotNone(det_noise)
        self.assertLess(det_noise.confidence, 0.35)

        # 2. Synthesized 4-channel rotor harmonics arriving from azimuth +45 deg
        az_true = np.deg2rad(45.0)
        u_dir = np.array([np.cos(az_true), np.sin(az_true), 0.3])
        u_dir /= np.linalg.norm(u_dir)
        mic_pos = np.array([[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.1, 0.1, 0.0], [-0.1, 0.1, 0.0]])
        uav_wf = np.zeros((4, n), dtype=np.float32)
        for ch in range(4):
            tau = -float(np.dot(mic_pos[ch], u_dir)) / 343.0
            td = t - tau
            sig = 0.5 * np.sin(2 * np.pi * 180.0 * td) + 0.3 * np.sin(2 * np.pi * 360.0 * td) + 0.15 * np.sin(2 * np.pi * 540.0 * td)
            uav_wf[ch] = (0.35 * sig + rng.normal(0.0, 0.02, size=n)).astype(np.float32)

        det_uav = fe.analyze_window(AudioPayload(timestamp=0.1, frame_idx=1, waveform=uav_wf, sample_rate=fs))
        self.assertIsNotNone(det_uav)
        self.assertGreater(det_uav.confidence, 0.75)
        az_err_deg = abs(np.rad2deg(np.arctan2(np.sin(det_uav.metadata["azimuth_rad"] - az_true), np.cos(det_uav.metadata["azimuth_rad"] - az_true))))
        self.assertLess(az_err_deg, 15.0)

        # 3. Unimodal Audio-Only pipeline on synthetic demo
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=5.0, include_audio=True, seed=42)
        pkts, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=False)
        pipe = Model3AudioBaselinePipeline()
        _states, diags = pipe.process_packets(pkts)
        pres_metrics = evaluate_audio_presence(diags, timing_mode="synthetic")
        self.assertGreaterEqual(pres_metrics["detection_f1"], 0.90)

    def test_strategy_a_audio_log_odds_and_four_modality_fusion(self) -> None:
        det_rgb = ModalityDetection3D("rgb", 1.0, np.array([1.0, 2.0, 12.5]), np.diag([0.05**2, 0.05**2, 0.5**2]), 0.75)
        det_rad = ModalityDetection3D("radar", 1.0, np.array([1.1, 2.1, 12.05]), np.diag([0.25**2, 0.25**2, 0.20**2]), 0.70)

        _, _, conf_no_aud = bayesian_information_fuse([det_rgb, det_rad])
        _, _, conf_pos_aud = bayesian_information_fuse([det_rgb, det_rad], audio_presence_conf=0.92)
        _, _, conf_neg_aud = bayesian_information_fuse([det_rgb, det_rad], audio_presence_conf=0.08)
        self.assertGreater(conf_pos_aud, conf_no_aud)
        self.assertLess(conf_neg_aud, conf_no_aud)

        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=20.0, include_radar=True, include_audio=True, seed=42)
        pkts, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)
        sa = StrategyALateFusionPipeline(loader.registry, use_synthetic_detections=True)
        states, diags = sa.process_packets(pkts)
        met, _ = evaluate_predictions(states, diags, loader.gt_df)
        self.assertLess(met["rmse_3d_m"], 0.12)
        self.assertGreaterEqual(met["detection_f1"], 0.98)

    def test_strategy_b_four_modality_strict_mask_isolation(self) -> None:
        net = CrossModalAttentionNet(seed=123)
        ckpt = Path("models/strategy_b_attention.npz")
        if ckpt.is_file():
            net.load(ckpt)

        prior = np.array([0.1, -0.1, 0.05, 0.2, 0.2, 0.2, 0.0, 0.85], dtype=np.float64)
        base_feats = np.zeros((NUM_MODALITIES, MODALITY_FEAT_DIM), dtype=np.float64)
        base_feats[0] = [0.05, -0.04, 0.40, 0.05, 0.05, 0.45, 0.3, 0.82, 0.01, 0.02, 0.01, 1.0]
        base_feats[1] = [0.02, -0.01, 0.03, 0.07, 0.07, 0.06, 0.2, 0.88, -0.005, 0.7, 0.5, 1.0]
        base_feats[2] = [0.08, 0.06, -0.04, 0.25, 0.25, 0.20, 0.3, 0.72, 0.0, 0.6, 0.3, 1.0]
        base_feats[3] = [0.7, 0.7, 0.1, 0.1, 0.8, 0.9, 0.8, 0.90, 0.0, 0.85, 0.5, 0.45]

        # Test strict bit-for-bit zero leakage for ALL 4 modality slots including Radar (2) & Audio (3)
        for masked_idx in range(NUM_MODALITIES):
            mask = np.ones(NUM_MODALITIES, dtype=np.uint8)
            mask[masked_idx] = 0
            perturbed = base_feats.copy()
            perturbed[masked_idx] = np.full(MODALITY_FEAT_DIM, 1e5, dtype=np.float64)

            out_clean = net.forward(prior, base_feats, mask)
            out_pert = net.forward(prior, perturbed, mask)

            np.testing.assert_array_equal(out_clean["delta_pos"], out_pert["delta_pos"])
            np.testing.assert_array_equal(out_clean["fused_cov"], out_pert["fused_cov"])
            np.testing.assert_array_equal(out_clean["attn_weights"], out_pert["attn_weights"])
            np.testing.assert_array_equal(out_clean["axis_gates"], out_pert["axis_gates"])
            self.assertEqual(out_clean["confidence"], out_pert["confidence"])
            self.assertEqual(float(out_clean["attn_weights"][masked_idx + 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
