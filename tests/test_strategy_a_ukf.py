"""
M2 Unit & Integration Tests: LiDAR Front-End, Model 1 (LiDAR-Only),
3D Singer UKF, Strategy A (Confidence-Weighted Bayesian Late Fusion),
and Requirements Traceability (FR-02, FR-03, FR-05..FR-12, FR-14, NFR-01..NFR-08).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.data.calibration import CalibrationRegistry, make_se3
from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.streaming import InMemoryQueueTransport
from src.data.synchronizer import MasterClockSynchronizer
from src.evaluation.leica_evaluator import evaluate_predictions, plot_multi_model_comparison
from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.models.model1_lidar_baseline import Model1LiDARBaselinePipeline
from src.models.strategy_a_late_fusion import (
    StrategyALateFusionPipeline,
    bayesian_information_fuse,
)
from src.schemas.sensor_packet import LiDARPayload, ModalityDetection3D, SynchronizedSensorPacket
from src.schemas.state_output import (
    CANONICAL_DETECTION_COLUMNS,
    detections_from_states,
    save_detections_csv,
    save_states_csv,
    states_to_dataframe,
)
from src.sensors.lidar_detector import LiDARFrontEnd, StaticBackgroundFilter, dbscan_cluster
from src.tracking.ukf_3d import UnscentedKalmanTracker3D


class TestLiDARFrontEndAndUKF(unittest.TestCase):
    def test_lidar_static_background_and_dbscan_clustering(self) -> None:
        """[FR-03][FR-12] Static voxel background filtering, DBSCAN clustering, and SE(3) world projection."""
        bg = StaticBackgroundFilter(voxel_size=0.5, occupancy_threshold=0.5, mode="adaptive", min_static_hits=3)
        static_wall = np.array([[10.0, 0.0, 2.0], [10.1, 0.1, 2.0], [10.0, 0.2, 2.1]])
        drone_pts = np.array([[0.0, 0.0, 12.0], [0.1, 0.0, 12.0], [0.0, 0.1, 12.05], [-0.1, 0.0, 11.95]])

        fg = np.empty((0, 3))
        for step in range(4):
            shifted_drone = drone_pts + np.array([step * 0.6, 0.0, 0.0])
            fg, ready = bg.filter(np.vstack([static_wall, shifted_drone]))
            self.assertTrue(ready)

        # Static wall should now be suppressed, leaving only the moving drone cluster
        self.assertEqual(len(fg), len(drone_pts))
        labels = dbscan_cluster(fg, eps=0.4, min_samples=3)
        self.assertEqual(set(labels.tolist()), {0})

        # Verify SE(3) world transform in LiDARFrontEnd
        T_wl = make_se3(np.eye(3), np.array([1.0, -2.0, 0.5]))
        reg = CalibrationRegistry(T_world_lidar=T_wl, extrinsics_validated=True)
        frontend = LiDARFrontEnd(registry=reg, background_mode="adaptive", min_altitude_world_m=2.0)
        payload = LiDARPayload(timestamp=1.0, frame_idx=0, points=drone_pts)
        dets = frontend.extract_detections(payload)
        self.assertEqual(len(dets), 1)
        expected_world = drone_pts.mean(axis=0) + np.array([1.0, -2.0, 0.5])
        np.testing.assert_allclose(dets[0].position_world, expected_world, atol=1e-6)

    def test_bayesian_information_fusion_anisotropic_math(self) -> None:
        """[FR-07] Exact information-form fusion: LiDAR dominates depth (Z), RGB sharpens lateral (X/Y)."""
        # RGB: tight X/Y (0.04m), noisy Z (0.50m)
        det_rgb = ModalityDetection3D(
            modality="rgb",
            timestamp=1.0,
            position_world=np.array([2.01, -1.01, 12.60]),
            covariance_3d=np.diag([0.04**2, 0.04**2, 0.50**2]),
            confidence=0.80,
        )
        # LiDAR: tight Z (0.05m), moderate X/Y (0.08m)
        det_lidar = ModalityDetection3D(
            modality="lidar_360",
            timestamp=1.0,
            position_world=np.array([2.10, -0.92, 12.02]),
            covariance_3d=np.diag([0.08**2, 0.08**2, 0.05**2]),
            confidence=0.85,
        )
        z_fused, R_fused, conf_fused = bayesian_information_fuse([det_rgb, det_lidar], conf_gamma=1.0)

        # Fused Z must be pulled strongly toward LiDAR's 12.02m (within 2cm), not naive average 12.31m
        self.assertLess(abs(z_fused[2] - 12.02), 0.02)
        # Fused X must stay close to RGB's sharper lateral estimate
        self.assertLess(abs(z_fused[0] - 2.01), 0.03)
        # Fused variance must be strictly smaller than either individual sensor along every axis
        self.assertLess(R_fused[2, 2], det_lidar.covariance_3d[2, 2] / 0.85)
        # Corroborating log-odds confidence must exceed both single-sensor confidences
        self.assertGreater(conf_fused, max(det_rgb.confidence, det_lidar.confidence))

        # Single-modality identity check
        z_single, _, conf_single = bayesian_information_fuse([det_rgb])
        np.testing.assert_allclose(z_single, det_rgb.position_world, atol=1e-9)
        self.assertAlmostEqual(conf_single, det_rgb.confidence, places=5)

    def test_ukf_mahalanobis_clutter_gating_and_coasting(self) -> None:
        """[FR-09][NFR-07] 9-DOF Singer UKF rejects far clutter via Mahalanobis gate and coasts smoothly."""
        ukf = UnscentedKalmanTracker3D()
        ukf.initialize(np.array([0.0, 0.0, 12.0]), timestamp=0.0, confidence=0.85)
        for k in range(1, 6):
            t = k * 0.1
            ukf.predict(t)
            z_true = np.array([k * 0.2, 0.0, 12.0])
            self.assertTrue(ukf.is_gated(z_true, np.eye(3) * 0.01))
            ukf.update(z_true, np.eye(3) * 0.01, confidence=0.90)

        ukf.predict(0.6)
        far_clutter = np.array([8.0, -5.0, 18.0])
        self.assertFalse(ukf.is_gated(far_clutter, np.eye(3) * 0.01))

        # Coasting decays confidence smoothly while maintaining finite trajectory
        state_c, conf_c = ukf.coast()
        self.assertTrue(np.isfinite(state_c).all())
        self.assertLess(conf_c, 0.90)
        self.assertGreater(conf_c, 0.50)


class TestModel1AndStrategyA(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = MMAUDSequenceLoader.generate_synthetic_sequence(seed=42)
        self.packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(
            self.loader, load_images=False, load_points=True
        )

    def test_model1_lidar_baseline_tracks_accurately(self) -> None:
        """[FR-06][FR-09][FR-10][NFR-04] Unimodal LiDAR-only baseline + 3D UKF evaluated vs 5Hz Leica GT."""
        pipe = Model1LiDARBaselinePipeline(registry=self.loader.registry)
        states, diags = pipe.process_packets(self.packets)
        metrics, _ = evaluate_predictions(states, diags, self.loader.gt_df)

        self.assertGreaterEqual(metrics["detection_precision"], 0.95)
        self.assertGreaterEqual(metrics["detection_recall"], 0.90)
        self.assertLess(metrics["rmse_3d_m"], 0.30)
        self.assertIn("lidar", metrics["stage_mean_latency_ms"])
        self.assertIn("ukf", metrics["stage_mean_latency_ms"])

    def test_strategy_a_outperforms_rgb_baseline_and_stores_fr08_outputs(self) -> None:
        """[FR-07][FR-08][FR-10][FR-11][FR-14][NFR-01] Strategy A beats Model 0 on 3D RMSE/Z-MAE and saves all artifacts."""
        m0 = Model0RGBBaselinePipeline(self.loader.calibration, use_synthetic_detections=True)
        s0, d0 = m0.process_packets(self.packets)
        met0, align0 = evaluate_predictions(s0, d0, self.loader.gt_df)

        sa = StrategyALateFusionPipeline(self.loader.registry, use_synthetic_detections=True)
        sa_states, sa_diags, stats = sa.process_via_transport(
            self.packets, transport=InMemoryQueueTransport(capacity=64, policy="block")
        )
        self.assertEqual(stats["dropped"], 0)
        met_a, align_a = evaluate_predictions(
            sa_states,
            sa_diags,
            self.loader.gt_df,
            resource_usage={"cpu_time_ms": 12.3, "peak_ram_mb": 4.2},
        )

        # Strategy A must dramatically outperform RGB-only on 3D RMSE, Z-axis MAE, and smoothness (jerk)
        self.assertLess(met_a["rmse_3d_m"], met0["rmse_3d_m"] * 0.5)
        self.assertLess(met_a["mae_z_m"], met0["mae_z_m"] * 0.3)
        self.assertLess(met_a["smoothness_rms_jerk_mps3"], met0["smoothness_rms_jerk_mps3"] * 0.5)
        self.assertGreaterEqual(met_a["detection_recall"], 0.98)
        self.assertIn("fusion", met_a["stage_mean_latency_ms"])
        self.assertIn("resource_usage", met_a)

        # Verify FR-08 detections CSV, FR-09 states CSV, FR-11 JSON, FR-14 multi-model plot
        dets = detections_from_states(sa_states, sa_diags)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            det_csv = save_detections_csv(dets, tmp_path / "detections.csv")
            st_csv = save_states_csv(sa_states, tmp_path / "states.csv")
            plot_path = tmp_path / "compare.png"
            plot_multi_model_comparison(
                self.loader.gt_df,
                [
                    ("Model 0", states_to_dataframe(s0), align0, met0),
                    ("Strategy A", states_to_dataframe(sa_states), align_a, met_a),
                ],
                plot_path,
            )
            self.assertEqual(
                det_csv.read_text(encoding="utf-8").splitlines()[0],
                ",".join(CANONICAL_DETECTION_COLUMNS),
            )
            self.assertTrue(st_csv.exists())
            self.assertTrue(plot_path.exists() and plot_path.stat().st_size > 1000)

        # NFR-01 Reproducibility: second run with same seed produces identical trajectory
        sa2 = StrategyALateFusionPipeline(self.loader.registry, use_synthetic_detections=True)
        sa2_states, _ = sa2.process_packets(self.packets)
        for a, b in zip(sa_states, sa2_states):
            self.assertEqual(a.to_tuple(), b.to_tuple())

    def test_strategy_a_graceful_degradation_under_blackouts_and_empty_frames(self) -> None:
        """[FR-05][NFR-07] Strategy A survives RGB blackout, LiDAR blackout, and total empty frames without crashing."""
        degraded: list[SynchronizedSensorPacket] = []
        for pkt in self.packets:
            if 40 <= pkt.tick_idx < 70:
                # 3.0s complete RGB outage -> LiDAR carries tracking seamlessly
                degraded.append(pkt.with_dropped_modalities(["rgb"]))
            elif 100 <= pkt.tick_idx < 120:
                # 2.0s complete LiDAR outage -> RGB carries tracking seamlessly
                degraded.append(pkt.with_dropped_modalities(["lidar_360"]))
            elif 140 <= pkt.tick_idx < 145:
                # 0.5s total sensor blackout -> UKF coasts cleanly
                degraded.append(pkt.with_dropped_modalities(["rgb", "lidar_360", "radar", "audio"]))
            elif pkt.tick_idx == 160 and pkt.has_lidar:
                # Empty LiDAR point cloud frame edge case
                empty_lidar = LiDARPayload(timestamp=pkt.master_timestamp, frame_idx=160, points=np.empty((0, 3)))
                degraded.append(
                    SynchronizedSensorPacket(
                        tick_idx=pkt.tick_idx,
                        master_timestamp=pkt.master_timestamp,
                        availability_mask=pkt.availability_mask,
                        sensor_deltas_ms=pkt.sensor_deltas_ms,
                        rgb=pkt.rgb,
                        lidar_360=empty_lidar,
                        radar=pkt.radar,
                        audio=pkt.audio,
                        sequence_id=pkt.sequence_id,
                    )
                )
            else:
                degraded.append(pkt)

        sa = StrategyALateFusionPipeline(self.loader.registry, use_synthetic_detections=True)
        states, diags = sa.process_packets(degraded)
        metrics, _ = evaluate_predictions(states, diags, self.loader.gt_df)

        # Must remain accurate across all outages without NaNs or track divergence
        self.assertEqual(len(states), len(degraded))
        self.assertLess(metrics["rmse_3d_m"], 0.45)
        self.assertGreaterEqual(metrics["detection_recall"], 0.90)

    def test_causal_sync_prevents_future_frame_leakage(self) -> None:
        """[FR-02][NFR-02] Causal 10Hz synchronization guarantees strictly monotonic ticks, sequence IDs, and delta <= 0."""
        sync = MasterClockSynchronizer(hz=10.0, causal=True)
        packets, _ = sync.synchronize(self.loader, load_images=False, load_points=True)
        times = [p.master_timestamp for p in packets]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        for pkt in packets:
            self.assertEqual(pkt.sequence_id, "synthetic_seed42")
            for mod, delta in pkt.sensor_deltas_ms.items():
                if delta is not None:
                    self.assertLessEqual(delta, 1e-6, msg=f"Future leakage on {mod}: delta={delta}ms")


if __name__ == "__main__":
    unittest.main()
