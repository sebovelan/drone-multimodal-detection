"""
M3 Unit & Integration Tests: Strategy B — Cross-Modal Attention Feature-Level Fusion.

Verifies:
- [FR-05][FR-07] Strict zero-leakage modality masking (perturbing masked modalities gives bit-for-bit identical output)
- [FR-05][NFR-07] Total sensor blackout stability (all-zero mask -> prior token fallback, zero NaNs)
- [FR-07][FR-08][NFR-07] Clutter / low-confidence false-positive suppression
- [FR-07][NFR-01] Deterministic modality-dropout training convergence & checkpoint reproducibility
- [NFR-03][NFR-04][NFR-06] Modular pipeline swapping across all 4 models via InMemoryQueueTransport & 10Hz RT compliance
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.streaming import InMemoryQueueTransport
from src.data.synchronizer import MasterClockSynchronizer
from src.evaluation.leica_evaluator import evaluate_predictions
from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.models.model1_lidar_baseline import Model1LiDARBaselinePipeline
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline
from src.models.strategy_b_feature_fusion import (
    CrossModalAttentionNet,
    MODALITY_FEAT_DIM,
    PRIOR_FEAT_DIM,
    StrategyBFeatureFusionPipeline,
)
from src.models.train_feature_fusion import train_cross_modal_attention
from src.schemas.sensor_packet import LiDARPayload, RGBPayload, SynchronizedSensorPacket


class TestStrategyBCrossModalAttention(unittest.TestCase):
    def test_cross_modal_attention_strict_mask_isolation(self) -> None:
        """[FR-05][FR-07] Perturbing unavailable modalities yields bit-for-bit identical outputs (zero leakage)."""
        net = CrossModalAttentionNet(seed=123)
        prior = np.array([0.1, -0.2, 0.05, 0.2, 0.2, 0.2, 0.0, 0.85], dtype=np.float64)

        base_feats = np.zeros((3, MODALITY_FEAT_DIM), dtype=np.float64)
        base_feats[0] = [0.05, -0.04, 0.40, 0.05, 0.05, 0.45, 0.3, 0.82, 0.01, 0.02, 0.01, 1.0]
        base_feats[1] = [0.02, -0.01, 0.03, 0.07, 0.07, 0.06, 0.2, 0.88, -0.005, 0.7, 0.5, 1.0]
        base_feats[2] = [0.10, 0.05, -0.05, 0.35, 0.35, 0.35, 0.4, 0.60, 0.0, 0.5, 0.0, 0.0]

        # Test masking out each modality individually with extreme adversarial noise in the masked slot
        for masked_idx in (0, 1, 2):
            mask = np.array([1, 1, 1], dtype=np.uint8)
            mask[masked_idx] = 0

            perturbed = base_feats.copy()
            perturbed[masked_idx] = np.array([1e5, -1e5, 9e4, 1e-4, 1e4, 1e4, 99.0, 0.99, 50.0, 9.0, 9.0, 1.0])

            out_clean = net.forward(prior, base_feats, mask)
            out_pert = net.forward(prior, perturbed, mask)

            np.testing.assert_array_equal(out_clean["delta_pos"], out_pert["delta_pos"])
            np.testing.assert_array_equal(out_clean["fused_cov"], out_pert["fused_cov"])
            np.testing.assert_array_equal(out_clean["attn_weights"], out_pert["attn_weights"])
            np.testing.assert_array_equal(out_clean["axis_gates"], out_pert["axis_gates"])
            self.assertEqual(out_clean["confidence"], out_pert["confidence"])

            # Masked modality must receive strictly 0.0 attention weight and 0.0 axis gate weight
            self.assertEqual(float(out_clean["attn_weights"][masked_idx + 1]), 0.0)
            np.testing.assert_array_equal(out_clean["axis_gates"][masked_idx], np.zeros(3))

    def test_total_blackout_mask_zero_no_nans(self) -> None:
        """[FR-05][NFR-07] All-zero availability_mask falls back safely to motion prior with zero NaNs."""
        net = CrossModalAttentionNet(seed=123)
        prior = np.zeros(PRIOR_FEAT_DIM, dtype=np.float64)
        noisy_feats = np.full((3, MODALITY_FEAT_DIM), 1e4, dtype=np.float64)
        zero_mask = np.array([0, 0, 0], dtype=np.uint8)

        out = net.forward(prior, noisy_feats, zero_mask)
        self.assertTrue(np.isfinite(out["delta_pos"]).all())
        self.assertTrue(np.isfinite(out["fused_cov"]).all())
        self.assertAlmostEqual(float(out["attn_weights"][0]), 1.0, places=6)
        self.assertEqual(float(out["confidence"]), 0.0)

    def test_false_positive_and_clutter_suppression(self) -> None:
        """[FR-07][FR-08][NFR-07] Clutter-only and low-confidence ticks are suppressed (0 false positives)."""
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=6.0, seed=42)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)

        ckpt = Path("models/strategy_b_attention.npz")
        pipe = StrategyBFeatureFusionPipeline(
            registry=loader.registry,
            use_synthetic_detections=True,
            checkpoint_path=ckpt if ckpt.is_file() else None,
            pre_conf_threshold=0.30,
            fusion_conf_threshold=0.50,
            seed=123,
        )

        # Warm up track cleanly on first 20 ticks, then inject 10 ticks containing ONLY far clutter & low-conf RGB
        injected: list[SynchronizedSensorPacket] = list(packets[:20])
        for pkt in packets[20:30]:
            clutter_pts_world = np.array(
                [[12.0, -10.0, 8.0], [12.1, -9.9, 8.05], [11.9, -10.1, 7.95], [12.05, -10.0, 8.1]]
            )
            clutter_lidar = LiDARPayload(
                timestamp=pkt.master_timestamp,
                frame_idx=pkt.tick_idx,
                points=loader.registry.world_to_lidar(clutter_pts_world),
            )
            low_conf_rgb = RGBPayload(
                timestamp=pkt.master_timestamp,
                frame_idx=pkt.tick_idx,
                has_stereo=False,
                synthetic_left_bbox=(100.0, 100.0, 20.0, 15.0, 0.18),  # Below pre_conf_threshold
            )
            injected.append(
                SynchronizedSensorPacket(
                    tick_idx=pkt.tick_idx,
                    master_timestamp=pkt.master_timestamp,
                    availability_mask=np.array([1, 1, 0], dtype=np.uint8),
                    sensor_deltas_ms={"rgb": 0.0, "lidar_360": 0.0, "radar": None},
                    rgb=low_conf_rgb,
                    lidar_360=clutter_lidar,
                    sequence_id=pkt.sequence_id,
                )
            )

        states, diags = pipe.process_packets(injected)
        clutter_diags = diags[20:30]
        false_positives = sum(1 for d in clutter_diags if d.detected)
        self.assertEqual(false_positives, 0, msg="Strategy B must suppress clutter-only & low-conf ticks.")
        self.assertTrue(all(np.isfinite([s.x, s.y, s.z, s.vx, s.vy, s.vz, s.conf]).all() for s in states))

    def test_strategy_b_training_convergence_and_determinism(self) -> None:
        """[FR-07][NFR-01] Modality-dropout training reduces loss and yields deterministic inference."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test_attn.npz"
            _net, report = train_cross_modal_attention(
                output_path=ckpt_path,
                epochs=8,
                lr=0.015,
                seed=123,
                train_seeds=(101,),
            )
            self.assertTrue(ckpt_path.is_file())
            self.assertLess(report["final_conf_bce"], report["initial_conf_bce"])
            self.assertLessEqual(report["final_pos_mse"], report["initial_pos_mse"])

            loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=5.0, seed=42)
            packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)

            p1 = StrategyBFeatureFusionPipeline(loader.registry, use_synthetic_detections=True, checkpoint_path=ckpt_path, seed=123)
            p2 = StrategyBFeatureFusionPipeline(loader.registry, use_synthetic_detections=True, checkpoint_path=ckpt_path, seed=123)
            s1, _ = p1.process_packets(packets)
            s2, _ = p2.process_packets(packets)
            for a, b in zip(s1, s2):
                self.assertEqual(a.to_tuple(), b.to_tuple())

    def test_strategy_b_accuracy_dropout_and_4way_modular_swapping(self) -> None:
        """[FR-05][FR-07][NFR-03][NFR-04][NFR-06][NFR-07] Modular 4-way swapping, accuracy, latency, and blackout resilience."""
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(seed=42)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)

        ckpt = Path("models/strategy_b_attention.npz")
        pipelines = [
            Model0RGBBaselinePipeline(loader.calibration, use_synthetic_detections=True),
            Model1LiDARBaselinePipeline(loader.registry),
            StrategyALateFusionPipeline(loader.registry, use_synthetic_detections=True),
            StrategyBFeatureFusionPipeline(
                loader.registry,
                use_synthetic_detections=True,
                checkpoint_path=ckpt if ckpt.is_file() else None,
                seed=123,
            ),
        ]

        results = {}
        for pipe in pipelines:
            states, diags, stats = pipe.process_via_transport(
                packets, transport=InMemoryQueueTransport(capacity=64, policy="block")
            )
            self.assertEqual(stats["dropped"], 0)
            metrics, _ = evaluate_predictions(states, diags, loader.gt_df)
            results[pipe.name] = metrics

        m0 = results["model0_rgb_baseline"]
        sb = results["strategy_b_feature_fusion"]

        self.assertGreaterEqual(sb["detection_precision"], 0.99)
        self.assertGreaterEqual(sb["detection_recall"], 0.96)
        self.assertLess(sb["rmse_3d_m"], m0["rmse_3d_m"] * 0.25)
        self.assertLess(sb["mae_z_m"], m0["mae_z_m"] * 0.15)
        self.assertLess(sb["smoothness_rms_jerk_mps3"], m0["smoothness_rms_jerk_mps3"] * 0.4)
        self.assertEqual(sb["realtime_10hz_compliance_rate"], 1.0)
        self.assertIn("attention", sb["stage_mean_latency_ms"])

        # Blackout degradation test (3s RGB outage + 2s LiDAR outage + 0.5s total blackout)
        degraded = []
        for pkt in packets:
            if 40 <= pkt.tick_idx < 70:
                degraded.append(pkt.with_dropped_modalities(["rgb"]))
            elif 100 <= pkt.tick_idx < 120:
                degraded.append(pkt.with_dropped_modalities(["lidar_360"]))
            elif 140 <= pkt.tick_idx < 145:
                degraded.append(pkt.with_dropped_modalities(["rgb", "lidar_360", "radar", "audio"]))
            else:
                degraded.append(pkt)

        sb_pipe = StrategyBFeatureFusionPipeline(
            loader.registry,
            use_synthetic_detections=True,
            checkpoint_path=ckpt if ckpt.is_file() else None,
            seed=123,
        )
        s_deg, d_deg = sb_pipe.process_packets(degraded)
        met_deg, _ = evaluate_predictions(s_deg, d_deg, loader.gt_df)
        self.assertLess(met_deg["rmse_3d_m"], 0.45)
        self.assertGreaterEqual(met_deg["detection_precision"], 0.98)


if __name__ == "__main__":
    unittest.main()
