"""Regression tests for Model 0 RGB Stereo Baseline + 5Hz Leica MS60 Evaluator."""

from __future__ import annotations

import unittest

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.streaming import InMemoryQueueTransport
from src.data.synchronizer import MasterClockSynchronizer
from src.evaluation.leica_evaluator import evaluate_predictions
from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.schemas.state_output import TrackState3D


class TestModel0RGBBaseline(unittest.TestCase):
    def test_model0_10hz_synthetic_demo_accuracy_and_contract(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(seed=42)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False)

        pipeline = Model0RGBBaselinePipeline(
            calibration=loader.calibration,
            depth_mode="auto",
            use_synthetic_detections=True,
        )
        states, diags = pipeline.process_packets(packets)

        self.assertEqual(len(states), len(packets))
        self.assertEqual(len(diags), len(packets))
        self.assertTrue(all(isinstance(s, TrackState3D) for s in states))

        metrics, aligned = evaluate_predictions(
            states=states,
            diagnostics=diags,
            gt_df=loader.gt_df,
            alignment_method="linear",
            distance_gate_m=2.0,
            timing_mode="synthetic",
        )
        self.assertEqual(len(aligned), len(loader.gt_df))
        self.assertGreaterEqual(metrics["detection_precision"], 0.95)
        self.assertGreaterEqual(metrics["detection_recall"], 0.85)
        self.assertLess(metrics["rmse_3d_m"], 0.70)
        self.assertEqual(metrics["realtime_10hz_compliance_rate"], 1.0)

    def test_model0_via_in_memory_transport_matches_direct(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=5.0, seed=42)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False)

        pipe_direct = Model0RGBBaselinePipeline(loader.calibration, use_synthetic_detections=True)
        states_direct, _ = pipe_direct.process_packets(packets)

        pipe_stream = Model0RGBBaselinePipeline(loader.calibration, use_synthetic_detections=True)
        transport = InMemoryQueueTransport(capacity=16, policy="block")
        states_stream, _, stats = pipe_stream.process_via_transport(packets, transport=transport)

        self.assertEqual(stats["published"], len(packets))
        self.assertEqual(stats["consumed"], len(packets))
        for sd, ss in zip(states_direct, states_stream):
            self.assertEqual(sd.to_tuple(), ss.to_tuple())

    def test_model0_native_30hz_parity_with_legacy_baseline(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(seed=42)
        pipeline = Model0RGBBaselinePipeline(loader.calibration, use_synthetic_detections=True)
        states, diags = pipeline.process_native_rgb(loader)
        metrics, _ = evaluate_predictions(states, diags, loader.gt_df)

        # Matches legacy drone-multimodal-detection synthetic benchmark (~0.487 m RMSE, ~93.8% recall)
        self.assertEqual(metrics["num_ticks"], 601)
        self.assertLess(metrics["rmse_3d_m"], 0.55)
        self.assertGreaterEqual(metrics["detection_recall"], 0.90)


if __name__ == "__main__":
    unittest.main()
