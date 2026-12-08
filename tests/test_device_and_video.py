"""Tests for compute device resolution (`--device`) and side-by-side MP4 demo video export."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import warnings

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.synchronizer import MasterClockSynchronizer
from src.device import resolve_device
from src.evaluation.demo_video import export_demo_video
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline


class TestDeviceAndDemoVideo(unittest.TestCase):
    def test_resolve_device_modes(self) -> None:
        dev_auto, desc_auto = resolve_device("auto")
        self.assertTrue(dev_auto.startswith(("cuda", "mps", "cpu")))
        self.assertTrue(len(desc_auto) > 0)

        dev_cpu, desc_cpu = resolve_device("cpu")
        self.assertEqual(dev_cpu, "cpu")
        self.assertIn("CPU", desc_cpu)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dev_cuda, _ = resolve_device("cuda")
            self.assertTrue(dev_cuda.startswith(("cuda", "cpu")))

        with self.assertRaises(ValueError):
            resolve_device("tpu_invalid")

    def test_export_demo_video_synthetic_mp4(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=2.0, seed=42)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)
        pipe = StrategyALateFusionPipeline(loader.registry, use_synthetic_detections=True)
        states, diags = pipe.process_packets(packets)

        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "test_demo.mp4"
            saved, backend, n_frames = export_demo_video(
                packets=packets,
                states=states,
                diagnostics=diags,
                gt_df=loader.gt_df,
                registry=loader.registry,
                output_path=mp4_path,
                fps=10.0,
                max_frames=10,
            )
            self.assertEqual(saved, mp4_path)
            self.assertEqual(n_frames, 10)
            self.assertTrue(mp4_path.is_file() and mp4_path.stat().st_size > 10_000)
            # Verify valid ISO-BMFF MP4 signature ('ftyp' at bytes 4..8)
            header = mp4_path.read_bytes()[:16]
            self.assertIn(b"ftyp", header, msg=f"Invalid MP4 header from backend {backend}")


if __name__ == "__main__":
    unittest.main()
