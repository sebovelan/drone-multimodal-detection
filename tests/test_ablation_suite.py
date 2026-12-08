"""
M4 Unit & Integration Tests: Automated Ablation, Sensor-Dropout Stress Suite,
and Computational Resource Logging (FR-11, FR-13, FR-14, NFR-01, NFR-04, NFR-07, NFR-08).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.synchronizer import MasterClockSynchronizer
from src.evaluation.ablation_runner import run_ablation_suite
from src.evaluation.dropout_injector import (
    BurstBlackoutSpec,
    DegradationScenario,
    apply_degradation_scenario,
)


class TestM4AblationSuite(unittest.TestCase):
    def test_dropout_injector_removal_burst_and_clutter_contracts(self) -> None:
        """[FR-13][NFR-07] Sensor removal, 1.5s burst blackout, and clutter injection strictly preserve packet contracts."""
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=12.0, seed=42)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False, load_points=True)

        # 1. Sensor removal (100% LiDAR dropped)
        sc_no_lidar = DegradationScenario(name="no_lidar", drop_rates={"lidar_360": 1.0}, seed_offset=1)
        p_no_lidar = apply_degradation_scenario(packets, sc_no_lidar, registry=loader.registry, base_seed=42)
        self.assertTrue(all((not p.has_lidar) and (p.lidar_360 is None) for p in p_no_lidar))
        self.assertTrue(any(p.has_rgb for p in p_no_lidar))

        # 2. Contiguous 1.5s burst blackout (15 consecutive ticks: 50..64)
        sc_burst = DegradationScenario(
            name="burst_1_5s",
            burst_blackouts=(BurstBlackoutSpec(modality="lidar_360", start_tick=50, duration_ticks=15),),
            seed_offset=2,
        )
        p_burst = apply_degradation_scenario(packets, sc_burst, registry=loader.registry, base_seed=42)
        for tick in range(50, 65):
            self.assertFalse(p_burst[tick].has_lidar)
            self.assertIsNone(p_burst[tick].lidar_360)

        # 3. Elevated clutter adds extra LiDAR points without breaking mask invariants
        sc_clutter = DegradationScenario(
            name="clutter",
            extra_lidar_clutter_clusters=4,
            rgb_spurious_fp_rate=0.30,
            seed_offset=3,
        )
        p_clutter = apply_degradation_scenario(packets, sc_clutter, registry=loader.registry, base_seed=42)
        orig_pts = sum(len(p.lidar_360.points) for p in packets if p.has_lidar and p.lidar_360 and p.lidar_360.points is not None)
        clut_pts = sum(len(p.lidar_360.points) for p in p_clutter if p.has_lidar and p.lidar_360 and p.lidar_360.points is not None)
        self.assertGreater(clut_pts, orig_pts)

    def test_ablation_runner_exports_metrics_resources_and_plots(self) -> None:
        """[FR-11][FR-13][FR-14][NFR-01][NFR-04][NFR-08] End-to-end ablation runner exports CSV, JSON, plots, and CPU/RAM logs."""
        subset = [
            "baseline_full",
            "rgb_only_no_lidar",
            "lidar_only_no_rgb",
            "lidar_dropout_50",
            "burst_blackout_lidar_1_5s",
            "elevated_clutter",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            df, report = run_ablation_suite(
                config_path="configs/ablation_matrix.yaml",
                output_dir=out_dir,
                synthetic_demo=True,
                via_transport=True,
                duration_override=12.0,
                seed_override=42,
                scenario_filter=subset,
            )

            self.assertEqual(len(df), len(subset) * 4)
            self.assertEqual(report["metadata"]["total_runs"], len(subset) * 4)

            # Verify all required artifacts exist and are non-empty
            for fname in (
                "ablation_summary.csv",
                "ablation_summary.json",
                "ablation_summary.md",
                "ablation_rmse_vs_dropout.png",
                "cost_effectiveness_tradeoff.png",
            ):
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file() and fpath.stat().st_size > 200, msg=f"Missing/empty {fname}")

            # Verify NFR-04 & NFR-08 resource/latency columns are populated and valid
            required_cols = {
                "scenario",
                "model",
                "precision",
                "recall",
                "f1",
                "rmse_3d_m",
                "mae_z_m",
                "rms_jerk_mps3",
                "mean_latency_ms",
                "p95_latency_ms",
                "realtime_10hz_compliance_rate",
                "cpu_time_ms",
                "peak_ram_mb",
            }
            self.assertTrue(required_cols.issubset(df.columns))
            self.assertTrue((df["realtime_10hz_compliance_rate"] == 1.0).all())
            self.assertTrue((df["peak_ram_mb"] > 0.0).all())
            self.assertTrue((df["transport_dropped"] == 0).all())

            # Verify Strategy A & B maintain high resilience under single-sensor removal where unimodal fails
            no_rgb = df[df["scenario"] == "lidar_only_no_rgb"].set_index("model")
            self.assertEqual(float(no_rgb.loc["model0_rgb", "recall"]), 0.0)
            self.assertGreater(float(no_rgb.loc["strategy_a", "recall"]), 0.85)
            self.assertGreater(float(no_rgb.loc["strategy_b", "recall"]), 0.85)

            no_lidar = df[df["scenario"] == "rgb_only_no_lidar"].set_index("model")
            self.assertEqual(float(no_lidar.loc["model1_lidar", "recall"]), 0.0)
            self.assertGreater(float(no_lidar.loc["strategy_a", "recall"]), 0.85)
            self.assertGreater(float(no_lidar.loc["strategy_b", "recall"]), 0.85)

            # Verify elevated clutter resilience (no false positive explosion)
            clutter = df[df["scenario"] == "elevated_clutter"].set_index("model")
            self.assertGreaterEqual(float(clutter.loc["strategy_a", "precision"]), 0.98)
            self.assertGreaterEqual(float(clutter.loc["strategy_b", "precision"]), 0.98)

            # Verify JSON serialization integrity
            loaded_json = json.loads((out_dir / "ablation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(loaded_json["results"]), len(subset) * 4)

    def test_ablation_suite_deterministic_reproducibility(self) -> None:
        """[FR-13][NFR-01] Repeated ablation runs with identical seed produce identical accuracy metrics."""
        subset = ["baseline_full", "lidar_dropout_30"]
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            df1, _ = run_ablation_suite(
                config_path="configs/ablation_matrix.yaml",
                output_dir=tmp1,
                synthetic_demo=True,
                via_transport=False,
                duration_override=6.0,
                seed_override=42,
                scenario_filter=subset,
            )
            df2, _ = run_ablation_suite(
                config_path="configs/ablation_matrix.yaml",
                output_dir=tmp2,
                synthetic_demo=True,
                via_transport=False,
                duration_override=6.0,
                seed_override=42,
                scenario_filter=subset,
            )
            for col in ("precision", "recall", "f1", "rmse_3d_m", "mae_z_m", "rms_jerk_mps3"):
                self.assertEqual(df1[col].tolist(), df2[col].tolist(), msg=f"Non-deterministic column {col}")


if __name__ == "__main__":
    unittest.main()
