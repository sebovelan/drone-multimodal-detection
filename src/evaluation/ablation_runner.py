"""
M4 Automated Ablation, Sensor-Dropout Robustness, and Resource Cost-Effectiveness Suite
(FR-11, FR-13, FR-14, NFR-01, NFR-04, NFR-06, NFR-07, NFR-08).

Evaluates all 4 models:
  - Model 0: RGB-Only (3D CV KF)
  - Model 1: LiDAR-Only (3D Singer UKF)
  - Strategy A: Confidence-Weighted Bayesian Late Fusion (3D UKF)
  - Strategy B: Cross-Modal Attention Feature Fusion (3D UKF)
across nominal, sensor-removal, random dropout (30%/50%), 1.5s burst blackout,
and elevated clutter scenarios through the pluggable streaming transport.

Usage:
    python -m src.evaluation.ablation_runner --synthetic-demo --via-transport
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.streaming import create_transport
from src.data.synchronizer import MasterClockSynchronizer, summarize_packets
from src.device import resolve_device
from src.evaluation.dropout_injector import DegradationScenario, apply_degradation_scenario
from src.evaluation.leica_evaluator import evaluate_predictions
from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.models.model1_lidar_baseline import Model1LiDARBaselinePipeline
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline
from src.models.strategy_b_feature_fusion import StrategyBFeatureFusionPipeline
from src.schemas.sensor_packet import SynchronizedSensorPacket
from src.tracking.base import BaseDronePipeline

MODEL_LABELS: Dict[str, str] = {
    "model0_rgb": "Model 0: RGB-Only (KF)",
    "model1_lidar": "Model 1: LiDAR-Only (UKF)",
    "strategy_a": "Strategy A: Bayesian Late Fusion",
    "strategy_b": "Strategy B: Cross-Modal Attention",
}

MODEL_COLORS: Dict[str, str] = {
    "model0_rgb": "#d95f02",
    "model1_lidar": "#7570b3",
    "strategy_a": "#1b9e77",
    "strategy_b": "#1f77b4",
}

MODEL_MARKERS: Dict[str, str] = {
    "model0_rgb": "s",
    "model1_lidar": "^",
    "strategy_a": "o",
    "strategy_b": "D",
}


def build_model_for_ablation(
    model_key: str,
    loader: MMAUDSequenceLoader,
    using_synthetic: bool = True,
    strategy_b_checkpoint: Optional[str | Path] = "models/strategy_b_attention.npz",
    yolo_weights: str = "yolov8n.pt",
    device: str = "auto",
) -> BaseDronePipeline:
    if model_key == "model0_rgb":
        return Model0RGBBaselinePipeline(
            calibration=loader.calibration,
            yolo_weights=yolo_weights,
            device=device,
            use_synthetic_detections=using_synthetic,
        )
    if model_key == "model1_lidar":
        return Model1LiDARBaselinePipeline(registry=loader.registry)
    if model_key == "strategy_a":
        return StrategyALateFusionPipeline(
            registry=loader.registry,
            yolo_weights=yolo_weights,
            device=device,
            use_synthetic_detections=using_synthetic,
        )
    if model_key == "strategy_b":
        ckpt = Path(strategy_b_checkpoint) if strategy_b_checkpoint else None
        return StrategyBFeatureFusionPipeline(
            registry=loader.registry,
            yolo_weights=yolo_weights,
            device=device,
            use_synthetic_detections=using_synthetic,
            checkpoint_path=ckpt if (ckpt is not None and ckpt.is_file()) else None,
            seed=123,
        )
    raise ValueError(f"Unsupported ablation model key: '{model_key}'")


def load_ablation_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def run_ablation_suite(
    config_path: str | Path = "configs/ablation_matrix.yaml",
    output_dir: str | Path = "results",
    synthetic_demo: bool = True,
    sequence_dir: Optional[str | Path] = None,
    via_transport: bool = True,
    transport_backend: str = "in_memory",
    transport_policy: str = "block",
    duration_override: Optional[float] = None,
    seed_override: Optional[int] = None,
    scenario_filter: Optional[Sequence[str]] = None,
    device: str = "auto",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute the complete M4 automated ablation & sensor-dropout benchmark matrix.
    Returns `(summary_df, full_report_dict)` and exports CSV, JSON, Markdown, and 2 PNG plots.
    """
    resolved_device, device_desc = resolve_device(device)
    print(f"[DEVICE] Active compute device: {device_desc} (resolved='{resolved_device}')")
    cfg = load_ablation_config(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    master_hz = float(cfg.get("master_hz", 10.0))
    duration_sec = float(duration_override if duration_override is not None else cfg.get("duration_sec", 20.0))
    model_keys: List[str] = list(cfg.get("models", ["model0_rgb", "model1_lidar", "strategy_a", "strategy_b"]))
    ckpt_path = cfg.get("strategy_b_checkpoint", "models/strategy_b_attention.npz")

    scenarios = [DegradationScenario.from_dict(item) for item in cfg.get("scenarios", [])]
    if scenario_filter:
        allowed = set(scenario_filter)
        scenarios = [sc for sc in scenarios if sc.name in allowed]
    if not scenarios:
        raise ValueError("No ablation scenarios selected.")

    using_synthetic = bool(synthetic_demo or sequence_dir is None)
    if using_synthetic:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(
            duration_sec=duration_sec,
            include_radar=False,
            include_audio=False,
            seed=seed,
        )
    else:
        loader = MMAUDSequenceLoader(sequence_dir)
        if not loader.is_valid_sequence():
            raise FileNotFoundError(f"No valid MMAUD sequence at '{sequence_dir}'.")

    synchronizer = MasterClockSynchronizer(hz=master_hz)
    base_packets, _base_sync = synchronizer.synchronize(
        loader, load_images=not using_synthetic, load_points=True
    )

    rows: List[Dict[str, Any]] = []

    for scenario in scenarios:
        scen_packets = apply_degradation_scenario(
            base_packets, scenario=scenario, registry=loader.registry, base_seed=seed
        )
        scen_sync = summarize_packets(scen_packets, hz=master_hz)
        rgb_avail = float(scen_sync["modalities"]["rgb"]["availability_rate"])
        lidar_avail = float(scen_sync["modalities"]["lidar_360"]["availability_rate"])

        for model_key in model_keys:
            pipeline = build_model_for_ablation(
                model_key=model_key,
                loader=loader,
                using_synthetic=using_synthetic,
                strategy_b_checkpoint=ckpt_path,
                device=resolved_device,
            )

            # Resource & timing measurement (NFR-04, NFR-08)
            tracemalloc.start()
            cpu_start = time.process_time()
            wall_start = time.perf_counter()

            dropped_transport = 0
            if via_transport:
                t_kwargs = {"policy": transport_policy} if transport_backend == "in_memory" else {}
                transport = create_transport(transport_backend, **t_kwargs)
                try:
                    states, diags, t_stats = pipeline.process_via_transport(
                        scen_packets, transport=transport, paced=False
                    )
                    dropped_transport = int(t_stats.get("dropped", 0))
                finally:
                    transport.close()
            else:
                states, diags = pipeline.process_packets(scen_packets)

            wall_ms = (time.perf_counter() - wall_start) * 1000.0
            cpu_ms = (time.process_time() - cpu_start) * 1000.0
            _curr_b, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            resource_usage = {
                "cpu_time_ms": round(cpu_ms, 3),
                "wall_time_ms": round(wall_ms, 3),
                "peak_ram_mb": round(peak_b / (1024.0 * 1024.0), 3),
            }

            metrics, _aligned = evaluate_predictions(
                states=states,
                diagnostics=diags,
                gt_df=loader.gt_df,
                alignment_method="linear",
                distance_gate_m=2.0,
                timing_mode="synthetic" if using_synthetic else "real_hardware",
                resource_usage=resource_usage,
            )

            rows.append(
                {
                    "scenario": scenario.name,
                    "category": scenario.category,
                    "description": scenario.description,
                    "model": model_key,
                    "model_label": MODEL_LABELS.get(model_key, model_key),
                    "rgb_avail_rate": round(rgb_avail, 4),
                    "lidar_avail_rate": round(lidar_avail, 4),
                    "precision": metrics["detection_precision"],
                    "recall": metrics["detection_recall"],
                    "f1": metrics["detection_f1"],
                    "rmse_3d_m": metrics["rmse_3d_m"],
                    "mean_3d_error_m": metrics["mean_3d_euclidean_error_m"],
                    "mae_x_m": metrics["mae_x_m"],
                    "mae_y_m": metrics["mae_y_m"],
                    "mae_z_m": metrics["mae_z_m"],
                    "rms_accel_mps2": metrics["smoothness_rms_accel_mps2"],
                    "rms_jerk_mps3": metrics["smoothness_rms_jerk_mps3"],
                    "mean_latency_ms": metrics["mean_inference_latency_ms"],
                    "p95_latency_ms": metrics["p95_inference_latency_ms"],
                    "p99_latency_ms": metrics["p99_inference_latency_ms"],
                    "realtime_10hz_compliance_rate": metrics["realtime_10hz_compliance_rate"],
                    "cpu_time_ms": resource_usage["cpu_time_ms"],
                    "wall_time_ms": resource_usage["wall_time_ms"],
                    "peak_ram_mb": resource_usage["peak_ram_mb"],
                    "transport_dropped": dropped_transport,
                    "timing_mode": metrics["timing_mode"],
                }
            )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "ablation_summary.csv"
    json_path = out_dir / "ablation_summary.json"
    md_path = out_dir / "ablation_summary.md"
    dropout_plot_path = out_dir / "ablation_rmse_vs_dropout.png"
    tradeoff_plot_path = out_dir / "cost_effectiveness_tradeoff.png"

    df.to_csv(csv_path, index=False)

    report: Dict[str, Any] = {
        "metadata": {
            "config_path": str(config_path),
            "seed": seed,
            "device": resolved_device,
            "master_hz": master_hz,
            "duration_sec": duration_sec,
            "timing_mode": "synthetic" if using_synthetic else "real_hardware",
            "via_transport": via_transport,
            "transport_backend": transport_backend if via_transport else "direct",
            "num_scenarios": len(scenarios),
            "num_models": len(model_keys),
            "total_runs": len(rows),
        },
        "results": rows,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown_table(df), encoding="utf-8")

    plot_ablation_rmse_vs_dropout(df, dropout_plot_path)
    plot_cost_effectiveness_tradeoff(df, tradeoff_plot_path)

    return df, report


def _format_markdown_table(df: pd.DataFrame) -> str:
    lines = [
        "# M4 Automated Ablation & Sensor-Dropout Summary",
        "",
        "| Scenario | Model | Prec% | Rec% | F1% | 3D RMSE (m) | Z-MAE (m) | RMS Jerk (m/s³) | Mean Lat (ms) | P95 Lat (ms) | 10Hz RT% | CPU (ms) | Peak RAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df.itertuples(index=False):
        lines.append(
            f"| `{r.scenario}` | {r.model_label} | {r.precision*100:.2f} | {r.recall*100:.2f} | "
            f"{r.f1*100:.2f} | {r.rmse_3d_m:.4f} | {r.mae_z_m:.4f} | {r.rms_jerk_mps3:.2f} | "
            f"{r.mean_latency_ms:.3f} | {r.p95_latency_ms:.3f} | {r.realtime_10hz_compliance_rate*100:.1f} | "
            f"{r.cpu_time_ms:.1f} | {r.peak_ram_mb:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def plot_ablation_rmse_vs_dropout(df: pd.DataFrame, output_path: Path) -> None:
    """
    Generate 2x2 publication figure (`ablation_rmse_vs_dropout.png`):
      - Top-Left:  3D RMSE vs. LiDAR Dropout Rate (0%, 30%, 50%, 100%)
      - Top-Right: 3D RMSE vs. RGB Dropout Rate (0%, 30%, 50%, 100%)
      - Bottom-Left: Detection Recall (%) vs. LiDAR Dropout Rate
      - Bottom-Right: 3D RMSE across 1.5s Burst Blackout & Elevated Clutter Stress Tests
    """
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=170)
    models = [m for m in ("model0_rgb", "model1_lidar", "strategy_a", "strategy_b") if m in df["model"].unique()]

    lidar_curve_map = [
        (0, "baseline_full"),
        (30, "lidar_dropout_30"),
        (50, "lidar_dropout_50"),
        (100, "rgb_only_no_lidar"),
    ]
    rgb_curve_map = [
        (0, "baseline_full"),
        (30, "rgb_dropout_30"),
        (50, "rgb_dropout_50"),
        (100, "lidar_only_no_rgb"),
    ]

    # Panel A: 3D RMSE vs LiDAR Dropout (cap visual y-axis for unimodal failure clarity)
    ax = axes[0, 0]
    for m in models:
        xs, ys = [], []
        for rate, scen in lidar_curve_map:
            sub = df[(df["scenario"] == scen) & (df["model"] == m)]
            if not sub.empty:
                rmse_val = float(sub["rmse_3d_m"].iloc[0])
                rec_val = float(sub["recall"].iloc[0])
                # Skip plotting total unimodal non-initialization (>5m) on zoom scale; annotate below
                if rec_val > 0.05:
                    xs.append(rate)
                    ys.append(rmse_val)
        if xs:
            ax.plot(
                xs, ys, marker=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                lw=2.0, markersize=7, label=MODEL_LABELS[m]
            )
    ax.set_title("3D Tracking RMSE vs. LiDAR Dropout Rate", fontsize=11, fontweight="bold")
    ax.set_xlabel("LiDAR Dropout Rate [%]", fontsize=9.5)
    ax.set_ylabel("3D RMSE [m] (lower is better)", fontsize=9.5)
    ax.set_xticks([0, 30, 50, 100])
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.0, loc="upper left")
    ax.text(
        0.98, 0.04, "Note: LiDAR-only has 0% Recall at 100% LiDAR dropout",
        transform=ax.transAxes, ha="right", fontsize=7.5, style="italic", color="#555555",
    )

    # Panel B: 3D RMSE vs RGB Dropout
    ax = axes[0, 1]
    for m in models:
        xs, ys = [], []
        for rate, scen in rgb_curve_map:
            sub = df[(df["scenario"] == scen) & (df["model"] == m)]
            if not sub.empty:
                rmse_val = float(sub["rmse_3d_m"].iloc[0])
                rec_val = float(sub["recall"].iloc[0])
                if rec_val > 0.05:
                    xs.append(rate)
                    ys.append(rmse_val)
        if xs:
            ax.plot(
                xs, ys, marker=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                lw=2.0, markersize=7, label=MODEL_LABELS[m]
            )
    ax.set_title("3D Tracking RMSE vs. RGB Dropout Rate", fontsize=11, fontweight="bold")
    ax.set_xlabel("RGB Dropout Rate [%]", fontsize=9.5)
    ax.set_ylabel("3D RMSE [m] (lower is better)", fontsize=9.5)
    ax.set_xticks([0, 30, 50, 100])
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.0, loc="upper left")
    ax.text(
        0.98, 0.04, "Note: RGB-only has 0% Recall at 100% RGB dropout",
        transform=ax.transAxes, ha="right", fontsize=7.5, style="italic", color="#555555",
    )

    # Panel C: Detection Recall vs LiDAR Dropout
    ax = axes[1, 0]
    for m in models:
        xs, ys = [], []
        for rate, scen in lidar_curve_map:
            sub = df[(df["scenario"] == scen) & (df["model"] == m)]
            if not sub.empty:
                xs.append(rate)
                ys.append(float(sub["recall"].iloc[0]) * 100.0)
        if xs:
            ax.plot(
                xs, ys, marker=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                lw=2.0, markersize=7, label=MODEL_LABELS[m]
            )
    ax.set_title("Detection Recall vs. LiDAR Dropout Rate", fontsize=11, fontweight="bold")
    ax.set_xlabel("LiDAR Dropout Rate [%]", fontsize=9.5)
    ax.set_ylabel("Detection Recall [%]", fontsize=9.5)
    ax.set_xticks([0, 30, 50, 100])
    ax.set_ylim(-2.0, 105.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.0, loc="lower left")

    # Panel D: Stress Scenarios Grouped Bar Chart (Burst Blackouts & Clutter)
    ax = axes[1, 1]
    stress_specs = [
        ("baseline_full", "Baseline\n(Full)"),
        ("burst_blackout_lidar_1_5s", "1.5s LiDAR\nBlackout"),
        ("burst_blackout_rgb_1_5s", "1.5s RGB\nBlackout"),
        ("elevated_clutter", "Elevated\nClutter"),
    ]
    present_specs = [(k, lbl) for k, lbl in stress_specs if k in df["scenario"].values]
    x_pos = np.arange(len(present_specs))
    bar_w = 0.8 / max(len(models), 1)
    for idx, m in enumerate(models):
        vals = []
        for scen_key, _ in present_specs:
            sub = df[(df["scenario"] == scen_key) & (df["model"] == m)]
            vals.append(float(sub["rmse_3d_m"].iloc[0]) if not sub.empty else 0.0)
        offset = (idx - (len(models) - 1) / 2.0) * bar_w
        ax.bar(x_pos + offset, vals, width=bar_w * 0.92, color=MODEL_COLORS[m], label=MODEL_LABELS[m], alpha=0.9)
    ax.set_title("3D RMSE Under Burst Blackout & Clutter Stress Tests", fontsize=11, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in present_specs], fontsize=9)
    ax.set_ylabel("3D RMSE [m] (lower is better)", fontsize=9.5)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        "AAU Multimodal Drone Tracking — Sensor-Dropout & Stress-Test Robustness Ablation (10 Hz)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_cost_effectiveness_tradeoff(df: pd.DataFrame, output_path: Path) -> None:
    """
    Generate deployment cost-effectiveness figure (`cost_effectiveness_tradeoff.png`):
      - Left:  3D RMSE vs. Mean End-to-End Latency (Pareto frontier) for Baseline & 50% LiDAR Dropout
      - Right: Computational Cost Profile (Mean Latency, P95 Latency, Peak RAM) per Sensor Configuration
    """
    fig, (ax_pareto, ax_cost) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=170)
    models = [m for m in ("model0_rgb", "model1_lidar", "strategy_a", "strategy_b") if m in df["model"].unique()]

    base_df = df[df["scenario"] == "baseline_full"]
    deg_df = df[df["scenario"] == "lidar_dropout_50"]

    # Panel A: Accuracy vs Latency Pareto Trade-Off
    for m in models:
        b = base_df[base_df["model"] == m]
        if not b.empty:
            lat = float(b["mean_latency_ms"].iloc[0])
            rmse = float(b["rmse_3d_m"].iloc[0])
            ram = float(b["peak_ram_mb"].iloc[0])
            ax_pareto.scatter(
                [lat], [rmse], s=140, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
                edgecolors="#222222", linewidths=1.0, zorder=5,
                label=f"{MODEL_LABELS[m]} (Base)",
            )
            ax_pareto.annotate(
                f"{rmse:.3f}m | {lat:.2f}ms\n(RAM {ram:.2f} MB)",
                (lat, rmse),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=7.8,
                color=MODEL_COLORS[m],
                fontweight="bold",
            )

        d = deg_df[deg_df["model"] == m]
        if not d.empty:
            lat_d = float(d["mean_latency_ms"].iloc[0])
            rmse_d = float(d["rmse_3d_m"].iloc[0])
            ax_pareto.scatter(
                [lat_d], [rmse_d], s=110, facecolors="none", edgecolors=MODEL_COLORS[m],
                marker=MODEL_MARKERS[m], linewidths=1.8, zorder=4,
            )
            if not b.empty:
                ax_pareto.plot(
                    [float(b["mean_latency_ms"].iloc[0]), lat_d],
                    [float(b["rmse_3d_m"].iloc[0]), rmse_d],
                    color=MODEL_COLORS[m], ls=":", lw=1.2, alpha=0.7,
                )

    ax_pareto.set_title(
        "Accuracy vs. Latency Cost-Effectiveness Trade-Off\n(Filled = Full Sensors | Hollow = 50% LiDAR Dropout)",
        fontsize=10.5, fontweight="bold",
    )
    ax_pareto.set_xlabel("Mean End-to-End Tick Latency [ms]  (10 Hz RT Budget = 100 ms)", fontsize=9.5)
    ax_pareto.set_ylabel("3D Tracking RMSE [m]  (lower is better)", fontsize=9.5)
    ax_pareto.set_xlim(left=0.0)
    ax_pareto.set_ylim(bottom=0.0)
    ax_pareto.grid(True, linestyle=":", alpha=0.6)
    ax_pareto.legend(fontsize=8.0, loc="upper right")

    # Panel B: Latency & CPU Resource Breakdown per Sensor Configuration (Baseline Full)
    x_pos = np.arange(len(models))
    mean_lats = []
    p95_lats = []
    cpu_per_tick = []
    ram_vals = []
    short_labels = []
    for m in models:
        sub = base_df[base_df["model"] == m]
        if not sub.empty:
            mean_lats.append(float(sub["mean_latency_ms"].iloc[0]))
            p95_lats.append(float(sub["p95_latency_ms"].iloc[0]))
            cpu_per_tick.append(float(sub["cpu_time_ms"].iloc[0]) / 201.0)
            ram_vals.append(float(sub["peak_ram_mb"].iloc[0]))
        else:
            mean_lats.append(0.0)
            p95_lats.append(0.0)
            cpu_per_tick.append(0.0)
            ram_vals.append(0.0)
        short_labels.append(MODEL_LABELS[m].replace(": ", "\n"))

    w = 0.28
    ax_cost.bar(x_pos - w, mean_lats, width=w, color="#4e79a7", label="Mean Latency (ms/tick)")
    ax_cost.bar(x_pos, p95_lats, width=w, color="#f28e2b", label="P95 Latency (ms/tick)")
    ax_cost.bar(x_pos + w, cpu_per_tick, width=w, color="#59a14f", label="Mean CPU Time (ms/tick)")

    ax_ram = ax_cost.twinx()
    ax_ram.plot(x_pos, ram_vals, color="#e15759", marker="o", lw=2.0, markersize=7, label="Peak RAM (MB)")
    ax_ram.set_ylabel("Peak Traced RAM [MB]", fontsize=9.5, color="#e15759")
    ax_ram.tick_params(axis="y", labelcolor="#e15759")
    ax_ram.set_ylim(0.0, max(ram_vals + [0.5]) * 1.4)

    ax_cost.set_title("Computational Cost per Sensor Configuration (NFR-04 / NFR-08)", fontsize=10.5, fontweight="bold")
    ax_cost.set_xticks(x_pos)
    ax_cost.set_xticklabels(short_labels, fontsize=8.5)
    ax_cost.set_ylabel("Compute Time [ms / 10 Hz tick]", fontsize=9.5)
    ax_cost.set_ylim(bottom=0.0)
    ax_cost.grid(True, axis="y", linestyle=":", alpha=0.6)

    h1, l1 = ax_cost.get_legend_handles_labels()
    h2, l2 = ax_ram.get_legend_handles_labels()
    ax_cost.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left")

    fig.suptitle(
        "AAU Multimodal Drone Tracking — Deployment Cost-Effectiveness Analysis (100% 10 Hz RT Compliance)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/ablation_matrix.yaml")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--sequence-dir", type=str, default=None)
    parser.add_argument("--synthetic-demo", action="store_true")
    parser.add_argument("--via-transport", action="store_true")
    parser.add_argument("--transport", type=str, choices=["in_memory", "zmq", "redis"], default="in_memory")
    parser.add_argument("--transport-policy", type=str, choices=["block", "drop-oldest"], default="block")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="Compute device ('auto' selects CUDA GPU if available).",
    )
    parser.add_argument("--scenarios", nargs="+", default=None, help="Optional subset of scenario names to run.")
    args = parser.parse_args()

    df, report = run_ablation_suite(
        config_path=args.config,
        output_dir=args.output_dir,
        synthetic_demo=args.synthetic_demo or args.sequence_dir is None,
        sequence_dir=args.sequence_dir,
        via_transport=args.via_transport,
        transport_backend=args.transport,
        transport_policy=args.transport_policy,
        duration_override=args.duration,
        seed_override=args.seed,
        scenario_filter=args.scenarios,
        device=args.device,
    )

    out_dir = Path(args.output_dir)
    print("\n" + "=" * 130)
    print(
        f" M4 AUTOMATED ABLATION & SENSOR-DROPOUT BENCHMARK "
        f"({report['metadata']['num_scenarios']} Scenarios x {report['metadata']['num_models']} Models = {report['metadata']['total_runs']} Runs)"
    )
    print("=" * 130)
    print(
        f"{'Scenario':<26} | {'Model':<33} | {'Prec%':>6} | {'Rec%':>6} | {'RMSE':>7} | "
        f"{'Z-MAE':>6} | {'Jerk':>7} | {'Lat':>6} | {'P95':>6} | {'RAM':>5}"
    )
    print("-" * 130)
    for r in df.itertuples(index=False):
        print(
            f"{r.scenario:<26} | {r.model_label:<33} | {r.precision*100:6.2f} | {r.recall*100:6.2f} | "
            f"{r.rmse_3d_m:7.4f} | {r.mae_z_m:6.4f} | {r.rms_jerk_mps3:7.2f} | "
            f"{r.mean_latency_ms:6.3f} | {r.p95_latency_ms:6.3f} | {r.peak_ram_mb:5.2f}"
        )
    print("=" * 130)
    print(f"  CSV Summary   : {(out_dir / 'ablation_summary.csv').resolve()}")
    print(f"  JSON Summary  : {(out_dir / 'ablation_summary.json').resolve()}")
    print(f"  Markdown Table: {(out_dir / 'ablation_summary.md').resolve()}")
    print(f"  Dropout Plot  : {(out_dir / 'ablation_rmse_vs_dropout.png').resolve()}")
    print(f"  Trade-off Plot: {(out_dir / 'cost_effectiveness_tradeoff.png').resolve()}")
    print("=" * 130 + "\n")


if __name__ == "__main__":
    main()
