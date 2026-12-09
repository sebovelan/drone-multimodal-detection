"""
Shared 5Hz Leica MS60 Ground-Truth Evaluation Pipeline.

Evaluates ANY model conforming to the unified `TrackState3D` schema
`(t, id, x, y, z, vx, vy, vz, conf)` + `TickDiagnostics` against the 5Hz Leica MS60
ground truth `[t, x, y, z]` on:
  (a) Detection Precision, Recall & F1 (with 3D Euclidean distance gate)
  (b) 3D Mean/Median Euclidean Tracking Error (m), 3D RMSE (m), and Per-Axis MAE (X/Y/Z)
  (c) Trajectory Smoothness: RMS 3D Acceleration (m/s^2) and RMS 3D Jerk (m/s^3)
  (d) Per-tick inference latency (mean, P95, P99 ms), throughput (Hz), and 10Hz real-time compliance
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.schemas.state_output import (
    TickDiagnostics,
    TrackState3D,
    diagnostics_to_dataframe,
    states_to_dataframe,
)


def align_trajectories(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    method: str = "linear",
) -> pd.DataFrame:
    """
    Temporally align model predictions (`t, x, y, z, vx, vy, vz, conf`) to 5Hz Leica MS60
    ground truth timestamps using 'linear' interpolation or 'nearest' neighbor matching.
    """
    if pred_df.empty or gt_df.empty:
        raise ValueError("Cannot align empty prediction or ground truth DataFrames.")

    time_col = "t" if "t" in pred_df.columns else "timestamp"
    pred_sorted = pred_df.sort_values(time_col).reset_index(drop=True)
    gt_sorted = gt_df.sort_values("t").reset_index(drop=True)

    t_pred = pred_sorted[time_col].to_numpy(dtype=np.float64)
    t_gt = gt_sorted["t"].to_numpy(dtype=np.float64)

    valid_mask = (t_gt >= t_pred[0] - 1e-6) & (t_gt <= t_pred[-1] + 1e-6)
    gt_aligned = gt_sorted.loc[valid_mask].copy().reset_index(drop=True)
    if gt_aligned.empty:
        raise ValueError("No overlapping timestamps between predictions and Leica ground truth.")
    t_eval = gt_aligned["t"].to_numpy(dtype=np.float64)

    interp_cols = [c for c in ("x", "y", "z", "vx", "vy", "vz", "conf") if c in pred_sorted.columns]

    if method == "nearest":
        indices = np.searchsorted(t_pred, t_eval, side="left")
        indices = np.clip(indices, 0, len(t_pred) - 1)
        prev_idx = np.maximum(indices - 1, 0)
        choose_prev = np.abs(t_eval - t_pred[prev_idx]) < np.abs(t_eval - t_pred[indices])
        best_idx = np.where(choose_prev, prev_idx, indices)
        for col in interp_cols:
            gt_aligned[f"pred_{col}"] = pred_sorted[col].to_numpy(dtype=np.float64)[best_idx]
        if "detected" in pred_sorted.columns:
            gt_aligned["detected"] = pred_sorted["detected"].to_numpy(dtype=bool)[best_idx]
    else:
        for col in interp_cols:
            gt_aligned[f"pred_{col}"] = np.interp(
                t_eval, t_pred, pred_sorted[col].to_numpy(dtype=np.float64)
            )
        if "detected" in pred_sorted.columns:
            nearest_idx = np.clip(
                np.round(np.interp(t_eval, t_pred, np.arange(len(t_pred)))).astype(int),
                0,
                len(t_pred) - 1,
            )
            gt_aligned["detected"] = pred_sorted["detected"].to_numpy(dtype=bool)[nearest_idx]

    return gt_aligned


def compute_smoothness_metrics(pred_df: pd.DataFrame) -> Tuple[float, float]:
    """
    Compute 3D trajectory smoothness metrics on the model output rate:
      - RMS 3D Acceleration (m/s^2)
      - RMS 3D Jerk (m/s^3) — lower indicates smoother state estimation
    """
    if len(pred_df) < 4:
        return 0.0, 0.0

    time_col = "t" if "t" in pred_df.columns else "timestamp"
    t = pred_df[time_col].to_numpy(dtype=np.float64)
    pos = pred_df[["x", "y", "z"]].to_numpy(dtype=np.float64)

    # Filter strictly increasing timestamps to guard numerical gradient
    dt = np.diff(t)
    if np.any(dt <= 0):
        keep = np.concatenate([[True], dt > 1e-6])
        t = t[keep]
        pos = pos[keep]
        if len(t) < 4:
            return 0.0, 0.0

    vel = np.gradient(pos, t, axis=0)
    acc = np.gradient(vel, t, axis=0)
    jerk = np.gradient(acc, t, axis=0)

    acc_mag = np.linalg.norm(acc, axis=1)
    jerk_mag = np.linalg.norm(jerk, axis=1)
    return float(np.sqrt(np.mean(acc_mag**2))), float(np.sqrt(np.mean(jerk_mag**2)))


def evaluate_predictions(
    states: Sequence[TrackState3D],
    diagnostics: Sequence[TickDiagnostics],
    gt_df: pd.DataFrame,
    alignment_method: str = "linear",
    distance_gate_m: float = 2.0,
    realtime_budget_ms: float = 100.0,
    timing_mode: str = "synthetic",
    resource_usage: Dict[str, float] | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Compute standardized AAU benchmark metrics against 5Hz Leica MS60 ground truth.
    """
    if len(states) != len(diagnostics):
        raise ValueError(
            f"states ({len(states)}) and diagnostics ({len(diagnostics)}) must have equal length."
        )
    if not states:
        raise ValueError("Cannot evaluate empty prediction list.")

    state_df = states_to_dataframe(states)
    diag_df = diagnostics_to_dataframe(diagnostics)
    pred_df = state_df.copy()
    pred_df["detected"] = diag_df["detected"].to_numpy(dtype=bool)
    pred_df["latency_ms"] = diag_df["latency_ms"].to_numpy(dtype=np.float64)

    aligned = align_trajectories(pred_df, gt_df, method=alignment_method)
    gt_xyz = aligned[["x", "y", "z"]].to_numpy(dtype=np.float64)
    pred_xyz = aligned[["pred_x", "pred_y", "pred_z"]].to_numpy(dtype=np.float64)
    diff = pred_xyz - gt_xyz
    euclid_err = np.linalg.norm(diff, axis=1)
    aligned["error_3d_m"] = euclid_err

    # (a) Detection Precision & Recall across all ticks within GT window
    t_pred = pred_df["t"].to_numpy(dtype=np.float64)
    t_gt = gt_df["t"].to_numpy(dtype=np.float64)
    gt_on_pred = np.column_stack(
        [
            np.interp(t_pred, t_gt, gt_df["x"].to_numpy(dtype=np.float64)),
            np.interp(t_pred, t_gt, gt_df["y"].to_numpy(dtype=np.float64)),
            np.interp(t_pred, t_gt, gt_df["z"].to_numpy(dtype=np.float64)),
        ]
    )
    frame_errors = np.linalg.norm(
        pred_df[["x", "y", "z"]].to_numpy(dtype=np.float64) - gt_on_pred, axis=1
    )
    detected_mask = pred_df["detected"].to_numpy(dtype=bool)

    tp = int(np.sum(detected_mask & (frame_errors <= distance_gate_m)))
    fp = int(np.sum(detected_mask & (frame_errors > distance_gate_m)))
    fn = int(np.sum(~detected_mask))

    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1_score = float(2.0 * precision * recall / max(precision + recall, 1e-8))

    # (b) 3D Tracking Error & RMSE (full window + active initialized track window)
    mean_error_m = float(np.mean(euclid_err))
    median_error_m = float(np.median(euclid_err))
    rmse_m = float(np.sqrt(np.mean(euclid_err**2)))
    mae_x = float(np.mean(np.abs(diff[:, 0])))
    mae_y = float(np.mean(np.abs(diff[:, 1])))
    mae_z = float(np.mean(np.abs(diff[:, 2])))

    # Active-track RMSE (ticks where tracker has initialized: id >= 0)
    active_mask = pred_df["id"].to_numpy(dtype=int) >= 0
    if np.any(active_mask):
        active_errs = frame_errors[active_mask]
        active_rmse_m = float(np.sqrt(np.mean(active_errs**2)))
        active_median_m = float(np.median(active_errs))
    else:
        active_rmse_m = rmse_m
        active_median_m = median_error_m

    # (c) Trajectory Smoothness
    rms_acc, rms_jerk = compute_smoothness_metrics(pred_df)

    # (d) End-to-End Latency & 10Hz Real-Time Compliance
    latencies = pred_df["latency_ms"].to_numpy(dtype=np.float64)
    mean_latency_ms = float(np.mean(latencies))
    p95_latency_ms = float(np.percentile(latencies, 95))
    p99_latency_ms = float(np.percentile(latencies, 99))
    fps = float(1000.0 / max(mean_latency_ms, 1e-3))
    rt_compliance = float(np.mean(latencies <= realtime_budget_ms))

    # Per-stage latency averages (NFR-04)
    stage_means: Dict[str, float] = {}
    for col in diag_df.columns:
        if col.startswith("stage_") and col.endswith("_ms"):
            vals = diag_df[col].dropna().to_numpy(dtype=np.float64)
            if len(vals):
                stage_key = col[len("stage_") : -len("_ms")]
                stage_means[stage_key] = round(float(np.mean(vals)), 4)

    model_name = diagnostics[0].model_name if diagnostics else "unknown"
    metrics: Dict[str, Any] = {
        "model_name": model_name,
        "timing_mode": timing_mode,
        "num_ticks": int(len(pred_df)),
        "num_gt_samples": int(len(aligned)),
        "distance_gate_m": float(distance_gate_m),
        "detection_precision": round(precision, 4),
        "detection_recall": round(recall, 4),
        "detection_f1": round(f1_score, 4),
        "mean_3d_euclidean_error_m": round(mean_error_m, 4),
        "median_3d_euclidean_error_m": round(median_error_m, 4),
        "rmse_3d_m": round(rmse_m, 4),
        "active_track_rmse_3d_m": round(active_rmse_m, 4),
        "active_track_median_error_m": round(active_median_m, 4),
        "mae_x_m": round(mae_x, 4),
        "mae_y_m": round(mae_y, 4),
        "mae_z_m": round(mae_z, 4),
        "smoothness_rms_accel_mps2": round(rms_acc, 4),
        "smoothness_rms_jerk_mps3": round(rms_jerk, 4),
        "mean_inference_latency_ms": round(mean_latency_ms, 3),
        "p95_inference_latency_ms": round(p95_latency_ms, 3),
        "p99_inference_latency_ms": round(p99_latency_ms, 3),
        "throughput_fps": round(fps, 2),
        "realtime_10hz_compliance_rate": round(rt_compliance, 4),
        "stage_mean_latency_ms": stage_means,
    }
    if resource_usage:
        metrics["resource_usage"] = dict(resource_usage)
    return metrics, aligned


def plot_trajectory_comparison(
    pred_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    metrics: Dict[str, Any],
    output_path: Path,
    model_label: str = "Model 0: RGB Baseline + 3D KF (10 Hz)",
) -> None:
    """
    Generate a 3-panel supervisor/thesis figure:
      - Left: 3D Trajectory (5Hz Leica MS60 GT vs. Model Prediction)
      - Top-Right: Per-axis X/Y/Z temporal alignment
      - Bottom-Right: 3D Euclidean error over time with Mean & RMSE bands
    """
    fig = plt.figure(figsize=(15, 7.5), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], hspace=0.32, wspace=0.25)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.plot(
        aligned_df["x"],
        aligned_df["y"],
        aligned_df["z"],
        color="#1b9e77",
        linewidth=2.4,
        label="Leica MS60 Ground Truth (5 Hz)",
    )
    ax3d.plot(
        pred_df["x"],
        pred_df["y"],
        pred_df["z"],
        color="#d95f02",
        linestyle="--",
        linewidth=1.8,
        alpha=0.9,
        label=model_label,
    )
    ax3d.scatter(
        [aligned_df["x"].iloc[0]],
        [aligned_df["y"].iloc[0]],
        [aligned_df["z"].iloc[0]],
        color="#1b9e77",
        s=65,
        marker="o",
        label="Start",
    )
    ax3d.scatter(
        [aligned_df["x"].iloc[-1]],
        [aligned_df["y"].iloc[-1]],
        [aligned_df["z"].iloc[-1]],
        color="#7570b3",
        s=75,
        marker="^",
        label="End",
    )
    ax3d.set_title(
        f"AAU Multimodal Drone Tracking — {model_label}\n"
        f"(Mean Err: {metrics['mean_3d_euclidean_error_m']:.3f} m | "
        f"RMSE: {metrics['rmse_3d_m']:.3f} m | "
        f"P: {metrics['detection_precision']*100:.1f}% | "
        f"R: {metrics['detection_recall']*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax3d.set_xlabel("X [m] (East)", fontsize=10)
    ax3d.set_ylabel("Y [m] (North)", fontsize=10)
    ax3d.set_zlabel("Z [m] (Altitude)", fontsize=10)
    ax3d.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax3d.grid(True, alpha=0.35)

    ax_xyz = fig.add_subplot(gs[0, 1])
    t = aligned_df["t"]
    ax_xyz.plot(t, aligned_df["x"], color="#1f77b4", lw=1.8, label="GT X")
    ax_xyz.plot(t, aligned_df["pred_x"], color="#1f77b4", ls="--", lw=1.3, label="Pred X")
    ax_xyz.plot(t, aligned_df["y"], color="#2ca02c", lw=1.8, label="GT Y")
    ax_xyz.plot(t, aligned_df["pred_y"], color="#2ca02c", ls="--", lw=1.3, label="Pred Y")
    ax_xyz.plot(t, aligned_df["z"], color="#d62728", lw=1.8, label="GT Z")
    ax_xyz.plot(t, aligned_df["pred_z"], color="#d62728", ls="--", lw=1.3, label="Pred Z")
    ax_xyz.set_title("Temporal Alignment: 3D Position Components (5 Hz Leica Sync)", fontsize=10.5, fontweight="bold")
    ax_xyz.set_xlabel("Time [s]", fontsize=9)
    ax_xyz.set_ylabel("Position [m]", fontsize=9)
    ax_xyz.legend(ncol=3, fontsize=7.5, loc="upper left")
    ax_xyz.grid(True, linestyle=":", alpha=0.6)

    ax_err = fig.add_subplot(gs[1, 1])
    ax_err.plot(t, aligned_df["error_3d_m"], color="#e7298a", lw=1.7, label="3D Euclidean Error")
    ax_err.axhline(
        metrics["mean_3d_euclidean_error_m"],
        color="#333333",
        linestyle="--",
        lw=1.3,
        label=f"Mean: {metrics['mean_3d_euclidean_error_m']:.3f} m",
    )
    ax_err.axhline(
        metrics["rmse_3d_m"],
        color="#66a61e",
        linestyle=":",
        lw=1.4,
        label=f"RMSE: {metrics['rmse_3d_m']:.3f} m",
    )
    ax_err.fill_between(t, 0, aligned_df["error_3d_m"], color="#e7298a", alpha=0.14)
    ax_err.set_title(
        f"3D Tracking Error & Smoothness (RMS Jerk: {metrics['smoothness_rms_jerk_mps3']:.2f} m/s³, "
        f"Mean Lat: {metrics['mean_inference_latency_ms']:.2f} ms)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_err.set_xlabel("Time [s]", fontsize=9)
    ax_err.set_ylabel("Euclidean Error [m]", fontsize=9)
    ax_err.set_ylim(bottom=0.0)
    ax_err.legend(loc="upper right", fontsize=8.5)
    ax_err.grid(True, linestyle=":", alpha=0.6)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_multi_model_comparison(
    gt_df: pd.DataFrame,
    model_runs: Sequence[Tuple[str, pd.DataFrame, pd.DataFrame, Dict[str, Any]]],
    output_path: Path,
) -> None:
    """
    Generate a 3-panel multi-model comparison figure (FR-14):
      - Left: 3D trajectories (5Hz Leica GT vs all evaluated models)
      - Top-Right: 3D Euclidean tracking error over time per model
      - Bottom-Right: Z-axis altitude alignment over time per model
    """
    palette = ["#d95f02", "#7570b3", "#1f77b4", "#e7298a"]
    fig = plt.figure(figsize=(16, 8), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], hspace=0.32, wspace=0.25)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_err = fig.add_subplot(gs[0, 1])
    ax_z = fig.add_subplot(gs[1, 1])

    ax3d.plot(
        gt_df["x"], gt_df["y"], gt_df["z"],
        color="#1b9e77", lw=2.6, label="Leica MS60 GT (5 Hz)"
    )
    ax_z.plot(gt_df["t"], gt_df["z"], color="#1b9e77", lw=2.2, label="Leica GT Z")

    for idx, (label, pred_df, aligned_df, metrics) in enumerate(model_runs):
        color = palette[idx % len(palette)]
        tag = f"{label} (RMSE={metrics['rmse_3d_m']:.3f}m)"
        ax3d.plot(pred_df["x"], pred_df["y"], pred_df["z"], color=color, ls="--", lw=1.6, alpha=0.9, label=tag)
        ax_err.plot(aligned_df["t"], aligned_df["error_3d_m"], color=color, lw=1.6, label=tag)
        ax_z.plot(aligned_df["t"], aligned_df["pred_z"], color=color, ls="--", lw=1.4, label=f"{label} Z (MAE={metrics['mae_z_m']:.3f}m)")

    ax3d.set_title("3D Trajectory Comparison: Unimodal Baselines vs. Multimodal Fusion", fontsize=11, fontweight="bold")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax3d.grid(True, alpha=0.35)

    ax_err.set_title("3D Euclidean Tracking Error vs. 5Hz Leica Ground Truth", fontsize=10.5, fontweight="bold")
    ax_err.set_xlabel("Time [s]")
    ax_err.set_ylabel("3D Error [m]")
    ax_err.set_ylim(bottom=0.0)
    ax_err.legend(loc="upper right", fontsize=8.0)
    ax_err.grid(True, linestyle=":", alpha=0.6)

    ax_z.set_title("Altitude (Z-Axis) Alignment — Depth Accuracy Comparison", fontsize=10.5, fontweight="bold")
    ax_z.set_xlabel("Time [s]")
    ax_z.set_ylabel("Z [m]")
    ax_z.legend(loc="upper left", fontsize=8.0)
    ax_z.grid(True, linestyle=":", alpha=0.6)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
