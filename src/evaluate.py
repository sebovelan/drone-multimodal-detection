"""
Unified Evaluation CLI Entry Point (M1 + M2 Side-by-Side Comparison).

Examples:
    python -m src.evaluate --synthetic-demo --via-transport --model model0_rgb
    python -m src.evaluate --synthetic-demo --via-transport --model strategy_a
    python -m src.evaluate --synthetic-demo --via-transport --model compare --output-dir results/m2_compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.streaming import create_transport
from src.data.synchronizer import MasterClockSynchronizer
from src.device import resolve_device
from src.evaluation.demo_video import export_demo_video
from src.evaluation.leica_evaluator import (
    evaluate_predictions,
    plot_multi_model_comparison,
    plot_trajectory_comparison,
)
from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.models.model1_lidar_baseline import Model1LiDARBaselinePipeline
from src.models.model2_radar_baseline import Model2RadarBaselinePipeline
from src.models.model3_audio_baseline import Model3AudioBaselinePipeline
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline
from src.models.strategy_b_feature_fusion import StrategyBFeatureFusionPipeline
from src.schemas.sensor_packet import SynchronizedSensorPacket
from src.schemas.state_output import (
    detections_from_states,
    diagnostics_to_dataframe,
    save_detections_csv,
    save_states_csv,
    states_to_dataframe,
)
from src.tracking.base import BaseDronePipeline


def build_pipeline(
    model_key: str,
    loader: MMAUDSequenceLoader,
    args: argparse.Namespace,
    using_synthetic: bool,
) -> Tuple[str, BaseDronePipeline]:
    if model_key == "model0_rgb":
        return (
            "Model 0: RGB-Only (KF)",
            Model0RGBBaselinePipeline(
                calibration=loader.calibration,
                yolo_weights=args.yolo_weights,
                conf_threshold=args.conf_threshold,
                depth_mode=args.depth_mode,
                device=args.device,
                imgsz=args.imgsz,
                use_synthetic_detections=using_synthetic,
            ),
        )
    if model_key == "model1_lidar":
        return (
            "Model 1: LiDAR-Only (UKF)",
            Model1LiDARBaselinePipeline(registry=loader.registry),
        )
    if model_key == "model2_radar":
        return (
            "Model 2: Radar-Only (UKF)",
            Model2RadarBaselinePipeline(registry=loader.registry),
        )
    if model_key == "model3_audio":
        return (
            "Model 3: Audio-Only (Presence)",
            Model3AudioBaselinePipeline(),
        )
    if model_key == "strategy_a":
        return (
            "Strategy A: Bayesian Late Fusion (UKF)",
            StrategyALateFusionPipeline(
                registry=loader.registry,
                yolo_weights=args.yolo_weights,
                conf_threshold=args.conf_threshold,
                depth_mode=args.depth_mode,
                device=args.device,
                imgsz=args.imgsz,
                use_synthetic_detections=using_synthetic,
            ),
        )
    if model_key == "strategy_b":
        ckpt = Path(args.strategy_b_checkpoint) if args.strategy_b_checkpoint else Path("models/strategy_b_attention.npz")
        return (
            "Strategy B: Cross-Modal Attn (UKF)",
            StrategyBFeatureFusionPipeline(
                registry=loader.registry,
                yolo_weights=args.yolo_weights,
                conf_threshold=args.conf_threshold,
                depth_mode=args.depth_mode,
                device=args.device,
                imgsz=args.imgsz,
                use_synthetic_detections=using_synthetic,
                checkpoint_path=ckpt if ckpt.is_file() else None,
                seed=123,
            ),
        )
    raise ValueError(f"Unsupported model key: {model_key}")


def run_single_model(
    model_key: str,
    loader: MMAUDSequenceLoader,
    packets: List[SynchronizedSensorPacket],
    args: argparse.Namespace,
    using_synthetic: bool,
    model_out_dir: Path,
) -> Tuple[str, Any, Any, Dict[str, Any], Optional[Dict[str, Any]]]:
    label, pipeline = build_pipeline(model_key, loader, args, using_synthetic)
    model_out_dir.mkdir(parents=True, exist_ok=True)

    # Resource instrumentation (NFR-08)
    tracemalloc.start()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    stream_stats: Optional[Dict[str, Any]] = None
    if args.native_rgb_rate and model_key == "model0_rgb":
        states, diagnostics = pipeline.process_native_rgb(loader)  # type: ignore[attr-defined]
    elif args.via_transport:
        transport_kwargs = {"policy": args.transport_policy} if args.transport == "in_memory" else {}
        transport = create_transport(args.transport, **transport_kwargs)
        try:
            states, diagnostics, stream_stats = pipeline.process_via_transport(
                packets, transport=transport, paced=False
            )
        finally:
            transport.close()
        (model_out_dir / "stream_stats.json").write_text(json.dumps(stream_stats, indent=2), encoding="utf-8")
    else:
        states, diagnostics = pipeline.process_packets(packets)

    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    cpu_ms = (time.process_time() - cpu_start) * 1000.0
    _curr_mem, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    resource_usage = {
        "cpu_time_ms": round(cpu_ms, 3),
        "wall_time_ms": round(wall_ms, 3),
        "peak_ram_mb": round(peak_mem_bytes / (1024.0 * 1024.0), 3),
    }

    # Store canonical trajectories (FR-09), standardized detections (FR-08), diagnostics, and metrics (FR-11)
    save_states_csv(states, model_out_dir / "estimated_state_vectors.csv")
    save_detections_csv(detections_from_states(states, diagnostics), model_out_dir / "detections.csv")
    diagnostics_to_dataframe(diagnostics).to_csv(model_out_dir / "tick_diagnostics.csv", index=False)

    metrics, aligned_df = evaluate_predictions(
        states=states,
        diagnostics=diagnostics,
        gt_df=loader.gt_df,
        alignment_method=args.align_method,
        distance_gate_m=args.distance_gate_m,
        timing_mode="synthetic" if using_synthetic else "real_hardware",
        resource_usage=resource_usage,
    )
    if hasattr(pipeline, "get_funnel_summary"):
        metrics["candidate_funnel"] = pipeline.get_funnel_summary()  # type: ignore[attr-defined]
    (model_out_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pred_df = states_to_dataframe(states)
    plot_trajectory_comparison(
        pred_df=pred_df,
        aligned_df=aligned_df,
        metrics=metrics,
        output_path=model_out_dir / f"{model_key}_vs_leica_gt_3d.png",
        model_label=label,
    )
    return label, pred_df, aligned_df, metrics, stream_stats, states, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Drone Tracking Pipelines on MMAUD or --synthetic-demo against 5Hz Leica MS60 GT."
    )
    parser.add_argument("--sequence-dir", type=str, default="data/mmaud_seq01")
    parser.add_argument("--calibration", type=str, default=None)
    parser.add_argument("--extrinsics-json", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        choices=["model0_rgb", "model1_lidar", "model2_radar", "model3_audio", "strategy_a", "strategy_b", "compare"],
        default="model0_rgb",
        help="Model to run, or 'compare' to run Model 0, Model 1, Strategy A, and Strategy B side-by-side.",
    )
    parser.add_argument("--audio-dir", type=str, default=None, help="Optional 4-channel WAV audio directory.")
    parser.add_argument(
        "--strategy-b-checkpoint",
        type=str,
        default="models/strategy_b_attention.npz",
        help="Optional trained Cross-Modal Attention checkpoint (.npz) for Strategy B.",
    )
    parser.add_argument("--yolo-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="Compute device for YOLOv8 / neural modules ('auto' selects CUDA GPU if available).",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--depth-mode", type=str, choices=["auto", "stereo", "monocular"], default="auto")
    parser.add_argument("--master-hz", type=float, default=10.0)
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Optional cap on sequence duration in seconds (useful for quick local real-data runs).",
    )
    parser.add_argument("--causal", action="store_true", help="Enforce strict zero-future-leakage causal sync (NFR-02).")
    parser.add_argument("--align-method", type=str, choices=["linear", "nearest"], default="linear")
    parser.add_argument("--distance-gate-m", type=float, default=2.0)
    parser.add_argument("--via-transport", action="store_true")
    parser.add_argument("--transport", type=str, choices=["in_memory", "zmq", "redis"], default="in_memory")
    parser.add_argument("--transport-policy", type=str, choices=["block", "drop-oldest"], default="block")
    parser.add_argument("--native-rgb-rate", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/eval")
    parser.add_argument(
        "--save-demo-video",
        type=str,
        default=None,
        help="Optional path to export side-by-side RGB+LiDAR demo video (e.g., results/demo.mp4).",
    )
    parser.add_argument(
        "--demo-video-max-frames",
        type=int,
        default=None,
        help="Optional cap on number of 10Hz frames rendered into --save-demo-video.",
    )
    parser.add_argument("--synthetic-demo", action="store_true")
    args = parser.parse_args()

    resolved_device, device_desc = resolve_device(args.device)
    args.device = resolved_device
    print(f"[DEVICE] Active compute device: {device_desc} (resolved='{resolved_device}')")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    using_synthetic = False
    if args.synthetic_demo:
        print(
            "[INFO] Running --synthetic-demo with calibrated 30Hz stereo RGB, "
            f"10Hz LiDAR 360, {args.master_hz:.0f}Hz master-clock sync, and 5Hz Leica MS60 GT..."
        )
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(seed=args.seed)
        using_synthetic = True
    else:
        seq_path = Path(args.sequence_dir)
        loader = MMAUDSequenceLoader(
            seq_path,
            calibration_path=args.calibration,
            extrinsics_json=args.extrinsics_json,
            audio_dir=args.audio_dir,
        )
        if not loader.is_valid_sequence():
            raise FileNotFoundError(
                f"No valid MMAUD sequence found in '{seq_path}'. Pass --synthetic-demo to run synthetic verification."
            )

    synchronizer = MasterClockSynchronizer(hz=args.master_hz, causal=args.causal)
    packets, sync_summary = synchronizer.synchronize(
        loader,
        load_images=not using_synthetic,
        load_points=True,
        max_duration_sec=args.max_duration,
    )
    (out_dir / "sync_summary.json").write_text(json.dumps(sync_summary, indent=2), encoding="utf-8")

    model_keys = (
        ["model0_rgb", "model1_lidar", "strategy_a", "strategy_b"]
        if args.model == "compare"
        else [args.model]
    )
    comparison_rows: List[Dict[str, Any]] = []
    plot_runs = []
    video_candidates: Dict[str, Tuple[str, Any, Any]] = {}

    for key in model_keys:
        sub_dir = out_dir / key if len(model_keys) > 1 else out_dir
        label, pred_df, aligned_df, metrics, _stats, states, diagnostics = run_single_model(
            key, loader, packets, args, using_synthetic, sub_dir
        )
        plot_runs.append((label, pred_df, aligned_df, metrics))
        comparison_rows.append({"label": label, **metrics})
        video_candidates[key] = (label, states, diagnostics)

    if args.save_demo_video:
        # Prefer Strategy A fused track during --model compare, else the selected model
        chosen_key = "strategy_a" if "strategy_a" in video_candidates else model_keys[-1]
        v_label, v_states, v_diags = video_candidates[chosen_key]
        v_path, v_backend, v_frames = export_demo_video(
            packets=packets,
            states=v_states,
            diagnostics=v_diags,
            gt_df=loader.gt_df,
            registry=loader.registry,
            output_path=args.save_demo_video,
            model_label=v_label,
            fps=args.master_hz,
            max_frames=args.demo_video_max_frames,
        )
        print(f"[VIDEO] Saved {v_frames} frames ({v_backend}) -> {v_path.resolve()}")

    if len(model_keys) > 1:
        comp_path = out_dir / "comparison_summary.json"
        comp_path.write_text(json.dumps(comparison_rows, indent=2), encoding="utf-8")
        plot_multi_model_comparison(
            gt_df=loader.gt_df,
            model_runs=plot_runs,
            output_path=out_dir / "multi_model_comparison_3d.png",
        )

    print("\n" + "=" * 116)
    print(
        f" AAU MULTIMODAL DRONE TRACKING — BENCHMARK SUMMARY "
        f"({'Synthetic Demo' if using_synthetic else args.sequence_dir} | {args.master_hz:.0f} Hz)"
    )
    print("=" * 116)
    header = (
        f"{'Model':<38} | {'Prec%':>6} | {'Rec%':>6} | {'F1%':>6} | "
        f"{'RMSE(m)':>7} | {'Z-MAE':>6} | {'Jerk':>7} | {'Lat(ms)':>7} | {'RAM(MB)':>7}"
    )
    print(header)
    print("-" * 116)
    for row in comparison_rows:
        ram = row.get("resource_usage", {}).get("peak_ram_mb", 0.0)
        print(
            f"{row['label']:<38} | "
            f"{row['detection_precision']*100:6.2f} | "
            f"{row['detection_recall']*100:6.2f} | "
            f"{row['detection_f1']*100:6.2f} | "
            f"{row['rmse_3d_m']:7.4f} | "
            f"{row['mae_z_m']:6.4f} | "
            f"{row['smoothness_rms_jerk_mps3']:7.2f} | "
            f"{row['mean_inference_latency_ms']:7.3f} | "
            f"{ram:7.2f}"
        )
    print("=" * 116)

    funnel_rows = [row for row in comparison_rows if "candidate_funnel" in row]
    if funnel_rows:
        print("\n LIDAR CANDIDATE FUNNEL TELEMETRY (Per-Frame Averages)")
        print("-" * 116)
        print(
            f"{'Model':<38} | {'Raw Pts':>8} | {'Voxel/FG Pts':>13} | "
            f"{'BG Red%':>7} | {'DBSCAN Clust':>12} | {'Accepted UAV':>12}"
        )
        print("-" * 116)
        for row in funnel_rows:
            f = row["candidate_funnel"]
            vf = f"{f['mean_voxel_points']:.1f} -> {f['mean_foreground_points']:.1f}"
            print(
                f"{row['label']:<38} | {f['mean_raw_points']:8.2f} | {vf:>13} | "
                f"{f['background_reduction_pct']:6.1f}% | {f['mean_dbscan_clusters']:12.2f} | "
                f"{f['mean_accepted_detections']:12.3f}"
            )
        print("=" * 116)
    print()


if __name__ == "__main__":
    main()
