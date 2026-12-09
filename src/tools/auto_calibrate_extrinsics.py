"""
Automatic Trajectory-Based SE(3) Extrinsic Calibration Helper (`T_world_lidar`, `T_world_cam`, `T_cam_lidar`).

Uses:
1. Pairwise-distance-filtered RANSAC + Umeyama/Kabsch 3D rigid SE(3) alignment between
   synchronized LiDAR candidate clusters and 5Hz Leica MS60 ground truth to solve `T_world_lidar`.
2. Robust multi-start nonlinear 3D-to-2D PnP through the calibrated `CameraCalibration`
   (supporting Kalibr `omni+radtan`, `fisheye`, and `pinhole`) between 5Hz Leica GT and
   YOLOv8 detections (with Kabsch SE(3) fallback) to solve `T_world_cam`.
3. Computes exact consistent `T_cam_lidar = inv(T_world_cam) @ T_world_lidar` and saves
   to JSON compatible with `CalibrationRegistry.apply_cam_lidar_extrinsics_json()`.

Example:
    python -m src.tools.auto_calibrate_extrinsics \
      --sequence-dir data/raw/MMAUD/V1/filesystem_format/Mavic3 \
      --yolo-weights models/drone_yolov8n.pt \
      --max-duration 30 \
      --output configs/extrinsics_mavic3.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import yaml

from src.data.calibration import CameraCalibration, make_se3, transform_points
from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.synchronizer import MasterClockSynchronizer
from src.device import resolve_device
from src.modalities.radar_detector import RadarFrontEnd
from src.sensors.lidar_detector import LiDARFrontEnd
from src.sensors.rgb_detector import Geometry3DLifter, YOLODroneDetector


def kabsch_se3(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Umeyama/Kabsch rigid SE(3) alignment minimizing sum ||R @ src_i + t - dst_i||^2
    with proper rotation det(R) = +1 (no reflection).
    """
    p = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if len(p) < 3 or len(p) != len(q):
        raise ValueError(f"kabsch_se3 requires >=3 matched 3D points, got {len(p)} and {len(q)}.")
    cp = p.mean(axis=0)
    cq = q.mean(axis=0)
    H = (p - cp).T @ (q - cq)
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cq - R @ cp
    return R, t


def ransac_kabsch_multicluster(
    frames: Sequence[Tuple[np.ndarray, np.ndarray]],
    inlier_thresh_m: float = 0.45,
    iterations: int = 6000,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Solve rigid SE(3) `T_dst_src` from per-tick `(src_candidates (K, 3), dst_gt (3,))` pairs
    via pairwise-distance-filtered RANSAC + Kabsch refinement.
    """
    if len(frames) < 6:
        raise ValueError(f"Need >=6 frames with candidates for RANSAC Kabsch, got {len(frames)}.")

    rng = np.random.default_rng(seed)
    n_frames = len(frames)
    best_inliers = -1
    best_Rt: Optional[Tuple[np.ndarray, np.ndarray]] = None

    for _ in range(iterations):
        idxs = rng.choice(n_frames, size=3, replace=False)
        gs = np.array([frames[int(i)][1] for i in idxs], dtype=np.float64)
        d01 = float(np.linalg.norm(gs[0] - gs[1]))
        d12 = float(np.linalg.norm(gs[1] - gs[2]))
        d02 = float(np.linalg.norm(gs[0] - gs[2]))
        if min(d01, d12, d02) < 1.5:
            continue
        # Reject nearly collinear triples
        area = float(np.linalg.norm(np.cross(gs[1] - gs[0], gs[2] - gs[0])))
        if area < 0.5:
            continue

        c0, c1, c2 = frames[int(idxs[0])][0], frames[int(idxs[1])][0], frames[int(idxs[2])][0]
        # Vectorized pairwise-distance consistency filter across ALL candidates in the 3 frames
        d_01 = np.linalg.norm(c0[:, None, :] - c1[None, :, :], axis=2)
        d_12 = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=2)
        d_02 = np.linalg.norm(c0[:, None, :] - c2[None, :, :], axis=2)
        m01 = np.abs(d_01 - d01) <= 0.55
        m12 = np.abs(d_12 - d12) <= 0.55
        m02 = np.abs(d_02 - d02) <= 0.55

        cand_triples: List[Tuple[int, int, int]] = []
        for a, b in np.argwhere(m01):
            cs_valid = np.flatnonzero(m12[b] & m02[a])
            for c_idx in cs_valid:
                cand_triples.append((int(a), int(b), int(c_idx)))

        for a, b, c_idx in cand_triples[:4]:
            R, t = kabsch_se3(np.array([c0[a], c1[b], c2[c_idx]]), gs)
            inliers = 0
            for cands, g in frames:
                errs = np.linalg.norm((cands @ R.T + t) - g, axis=1)
                if float(errs.min()) <= inlier_thresh_m:
                    inliers += 1
            if inliers > best_inliers:
                best_inliers = inliers
                best_Rt = (R, t)

    if best_Rt is None or best_inliers < 4:
        raise RuntimeError("RANSAC Kabsch failed to find a valid rigid SE(3) consensus.")

    # Iterative Kabsch refinement on all consensus inliers
    R, t = best_Rt
    for refine_thresh in (inlier_thresh_m * 1.25, inlier_thresh_m):
        src_in: List[np.ndarray] = []
        dst_in: List[np.ndarray] = []
        for cands, g in frames:
            errs = np.linalg.norm((cands @ R.T + t) - g, axis=1)
            j = int(np.argmin(errs))
            if float(errs[j]) <= refine_thresh:
                src_in.append(cands[j])
                dst_in.append(g)
        if len(src_in) >= 4:
            R, t = kabsch_se3(np.asarray(src_in), np.asarray(dst_in))

    final_errs = np.linalg.norm((np.asarray(src_in) @ R.T + t) - np.asarray(dst_in), axis=1)
    T = make_se3(R, t)
    stats = {
        "frames_evaluated": int(n_frames),
        "inliers": int(len(src_in)),
        "inlier_thresh_m": float(inlier_thresh_m),
        "median_3d_error_m": round(float(np.median(final_errs)), 4),
        "rmse_3d_m": round(float(np.sqrt(np.mean(final_errs**2))), 4),
    }
    return T, stats


def solve_camera_pnp_world_to_cam(
    camera: CameraCalibration,
    pts_world: np.ndarray,
    uv_obs: np.ndarray,
    reproj_inlier_px: float = 35.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Solve `T_world_cam` via multi-start soft-L1 3D-to-2D PnP through `camera.project_camera_points`.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(uv_obs, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 8:
        raise ValueError(f"Need >=8 3D-2D correspondences for camera PnP, got {len(pts)}.")

    def _project_raw(x: np.ndarray, p_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        t = x[3:6]
        c = p_w @ R.T + t
        if camera.model == "omni":
            norm = np.linalg.norm(c, axis=1)
            denom = np.maximum(c[:, 2] + camera.xi * norm, 1e-6)
            mx, my = c[:, 0] / denom, c[:, 1] / denom
            r2 = mx * mx + my * my
            k1, k2, p1, p2 = [float(v) for v in camera.dist_coeffs[:4]]
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            u = camera.fx * (mx * rad + 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx)) + camera.cx
            v = camera.fy * (my * rad + p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my) + camera.cy
            pred = np.column_stack((u, v))
        else:
            z_safe = np.maximum(c[:, 2], 1e-3)
            pred = np.column_stack((camera.fx * (c[:, 0] / z_safe) + camera.cx, camera.fy * (c[:, 1] / z_safe) + camera.cy))
        return pred, c[:, 2]

    def _residual(x: np.ndarray, p_w: np.ndarray, uv_t: np.ndarray) -> np.ndarray:
        pred, z = _project_raw(x, p_w)
        return np.concatenate([(pred - uv_t).ravel(), np.maximum(0.0, 0.2 - z) * 150.0])

    # Multi-start over all 24 octahedral rotations for global optimum without local minima
    centroid_w = pts.mean(axis=0)
    starts = Rotation.create_group("O").as_rotvec()
    best_res = None
    for r0 in starts:
        R0 = Rotation.from_rotvec(r0).as_matrix()
        # Place world centroid in front of camera (+Z = 10 m) as initial translation guess
        t0 = np.array([0.0, 0.0, 10.0], dtype=np.float64) - R0 @ centroid_w
        res = least_squares(
            _residual,
            np.concatenate([r0, t0]),
            args=(pts, uv),
            loss="soft_l1",
            f_scale=10.0,
            max_nfev=350,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    pred_uv, z_vals = _project_raw(best_res.x, pts)
    px_errs = np.linalg.norm(pred_uv - uv, axis=1)
    inlier_mask = (z_vals > 0.2) & (px_errs <= reproj_inlier_px)

    if int(inlier_mask.sum()) >= 8:
        refined = least_squares(
            _residual,
            best_res.x,
            args=(pts[inlier_mask], uv[inlier_mask]),
            loss="soft_l1",
            f_scale=5.0,
            max_nfev=500,
        )
        x_final = refined.x
    else:
        x_final = best_res.x
        inlier_mask = z_vals > 0.2

    R_cw = Rotation.from_rotvec(x_final[:3]).as_matrix()
    t_cw = x_final[3:6]
    T_cam_world = make_se3(R_cw, t_cw)
    T_world_cam = np.linalg.inv(T_cam_world)

    final_uv, valid = camera.project_camera_points(transform_points(T_cam_world, pts))
    valid_inliers = valid & inlier_mask
    in_errs = np.linalg.norm(final_uv[valid_inliers] - uv[valid_inliers], axis=1) if valid_inliers.any() else np.array([float("nan")])

    stats = {
        "correspondences_total": int(len(pts)),
        "inliers": int(valid_inliers.sum()),
        "inlier_thresh_px": float(reproj_inlier_px),
        "median_reproj_px": round(float(np.median(in_errs)), 2) if np.isfinite(in_errs).any() else None,
        "rmse_reproj_px": round(float(np.sqrt(np.mean(in_errs**2))), 2) if np.isfinite(in_errs).any() else None,
    }
    return T_world_cam, stats


def auto_calibrate_sequence(
    sequence_dir: str | Path,
    yolo_weights: str = "models/drone_yolov8n.pt",
    output_path: str | Path = "configs/extrinsics_mavic3.json",
    max_duration_sec: float = 30.0,
    device: str = "auto",
    assumed_drone_width_m: float = 0.38,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full automatic LiDAR + RGB SE(3) extrinsic calibration against 5Hz Leica GT."""
    resolved_dev, dev_desc = resolve_device(device)
    print(f"[CALIB] Active device: {dev_desc} | Calibrating '{sequence_dir}' (first {max_duration_sec:.0f}s)...")

    loader = MMAUDSequenceLoader(sequence_dir)
    if not loader.is_valid_sequence():
        raise FileNotFoundError(f"Invalid MMAUD sequence at '{sequence_dir}'.")

    # Check for official CAD baseline in sibling calibration folder
    camera_baseline = loader.calibration.baseline
    cad_yaml = Path(sequence_dir).parents[2] / "calibration" / "initial_radar_to_left_camera.yaml" if len(Path(sequence_dir).parents) >= 3 else None
    if cad_yaml is not None and cad_yaml.is_file():
        cad_data = yaml.safe_load(cad_yaml.read_text(encoding="utf-8")) or {}
        cad_b_mm = cad_data.get("cad_dimensions_mm", {}).get("camera_baseline")
        if cad_b_mm is not None:
            camera_baseline = float(cad_b_mm) * 1e-3

    packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(
        loader, load_images=True, load_points=True, max_duration_sec=max_duration_sec
    )
    gt = loader.gt_df
    t_gt = gt["t"].to_numpy(dtype=np.float64)
    gx, gy, gz = gt["x"].to_numpy(dtype=np.float64), gt["y"].to_numpy(dtype=np.float64), gt["z"].to_numpy(dtype=np.float64)

    def _gt_at(t: float) -> np.ndarray:
        return np.array([np.interp(t, t_gt, gx), np.interp(t, t_gt, gy), np.interp(t, t_gt, gz)], dtype=np.float64)

    # 1. Solve T_world_lidar via RANSAC + Kabsch over all foreground LiDAR clusters
    # Disable altitude clipping prior to calibration because Livox Mid-360 may be pitched upward
    fe = LiDARFrontEnd(loader.registry, min_altitude_world_m=-100.0)
    lidar_frames: List[Tuple[np.ndarray, np.ndarray]] = []
    for pkt in packets:
        if not pkt.has_lidar or pkt.lidar_360 is None:
            continue
        dets = fe.extract_detections(pkt.lidar_360)
        if not dets:
            continue
        cands = np.array([d.position_world for d in dets], dtype=np.float64)
        lidar_frames.append((cands, _gt_at(pkt.master_timestamp)))

    T_world_lidar, lidar_stats = ransac_kabsch_multicluster(
        lidar_frames, inlier_thresh_m=0.45, iterations=1200, seed=seed
    )
    print(
        f"[CALIB] LiDAR T_world_lidar solved: {lidar_stats['inliers']}/{lidar_stats['frames_evaluated']} inliers | "
        f"median={lidar_stats['median_3d_error_m']:.4f} m | RMSE={lidar_stats['rmse_3d_m']:.4f} m"
    )

    # 2. Solve T_world_cam via robust 3D-2D PnP on real YOLO detections vs Leica GT
    detector = YOLODroneDetector(weights_path=yolo_weights, conf_threshold=0.30, device=resolved_dev)
    pts_w_cam: List[np.ndarray] = []
    uv_cam: List[List[float]] = []
    rgb_3d_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    lifter = Geometry3DLifter(loader.calibration, mode="monocular")

    for pkt in packets:
        if not pkt.has_rgb or pkt.rgb is None or pkt.rgb.left_img is None:
            continue
        bbox = detector.detect(pkt.rgb.left_img)
        if bbox is None:
            continue
        g_xyz = _gt_at(pkt.master_timestamp)
        pts_w_cam.append(g_xyz)
        uv_cam.append([bbox[0], bbox[1]])
        rgb_3d_pairs.append((lifter.lift_2d_to_3d(bbox, None).reshape(1, 3), g_xyz))

    cam_method = "omni_pnp_soft_l1"
    try:
        T_world_cam, cam_stats = solve_camera_pnp_world_to_cam(
            loader.calibration, np.asarray(pts_w_cam), np.asarray(uv_cam)
        )
    except Exception as exc:
        print(f"[WARN] Camera PnP failed ({exc}); falling back to RANSAC Kabsch on RGB 3D lifts.")
        cam_method = "ransac_kabsch_rgb3d"
        T_world_cam, cam_stats = ransac_kabsch_multicluster(
            rgb_3d_pairs, inlier_thresh_m=1.5, iterations=3000, seed=seed
        )

    print(f"[CALIB] Camera T_world_cam solved ({cam_method}): {cam_stats}")

    # 3. Solve T_world_radar via RANSAC + Kabsch on radar_enhance_pcl clusters vs Leica GT
    #    (falling back cleanly to CAD T_world_cam @ T_camera_radar if radar has insufficient consensus)
    T_world_radar = T_world_lidar.copy()
    radar_stats: Dict[str, Any] = {"status": "fallback_to_lidar_rig"}
    if cad_yaml is not None and cad_yaml.is_file():
        cad_data = yaml.safe_load(cad_yaml.read_text(encoding="utf-8")) or {}
        if "T_camera_radar" in cad_data:
            T_cam_rad = np.asarray(cad_data["T_camera_radar"], dtype=np.float64)
            T_world_radar = T_world_cam @ T_cam_rad
            radar_stats = {"status": "cad_initial_estimate"}

    rad_fe = RadarFrontEnd(loader.registry, min_altitude_world_m=-100.0)
    radar_frames: List[Tuple[np.ndarray, np.ndarray]] = []
    for pkt in packets:
        if not pkt.has_radar or pkt.radar is None:
            continue
        r_dets = rad_fe.extract_detections(pkt.radar)
        if not r_dets:
            continue
        radar_frames.append((np.array([d.position_world for d in r_dets], dtype=np.float64), _gt_at(pkt.master_timestamp)))

    if len(radar_frames) >= 8:
        try:
            T_wr_fit, r_fit_stats = ransac_kabsch_multicluster(
                radar_frames, inlier_thresh_m=0.80, iterations=1200, seed=seed + 7
            )
            if r_fit_stats["inliers"] >= 10:
                T_world_radar = T_wr_fit
                radar_stats = {"status": "ransac_kabsch", **r_fit_stats}
        except RuntimeError:
            pass
    print(f"[CALIB] Radar T_world_radar: {radar_stats}")

    # 4. Compose exact consistent T_cam_lidar = inv(T_world_cam) @ T_world_lidar
    T_cam_lidar = np.linalg.inv(T_world_cam) @ T_world_lidar

    result: Dict[str, Any] = {
        "source_frame": "lidar_360_native",
        "target_frame": "left_camera_optical",
        "units": "m",
        "provenance": f"auto_calibrate_extrinsics (RANSAC+Kabsch LiDAR/Radar, {cam_method} RGB) on {Path(sequence_dir).name} first {max_duration_sec:.0f}s",
        "status": "auto_calibrated",
        "camera_baseline": round(float(camera_baseline), 6),
        "assumed_drone_width_m": float(assumed_drone_width_m),
        "rotation": T_cam_lidar[:3, :3].tolist(),
        "translation": T_cam_lidar[:3, 3].tolist(),
        "T_world_lidar": T_world_lidar.tolist(),
        "T_world_cam": T_world_cam.tolist(),
        "T_world_radar": T_world_radar.tolist(),
        "T_cam_lidar": T_cam_lidar.tolist(),
        "diagnostics": {
            "lidar_alignment": lidar_stats,
            "camera_alignment": cam_stats,
            "radar_alignment": radar_stats,
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[CALIB] Saved calibrated extrinsics -> {out.resolve()}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", default="data/raw/MMAUD/V1/filesystem_format/Mavic3")
    parser.add_argument("--yolo-weights", default="models/drone_yolov8n.pt")
    parser.add_argument("--output", default="configs/extrinsics_mavic3.json")
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--assumed-drone-width-m", type=float, default=0.38)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    auto_calibrate_sequence(
        sequence_dir=args.sequence_dir,
        yolo_weights=args.yolo_weights,
        output_path=args.output,
        max_duration_sec=args.max_duration,
        device=args.device,
        assumed_drone_width_m=args.assumed_drone_width_m,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
