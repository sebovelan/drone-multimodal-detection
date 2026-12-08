"""
Fit LiDAR-to-left-camera SE(3) extrinsics from manually verified 3D-2D correspondences
with an independent holdout split (clean refactor of colleague's `fit_extrinsics.py`).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

from src.data.calibration import CameraCalibration, make_se3, transform_points


def fit_extrinsics(
    camera: CameraCalibration,
    train: Tuple[np.ndarray, np.ndarray],
    holdout: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, object]:
    """Solve SE(3) rotation + translation via multi-start soft-L1 nonlinear least squares."""
    from scipy.optimize import least_squares  # type: ignore
    from scipy.spatial.transform import Rotation  # type: ignore

    pts_train, uv_train = train
    pts_test, uv_test = holdout
    if (
        len(pts_train) < 8
        or len(pts_test) < 4
        or np.linalg.matrix_rank(pts_train - pts_train.mean(axis=0)) < 3
    ):
        raise ValueError("Need >=8 non-coplanar train and >=4 independent holdout correspondences.")

    def _project_raw(x: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        t = x[3:6]
        pts_cam = pts @ R.T + t
        uv, _ = camera.project_camera_points(pts_cam)
        uv = np.nan_to_num(uv, nan=1e4)
        return uv, pts_cam[:, 2]

    def _residual(x: np.ndarray) -> np.ndarray:
        pred_uv, z = _project_raw(x, pts_train)
        return np.concatenate([(pred_uv - uv_train).ravel(), np.maximum(0.0, 0.01 - z) * 100.0])

    starts = Rotation.create_group("O").as_rotvec()
    fits = [
        least_squares(_residual, np.concatenate([r0, np.zeros(3)]), loss="soft_l1", f_scale=5.0, max_nfev=500)
        for r0 in starts
    ]
    best = min(fits, key=lambda res: res.cost)
    R_best = Rotation.from_rotvec(best.x[:3]).as_matrix()
    t_best = best.x[3:6]
    T_cl = make_se3(R_best, t_best)

    def _eval_split(pts: np.ndarray, uv_gt: np.ndarray) -> Dict[str, object]:
        pred_uv, valid = camera.project_camera_points(transform_points(T_cl, pts))
        err = np.linalg.norm(pred_uv - uv_gt, axis=1)
        return {
            "count": int(len(pts)),
            "valid": int(valid.sum()),
            "median_px": float(np.median(err[valid])) if valid.any() else None,
            "rmse_px": float(np.sqrt(np.mean(err[valid] ** 2))) if valid.any() else None,
        }

    return {
        "source_frame": "lidar_360_native",
        "target_frame": "left_camera_optical",
        "units": "m",
        "provenance": "manual 3D-2D correspondences",
        "status": "estimated_requires_visual_validation",
        "rotation": R_best.tolist(),
        "translation": t_best.tolist(),
        "train": _eval_split(pts_train, uv_train),
        "holdout": _eval_split(pts_test, uv_test),
        "optimizer_success": bool(best.success),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correspondences", required=True)
    parser.add_argument("--camera-yaml", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.correspondences, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def _group(split: str) -> Tuple[np.ndarray, np.ndarray]:
        sub = [r for r in rows if r["split"] == split]
        pts = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in sub], dtype=np.float64)
        uv = np.array([[float(r[k]) for k in ("u", "v")] for r in sub], dtype=np.float64)
        return pts, uv

    camera = CameraCalibration.from_yaml_or_json(args.camera_yaml)
    result = fit_extrinsics(camera, _group("train"), _group("holdout"))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
