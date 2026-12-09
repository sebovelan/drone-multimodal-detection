"""
Unified Camera Calibration (Fisheye Equidistant, Pinhole, Kalibr Omni+Radtan)
and Multi-Sensor SE(3) Extrinsic Calibration Registry.

Unifies:
- Single-modality baseline CameraCalibration (`fisheye` equidistant & `pinhole`)
- Colleague's Kalibr `omni` + `radtan` (Mei unified model) OmniCamera
- Multi-sensor SE(3) transforms (`T_world_cam`, `T_world_lidar`, `T_world_radar`, `T_cam_lidar`)
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import yaml

try:
    import cv2
except ImportError:
    cv2 = None


def validate_se3(T: np.ndarray, name: str = "T", atol: float = 1e-4) -> np.ndarray:
    """Validate and return a 4x4 homogeneous SE(3) transformation matrix."""
    mat = np.asarray(T, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix, got shape {mat.shape}")
    R = mat[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=atol) or not np.isclose(np.linalg.det(R), 1.0, atol=atol):
        raise ValueError(f"{name} upper-left 3x3 block must be a valid SO(3) rotation matrix")
    if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=atol):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    return mat


def make_se3(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Construct a validated 4x4 SE(3) matrix from 3x3 rotation and 3-vector translation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return validate_se3(T)


def transform_points(T_dst_src: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply 4x4 SE(3) transform to a (3,) point or (N, 3) point array."""
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    pts_2d = pts.reshape(-1, 3)
    if len(pts_2d) == 0:
        return pts_2d.copy()
    R = T_dst_src[:3, :3]
    t = T_dst_src[:3, 3]
    out = pts_2d @ R.T + t
    return out[0] if single else out


@dataclasses.dataclass
class CameraCalibration:
    """
    Unified camera intrinsic and stereo extrinsic calibration parameters.

    Supported camera models:
    - 'fisheye': Equidistant fisheye model (4 distortion coeffs k1..k4)
    - 'pinhole': Standard pinhole + plumb_bob/radtan model
    - 'omni':    Kalibr Mei unified omnidirectional model (xi, fx, fy, cx, cy + k1, k2, p1, p2)
    """

    fx: float = 450.0
    fy: float = 450.0
    cx: float = 640.0
    cy: float = 360.0
    width: int = 1280
    height: int = 720
    model: str = "fisheye"
    distortion_model: str = "equidistant"
    xi: float = 0.0  # Mirror parameter for Kalibr 'omni' model
    dist_coeffs: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )
    baseline: float = 0.20
    R_stereo: np.ndarray = dataclasses.field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )
    T_stereo: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([-0.20, 0.0, 0.0], dtype=np.float64)
    )
    T_world_cam: np.ndarray = dataclasses.field(
        default_factory=lambda: np.eye(4, dtype=np.float64)
    )
    assumed_drone_width_m: float = 0.50

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic camera matrix."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def undistort_point(self, u: float, v: float) -> Tuple[float, float]:
        """Convert raw image pixel (u, v) to normalized camera ray coordinates (x_n, y_n)."""
        if self.model == "omni":
            return self._undistort_omni(u, v)

        if cv2 is not None and np.any(self.dist_coeffs != 0):
            pts = np.array([[[u, v]]], dtype=np.float64)
            if self.model == "fisheye" and len(self.dist_coeffs) == 4:
                undist = cv2.fisheye.undistortPoints(pts, self.K, self.dist_coeffs)
            else:
                undist = cv2.undistortPoints(pts, self.K, self.dist_coeffs)
            return float(undist[0, 0, 0]), float(undist[0, 0, 1])

        x_d = (u - self.cx) / self.fx
        y_d = (v - self.cy) / self.fy
        if self.model == "fisheye" and np.any(self.dist_coeffs != 0):
            theta_d = float(np.hypot(x_d, y_d))
            if theta_d > 1e-8:
                k1, k2, k3, k4 = [float(c) for c in self.dist_coeffs[:4]]
                theta = theta_d
                for _ in range(6):
                    t2 = theta * theta
                    f_val = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4) - theta_d
                    df_val = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2**2 + 7.0 * k3 * t2**3 + 9.0 * k4 * t2**4
                    theta = theta - f_val / max(df_val, 1e-6)
                scale = np.tan(theta) / theta_d
                return float(x_d * scale), float(y_d * scale)
        return float(x_d), float(y_d)

    def _undistort_omni(self, u: float, v: float) -> Tuple[float, float]:
        """Invert Kalibr omni+radtan projection to normalized front-hemisphere ray (X/Z, Y/Z)."""
        xd = (u - self.cx) / self.fx
        yd = (v - self.cy) / self.fy
        k1, k2, p1, p2 = [float(c) for c in self.dist_coeffs[:4]]

        # Fixed-point iteration to invert radtan distortion on the omni sensor plane
        mx, my = xd, yd
        for _ in range(8):
            r2 = mx * mx + my * my
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            dx = 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx)
            dy = p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my
            mx = (xd - dx) / max(rad, 1e-6)
            my = (yd - dy) / max(rad, 1e-6)

        # Lift from omni plane back to unit sphere: (X_s, Y_s, Z_s)
        r2 = mx * mx + my * my
        disc = max(1.0 + (1.0 - self.xi * self.xi) * r2, 1e-12)
        factor = (self.xi + np.sqrt(disc)) / (r2 + 1.0)
        xs = factor * mx
        ys = factor * my
        zs = max(factor - self.xi, 1e-4)
        return float(xs / zs), float(ys / zs)

    def project_camera_points(self, points_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project (N, 3) points in camera optical coordinates to (N, 2) pixels and validity mask.
        Supports 'omni', 'fisheye', and 'pinhole' models.
        """
        p = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
        n = len(p)
        uv = np.full((n, 2), np.nan, dtype=np.float64)
        if n == 0:
            return uv, np.zeros(0, dtype=bool)

        valid = np.isfinite(p).all(axis=1) & (p[:, 2] > 1e-4)

        if self.model == "omni":
            norm = np.linalg.norm(p, axis=1)
            denom = p[:, 2] + self.xi * norm
            valid &= denom > 1e-12
            mx = np.zeros(n, dtype=np.float64)
            my = np.zeros(n, dtype=np.float64)
            mx[valid] = p[valid, 0] / denom[valid]
            my[valid] = p[valid, 1] / denom[valid]
            r2 = mx * mx + my * my
            k1, k2, p1, p2 = [float(c) for c in self.dist_coeffs[:4]]
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            u = self.fx * (mx * rad + 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx)) + self.cx
            v = self.fy * (my * rad + p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my) + self.cy
            uv[valid, 0] = u[valid]
            uv[valid, 1] = v[valid]
        else:
            x_n = np.zeros(n, dtype=np.float64)
            y_n = np.zeros(n, dtype=np.float64)
            x_n[valid] = p[valid, 0] / p[valid, 2]
            y_n[valid] = p[valid, 1] / p[valid, 2]

            if self.model == "fisheye" and np.any(self.dist_coeffs != 0):
                r = np.hypot(x_n, y_n)
                theta = np.arctan(r)
                k1, k2, k3, k4 = [float(c) for c in self.dist_coeffs[:4]]
                theta_d = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
                scale = np.where(r > 1e-8, theta_d / np.maximum(r, 1e-8), 1.0)
                uv[valid, 0] = self.fx * x_n[valid] * scale[valid] + self.cx
                uv[valid, 1] = self.fy * y_n[valid] * scale[valid] + self.cy
            else:
                uv[valid, 0] = self.fx * x_n[valid] + self.cx
                uv[valid, 1] = self.fy * y_n[valid] + self.cy

        valid &= (
            np.isfinite(uv[:, 0])
            & np.isfinite(uv[:, 1])
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < self.width)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < self.height)
        )
        return uv, valid

    def project_3d_to_2d(
        self, xyz_world: np.ndarray, right_cam: bool = False
    ) -> Tuple[float, float, float]:
        """Project a single 3D world point [x, y, z] into (u, v, depth_cam)."""
        T_cam_world = np.linalg.inv(self.T_world_cam)
        pt_cam = transform_points(T_cam_world, np.asarray(xyz_world, dtype=np.float64))
        if right_cam:
            pt_cam = self.R_stereo @ pt_cam + self.T_stereo
        z = max(float(pt_cam[2]), 1e-3)
        pt_safe = np.array([[pt_cam[0], pt_cam[1], z]], dtype=np.float64)

        if self.model == "omni":
            norm = float(np.linalg.norm(pt_safe[0]))
            denom = max(z + self.xi * norm, 1e-12)
            mx, my = pt_cam[0] / denom, pt_cam[1] / denom
            r2 = mx * mx + my * my
            k1, k2, p1, p2 = [float(c) for c in self.dist_coeffs[:4]]
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            u = self.fx * (mx * rad + 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx)) + self.cx
            v = self.fy * (my * rad + p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my) + self.cy
            return float(u), float(v), float(z)

        x_n = pt_cam[0] / z
        y_n = pt_cam[1] / z
        if self.model == "fisheye" and np.any(self.dist_coeffs != 0):
            r = float(np.hypot(x_n, y_n))
            theta = float(np.arctan(r))
            k1, k2, k3, k4 = [float(c) for c in self.dist_coeffs[:4]]
            theta_d = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
            scale = (theta_d / r) if r > 1e-8 else 1.0
            u = self.fx * x_n * scale + self.cx
            v = self.fy * y_n * scale + self.cy
        else:
            u = self.fx * x_n + self.cx
            v = self.fy * y_n + self.cy
        return float(u), float(v), float(z)

    @classmethod
    def from_yaml_or_json(cls, path: str | Path) -> "CameraCalibration":
        """Parse Kalibr camchain YAML (`omni`+`radtan`, `fisheye`, `pinhole`) or flat JSON/YAML."""
        calib_path = Path(path)
        with calib_path.open("r", encoding="utf-8") as f:
            data = json.load(f) if calib_path.suffix.lower() == ".json" else (yaml.safe_load(f) or {})

        cam0 = data.get("cam0", data)
        camera_model = str(cam0.get("camera_model", "fisheye")).lower()
        dist_model = str(cam0.get("distortion_model", "radtan" if camera_model == "omni" else "equidistant")).lower()
        intrinsics = cam0.get("intrinsics", None)

        xi = 0.0
        if intrinsics is not None:
            if camera_model == "omni" and len(intrinsics) >= 5:
                xi, fx, fy, cx, cy = [float(v) for v in intrinsics[:5]]
            elif len(intrinsics) >= 4:
                fx, fy, cx, cy = [float(v) for v in intrinsics[:4]]
            else:
                raise ValueError(f"Unexpected intrinsics length in {calib_path}: {intrinsics}")
        else:
            xi = float(cam0.get("xi", 0.0))
            fx = float(cam0.get("fx", 450.0))
            fy = float(cam0.get("fy", 450.0))
            cx = float(cam0.get("cx", 640.0))
            cy = float(cam0.get("cy", 360.0))

        resolution = cam0.get("resolution", [1280, 720])
        dist = np.array(
            cam0.get("distortion_coeffs", cam0.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0])),
            dtype=np.float64,
        )
        baseline = float(data.get("baseline", 0.20))

        cam1 = data.get("cam1", {})
        T_cn_cnm1 = cam1.get("T_cn_cnm1", None)
        if T_cn_cnm1 is not None:
            T_mat = np.array(T_cn_cnm1, dtype=np.float64)
            R_stereo = T_mat[:3, :3]
            T_stereo = T_mat[:3, 3]
            baseline = float(np.linalg.norm(T_stereo))
        else:
            R_stereo = np.eye(3, dtype=np.float64)
            T_stereo = np.array([-baseline, 0.0, 0.0], dtype=np.float64)

        extrinsics = data.get("extrinsics", {})
        T_world_cam = validate_se3(
            extrinsics.get("T_world_cam", data.get("T_world_cam", np.eye(4).tolist())),
            name="T_world_cam",
        )

        return cls(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            width=int(resolution[0]),
            height=int(resolution[1]),
            model=camera_model,
            distortion_model=dist_model,
            xi=xi,
            dist_coeffs=dist,
            baseline=baseline,
            R_stereo=R_stereo,
            T_stereo=T_stereo,
            T_world_cam=T_world_cam,
            assumed_drone_width_m=float(data.get("assumed_drone_width_m", 0.50)),
        )


@dataclasses.dataclass
class CalibrationRegistry:
    """
    Central SE(3) spatial calibration registry mapping all sensor frames
    (camera optical, lidar_360_native, radar_native) into the Leica world frame.
    """

    camera: CameraCalibration = dataclasses.field(default_factory=CameraCalibration)
    T_world_cam: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_world_lidar: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_world_radar: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(4, dtype=np.float64))
    T_cam_lidar: Optional[np.ndarray] = None
    extrinsics_validated: bool = False
    provenance: str = "default_identity"

    def __post_init__(self) -> None:
        self.T_world_cam = validate_se3(self.T_world_cam, "T_world_cam")
        self.T_world_lidar = validate_se3(self.T_world_lidar, "T_world_lidar")
        self.T_world_radar = validate_se3(self.T_world_radar, "T_world_radar")
        self.camera.T_world_cam = self.T_world_cam.copy()
        if self.T_cam_lidar is not None:
            self.T_cam_lidar = validate_se3(self.T_cam_lidar, "T_cam_lidar")
        else:
            self.T_cam_lidar = np.linalg.inv(self.T_world_cam) @ self.T_world_lidar

    def lidar_to_world(self, points: np.ndarray) -> np.ndarray:
        return transform_points(self.T_world_lidar, points)

    def world_to_lidar(self, points: np.ndarray) -> np.ndarray:
        return transform_points(np.linalg.inv(self.T_world_lidar), points)

    def cam_to_world(self, points: np.ndarray) -> np.ndarray:
        return transform_points(self.T_world_cam, points)

    def world_to_cam(self, points: np.ndarray) -> np.ndarray:
        return transform_points(np.linalg.inv(self.T_world_cam), points)

    def radar_to_world(self, points: np.ndarray) -> np.ndarray:
        return transform_points(self.T_world_radar, points)

    def project_lidar_to_left_camera(self, points_lidar: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) lidar_360_native points into left camera pixel coordinates."""
        pts_cam = transform_points(self.T_cam_lidar, points_lidar)
        return self.camera.project_camera_points(pts_cam)

    def apply_cam_lidar_extrinsics_json(self, extrinsics_json_path: str | Path) -> None:
        """
        Load calibrated SE(3) extrinsics JSON emitted by `fit_extrinsics.py` or
        `auto_calibrate_extrinsics.py` and update registry + camera transforms.
        """
        meta = json.loads(Path(extrinsics_json_path).read_text(encoding="utf-8"))

        if "T_world_cam" in meta:
            self.T_world_cam = validate_se3(np.asarray(meta["T_world_cam"], dtype=np.float64), "T_world_cam")
            self.camera.T_world_cam = self.T_world_cam.copy()

        if "T_world_lidar" in meta:
            self.T_world_lidar = validate_se3(np.asarray(meta["T_world_lidar"], dtype=np.float64), "T_world_lidar")

        if "T_world_radar" in meta:
            self.T_world_radar = validate_se3(np.asarray(meta["T_world_radar"], dtype=np.float64), "T_world_radar")

        if "T_cam_lidar" in meta:
            self.T_cam_lidar = validate_se3(np.asarray(meta["T_cam_lidar"], dtype=np.float64), "T_cam_lidar")
        elif "rotation" in meta and "translation" in meta:
            if meta.get("source_frame") != "lidar_360_native" or meta.get("target_frame") != "left_camera_optical":
                raise ValueError("Extrinsics JSON must map lidar_360_native -> left_camera_optical")
            T_cl = make_se3(np.asarray(meta["rotation"]), np.asarray(meta["translation"]))
            self.T_cam_lidar = T_cl
            if "T_world_lidar" not in meta:
                self.T_world_lidar = self.T_world_cam @ T_cl
        else:
            self.T_cam_lidar = np.linalg.inv(self.T_world_cam) @ self.T_world_lidar

        if "camera_baseline" in meta:
            b = float(meta["camera_baseline"])
            self.camera.baseline = b
            self.camera.T_stereo = np.array([-b, 0.0, 0.0], dtype=np.float64)
        if "assumed_drone_width_m" in meta:
            self.camera.assumed_drone_width_m = float(meta["assumed_drone_width_m"])

        self.provenance = str(meta.get("provenance", "extrinsics_json"))
        self.extrinsics_validated = meta.get("status") in ("validated", "auto_calibrated")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CalibrationRegistry":
        calib_path = Path(path)
        camera = CameraCalibration.from_yaml_or_json(calib_path)
        with calib_path.open("r", encoding="utf-8") as f:
            data = json.load(f) if calib_path.suffix.lower() == ".json" else (yaml.safe_load(f) or {})
        ext = data.get("extrinsics", {})
        T_wc = validate_se3(ext.get("T_world_cam", camera.T_world_cam), "T_world_cam")
        T_wl = validate_se3(ext.get("T_world_lidar", np.eye(4)), "T_world_lidar")
        T_wr = validate_se3(ext.get("T_world_radar", np.eye(4)), "T_world_radar")
        T_cl_raw = ext.get("T_cam_lidar", None)
        T_cl = validate_se3(T_cl_raw, "T_cam_lidar") if T_cl_raw is not None else None
        return cls(
            camera=camera,
            T_world_cam=T_wc,
            T_world_lidar=T_wl,
            T_world_radar=T_wr,
            T_cam_lidar=T_cl,
            extrinsics_validated=bool(ext.get("validated", False)),
            provenance=str(ext.get("provenance", calib_path.name)),
        )
