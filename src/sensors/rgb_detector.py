"""
RGB Drone Detector (YOLOv8) & Stereo/Monocular 3D Geometric Lifter.

Resolves the repo conflict between:
- Standard COCO weights (`yolov8n.pt`, aerial classes airplane/bird/kite)
- Custom UAV checkpoints (`models/drone_yolov8n.pt`, classes quadcopter/fixed-wing)
by resolving custom UAV classes when present and gracefully falling back to COCO
aerial classes unless `strict_classes=True`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.data.calibration import CameraCalibration
from src.device import resolve_device
from src.schemas.sensor_packet import BBox2D, ModalityDetection3D


class YOLODroneDetector:
    """YOLOv8 wrapper supporting both custom UAV checkpoints and standard COCO weights."""

    DEFAULT_UAV_CLASS_NAMES: Tuple[str, ...] = ("quadcopter", "fixed-wing", "drone", "uav")
    DEFAULT_COCO_AERIAL_IDS: Tuple[int, ...] = (0, 4, 14, 33)

    def __init__(
        self,
        weights_path: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        device: Optional[str] = "auto",
        imgsz: int = 640,
        target_classes: Optional[Sequence[str]] = None,
        strict_classes: bool = False,
    ) -> None:
        self.weights_path = weights_path
        self.conf_threshold = float(conf_threshold)
        resolved_dev, resolved_desc = resolve_device(device or "auto")
        self.device = resolved_dev
        self.device_description = resolved_desc
        self.imgsz = int(imgsz)
        self.target_classes = tuple(target_classes) if target_classes is not None else self.DEFAULT_UAV_CLASS_NAMES
        self.strict_classes = bool(strict_classes)
        self.model = None
        self._resolved_class_ids: Optional[List[int]] = None

    def _ensure_loaded(self) -> Optional[List[int]]:
        if self.model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is not installed. Run `pip install ultralytics` or use --synthetic-demo."
                ) from exc
            self.model = YOLO(self.weights_path)

            raw_names = self.model.names
            names: Dict[int, str] = (
                dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
            )
            lower_to_id = {str(v).lower(): int(k) for k, v in names.items()}
            matched_ids = [
                lower_to_id[c.lower()] for c in self.target_classes if c.lower() in lower_to_id
            ]
            if matched_ids:
                self._resolved_class_ids = matched_ids
            elif self.strict_classes:
                raise ValueError(
                    f"Target classes {self.target_classes} not found in model names: {list(names.values())}"
                )
            else:
                # Graceful fallback to COCO aerial classes (or all classes if custom model)
                coco_present = [cid for cid in self.DEFAULT_COCO_AERIAL_IDS if cid in names]
                self._resolved_class_ids = coco_present if coco_present else None

        return self._resolved_class_ids

    def detect_all(self, image: Optional[np.ndarray]) -> List[Dict[str, object]]:
        """Return all drone candidate detections sorted by descending confidence."""
        if image is None:
            return []
        class_ids = self._ensure_loaded()
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            device=self.device,
            imgsz=self.imgsz,
            classes=class_ids,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xywh = boxes.xywh.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        names = results[0].names

        candidates: List[Dict[str, object]] = []
        for box, conf, cls_id in zip(xywh, confs, classes):
            u, v, w, h = [float(x) for x in box]
            candidates.append(
                {
                    "bbox": (u, v, w, h),
                    "confidence": float(conf),
                    "class_id": int(cls_id),
                    "class_label": str(names[int(cls_id)]) if isinstance(names, dict) else str(cls_id),
                }
            )
        return sorted(candidates, key=lambda item: float(item["confidence"]), reverse=True)

    def detect(self, image: Optional[np.ndarray]) -> Optional[BBox2D]:
        """Return highest-confidence detection as `(u, v, w, h, conf)`, or None."""
        candidates = self.detect_all(image)
        if not candidates:
            return None
        best = candidates[0]
        u, v, w, h = best["bbox"]  # type: ignore[misc]
        return float(u), float(v), float(w), float(h), float(best["confidence"])


class Geometry3DLifter:
    """
    Lifts 2D image bounding boxes `(u, v, w, h, conf)` to 3D Leica world coordinates `[x, y, z]`
    using Stereo Ray Triangulation (inverse-variance fused with monocular scale) or
    Monocular Pinhole Scale Approximation, and models anisotropic 3D measurement covariance.
    """

    def __init__(self, calibration: CameraCalibration, mode: str = "auto") -> None:
        if mode not in ("auto", "stereo", "monocular"):
            raise ValueError(f"Unsupported depth mode '{mode}'. Expected auto | stereo | monocular.")
        self.calib = calibration
        self.mode = mode

    def lift_2d_to_3d(
        self,
        left_bbox: BBox2D,
        right_bbox: Optional[BBox2D] = None,
    ) -> np.ndarray:
        """Convert 2D detection(s) into a 3D world point `[x, y, z]` in meters."""
        pt_world, _ = self.lift_with_covariance(left_bbox, right_bbox)
        return pt_world

    def lift_with_covariance(
        self,
        left_bbox: BBox2D,
        right_bbox: Optional[BBox2D] = None,
        pixel_sigma: float = 1.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lift 2D detection(s) to 3D world position AND anisotropic 3x3 covariance matrix R_rgb.
        Captures tight lateral pixel uncertainty vs. depth-dependent Z uncertainty.
        """
        u_l, v_l, w_l, _h_l, _conf = left_bbox
        xn_l, yn_l = self.calib.undistort_point(u_l, v_l)

        use_stereo = (
            self.mode in ("auto", "stereo")
            and right_bbox is not None
            and self.calib.baseline > 1e-4
        )

        depth_z: Optional[float] = None
        sigma_z: float = 1.0

        # Effective pinhole focal length: for Mei 'omni' model, angular scale near center is fx / (1 + xi)
        f_eff = self.calib.fx / (1.0 + self.calib.xi) if self.calib.model == "omni" else self.calib.fx

        if use_stereo and right_bbox is not None:
            u_r, v_r, _, _, _ = right_bbox
            xn_r, _yn_r = self.calib.undistort_point(u_r, v_r)
            disparity_n = abs(xn_l - xn_r)
            if disparity_n > 1e-4:
                z_stereo = self.calib.baseline / disparity_n
                z_mono = (f_eff * self.calib.assumed_drone_width_m) / max(w_l, 2.0)
                sigma_stereo = (z_stereo**2) * 1.2 / max(f_eff * self.calib.baseline, 1e-4)
                sigma_mono = 0.08 * z_mono
                w_s = 1.0 / max(sigma_stereo**2, 1e-4)
                w_m = 1.0 / max(sigma_mono**2, 1e-4)
                depth_z = (w_s * z_stereo + w_m * z_mono) / (w_s + w_m)
                sigma_z = float(np.sqrt(1.0 / (w_s + w_m)))

        if depth_z is None or not (0.5 <= depth_z <= 150.0):
            eff_w = max(w_l, 2.0)
            depth_z = (f_eff * self.calib.assumed_drone_width_m) / eff_w
            sigma_z = max(0.12 * depth_z, 0.25)

        pt_cam = np.array([xn_l * depth_z, yn_l * depth_z, depth_z, 1.0], dtype=np.float64)
        pt_world = (self.calib.T_world_cam @ pt_cam)[:3]

        # Exact ray-aligned 3D covariance via Jacobian of p_cam = [x_n * Z, y_n * Z, Z]^T
        # Depth uncertainty sigma_z propagates along the viewing ray [x_n, y_n, 1]^T without
        # corrupting perpendicular bearing precision (Z * sigma_theta).
        sigma_xn = pixel_sigma / max(f_eff, 1.0)
        sigma_yn = pixel_sigma / max(
            self.calib.fy / (1.0 + self.calib.xi) if self.calib.model == "omni" else self.calib.fy, 1.0
        )
        J = np.array(
            [
                [depth_z, 0.0, xn_l],
                [0.0, depth_z, yn_l],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cov_ray_depth = np.diag([sigma_xn**2, sigma_yn**2, max(sigma_z, 0.10) ** 2])
        cov_cam = J @ cov_ray_depth @ J.T + np.eye(3, dtype=np.float64) * (0.02**2)
        R_wc = self.calib.T_world_cam[:3, :3]
        cov_world = R_wc @ cov_cam @ R_wc.T
        return pt_world, cov_world

    def to_modality_detection(
        self,
        timestamp: float,
        left_bbox: BBox2D,
        right_bbox: Optional[BBox2D] = None,
        sensor_delta_ms: float = 0.0,
    ) -> ModalityDetection3D:
        """Build a standardized `ModalityDetection3D` from 2D stereo/mono bounding boxes."""
        pos_w, cov_w = self.lift_with_covariance(left_bbox, right_bbox)
        sync_var = (3.0 * abs(sensor_delta_ms) * 1e-3) ** 2
        cov_w = cov_w + np.eye(3, dtype=np.float64) * sync_var
        u_l, v_l, w_l, h_l, conf = left_bbox
        xn_l, yn_l = self.calib.undistort_point(u_l, v_l)
        disparity = 0.0
        if right_bbox is not None:
            xn_r, _ = self.calib.undistort_point(right_bbox[0], right_bbox[1])
            disparity = abs(xn_l - xn_r)
        feat = np.array(
            [
                pos_w[0],
                pos_w[1],
                pos_w[2],
                xn_l,
                yn_l,
                w_l / max(self.calib.width, 1),
                h_l / max(self.calib.height, 1),
                disparity,
                conf,
                sensor_delta_ms * 1e-3,
            ],
            dtype=np.float32,
        )
        return ModalityDetection3D(
            modality="rgb",
            timestamp=timestamp,
            position_world=pos_w,
            covariance_3d=cov_w,
            confidence=float(np.clip(conf, 0.0, 1.0)),
            feature_vector=feat,
            sensor_delta_ms=sensor_delta_ms,
            metadata={"left_bbox": left_bbox, "has_stereo": right_bbox is not None},
        )
