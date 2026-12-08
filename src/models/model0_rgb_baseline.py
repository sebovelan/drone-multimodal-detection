"""
Model 0: Single-Modality RGB Stereo Baseline Pipeline (Preserved from `drone-multimodal-detection`).

Adapts your clean RGB baseline (YOLOv8 detector + Stereo/Monocular 3D Geometric Lifter +
3D Constant-Velocity Kalman Filter) onto the strict 10Hz `SynchronizedSensorPacket`
and canonical `(t, id, x, y, z, vx, vy, vz, conf)` `TrackState3D` contracts.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple
import numpy as np

from src.data.calibration import CameraCalibration
from src.data.dataset_loader import MMAUDSequenceLoader
from src.schemas.sensor_packet import BBox2D, SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D
from src.sensors.rgb_detector import Geometry3DLifter, YOLODroneDetector
from src.tracking.base import BaseDronePipeline
from src.tracking.kf_3d import ConstantVelocityKalmanTracker3D


class Model0RGBBaselinePipeline(BaseDronePipeline):
    """Model 0 — Single-modality RGB Stereo + 3D CV Kalman Filter baseline."""

    name: str = "model0_rgb_baseline"

    def __init__(
        self,
        calibration: CameraCalibration,
        yolo_weights: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        depth_mode: str = "auto",
        device: Optional[str] = "auto",
        imgsz: int = 640,
        use_synthetic_detections: bool = False,
        track_id: int = 1,
    ) -> None:
        self.calibration = calibration
        self.use_synthetic_detections = bool(use_synthetic_detections)
        self.detector = YOLODroneDetector(
            weights_path=yolo_weights,
            conf_threshold=conf_threshold,
            device=device,
            imgsz=imgsz,
        )
        self.lifter = Geometry3DLifter(calibration=calibration, mode=depth_mode)
        self.tracker = ConstantVelocityKalmanTracker3D(track_id=track_id, class_label="drone")

    def reset(self) -> None:
        self.tracker.reset()

    def _extract_bboxes(
        self, packet: SynchronizedSensorPacket
    ) -> Tuple[Optional[BBox2D], Optional[BBox2D]]:
        if not packet.has_rgb or packet.rgb is None:
            return None, None

        rgb = packet.rgb
        if self.use_synthetic_detections or rgb.left_img is None:
            return rgb.synthetic_left_bbox, rgb.synthetic_right_bbox

        left_bbox = self.detector.detect(rgb.left_img)
        right_bbox = self.detector.detect(rgb.right_img) if rgb.right_img is not None else None
        return left_bbox, right_bbox

    def step(self, packet: SynchronizedSensorPacket) -> Tuple[TrackState3D, TickDiagnostics]:
        """Process a single 10Hz SynchronizedSensorPacket using RGB only."""
        t_start = time.perf_counter()

        left_bbox, right_bbox = self._extract_bboxes(packet)
        measurement_xyz: Optional[np.ndarray] = None
        det_conf: Optional[float] = None

        if left_bbox is not None:
            measurement_xyz = self.lifter.lift_2d_to_3d(left_bbox, right_bbox)
            det_conf = left_bbox[4]
        rgb_ms = (time.perf_counter() - t_start) * 1000.0

        t_kf = time.perf_counter()
        state_6d, conf_out, detected = self.tracker.step(
            timestamp=packet.master_timestamp,
            measurement_xyz=measurement_xyz,
            confidence=det_conf,
        )
        kf_ms = (time.perf_counter() - t_kf) * 1000.0

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        x, y, z, vx, vy, vz = [float(v) for v in state_6d]
        track_id = self.tracker.track_id if self.tracker.initialized else -1

        state = TrackState3D(
            t=packet.master_timestamp,
            id=track_id,
            x=x,
            y=y,
            z=z,
            vx=vx,
            vy=vy,
            vz=vz,
            conf=float(np.clip(conf_out, 0.0, 1.0)),
        )
        diag = TickDiagnostics(
            t=packet.master_timestamp,
            detected=detected,
            latency_ms=latency_ms,
            active_mask=packet.mask_tuple,
            model_name=self.name,
            class_label=self.tracker.class_label,
            heading=state.heading,
            stage_latencies_ms={"rgb": rgb_ms, "kf": kf_ms},
            rgb_bbox=left_bbox,
        )
        return state, diag

    def process_native_rgb(
        self, loader: MMAUDSequenceLoader
    ) -> Tuple[List[TrackState3D], List[TickDiagnostics]]:
        """
        Optional backward-compatibility path running directly at native RGB frame rate
        (e.g., 30Hz) without 10Hz downsampling, for direct comparison with the legacy repo.
        """
        self.reset()
        states: List[TrackState3D] = []
        diags: List[TickDiagnostics] = []
        load_images = not self.use_synthetic_detections

        for rgb_payload in loader.iter_frames(load_images=load_images):
            pkt = SynchronizedSensorPacket(
                tick_idx=max(0, rgb_payload.frame_idx),
                master_timestamp=rgb_payload.timestamp,
                availability_mask=np.array([1, 0, 0], dtype=np.uint8),
                sensor_deltas_ms={"rgb": 0.0, "lidar_360": None, "radar": None},
                rgb=rgb_payload,
            )
            state, diag = self.step(pkt)
            states.append(state)
            diags.append(diag)

        return states, diags
