"""
Strategy A: Late / Decision-Level Confidence-Weighted Bayesian Fusion + 3D UKF Tracker
(M2 — FR-05, FR-07, FR-08, FR-09, FR-12, NFR-04, NFR-07).

Key properties:
1. Respects `packet.availability_mask` strictly — skips missing modalities with zero stale reuse.
2. Gates per-modality 3D world proposals against the UKF predicted state using Mahalanobis
   distance to suppress background clutter and false positives.
3. Fuses all active gated modalities in exact Gaussian Information Form with confidence-scaled
   anisotropic covariances:
       Lambda_fused = sum_m (R_m / conf_m^gamma)^(-1)
       z_fused      = Lambda_fused^(-1) * sum_m (R_m / conf_m^gamma)^(-1) * z_m
   so LiDAR naturally dominates 3D depth while RGB sharpens lateral localization.
4. Combines independent modality confidences via Bayesian log-odds fusion.
5. Degrades seamlessly to single-modality UKF update when one sensor drops out, or
   Singer damped-acceleration coasting during total sensor blackouts.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import BBox2D, ModalityDetection3D, SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D
from src.sensors.lidar_detector import LiDARFrontEnd
from src.sensors.radar_adapter import RadarFrontEndStub
from src.sensors.rgb_detector import Geometry3DLifter, YOLODroneDetector
from src.tracking.base import BaseDronePipeline
from src.tracking.ukf_3d import UnscentedKalmanTracker3D


def bayesian_information_fuse(
    detections: Sequence[ModalityDetection3D],
    conf_gamma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fuse one or more 3D world-frame ModalityDetection3D observations via
    confidence-weighted Bayesian Information-Form fusion + log-odds confidence update.

    Returns:
        `(z_fused (3,), R_fused (3, 3), conf_fused)`
    """
    if not detections:
        raise ValueError("bayesian_information_fuse requires at least one detection.")

    lambda_total = np.zeros((3, 3), dtype=np.float64)
    eta_total = np.zeros(3, dtype=np.float64)
    log_odds_sum = 0.0

    for det in detections:
        conf_clamped = float(np.clip(det.confidence, 0.05, 0.98))
        weight = max(conf_clamped**conf_gamma, 0.05)
        R_eff = (0.5 * (det.covariance_3d + det.covariance_3d.T)) / weight + np.eye(3) * 1e-6
        info_mat = np.linalg.inv(R_eff)
        lambda_total += info_mat
        eta_total += info_mat @ det.position_world
        log_odds_sum += float(np.log(conf_clamped / (1.0 - conf_clamped)))

    R_fused = np.linalg.inv(lambda_total)
    R_fused = 0.5 * (R_fused + R_fused.T)
    z_fused = R_fused @ eta_total
    conf_fused = float(np.clip(1.0 / (1.0 + np.exp(-log_odds_sum)), 0.0, 0.999))
    return z_fused, R_fused, conf_fused


class StrategyALateFusionPipeline(BaseDronePipeline):
    """Strategy A — Confidence-Weighted Bayesian Late Fusion + 9-DOF 3D UKF Tracker."""

    name: str = "strategy_a_late_fusion"

    def __init__(
        self,
        registry: CalibrationRegistry,
        yolo_weights: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        depth_mode: str = "auto",
        device: Optional[str] = "auto",
        imgsz: int = 640,
        use_synthetic_detections: bool = False,
        conf_gamma: float = 1.0,
        init_agreement_gate_m: float = 3.0,
        background_mode: str = "adaptive",
        track_id: int = 1,
        max_coast_ticks: int = 20,
    ) -> None:
        self.registry = registry
        self.max_coast_ticks = int(max_coast_ticks)
        self.use_synthetic_detections = bool(use_synthetic_detections)
        self.conf_gamma = float(conf_gamma)
        self.init_agreement_gate_m = float(init_agreement_gate_m)

        self.rgb_detector = YOLODroneDetector(
            weights_path=yolo_weights,
            conf_threshold=conf_threshold,
            device=device,
            imgsz=imgsz,
        )
        self.rgb_lifter = Geometry3DLifter(calibration=registry.camera, mode=depth_mode)
        self.lidar_frontend = LiDARFrontEnd(registry=registry, background_mode=background_mode)
        self.radar_frontend = RadarFrontEndStub(registry=registry)
        self.tracker = UnscentedKalmanTracker3D(track_id=track_id, class_label="drone")
        self._ticks_processed: int = 0
        self._accepted_detections: int = 0
        self._semantically_verified: bool = False

    def reset(self) -> None:
        self.lidar_frontend.reset()
        self.tracker.reset()
        self._ticks_processed = 0
        self._accepted_detections = 0
        self._semantically_verified = False

    def get_funnel_summary(self) -> Dict[str, float]:
        funnel = self.lidar_frontend.get_funnel_summary()
        denom = max(self._ticks_processed, 1)
        funnel["mean_accepted_detections"] = round(self._accepted_detections / denom, 3)
        return funnel

    def _extract_rgb(self, packet: SynchronizedSensorPacket) -> List[ModalityDetection3D]:
        if not packet.has_rgb or packet.rgb is None:
            return []
        rgb = packet.rgb
        left_bbox: Optional[BBox2D]
        right_bbox: Optional[BBox2D]
        if self.use_synthetic_detections or rgb.left_img is None:
            left_bbox = rgb.synthetic_left_bbox
            right_bbox = rgb.synthetic_right_bbox
        else:
            left_bbox = self.rgb_detector.detect(rgb.left_img)
            right_bbox = self.rgb_detector.detect(rgb.right_img) if rgb.right_img is not None else None

        if left_bbox is None:
            return []
        delta_ms = packet.sensor_deltas_ms.get("rgb") or 0.0
        return [
            self.rgb_lifter.to_modality_detection(
                timestamp=rgb.timestamp,
                left_bbox=left_bbox,
                right_bbox=right_bbox,
                sensor_delta_ms=delta_ms,
            )
        ]

    def _select_initial_detections(
        self, by_modality: Dict[str, List[ModalityDetection3D]]
    ) -> List[ModalityDetection3D]:
        rgb_dets = by_modality.get("rgb", [])
        lidar_dets = by_modality.get("lidar_360", [])
        radar_dets = by_modality.get("radar", [])

        # Prefer spatially corroborated RGB + LiDAR pair for clean track birth
        if rgb_dets and lidar_dets:
            rgb_best = rgb_dets[0]
            nearest_lidar = min(
                lidar_dets,
                key=lambda d: float(np.linalg.norm(d.position_world - rgb_best.position_world)),
            )
            dist = float(np.linalg.norm(nearest_lidar.position_world - rgb_best.position_world))
            if dist <= self.init_agreement_gate_m:
                selected = [rgb_best, nearest_lidar]
                if radar_dets:
                    r_best = min(
                        radar_dets,
                        key=lambda d: float(np.linalg.norm(d.position_world - nearest_lidar.position_world)),
                    )
                    if float(np.linalg.norm(r_best.position_world - nearest_lidar.position_world)) <= self.init_agreement_gate_m:
                        selected.append(r_best)
                return selected

        if rgb_dets:
            return [rgb_dets[0]]
        if lidar_dets:
            moving_l = [d for d in lidar_dets if d.metadata.get("moving", False)]
            if not moving_l:
                return []
            best_l = max(
                moving_l,
                key=lambda d: (d.metadata.get("voxel_points", 0), d.confidence),
            )
            return [best_l]
        if radar_dets:
            return [radar_dets[0]]
        return []

    def _gate_per_modality(
        self, by_modality: Dict[str, List[ModalityDetection3D]]
    ) -> List[ModalityDetection3D]:
        selected: List[ModalityDetection3D] = []
        for mod_dets in by_modality.values():
            if not mod_dets:
                continue
            gated = [
                (self.tracker.mahalanobis_distance_sq(d.position_world, d.covariance_3d), d)
                for d in mod_dets
                if self.tracker.is_gated(d.position_world, d.covariance_3d)
            ]
            if gated:
                gated.sort(key=lambda pair: pair[0])
                selected.append(gated[0][1])
        return selected

    def step(self, packet: SynchronizedSensorPacket) -> Tuple[TrackState3D, TickDiagnostics]:
        t0 = time.perf_counter()

        # Stage 1: Per-modality front-ends (gated by availability_mask)
        t_rgb = time.perf_counter()
        rgb_dets = self._extract_rgb(packet)
        rgb_ms = (time.perf_counter() - t_rgb) * 1000.0

        t_lidar = time.perf_counter()
        lidar_dets: List[ModalityDetection3D] = []
        if packet.has_lidar and packet.lidar_360 is not None:
            lidar_dets = self.lidar_frontend.extract_detections(
                packet.lidar_360, sensor_delta_ms=packet.sensor_deltas_ms.get("lidar_360") or 0.0
            )
        lidar_ms = (time.perf_counter() - t_lidar) * 1000.0

        t_radar = time.perf_counter()
        radar_dets: List[ModalityDetection3D] = []
        if packet.has_radar and packet.radar is not None:
            radar_dets = self.radar_frontend.extract_detections(
                packet.radar, sensor_delta_ms=packet.sensor_deltas_ms.get("radar") or 0.0
            )
        radar_ms = (time.perf_counter() - t_radar) * 1000.0

        by_modality = {"rgb": rgb_dets, "lidar_360": lidar_dets, "radar": radar_dets}

        # Stage 2: UKF Predict + Gating + Confidence-Weighted Bayesian Late Fusion
        t_ukf_pred = time.perf_counter()
        if self.tracker.initialized:
            self.tracker.predict(packet.master_timestamp)
        ukf_ms = (time.perf_counter() - t_ukf_pred) * 1000.0

        t_fusion = time.perf_counter()
        reinit_semantic = False
        if not self.tracker.initialized:
            active_dets = self._select_initial_detections(by_modality)
        else:
            active_dets = self._gate_per_modality(by_modality)
            # Semantic re-lock: if track was born from unverified LiDAR clutter and a real
            # YOLOv8 RGB UAV detection appears outside the clutter gate, re-lock onto the UAV.
            if (
                not self._semantically_verified
                and rgb_dets
                and not any(d.modality == "rgb" for d in active_dets)
            ):
                active_dets = self._select_initial_detections(by_modality)
                if active_dets:
                    reinit_semantic = True

        fused_modalities = [d.modality for d in active_dets]
        z_fused: Optional[np.ndarray] = None
        R_fused: Optional[np.ndarray] = None
        conf_fused: float = 0.0
        if active_dets:
            z_fused, R_fused, conf_fused = bayesian_information_fuse(
                active_dets, conf_gamma=self.conf_gamma
            )
        fusion_ms = (time.perf_counter() - t_fusion) * 1000.0

        # Stage 3: UKF Update or Coast
        t_ukf_upd = time.perf_counter()
        if z_fused is not None and R_fused is not None:
            if any(d.modality == "rgb" for d in active_dets):
                self._semantically_verified = True
            if (not self.tracker.initialized) or reinit_semantic:
                init_vel = next((d.velocity_world for d in active_dets if d.velocity_world is not None), None)
                self.tracker.initialize(
                    xyz=z_fused,
                    timestamp=packet.master_timestamp,
                    confidence=conf_fused,
                    velocity=init_vel,
                    pos_cov=R_fused,
                )
                state_6d = self.tracker.get_state_6d()
                conf_out = self.tracker.last_confidence
            else:
                state_6d, conf_out = self.tracker.update(
                    measurement_xyz=z_fused,
                    measurement_cov=R_fused,
                    confidence=conf_fused,
                )
            detected = True
        else:
            if self.tracker.initialized:
                state_6d, conf_out = self.tracker.coast()
                if self.tracker.missed_streak >= self.max_coast_ticks:
                    self.tracker.reset()
                    self._semantically_verified = False
            else:
                state_6d = self.tracker.get_state_6d()
                conf_out = 0.0
            detected = False
        ukf_ms += (time.perf_counter() - t_ukf_upd) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        self._ticks_processed += 1
        if detected:
            self._accepted_detections += 1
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
            conf=float(conf_out),
        )
        diag = TickDiagnostics(
            t=packet.master_timestamp,
            detected=detected,
            latency_ms=total_ms,
            active_mask=packet.mask_tuple,
            model_name=self.name,
            class_label=self.tracker.class_label,
            heading=state.heading,
            notes="fused:" + "+".join(fused_modalities) if fused_modalities else "coast",
            stage_latencies_ms={
                "rgb": rgb_ms,
                "lidar": lidar_ms,
                "radar": radar_ms,
                "fusion": fusion_ms,
                "ukf": ukf_ms,
            },
            rgb_bbox=rgb_dets[0].metadata.get("left_bbox") if rgb_dets else None,
        )
        return state, diag
