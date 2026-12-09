"""
Strategy A: 4-Modality Late / Decision-Level Confidence-Weighted Bayesian Fusion + 3D UKF Tracker
(RGB + LiDAR + mmWave Radar 3D Information Fusion + 4-Channel Audio Presence Log-Odds Corroboration).

Key properties:
1. Strictly respects `packet.availability_mask` (`[rgb, lidar_360, radar, audio]`) and `enabled_modalities`.
2. Gates spatial 3D proposals (`rgb`, `lidar_360`, `radar`) via UKF Mahalanobis distance.
3. Fuses gated 3D spatial observations in exact Gaussian Information Form:
       Lambda_fused = sum_m (R_m / conf_m^gamma)^(-1)
       z_fused      = Lambda_fused^(-1) * sum_m (R_m / conf_m^gamma)^(-1) * z_m
4. Incorporates 4-channel Audio UAV presence probability via Bayesian log-odds corroboration
   and suppresses pre-takeoff / background false locks when audio reports acoustic silence
   without RGB UAV confirmation.
5. Semantic RGB corroboration & re-lock prevents long-term clutter capture on real outdoor data.
"""

from __future__ import annotations

import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from src.data.calibration import CalibrationRegistry
from src.modalities.audio_detector import AudioFrontEnd
from src.modalities.radar_detector import RadarFrontEnd
from src.schemas.sensor_packet import BBox2D, CANONICAL_MODALITIES, ModalityDetection3D, SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D
from src.sensors.lidar_detector import LiDARFrontEnd
from src.sensors.rgb_detector import Geometry3DLifter, YOLODroneDetector
from src.tracking.base import BaseDronePipeline
from src.tracking.ukf_3d import UnscentedKalmanTracker3D

SPATIAL_MODALITIES: Tuple[str, ...] = ("rgb", "lidar_360", "radar")


def bayesian_information_fuse(
    detections: Sequence[ModalityDetection3D],
    conf_gamma: float = 1.0,
    audio_presence_conf: Optional[float] = None,
    audio_log_odds_weight: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fuse one or more 3D spatial `ModalityDetection3D` observations via confidence-weighted
    Gaussian Information-Form fusion + Bayesian log-odds confidence update (optionally
    corroborated by 4-channel Audio presence probability).
    """
    spatial = [d for d in detections if d.modality in SPATIAL_MODALITIES]
    if not spatial:
        raise ValueError("bayesian_information_fuse requires at least one 3D spatial detection.")

    lambda_total = np.zeros((3, 3), dtype=np.float64)
    eta_total = np.zeros(3, dtype=np.float64)
    log_odds_sum = 0.0

    for det in spatial:
        conf_clamped = float(np.clip(det.confidence, 0.05, 0.98))
        weight = max(conf_clamped**conf_gamma, 0.05)
        R_eff = (0.5 * (det.covariance_3d + det.covariance_3d.T)) / weight + np.eye(3) * 1e-6
        info_mat = np.linalg.inv(R_eff)
        lambda_total += info_mat
        eta_total += info_mat @ det.position_world
        log_odds_sum += float(np.log(conf_clamped / (1.0 - conf_clamped)))

    if audio_presence_conf is not None:
        p_aud = float(np.clip(audio_presence_conf, 0.05, 0.95))
        log_odds_sum += float(audio_log_odds_weight) * float(np.log(p_aud / (1.0 - p_aud)))

    R_fused = np.linalg.inv(lambda_total)
    R_fused = 0.5 * (R_fused + R_fused.T)
    z_fused = R_fused @ eta_total
    conf_fused = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(log_odds_sum, -25.0, 25.0))), 0.0, 0.999))
    return z_fused, R_fused, conf_fused


class StrategyALateFusionPipeline(BaseDronePipeline):
    """Strategy A — 4-Modality Confidence-Weighted Bayesian Late Fusion + 9-DOF 3D UKF."""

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
        enabled_modalities: Iterable[str] = CANONICAL_MODALITIES,
        audio_silence_veto_thresh: float = 0.25,
    ) -> None:
        self.registry = registry
        self.max_coast_ticks = int(max_coast_ticks)
        self.use_synthetic_detections = bool(use_synthetic_detections)
        self.conf_gamma = float(conf_gamma)
        self.init_agreement_gate_m = float(init_agreement_gate_m)
        self.enabled_modalities = frozenset(enabled_modalities)
        self.audio_silence_veto_thresh = float(audio_silence_veto_thresh)

        self.rgb_detector = YOLODroneDetector(
            weights_path=yolo_weights,
            conf_threshold=conf_threshold,
            device=device,
            imgsz=imgsz,
        )
        self.rgb_lifter = Geometry3DLifter(calibration=registry.camera, mode=depth_mode)
        self.lidar_frontend = LiDARFrontEnd(registry=registry, background_mode=background_mode)
        self.radar_frontend = RadarFrontEnd(registry=registry, background_mode=background_mode)
        self.audio_frontend = AudioFrontEnd()
        self.tracker = UnscentedKalmanTracker3D(track_id=track_id, class_label="drone")

        self._ticks_processed: int = 0
        self._accepted_detections: int = 0
        self._semantically_verified: bool = False

    def reset(self) -> None:
        self.lidar_frontend.reset()
        self.radar_frontend.reset()
        self.audio_frontend.reset()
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
        if "rgb" not in self.enabled_modalities or not packet.has_rgb or packet.rgb is None:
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
        self,
        by_modality: Dict[str, List[ModalityDetection3D]],
        audio_presence_conf: Optional[float],
    ) -> List[ModalityDetection3D]:
        rgb_dets = by_modality.get("rgb", [])
        lidar_dets = by_modality.get("lidar_360", [])
        radar_dets = by_modality.get("radar", [])

        # Prefer spatially corroborated RGB + LiDAR (+ Radar) pair for clean track birth
        if rgb_dets:
            rgb_best = rgb_dets[0]
            selected = [rgb_best]
            if lidar_dets:
                nearest_l = min(
                    lidar_dets,
                    key=lambda d: float(np.linalg.norm(d.position_world - rgb_best.position_world)),
                )
                if float(np.linalg.norm(nearest_l.position_world - rgb_best.position_world)) <= self.init_agreement_gate_m:
                    selected.append(nearest_l)
            if radar_dets:
                ref = selected[-1].position_world
                nearest_r = min(radar_dets, key=lambda d: float(np.linalg.norm(d.position_world - ref)))
                if float(np.linalg.norm(nearest_r.position_world - ref)) <= self.init_agreement_gate_m:
                    selected.append(nearest_r)
            return selected

        # Audio silence veto: if audio actively confirms silence, suppress unverified non-RGB birth
        if audio_presence_conf is not None and audio_presence_conf < self.audio_silence_veto_thresh:
            return []

        # Non-RGB birth: require confirmed moving target (prevents static clutter birth)
        if lidar_dets:
            moving_l = [d for d in lidar_dets if d.metadata.get("moving", False)]
            if moving_l:
                best_l = max(moving_l, key=lambda d: (d.metadata.get("voxel_points", 0), d.confidence))
                selected = [best_l]
                if radar_dets:
                    nearest_r = min(
                        radar_dets,
                        key=lambda d: float(np.linalg.norm(d.position_world - best_l.position_world)),
                    )
                    if float(np.linalg.norm(nearest_r.position_world - best_l.position_world)) <= self.init_agreement_gate_m:
                        selected.append(nearest_r)
                return selected

        if radar_dets:
            moving_r = [d for d in radar_dets if d.metadata.get("moving", False)]
            if moving_r:
                return [max(moving_r, key=lambda d: (d.metadata.get("n_pts", 0), d.confidence))]
        return []

    def _gate_per_modality(
        self, by_modality: Dict[str, List[ModalityDetection3D]]
    ) -> List[ModalityDetection3D]:
        selected: List[ModalityDetection3D] = []
        for mod in SPATIAL_MODALITIES:
            mod_dets = by_modality.get(mod, [])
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

        # Stage 1: Per-modality front-ends (gated by availability_mask & enabled_modalities)
        t_rgb = time.perf_counter()
        rgb_dets = self._extract_rgb(packet)
        rgb_ms = (time.perf_counter() - t_rgb) * 1000.0

        t_lidar = time.perf_counter()
        lidar_dets: List[ModalityDetection3D] = []
        if "lidar_360" in self.enabled_modalities and packet.has_lidar and packet.lidar_360 is not None:
            lidar_dets = self.lidar_frontend.extract_detections(
                packet.lidar_360, sensor_delta_ms=packet.sensor_deltas_ms.get("lidar_360") or 0.0
            )
        lidar_ms = (time.perf_counter() - t_lidar) * 1000.0

        t_radar = time.perf_counter()
        radar_dets: List[ModalityDetection3D] = []
        if "radar" in self.enabled_modalities and packet.has_radar and packet.radar is not None:
            radar_dets = self.radar_frontend.extract_detections(
                packet.radar, sensor_delta_ms=packet.sensor_deltas_ms.get("radar") or 0.0
            )
        radar_ms = (time.perf_counter() - t_radar) * 1000.0

        t_audio = time.perf_counter()
        audio_det: Optional[ModalityDetection3D] = None
        if "audio" in self.enabled_modalities and packet.has_audio and packet.audio is not None:
            audio_det = self.audio_frontend.analyze_window(
                packet.audio, sensor_delta_ms=packet.sensor_deltas_ms.get("audio") or 0.0
            )
        audio_ms = (time.perf_counter() - t_audio) * 1000.0
        audio_conf = audio_det.confidence if audio_det is not None else None

        by_modality = {"rgb": rgb_dets, "lidar_360": lidar_dets, "radar": radar_dets}

        # Stage 2: UKF Predict + Gating + Confidence-Weighted Bayesian Late Fusion
        t_ukf_pred = time.perf_counter()
        if self.tracker.initialized:
            self.tracker.predict(packet.master_timestamp)
        ukf_ms = (time.perf_counter() - t_ukf_pred) * 1000.0

        t_fusion = time.perf_counter()
        reinit_semantic = False
        if not self.tracker.initialized:
            active_dets = self._select_initial_detections(by_modality, audio_conf)
        else:
            active_dets = self._gate_per_modality(by_modality)
            if (
                not self._semantically_verified
                and rgb_dets
                and not any(d.modality == "rgb" for d in active_dets)
            ):
                active_dets = self._select_initial_detections(by_modality, audio_conf)
                if active_dets:
                    reinit_semantic = True

        fused_modalities = [d.modality for d in active_dets]
        if audio_det is not None and active_dets:
            fused_modalities.append("audio")

        z_fused: Optional[np.ndarray] = None
        R_fused: Optional[np.ndarray] = None
        conf_fused: float = 0.0
        if active_dets:
            z_fused, R_fused, conf_fused = bayesian_information_fuse(
                active_dets,
                conf_gamma=self.conf_gamma,
                audio_presence_conf=audio_conf,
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
                "audio": audio_ms,
                "fusion": fusion_ms,
                "ukf": ukf_ms,
            },
            rgb_bbox=rgb_dets[0].metadata.get("left_bbox") if rgb_dets else None,
        )
        return state, diag
