"""
Model 1: Single-Modality LiDAR 360 Baseline Pipeline (M2 — FR-06, FR-09, FR-12).

Processes only the `lidar_360` slot of 10Hz `SynchronizedSensorPacket`s through
`LiDARFrontEnd` (voxel filter, static background suppression, DBSCAN, SE(3) world
projection) and tracks the drone with `UnscentedKalmanTracker3D` + Mahalanobis
clutter gating.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import ModalityDetection3D, SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D
from src.sensors.lidar_detector import LiDARFrontEnd
from src.tracking.base import BaseDronePipeline
from src.tracking.ukf_3d import UnscentedKalmanTracker3D


class Model1LiDARBaselinePipeline(BaseDronePipeline):
    """Model 1 — Unimodal 360-degree LiDAR + 3D UKF tracker baseline."""

    name: str = "model1_lidar_baseline"

    def __init__(
        self,
        registry: CalibrationRegistry,
        track_id: int = 1,
        background_mode: str = "adaptive",
        min_altitude_world_m: float = 0.5,
        max_coast_ticks: int = 20,
    ) -> None:
        self.registry = registry
        self.max_coast_ticks = int(max_coast_ticks)
        self.lidar_frontend = LiDARFrontEnd(
            registry=registry,
            background_mode=background_mode,
            min_altitude_world_m=min_altitude_world_m,
        )
        self.tracker = UnscentedKalmanTracker3D(track_id=track_id, class_label="drone")
        self._ticks_processed: int = 0
        self._accepted_detections: int = 0

    def reset(self) -> None:
        self.lidar_frontend.reset()
        self.tracker.reset()
        self._ticks_processed = 0
        self._accepted_detections = 0

    def get_funnel_summary(self) -> dict[str, float]:
        funnel = self.lidar_frontend.get_funnel_summary()
        denom = max(self._ticks_processed, 1)
        funnel["mean_accepted_detections"] = round(self._accepted_detections / denom, 3)
        return funnel

    def _select_candidate(
        self, candidates: list[ModalityDetection3D]
    ) -> Optional[ModalityDetection3D]:
        if not candidates:
            return None
        if not self.tracker.initialized:
            # Prefer highest-confidence moving/dense cluster for initialization
            return max(
                candidates,
                key=lambda d: (
                    1 if d.metadata.get("moving", False) else 0,
                    d.metadata.get("voxel_points", 0),
                    d.confidence,
                ),
            )
        # Mahalanobis-gated nearest candidate
        gated = [
            (self.tracker.mahalanobis_distance_sq(d.position_world, d.covariance_3d), d)
            for d in candidates
            if self.tracker.is_gated(d.position_world, d.covariance_3d)
        ]
        if not gated:
            return None
        gated.sort(key=lambda item: item[0])
        return gated[0][1]

    def step(self, packet: SynchronizedSensorPacket) -> Tuple[TrackState3D, TickDiagnostics]:
        t0 = time.perf_counter()
        t_lidar_start = t0

        candidates: list[ModalityDetection3D] = []
        if packet.has_lidar and packet.lidar_360 is not None:
            delta_ms = packet.sensor_deltas_ms.get("lidar_360") or 0.0
            candidates = self.lidar_frontend.extract_detections(packet.lidar_360, sensor_delta_ms=delta_ms)
        lidar_ms = (time.perf_counter() - t_lidar_start) * 1000.0

        t_ukf_start = time.perf_counter()
        if self.tracker.initialized:
            self.tracker.predict(packet.master_timestamp)

        selected = self._select_candidate(candidates)
        if selected is not None:
            if not self.tracker.initialized:
                self.tracker.initialize(
                    xyz=selected.position_world,
                    timestamp=packet.master_timestamp,
                    confidence=selected.confidence,
                    velocity=selected.velocity_world,
                    pos_cov=selected.covariance_3d,
                )
                state_6d = self.tracker.get_state_6d()
                conf_out = self.tracker.last_confidence
            else:
                R_eff = selected.covariance_3d / max(selected.confidence, 0.1)
                state_6d, conf_out = self.tracker.update(
                    measurement_xyz=selected.position_world,
                    measurement_cov=R_eff,
                    confidence=selected.confidence,
                )
            detected = True
        else:
            if self.tracker.initialized:
                state_6d, conf_out = self.tracker.coast()
                if self.tracker.missed_streak >= self.max_coast_ticks:
                    self.tracker.reset()
            else:
                state_6d = self.tracker.get_state_6d()
                conf_out = 0.0
            detected = False

        ukf_ms = (time.perf_counter() - t_ukf_start) * 1000.0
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
            stage_latencies_ms={"lidar": lidar_ms, "ukf": ukf_ms},
        )
        return state, diag
