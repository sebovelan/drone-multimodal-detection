"""
mmWave Radar Front-End (`src/modalities/radar_detector.py`).

Processes MMAUD `radar_enhance_pcl` (`N x 3` XYZ) or 4D Doppler radar (`N x >=4` [x, y, z, doppler]):
1. Finite & range filtering (`1.0 .. 60.0 m`).
2. Static clutter rejection:
   - Doppler velocity gating (`|v_doppler| >= min_doppler_mps`) when 4th column is available.
   - Adaptive 3D voxel occupancy static background subtraction (`StaticBackgroundFilter`).
3. DBSCAN clustering + physical UAV cluster extent filtering + temporal `CandidateTracker`.
4. SE(3) transformation into Leica world frame via `CalibrationRegistry.radar_to_world()`
   with physical anisotropic mmWave radar covariance and calibrated confidence scoring.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import ModalityDetection3D, RadarPayload
from src.sensors.lidar_detector import CandidateTracker, StaticBackgroundFilter, dbscan_cluster


class RadarFrontEnd:
    """Real mmWave Radar point-cloud detector conforming to `ModalityDetection3D`."""

    def __init__(
        self,
        registry: CalibrationRegistry,
        eps: float = 0.75,
        min_samples: int = 3,
        min_range_m: float = 1.0,
        max_range_m: float = 60.0,
        max_extent_m: float = 2.5,
        min_altitude_world_m: float = 0.4,
        min_doppler_mps: float = 0.12,
        background_voxel_m: float = 0.60,
        background_occupancy: float = 0.35,
        background_warmup_frames: int = 30,
        background_mode: str = "adaptive",
    ) -> None:
        self.registry = registry
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.max_extent_m = float(max_extent_m)
        self.min_altitude_world_m = float(min_altitude_world_m)
        self.min_doppler_mps = float(min_doppler_mps)

        self.background = StaticBackgroundFilter(
            voxel_size=background_voxel_m,
            occupancy_threshold=background_occupancy,
            warmup_frames=background_warmup_frames,
            mode=background_mode,
            min_static_hits=3,
        )
        self.candidate_tracker = CandidateTracker(gate=2.2, max_gap=0.6, min_hits=2, motion_threshold=0.25)
        self.reset()

    def reset(self) -> None:
        self.background.reset()
        self.candidate_tracker.reset()
        self._scans: int = 0
        self._raw_pts: int = 0
        self._fg_pts: int = 0
        self._clusters: int = 0

    def get_funnel_summary(self) -> Dict[str, float]:
        n = max(self._scans, 1)
        mean_raw = self._raw_pts / n
        mean_fg = self._fg_pts / n
        red = (1.0 - mean_fg / mean_raw) * 100.0 if mean_raw > 0 else 0.0
        return {
            "radar_scans_processed": int(self._scans),
            "mean_raw_points": round(mean_raw, 2),
            "mean_foreground_points": round(mean_fg, 2),
            "mean_dbscan_clusters": round(self._clusters / n, 2),
            "clutter_reduction_pct": round(red, 2),
        }

    def _estimate_world_covariance(
        self, centroid_radar: np.ndarray, n_pts: int, sensor_delta_ms: float = 0.0
    ) -> np.ndarray:
        """Anisotropic mmWave radar covariance: tight radial range (~0.18m), wider angular spread."""
        r = float(np.linalg.norm(centroid_radar))
        sigma_r = max(0.18, 0.010 * r)
        sigma_t = max(0.28, 0.025 * r) / float(np.sqrt(max(n_pts / 4.0, 1.0)))
        sync_var = (3.0 * abs(sensor_delta_ms) * 1e-3) ** 2

        r_hat = centroid_radar / r if r > 1e-4 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ref = np.array([1.0, 0.0, 0.0]) if abs(r_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(r_hat, ref)
        u1 /= max(float(np.linalg.norm(u1)), 1e-8)
        u2 = np.cross(r_hat, u1)
        basis = np.column_stack([r_hat, u1, u2])
        cov_local = basis @ np.diag([sigma_r**2 + sync_var, sigma_t**2 + sync_var, sigma_t**2 + sync_var]) @ basis.T
        R_wr = self.registry.T_world_radar[:3, :3]
        return R_wr @ cov_local @ R_wr.T

    def extract_detections(
        self, payload: Optional[RadarPayload], sensor_delta_ms: float = 0.0
    ) -> List[ModalityDetection3D]:
        if payload is None or payload.points is None or len(payload.points) == 0:
            return []

        raw = np.asarray(payload.points, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] < 3:
            return []

        self._scans += 1
        self._raw_pts += len(raw)

        finite_mask = np.isfinite(raw[:, :3]).all(axis=1)
        raw = raw[finite_mask]
        if len(raw) == 0:
            return []

        ranges = np.linalg.norm(raw[:, :3], axis=1)
        valid_mask = (ranges >= self.min_range_m) & (ranges <= self.max_range_m)
        raw = raw[valid_mask]
        if len(raw) == 0:
            return []

        has_doppler = raw.shape[1] >= 4 and np.isfinite(raw[:, 3]).all()
        if has_doppler:
            # Doppler velocity gating removes stationary ground/wall clutter immediately
            dop_mask = np.abs(raw[:, 3]) >= self.min_doppler_mps
            if np.any(dop_mask):
                raw = raw[dop_mask]

        xyz = raw[:, :3]
        doppler_col = raw[:, 3] if has_doppler else None

        # Static voxel occupancy filtering (crucial for 3D `radar_enhance_pcl` without Doppler)
        fg_pts, ready = self.background.filter(xyz)
        self._fg_pts += len(fg_pts)
        if not ready or len(fg_pts) == 0:
            return []

        labels = dbscan_cluster(fg_pts, eps=self.eps, min_samples=self.min_samples)
        raw_candidates: List[Dict[str, Any]] = []
        for label in np.unique(labels):
            if label < 0:
                continue
            cluster = fg_pts[labels == label]
            extent = np.ptp(cluster, axis=0)
            extent_norm = float(np.linalg.norm(extent))
            if extent_norm > self.max_extent_m:
                continue
            centroid_radar = cluster.mean(axis=0)
            centroid_world = self.registry.radar_to_world(centroid_radar)
            if centroid_world[2] < self.min_altitude_world_m:
                continue
            mean_dop = float(np.mean(np.abs(doppler_col))) if doppler_col is not None and len(doppler_col) > 0 else 0.0
            raw_candidates.append(
                {
                    "cluster_id": int(label),
                    "centroid": centroid_radar,
                    "centroid_world": centroid_world,
                    "extent": extent,
                    "extent_norm": extent_norm,
                    "n_pts": int(len(cluster)),
                    "mean_abs_doppler": mean_dop,
                }
            )

        self._clusters += len(raw_candidates)
        if not raw_candidates:
            return []

        track_rows = self.candidate_tracker.update(payload.timestamp, raw_candidates)
        track_by_cluster = {row["cluster_id"]: row for row in track_rows}
        R_wr = self.registry.T_world_radar[:3, :3]

        detections: List[ModalityDetection3D] = []
        for cand in raw_candidates:
            tr = track_by_cluster.get(cand["cluster_id"], {})
            confirmed = bool(tr.get("confirmed", False))
            moving = bool(tr.get("moving", False))
            vel_radar = np.asarray(tr.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64)
            vel_world = R_wr @ vel_radar if confirmed else None

            density = min(1.0, cand["n_pts"] / 8.0)
            conf = 0.38 + 0.25 * density + (0.08 if confirmed else 0.0) + (0.12 if moving else 0.0)
            if cand["mean_abs_doppler"] >= self.min_doppler_mps:
                conf += 0.06
            conf = float(np.clip(conf, 0.20, 0.90))

            centroid_radar = cand["centroid"]
            centroid_world = cand["centroid_world"]
            cov_world = self._estimate_world_covariance(
                centroid_radar, cand["n_pts"], sensor_delta_ms=sensor_delta_ms
            )
            feat = np.array(
                [
                    centroid_world[0],
                    centroid_world[1],
                    centroid_world[2],
                    min(cand["n_pts"] / 12.0, 2.0),
                    min(cand["extent_norm"], 2.0),
                    min(cand["mean_abs_doppler"] / 5.0, 2.0),
                    1.0 if moving else 0.0,
                    conf,
                    sensor_delta_ms * 1e-3,
                ],
                dtype=np.float32,
            )
            detections.append(
                ModalityDetection3D(
                    modality="radar",
                    timestamp=payload.timestamp,
                    position_world=centroid_world,
                    covariance_3d=cov_world,
                    confidence=conf,
                    velocity_world=vel_world,
                    feature_vector=feat,
                    sensor_delta_ms=sensor_delta_ms,
                    metadata={
                        "cluster_id": cand["cluster_id"],
                        "n_pts": cand["n_pts"],
                        "extent_norm": cand["extent_norm"],
                        "confirmed": confirmed,
                        "moving": moving,
                        "mean_abs_doppler": cand["mean_abs_doppler"],
                        "candidate_track_id": tr.get("track_id"),
                    },
                )
            )

        return sorted(detections, key=lambda d: d.confidence, reverse=True)
