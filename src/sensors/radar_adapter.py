"""
Extensible mmWave Radar Adapter Stub (MMAUD `radar_enhance_pcl`).

Conforms to the shared `ModalityDetection3D` contract so radar can be plugged into
Strategy A (Bayesian Late Fusion) and Strategy B (Cross-Modal Attention) whenever
`availability_mask[2] == 1`. Defaults cleanly to no observations when radar is absent.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import ModalityDetection3D, RadarPayload


class RadarFrontEndStub:
    """Minimal pass-through adapter for optional MMAUD radar_enhance_pcl point clouds."""

    def __init__(
        self,
        registry: CalibrationRegistry,
        min_range_m: float = 1.0,
        max_range_m: float = 60.0,
        default_confidence: float = 0.60,
        position_std_m: float = 0.35,
    ) -> None:
        self.registry = registry
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.default_confidence = float(default_confidence)
        self.position_std_m = float(position_std_m)

    def extract_detections(
        self, payload: Optional[RadarPayload], sensor_delta_ms: float = 0.0
    ) -> List[ModalityDetection3D]:
        if payload is None or payload.points is None or len(payload.points) == 0:
            return []
        pts = np.asarray(payload.points, dtype=np.float64)
        xyz = pts[:, :3]
        finite = xyz[np.isfinite(xyz).all(axis=1)]
        if len(finite) == 0:
            return []
        ranges = np.linalg.norm(finite, axis=1)
        valid = finite[(ranges >= self.min_range_m) & (ranges <= self.max_range_m)]
        if len(valid) == 0:
            return []
        centroid_world = self.registry.radar_to_world(valid.mean(axis=0))
        cov = np.eye(3, dtype=np.float64) * (self.position_std_m**2)
        feat = np.array(
            [
                centroid_world[0],
                centroid_world[1],
                centroid_world[2],
                float(len(valid)),
                self.default_confidence,
                sensor_delta_ms * 1e-3,
            ],
            dtype=np.float32,
        )
        return [
            ModalityDetection3D(
                modality="radar",
                timestamp=payload.timestamp,
                position_world=centroid_world,
                covariance_3d=cov,
                confidence=self.default_confidence,
                feature_vector=feat,
                sensor_delta_ms=sensor_delta_ms,
            )
        ]
