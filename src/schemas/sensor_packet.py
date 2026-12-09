"""
Strict 10Hz Synchronized Sensor Packet & Per-Modality 3D Observation Contracts (4 Modalities).

Canonical modality order for the binary availability mask:
    index 0 -> "rgb"       (stereo/monocular RGB image pair or synthetic detections)
    index 1 -> "lidar_360" (Livox Mid-360 3D point cloud or synthetic clusters)
    index 2 -> "radar"     (mmWave radar point cloud `radar_enhance_pcl`)
    index 3 -> "audio"     (4-channel microphone array 100 ms window)
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np

CANONICAL_MODALITIES: Tuple[str, ...] = ("rgb", "lidar_360", "radar", "audio")
MODALITY_INDEX: Dict[str, int] = {m: idx for idx, m in enumerate(CANONICAL_MODALITIES)}

BBox2D = Tuple[float, float, float, float, float]  # (u_center, v_center, width, height, conf)


@dataclasses.dataclass(frozen=True)
class RGBPayload:
    """Synchronized stereo/monocular RGB sensor payload."""

    timestamp: float
    frame_idx: int = -1
    left_img: Optional[np.ndarray] = None
    right_img: Optional[np.ndarray] = None
    has_stereo: bool = False
    synthetic_left_bbox: Optional[BBox2D] = None
    synthetic_right_bbox: Optional[BBox2D] = None


@dataclasses.dataclass(frozen=True)
class LiDARPayload:
    """Synchronized 360-degree LiDAR point cloud payload (native LiDAR frame)."""

    timestamp: float
    frame_idx: int = -1
    points: Optional[np.ndarray] = None  # (N, 3) float32/64 in lidar_360_native frame
    synthetic_clusters: Optional[List[Dict[str, Any]]] = None

    def __post_init__(self) -> None:
        if self.points is not None:
            pts = np.asarray(self.points)
            if pts.ndim != 2 or pts.shape[1] < 3:
                raise ValueError(
                    f"LiDARPayload.points must have shape (N, >=3), got {pts.shape}"
                )


@dataclasses.dataclass(frozen=True)
class RadarPayload:
    """Synchronized mmWave radar point cloud payload (native radar frame)."""

    timestamp: float
    frame_idx: int = -1
    points: Optional[np.ndarray] = None  # (M, >=3) [x, y, z, (doppler, intensity, ...)]

    def __post_init__(self) -> None:
        if self.points is not None:
            pts = np.asarray(self.points)
            if pts.ndim != 2 or pts.shape[1] < 3:
                raise ValueError(
                    f"RadarPayload.points must have shape (M, >=3), got {pts.shape}"
                )


@dataclasses.dataclass(frozen=True)
class AudioPayload:
    """Synchronized 4-channel microphone array 100 ms audio window."""

    timestamp: float
    frame_idx: int = -1
    waveform: Optional[np.ndarray] = None  # (C, N_samples) float32/64, typically C=4
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"AudioPayload.sample_rate must be > 0, got {self.sample_rate}")
        if self.waveform is not None:
            wf = np.asarray(self.waveform)
            if wf.ndim != 2 or wf.shape[0] < 1 or wf.shape[1] < 1:
                raise ValueError(
                    f"AudioPayload.waveform must have shape (C>=1, N>=1), got {wf.shape}"
                )


@dataclasses.dataclass(frozen=True)
class SynchronizedSensorPacket:
    """
    Strict 10Hz master-clock sensor packet consumed by all tracking/fusion models.

    Contract Invariants:
    1. `availability_mask` is a 1D uint8 array of length 4 (`[rgb, lidar_360, radar, audio]`)
       containing only 0 or 1.
    2. For every modality `m`, `getattr(self, m) is not None` IFF
       `availability_mask[MODALITY_INDEX[m]] == 1` (zero stale payload leakage).
    3. `sensor_deltas_ms[m]` is a finite float when active and None when missing.
    4. Every 10Hz master tick emits a packet even when all mask entries are 0.
    """

    tick_idx: int
    master_timestamp: float
    availability_mask: np.ndarray
    sensor_deltas_ms: Dict[str, Optional[float]]
    rgb: Optional[RGBPayload] = None
    lidar_360: Optional[LiDARPayload] = None
    radar: Optional[RadarPayload] = None
    audio: Optional[AudioPayload] = None
    sequence_id: str = "default"

    def __post_init__(self) -> None:
        if self.tick_idx < 0:
            raise ValueError(f"tick_idx must be >= 0, got {self.tick_idx}")
        if not np.isfinite(self.master_timestamp):
            raise ValueError(f"master_timestamp must be finite, got {self.master_timestamp}")

        mask = np.asarray(self.availability_mask, dtype=np.uint8)
        # Accept legacy 3-element masks seamlessly by padding audio=0 when audio payload is None
        if mask.shape == (3,) and self.audio is None:
            mask = np.array([mask[0], mask[1], mask[2], 0], dtype=np.uint8)
        if mask.shape != (len(CANONICAL_MODALITIES),):
            raise ValueError(
                f"availability_mask must have shape {(len(CANONICAL_MODALITIES),)}, got {mask.shape}"
            )
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError(f"availability_mask must be binary {{0, 1}}, got {mask.tolist()}")

        mask = mask.copy()
        mask.setflags(write=False)
        object.__setattr__(self, "availability_mask", mask)

        normalized_deltas: Dict[str, Optional[float]] = {}
        for idx, mod in enumerate(CANONICAL_MODALITIES):
            payload = getattr(self, mod)
            is_present = bool(mask[idx] == 1)
            if is_present and payload is None:
                raise ValueError(
                    f"Contract violation: availability_mask[{mod}] == 1 but payload is None."
                )
            if not is_present and payload is not None:
                raise ValueError(
                    f"Contract violation: availability_mask[{mod}] == 0 but payload is not None."
                )

            delta = self.sensor_deltas_ms.get(mod, None)
            if is_present:
                if delta is None or not np.isfinite(float(delta)):
                    raise ValueError(
                        f"Contract violation: active modality '{mod}' requires finite sensor_deltas_ms."
                    )
                normalized_deltas[mod] = float(delta)
            else:
                if delta is not None:
                    raise ValueError(
                        f"Contract violation: missing modality '{mod}' must have sensor_deltas_ms=None."
                    )
                normalized_deltas[mod] = None

        object.__setattr__(self, "sensor_deltas_ms", normalized_deltas)

    @property
    def has_rgb(self) -> bool:
        return bool(self.availability_mask[MODALITY_INDEX["rgb"]] == 1)

    @property
    def has_lidar(self) -> bool:
        return bool(self.availability_mask[MODALITY_INDEX["lidar_360"]] == 1)

    @property
    def has_radar(self) -> bool:
        return bool(self.availability_mask[MODALITY_INDEX["radar"]] == 1)

    @property
    def has_audio(self) -> bool:
        return bool(self.availability_mask[MODALITY_INDEX["audio"]] == 1)

    @property
    def mask_tuple(self) -> Tuple[int, int, int, int]:
        return (
            int(self.availability_mask[0]),
            int(self.availability_mask[1]),
            int(self.availability_mask[2]),
            int(self.availability_mask[3]),
        )

    @property
    def active_modalities(self) -> Tuple[str, ...]:
        return tuple(
            mod for idx, mod in enumerate(CANONICAL_MODALITIES) if self.availability_mask[idx] == 1
        )

    def with_dropped_modalities(self, drop_modalities: Iterable[str]) -> "SynchronizedSensorPacket":
        """Return a new validated packet with specified modalities masked out (set to 0 / None)."""
        drop_set = set(drop_modalities)
        unknown = drop_set - set(CANONICAL_MODALITIES)
        if unknown:
            raise ValueError(f"Unknown modalities to drop: {sorted(unknown)}")

        new_mask = self.availability_mask.copy()
        new_deltas = dict(self.sensor_deltas_ms)
        kwargs: Dict[str, Any] = {
            "rgb": self.rgb,
            "lidar_360": self.lidar_360,
            "radar": self.radar,
            "audio": self.audio,
        }
        for mod in drop_set:
            new_mask[MODALITY_INDEX[mod]] = 0
            new_deltas[mod] = None
            kwargs[mod] = None

        return SynchronizedSensorPacket(
            tick_idx=self.tick_idx,
            master_timestamp=self.master_timestamp,
            availability_mask=new_mask,
            sensor_deltas_ms=new_deltas,
            sequence_id=self.sequence_id,
            **kwargs,
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        """Lightweight JSON-serializable metadata summary (without raw buffers)."""
        return {
            "sequence_id": self.sequence_id,
            "tick_idx": self.tick_idx,
            "master_timestamp": round(self.master_timestamp, 6),
            "availability_mask": [int(v) for v in self.availability_mask],
            "active_modalities": list(self.active_modalities),
            "sensor_deltas_ms": dict(self.sensor_deltas_ms),
        }


@dataclasses.dataclass
class ModalityDetection3D:
    """
    Normalized per-modality observation in the Leica world frame.
    For 3D spatial sensors (`rgb`, `lidar_360`, `radar`), `position_world` and
    `covariance_3d` encode the 3D position estimate. For acoustic (`audio`),
    `confidence` carries UAV presence probability and `feature_vector` / `metadata`
    carry spectral harmonic & GCC-PHAT Direction-of-Arrival (DoA) features.
    """

    modality: str
    timestamp: float
    position_world: np.ndarray        # (3,) float64 [x, y, z] in meters (or zeros for audio-only)
    covariance_3d: np.ndarray         # (3, 3) float64 symmetric positive-definite covariance
    confidence: float                 # Calibrated confidence / presence probability in [0.0, 1.0]
    velocity_world: Optional[np.ndarray] = None
    feature_vector: Optional[np.ndarray] = None
    sensor_delta_ms: float = 0.0
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality not in CANONICAL_MODALITIES:
            raise ValueError(f"Unsupported modality '{self.modality}'. Expected one of {CANONICAL_MODALITIES}.")

        pos = np.asarray(self.position_world, dtype=np.float64).reshape(-1)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError(f"position_world must be finite shape (3,), got {pos}")
        self.position_world = pos

        cov = np.asarray(self.covariance_3d, dtype=np.float64)
        if cov.shape != (3, 3) or not np.isfinite(cov).all():
            raise ValueError(f"covariance_3d must be finite shape (3, 3), got {cov.shape}")
        self.covariance_3d = cov

        conf = float(self.confidence)
        if not np.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")
        self.confidence = conf

        if self.velocity_world is not None:
            vel = np.asarray(self.velocity_world, dtype=np.float64).reshape(-1)
            if vel.shape != (3,) or not np.isfinite(vel).all():
                raise ValueError(f"velocity_world must be finite shape (3,), got {vel}")
            self.velocity_world = vel

        if self.feature_vector is not None:
            feat = np.asarray(self.feature_vector, dtype=np.float32).reshape(-1)
            if not np.isfinite(feat).all():
                raise ValueError("feature_vector contains non-finite values")
            self.feature_vector = feat
