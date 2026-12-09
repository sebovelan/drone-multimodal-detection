"""
Strict Unified 3D Track State Output Schema: (t, id, x, y, z, vx, vy, vz, conf).

Every model in the monorepo (Model 0 RGB baseline, Model 1 LiDAR baseline,
Strategy A Bayesian Late Fusion + UKF, Strategy B Cross-Modal Attention Fusion)
MUST emit TrackState3D instances conforming to this exact 9-field schema so
the shared 5Hz Leica MS60 evaluator benchmarks all models identically.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

CANONICAL_STATE_COLUMNS: Tuple[str, ...] = (
    "t",
    "id",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "conf",
)

CANONICAL_DETECTION_COLUMNS: Tuple[str, ...] = (
    "t",
    "present",
    "conf",
    "x",
    "y",
    "z",
)


@dataclasses.dataclass(frozen=True)
class DetectionOutput3D:
    """
    Standardized per-tick drone detection output (FR-08):
    (t, present, conf, x, y, z).
    """

    t: float
    present: bool
    conf: float
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "present", bool(self.present))
        for field_name in ("t", "conf", "x", "y", "z"):
            val = float(getattr(self, field_name))
            if not np.isfinite(val):
                raise ValueError(f"DetectionOutput3D.{field_name} must be finite, got {val}")
            object.__setattr__(self, field_name, val)
        if not (0.0 <= self.conf <= 1.0):
            raise ValueError(f"DetectionOutput3D.conf must be in [0.0, 1.0], got {self.conf}")

    def to_tuple(self) -> Tuple[float, bool, float, float, float, float]:
        return (self.t, self.present, self.conf, self.x, self.y, self.z)

    def to_dict(self) -> Dict[str, float | bool]:
        return {
            "t": self.t,
            "present": self.present,
            "conf": self.conf,
            "x": self.x,
            "y": self.y,
            "z": self.z,
        }


@dataclasses.dataclass(frozen=True)
class TrackState3D:
    """Canonical 9-field 3D drone state vector: (t, id, x, y, z, vx, vy, vz, conf)."""

    t: float
    id: int
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    conf: float

    def __post_init__(self) -> None:
        if not isinstance(self.id, (int, np.integer)):
            raise TypeError(f"TrackState3D.id must be an integer, got {type(self.id).__name__}")
        object.__setattr__(self, "id", int(self.id))

        for field_name in ("t", "x", "y", "z", "vx", "vy", "vz", "conf"):
            val = float(getattr(self, field_name))
            if not np.isfinite(val):
                raise ValueError(f"TrackState3D.{field_name} must be finite, got {val}")
            object.__setattr__(self, field_name, val)

        if not (0.0 <= self.conf <= 1.0):
            raise ValueError(f"TrackState3D.conf must be in [0.0, 1.0], got {self.conf}")

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.vz], dtype=np.float64)

    @property
    def heading(self) -> float:
        """Horizontal heading angle (yaw in radians): atan2(vy, vx)."""
        return float(np.arctan2(self.vy, self.vx)) if np.hypot(self.vx, self.vy) > 1e-2 else 0.0

    @property
    def speed(self) -> float:
        return float(np.linalg.norm([self.vx, self.vy, self.vz]))

    def to_tuple(self) -> Tuple[float, int, float, float, float, float, float, float, float]:
        """Return exact 9-element canonical tuple (t, id, x, y, z, vx, vy, vz, conf)."""
        return (self.t, self.id, self.x, self.y, self.z, self.vx, self.vy, self.vz, self.conf)

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "t": self.t,
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "vx": self.vx,
            "vy": self.vy,
            "vz": self.vz,
            "conf": self.conf,
        }


@dataclasses.dataclass(frozen=True)
class TickDiagnostics:
    """Per-tick operational diagnostics paired 1-to-1 with TrackState3D (NFR-04)."""

    t: float
    detected: bool
    latency_ms: float
    active_mask: Tuple[int, ...] = (0, 0, 0, 0)
    model_name: str = "unknown"
    class_label: str = "drone"
    heading: float = 0.0
    notes: str = ""
    stage_latencies_ms: Dict[str, float] = dataclasses.field(default_factory=dict)
    rgb_bbox: Optional[Tuple[float, float, float, float, float]] = None

    def to_dict(self) -> Dict[str, object]:
        m = self.active_mask
        mask_audio = int(m[3]) if len(m) >= 4 else 0
        row: Dict[str, object] = {
            "t": float(self.t),
            "detected": bool(self.detected),
            "latency_ms": float(self.latency_ms),
            "mask_rgb": int(m[0]) if len(m) >= 1 else 0,
            "mask_lidar": int(m[1]) if len(m) >= 2 else 0,
            "mask_radar": int(m[2]) if len(m) >= 3 else 0,
            "mask_audio": mask_audio,
            "model_name": self.model_name,
            "class_label": self.class_label,
            "heading": float(self.heading),
            "notes": self.notes,
        }
        for stage_k, stage_v in self.stage_latencies_ms.items():
            row[f"stage_{stage_k}_ms"] = round(float(stage_v), 4)
        return row


def states_to_dataframe(states: Sequence[TrackState3D]) -> pd.DataFrame:
    """Convert TrackState3D records to a DataFrame with exact canonical columns."""
    if not states:
        return pd.DataFrame(columns=list(CANONICAL_STATE_COLUMNS))
    df = pd.DataFrame([s.to_dict() for s in states], columns=list(CANONICAL_STATE_COLUMNS))
    df["id"] = df["id"].astype(int)
    return df


def detections_from_states(
    states: Sequence[TrackState3D], diagnostics: Sequence[TickDiagnostics]
) -> List[DetectionOutput3D]:
    """Derive standardized FR-08 DetectionOutput3D records from states + diagnostics."""
    if len(states) != len(diagnostics):
        raise ValueError("states and diagnostics must have equal length.")
    return [
        DetectionOutput3D(
            t=s.t,
            present=d.detected,
            conf=s.conf,
            x=s.x,
            y=s.y,
            z=s.z,
        )
        for s, d in zip(states, diagnostics)
    ]


def detections_to_dataframe(detections: Sequence[DetectionOutput3D]) -> pd.DataFrame:
    """Convert DetectionOutput3D records to a DataFrame with exact FR-08 columns."""
    if not detections:
        return pd.DataFrame(columns=list(CANONICAL_DETECTION_COLUMNS))
    df = pd.DataFrame([d.to_dict() for d in detections], columns=list(CANONICAL_DETECTION_COLUMNS))
    df["present"] = df["present"].astype(bool)
    return df


def save_detections_csv(detections: Sequence[DetectionOutput3D], path: str | Path) -> Path:
    """Write standardized FR-08 detection outputs `(t, present, conf, x, y, z)` to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    detections_to_dataframe(detections).to_csv(out_path, index=False)
    return out_path


def diagnostics_to_dataframe(diags: Sequence[TickDiagnostics]) -> pd.DataFrame:
    """Convert TickDiagnostics records to a structured pandas DataFrame."""
    base_cols = [
        "t",
        "detected",
        "latency_ms",
        "mask_rgb",
        "mask_lidar",
        "mask_radar",
        "mask_audio",
        "model_name",
        "class_label",
        "heading",
        "notes",
    ]
    if not diags:
        return pd.DataFrame(columns=base_cols)
    return pd.DataFrame([d.to_dict() for d in diags])


def save_states_csv(states: Sequence[TrackState3D], path: str | Path) -> Path:
    """Write TrackState3D records to CSV with strictly canonical 9-column header."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = states_to_dataframe(states)
    df.to_csv(out_path, index=False)
    return out_path


def load_states_csv(path: str | Path) -> List[TrackState3D]:
    """Read and validate canonical TrackState3D records from CSV."""
    df = pd.read_csv(path)
    missing = set(CANONICAL_STATE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"State CSV missing canonical columns: {sorted(missing)}")
    states: List[TrackState3D] = []
    for row in df[list(CANONICAL_STATE_COLUMNS)].itertuples(index=False):
        states.append(
            TrackState3D(
                t=float(row.t),
                id=int(row.id),
                x=float(row.x),
                y=float(row.y),
                z=float(row.z),
                vx=float(row.vx),
                vy=float(row.vy),
                vz=float(row.vz),
                conf=float(row.conf),
            )
        )
    return states


def save_states_jsonl(states: Iterable[TrackState3D], path: str | Path) -> Path:
    """Write TrackState3D records as newline-delimited JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for state in states:
            f.write(json.dumps(state.to_dict()) + "\n")
    return out_path
