"""Strict shared data contracts for 10Hz sensor packets and 3D track state outputs."""

from src.schemas.sensor_packet import (
    CANONICAL_MODALITIES,
    MODALITY_INDEX,
    LiDARPayload,
    ModalityDetection3D,
    RGBPayload,
    RadarPayload,
    SynchronizedSensorPacket,
)
from src.schemas.state_output import (
    CANONICAL_DETECTION_COLUMNS,
    CANONICAL_STATE_COLUMNS,
    DetectionOutput3D,
    TickDiagnostics,
    TrackState3D,
    detections_from_states,
    detections_to_dataframe,
    diagnostics_to_dataframe,
    load_states_csv,
    save_detections_csv,
    save_states_csv,
    save_states_jsonl,
    states_to_dataframe,
)

__all__ = [
    "CANONICAL_MODALITIES",
    "MODALITY_INDEX",
    "RGBPayload",
    "LiDARPayload",
    "RadarPayload",
    "SynchronizedSensorPacket",
    "ModalityDetection3D",
    "CANONICAL_STATE_COLUMNS",
    "CANONICAL_DETECTION_COLUMNS",
    "DetectionOutput3D",
    "TrackState3D",
    "TickDiagnostics",
    "detections_from_states",
    "detections_to_dataframe",
    "save_detections_csv",
    "states_to_dataframe",
    "diagnostics_to_dataframe",
    "save_states_csv",
    "load_states_csv",
    "save_states_jsonl",
]
