"""
Model 3: Unimodal 4-Channel Audio Presence & DoA Baseline Pipeline.

Evaluates UAV acoustic presence (`detected = presence_conf >= presence_threshold`)
and GCC-PHAT Direction-of-Arrival azimuth (`heading`) from 100 ms 4-channel audio windows.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

from src.modalities.audio_detector import AudioFrontEnd
from src.schemas.sensor_packet import SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D
from src.tracking.base import BaseDronePipeline


class Model3AudioBaselinePipeline(BaseDronePipeline):
    """Unimodal 4-channel Audio presence & DoA baseline."""

    name: str = "model3_audio_baseline"

    def __init__(self, presence_threshold: float = 0.50, track_id: int = 1) -> None:
        self.presence_threshold = float(presence_threshold)
        self.track_id = int(track_id)
        self.audio_frontend = AudioFrontEnd(presence_threshold=presence_threshold)

    def reset(self) -> None:
        self.audio_frontend.reset()

    def get_summary(self) -> Dict[str, float]:
        return self.audio_frontend.get_summary()

    def step(self, packet: SynchronizedSensorPacket) -> Tuple[TrackState3D, TickDiagnostics]:
        t0 = time.perf_counter()
        det = None
        if packet.has_audio and packet.audio is not None:
            delta_ms = packet.sensor_deltas_ms.get("audio") or 0.0
            det = self.audio_frontend.analyze_window(packet.audio, sensor_delta_ms=delta_ms)
        audio_ms = (time.perf_counter() - t0) * 1000.0

        if det is not None:
            conf = float(det.confidence)
            detected = conf >= self.presence_threshold
            az = float(det.metadata.get("azimuth_rad", 0.0))
            note = f"audio_doa_deg={az * 57.2958:.1f}" if detected else "audio_below_thresh"
        else:
            conf = 0.0
            detected = False
            az = 0.0
            note = "audio_unavailable"

        state = TrackState3D(
            t=packet.master_timestamp,
            id=self.track_id if detected else -1,
            x=0.0,
            y=0.0,
            z=0.0,
            vx=0.0,
            vy=0.0,
            vz=0.0,
            conf=conf,
        )
        diag = TickDiagnostics(
            t=packet.master_timestamp,
            detected=detected,
            latency_ms=audio_ms,
            active_mask=packet.mask_tuple,
            model_name=self.name,
            class_label="drone",
            heading=az,
            notes=note,
            stage_latencies_ms={"audio": audio_ms},
        )
        return state, diag
