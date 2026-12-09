"""
10Hz Master-Clock Multimodal Synchronizer (Offline Deterministic Grid + Online Bounded Watermark).

Replaces colleague's RGB-anchored synchronizer with a modality-agnostic 10Hz master clock:
- Every master tick `t_k = t_0 + k / hz` emits a validated `SynchronizedSensorPacket`.
- Missing or out-of-tolerance modalities receive mask bit `0` and `payload=None` (never stale data).
- RGB outage does NOT suppress LiDAR or Radar emissions, enabling true sensor-dropout resilience.
"""

from __future__ import annotations

import bisect
from collections import deque
import threading
import time
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Tuple
import numpy as np

from src.data.dataset_loader import MMAUDSequenceLoader
from src.schemas.sensor_packet import (
    AudioPayload,
    CANONICAL_MODALITIES,
    MODALITY_INDEX,
    LiDARPayload,
    RGBPayload,
    RadarPayload,
    SynchronizedSensorPacket,
)

DEFAULT_TOLERANCES_MS: Dict[str, float] = {
    "rgb": 50.0,
    "lidar_360": 60.0,
    "radar": 60.0,
    "audio": 60.0,
}


def _match_nearest_index(
    timestamps: Sequence[float],
    target_t: float,
    tolerance_sec: float,
    used_indices: Optional[set] = None,
    causal: bool = False,
) -> Optional[int]:
    """
    Find nearest index in sorted `timestamps` within `tolerance_sec` of `target_t`.
    When `causal=True`, enforces zero future-frame leakage (NFR-02): `timestamp <= target_t`.
    """
    if not timestamps:
        return None
    if causal:
        pos = bisect.bisect_right(timestamps, target_t + 1e-9) - 1
        while pos >= 0:
            if used_indices is not None and pos in used_indices:
                pos -= 1
                continue
            dt = target_t - timestamps[pos]
            if 0.0 <= dt + 1e-9 and dt <= tolerance_sec + 1e-9:
                return pos
            break
        return None

    pos = bisect.bisect_left(timestamps, target_t)
    candidates = [idx for idx in (pos - 1, pos) if 0 <= idx < len(timestamps)]
    if used_indices is not None:
        candidates = [idx for idx in candidates if idx not in used_indices]
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(timestamps[i] - target_t))
    if abs(timestamps[best] - target_t) <= tolerance_sec + 1e-9:
        return best
    return None


class MasterClockSynchronizer:
    """
    Deterministic fixed-rate (default 10Hz) master-clock synchronizer.

    Aligns heterogeneous sensor streams (e.g., 30Hz RGB, ~9.55-10Hz LiDAR, 10Hz Radar)
    onto uniform discrete timestamps `t_k = t_0 + k * (1 / hz)` with strict binary
    availability masks and per-sensor timestamp deltas.
    """

    def __init__(
        self,
        hz: float = 10.0,
        tolerances_ms: Optional[Dict[str, float]] = None,
        allow_reuse: bool = False,
        causal: bool = False,
    ) -> None:
        if hz <= 0:
            raise ValueError(f"Master clock frequency hz must be > 0, got {hz}")
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.allow_reuse = bool(allow_reuse)
        self.causal = bool(causal)
        self.tolerances_ms: Dict[str, float] = dict(DEFAULT_TOLERANCES_MS)
        if tolerances_ms:
            for k, v in tolerances_ms.items():
                if k not in CANONICAL_MODALITIES:
                    raise ValueError(f"Unknown modality '{k}' in tolerances_ms")
                if v < 0:
                    raise ValueError(f"Tolerance for '{k}' must be >= 0, got {v}")
                self.tolerances_ms[k] = float(v)

    def _compute_time_bounds(
        self, loader: MMAUDSequenceLoader, max_duration_sec: Optional[float] = None
    ) -> Tuple[float, float]:
        starts: List[float] = []
        ends: List[float] = []
        for records in (loader.rgb_records, loader.lidar_records, loader.radar_records, loader.audio_records):
            if records:
                starts.append(float(records[0].timestamp))
                ends.append(float(records[-1].timestamp))
        if not starts:
            raise ValueError("Cannot synchronize loader with no sensor records.")
        t_start = min(starts)
        t_end = max(ends)
        if max_duration_sec is not None:
            if max_duration_sec <= 0:
                raise ValueError(f"max_duration_sec must be > 0, got {max_duration_sec}")
            t_end = min(t_end, t_start + float(max_duration_sec))
        return t_start, t_end

    def iter_packets(
        self,
        loader: MMAUDSequenceLoader,
        load_images: bool = True,
        load_points: bool = True,
        max_duration_sec: Optional[float] = None,
    ) -> Iterator[SynchronizedSensorPacket]:
        """Lazily yield synchronized 10Hz packets across the sequence."""
        rgb_recs = sorted(loader.rgb_records, key=lambda r: r.timestamp)
        lidar_recs = sorted(loader.lidar_records, key=lambda r: r.timestamp)
        radar_recs = sorted(loader.radar_records, key=lambda r: r.timestamp)
        audio_recs = sorted(loader.audio_records, key=lambda r: r.timestamp)

        rgb_ts = [r.timestamp for r in rgb_recs]
        lidar_ts = [r.timestamp for r in lidar_recs]
        radar_ts = [r.timestamp for r in radar_recs]
        audio_ts = [r.timestamp for r in audio_recs]

        t_start, t_end = self._compute_time_bounds(loader, max_duration_sec=max_duration_sec)
        n_ticks = int(np.floor((t_end - t_start) * self.hz + 1e-6)) + 1

        used_rgb: Optional[set] = None if self.allow_reuse else set()
        used_lidar: Optional[set] = None if self.allow_reuse else set()
        used_radar: Optional[set] = None if self.allow_reuse else set()
        used_audio: Optional[set] = None if self.allow_reuse else set()

        tol_rgb = self.tolerances_ms["rgb"] * 1e-3
        tol_lidar = self.tolerances_ms["lidar_360"] * 1e-3
        tol_radar = self.tolerances_ms["radar"] * 1e-3
        tol_audio = self.tolerances_ms["audio"] * 1e-3

        for tick_idx in range(n_ticks):
            t_master = float(t_start + tick_idx * self.dt)
            mask = np.zeros(len(CANONICAL_MODALITIES), dtype=np.uint8)
            deltas_ms: Dict[str, Optional[float]] = {m: None for m in CANONICAL_MODALITIES}

            rgb_payload: Optional[RGBPayload] = None
            lidar_payload: Optional[LiDARPayload] = None
            radar_payload: Optional[RadarPayload] = None
            audio_payload: Optional[AudioPayload] = None

            rgb_idx = _match_nearest_index(rgb_ts, t_master, tol_rgb, used_rgb, causal=self.causal)
            if rgb_idx is not None:
                if used_rgb is not None:
                    used_rgb.add(rgb_idx)
                rgb_payload = rgb_recs[rgb_idx].to_payload(load_images=load_images)
                mask[MODALITY_INDEX["rgb"]] = 1
                deltas_ms["rgb"] = (rgb_payload.timestamp - t_master) * 1000.0

            lidar_idx = _match_nearest_index(lidar_ts, t_master, tol_lidar, used_lidar, causal=self.causal)
            if lidar_idx is not None:
                if used_lidar is not None:
                    used_lidar.add(lidar_idx)
                lidar_payload = lidar_recs[lidar_idx].to_payload(load_points=load_points)
                mask[MODALITY_INDEX["lidar_360"]] = 1
                deltas_ms["lidar_360"] = (lidar_payload.timestamp - t_master) * 1000.0

            radar_idx = _match_nearest_index(radar_ts, t_master, tol_radar, used_radar, causal=self.causal)
            if radar_idx is not None:
                if used_radar is not None:
                    used_radar.add(radar_idx)
                radar_payload = radar_recs[radar_idx].to_payload(load_points=load_points)
                mask[MODALITY_INDEX["radar"]] = 1
                deltas_ms["radar"] = (radar_payload.timestamp - t_master) * 1000.0

            audio_idx = _match_nearest_index(audio_ts, t_master, tol_audio, used_audio, causal=self.causal)
            if audio_idx is not None:
                if used_audio is not None:
                    used_audio.add(audio_idx)
                audio_payload = audio_recs[audio_idx].to_payload(load_audio=True)
                mask[MODALITY_INDEX["audio"]] = 1
                deltas_ms["audio"] = (audio_payload.timestamp - t_master) * 1000.0

            yield SynchronizedSensorPacket(
                tick_idx=tick_idx,
                master_timestamp=t_master,
                availability_mask=mask,
                sensor_deltas_ms=deltas_ms,
                rgb=rgb_payload,
                lidar_360=lidar_payload,
                radar=radar_payload,
                audio=audio_payload,
                sequence_id=loader.sequence_id,
            )

    def synchronize(
        self,
        loader: MMAUDSequenceLoader,
        load_images: bool = True,
        load_points: bool = True,
        max_duration_sec: Optional[float] = None,
    ) -> Tuple[List[SynchronizedSensorPacket], Dict[str, Any]]:
        """Materialize all 10Hz packets and compute synchronization telemetry summary."""
        packets = list(
            self.iter_packets(
                loader,
                load_images=load_images,
                load_points=load_points,
                max_duration_sec=max_duration_sec,
            )
        )
        summary = summarize_packets(packets, hz=self.hz, tolerances_ms=self.tolerances_ms)
        return packets, summary


def summarize_packets(
    packets: Sequence[SynchronizedSensorPacket],
    hz: float = 10.0,
    tolerances_ms: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute modality availability rates and synchronization jitter statistics."""
    n = len(packets)
    per_modality: Dict[str, Dict[str, Any]] = {}
    for mod in CANONICAL_MODALITIES:
        deltas = [abs(p.sensor_deltas_ms[mod]) for p in packets if p.sensor_deltas_ms[mod] is not None]
        per_modality[mod] = {
            "available_ticks": len(deltas),
            "availability_rate": round(len(deltas) / n, 4) if n else 0.0,
            "mean_abs_delta_ms": round(float(np.mean(deltas)), 3) if deltas else None,
            "max_abs_delta_ms": round(float(np.max(deltas)), 3) if deltas else None,
        }

    both_rgb_lidar = sum(1 for p in packets if p.has_rgb and p.has_lidar)
    empty_ticks = sum(1 for p in packets if not p.active_modalities)
    return {
        "master_hz": hz,
        "total_ticks": n,
        "both_rgb_and_lidar_ticks": both_rgb_lidar,
        "empty_ticks": empty_ticks,
        "tolerances_ms": dict(tolerances_ms or DEFAULT_TOLERANCES_MS),
        "modalities": per_modality,
    }


class OnlineMasterClockSynchronizer:
    """
    Bounded online 10Hz master-clock join (evolution of colleague's `OnlineSynchronizer`).

    Buffers arriving sensor payloads in per-modality bounded deques and emits a
    `SynchronizedSensorPacket` at each 10Hz tick as soon as either:
    - All expected active modalities have passed watermark `t_tick + tol`, OR
    - `wait_ms` wall-clock timeout elapses (preventing head-of-line blocking during sensor outages).
    """

    def __init__(
        self,
        hz: float = 10.0,
        tolerances_ms: Optional[Dict[str, float]] = None,
        wait_ms: float = 150.0,
        capacity: int = 64,
        expected_modalities: Sequence[str] = ("rgb", "lidar_360"),
    ) -> None:
        if hz <= 0 or wait_ms < 0 or capacity < 1:
            raise ValueError("Invalid OnlineMasterClockSynchronizer configuration")
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.wait_ms = float(wait_ms)
        self.capacity = int(capacity)
        self.tolerances_ms = dict(DEFAULT_TOLERANCES_MS)
        if tolerances_ms:
            self.tolerances_ms.update(tolerances_ms)
        self.expected_modalities = tuple(expected_modalities)

        self._lock = threading.Lock()
        self._buffers: Dict[str, Deque[Any]] = {m: deque(maxlen=capacity) for m in CANONICAL_MODALITIES}
        self._watermarks: Dict[str, float] = {m: float("-inf") for m in CANONICAL_MODALITIES}
        self._origin: Optional[float] = None
        self._next_tick_idx: int = 0
        self._tick_opened_monotonic: Optional[float] = None
        self._emitted: List[SynchronizedSensorPacket] = []

    def push(
        self, modality: str, payload: RGBPayload | LiDARPayload | RadarPayload | AudioPayload
    ) -> List[SynchronizedSensorPacket]:
        """Ingest one sensor payload and emit any newly ready 10Hz packets."""
        if modality not in CANONICAL_MODALITIES:
            raise ValueError(f"Unknown modality: {modality}")
        now = time.monotonic()
        with self._lock:
            ts = float(payload.timestamp)
            if self._origin is None:
                self._origin = ts
                self._tick_opened_monotonic = now
            self._buffers[modality].append(payload)
            self._watermarks[modality] = max(self._watermarks[modality], ts)
            return self._drain_locked(now, flush_all=False)

    def tick(self) -> List[SynchronizedSensorPacket]:
        """Advance timeout-based draining without new sensor arrivals."""
        with self._lock:
            return self._drain_locked(time.monotonic(), flush_all=False)

    def finish(self) -> List[SynchronizedSensorPacket]:
        """Flush all remaining ticks up to the latest sensor watermark."""
        with self._lock:
            return self._drain_locked(time.monotonic(), flush_all=True)

    @property
    def packets(self) -> List[SynchronizedSensorPacket]:
        with self._lock:
            return list(self._emitted)

    def _drain_locked(self, now: float, flush_all: bool) -> List[SynchronizedSensorPacket]:
        if self._origin is None:
            return []
        latest_ts = max(self._watermarks.values())
        newly_emitted: List[SynchronizedSensorPacket] = []

        while True:
            t_tick = self._origin + self._next_tick_idx * self.dt
            if t_tick > latest_ts + 1e-6:
                break

            all_past_watermark = all(
                self._watermarks[m] >= t_tick + self.tolerances_ms[m] * 1e-3
                for m in self.expected_modalities
            )
            timed_out = (
                self._tick_opened_monotonic is not None
                and (now - self._tick_opened_monotonic) * 1000.0 >= self.wait_ms
            )
            if not (flush_all or all_past_watermark or timed_out):
                break

            packet = self._assemble_tick_locked(self._next_tick_idx, t_tick)
            self._emitted.append(packet)
            newly_emitted.append(packet)
            self._next_tick_idx += 1
            self._tick_opened_monotonic = now

        return newly_emitted

    def _assemble_tick_locked(self, tick_idx: int, t_tick: float) -> SynchronizedSensorPacket:
        mask = np.zeros(len(CANONICAL_MODALITIES), dtype=np.uint8)
        deltas_ms: Dict[str, Optional[float]] = {m: None for m in CANONICAL_MODALITIES}
        payloads: Dict[str, Any] = {m: None for m in CANONICAL_MODALITIES}

        for mod in CANONICAL_MODALITIES:
            buf = self._buffers[mod]
            if not buf:
                continue
            tol_sec = self.tolerances_ms[mod] * 1e-3
            best = min(buf, key=lambda p: abs(p.timestamp - t_tick))
            if abs(best.timestamp - t_tick) <= tol_sec + 1e-9:
                mask[MODALITY_INDEX[mod]] = 1
                deltas_ms[mod] = (best.timestamp - t_tick) * 1000.0
                payloads[mod] = best

        return SynchronizedSensorPacket(
            tick_idx=tick_idx,
            master_timestamp=t_tick,
            availability_mask=mask,
            sensor_deltas_ms=deltas_ms,
            rgb=payloads["rgb"],
            lidar_360=payloads["lidar_360"],
            radar=payloads["radar"],
            audio=payloads["audio"],
        )
