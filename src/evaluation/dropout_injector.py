"""
Deterministic Sensor-Dropout, Burst-Blackout & Clutter Stress-Test Injector (M4 — FR-13, NFR-01, NFR-07).

Applies seeded, contract-compliant degradations onto a 10Hz `SynchronizedSensorPacket` stream:
- Sensor removal (100% dropout of one modality)
- Random per-tick modality dropout (e.g., 30%, 50% RGB or LiDAR loss)
- Contiguous burst blackouts (e.g., 1.5s = 15 consecutive 10Hz ticks)
- Elevated clutter & false-positive stress (extra LiDAR clutter clusters + low-conf RGB false positives)
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import (
    CANONICAL_MODALITIES,
    LiDARPayload,
    RGBPayload,
    SynchronizedSensorPacket,
)


@dataclasses.dataclass(frozen=True)
class BurstBlackoutSpec:
    """Contiguous blackout window on a single modality."""

    modality: str
    start_tick: int
    duration_ticks: int

    def contains(self, tick_idx: int) -> bool:
        return self.start_tick <= tick_idx < (self.start_tick + self.duration_ticks)


@dataclasses.dataclass(frozen=True)
class DegradationScenario:
    """Complete deterministic specification of one M4 ablation/stress scenario."""

    name: str
    category: str = "custom"
    description: str = ""
    drop_rates: Dict[str, float] = dataclasses.field(default_factory=dict)
    burst_blackouts: Tuple[BurstBlackoutSpec, ...] = ()
    extra_lidar_clutter_clusters: int = 0
    rgb_spurious_fp_rate: float = 0.0
    seed_offset: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DegradationScenario":
        bursts = tuple(
            BurstBlackoutSpec(
                modality=str(b["modality"]),
                start_tick=int(b["start_tick"]),
                duration_ticks=int(b["duration_ticks"]),
            )
            for b in data.get("burst_blackouts", [])
        )
        drop_rates = {str(k): float(v) for k, v in data.get("drop_rates", {}).items()}
        for mod, rate in drop_rates.items():
            if mod not in CANONICAL_MODALITIES:
                raise ValueError(f"Unknown modality '{mod}' in scenario '{data.get('name')}'")
            if not (0.0 <= rate <= 1.0):
                raise ValueError(f"Dropout rate for '{mod}' must be in [0, 1], got {rate}")
        return cls(
            name=str(data["name"]),
            category=str(data.get("category", "custom")),
            description=str(data.get("description", "")),
            drop_rates=drop_rates,
            burst_blackouts=bursts,
            extra_lidar_clutter_clusters=int(data.get("extra_lidar_clutter_clusters", 0)),
            rgb_spurious_fp_rate=float(data.get("rgb_spurious_fp_rate", 0.0)),
            seed_offset=int(data.get("seed_offset", 0)),
        )


def apply_degradation_scenario(
    packets: Sequence[SynchronizedSensorPacket],
    scenario: DegradationScenario,
    registry: Optional[CalibrationRegistry] = None,
    base_seed: int = 42,
) -> List[SynchronizedSensorPacket]:
    """
    Transform a nominal 10Hz packet sequence according to `scenario` deterministically.
    Every returned packet strictly obeys all `SynchronizedSensorPacket` mask invariants.
    """
    rng = np.random.default_rng(base_seed + 1000 + scenario.seed_offset)
    degraded: List[SynchronizedSensorPacket] = []

    for pkt in packets:
        to_drop: List[str] = []

        # 1. Random per-modality dropout / full sensor removal
        for mod, rate in scenario.drop_rates.items():
            if rate >= 1.0 or (rate > 0.0 and float(rng.random()) < rate):
                to_drop.append(mod)

        # 2. Contiguous burst blackouts
        for burst in scenario.burst_blackouts:
            if burst.contains(pkt.tick_idx):
                to_drop.append(burst.modality)

        cur_pkt = pkt.with_dropped_modalities(to_drop) if to_drop else pkt

        # 3. Elevated clutter / spurious false-positive injection
        new_rgb = cur_pkt.rgb
        new_lidar = cur_pkt.lidar_360
        changed = False

        if (
            scenario.extra_lidar_clutter_clusters > 0
            and cur_pkt.has_lidar
            and cur_pkt.lidar_360 is not None
            and cur_pkt.lidar_360.points is not None
        ):
            base_pts = np.asarray(cur_pkt.lidar_360.points, dtype=np.float64)
            clutter_blocks = [base_pts]
            for _ in range(scenario.extra_lidar_clutter_clusters):
                # Inject compact drone-sized false clutter clusters away from rig center
                c_world = np.array(
                    [
                        rng.uniform(-11.0, 11.0),
                        rng.uniform(-11.0, 11.0),
                        rng.uniform(4.5, 19.0),
                    ],
                    dtype=np.float64,
                )
                c_lidar = registry.world_to_lidar(c_world) if registry is not None else c_world
                # Keep clutter at least 3.5m away from the existing target cluster centroid
                if len(base_pts) > 0:
                    high_pts = base_pts[base_pts[:, 2] > 6.0]
                    if len(high_pts) > 0 and float(np.linalg.norm(c_lidar - high_pts.mean(axis=0))) < 3.5:
                        c_lidar = c_lidar + np.array([5.0, -5.0, 0.0])
                pts_cluster = c_lidar + rng.normal(0.0, 0.11, size=(6, 3))
                clutter_blocks.append(pts_cluster)

            new_lidar = LiDARPayload(
                timestamp=cur_pkt.lidar_360.timestamp,
                frame_idx=cur_pkt.lidar_360.frame_idx,
                points=np.vstack(clutter_blocks),
                synthetic_clusters=cur_pkt.lidar_360.synthetic_clusters,
            )
            changed = True

        if (
            scenario.rgb_spurious_fp_rate > 0.0
            and cur_pkt.has_rgb
            and cur_pkt.rgb is not None
            and cur_pkt.rgb.synthetic_left_bbox is None
            and float(rng.random()) < scenario.rgb_spurious_fp_rate
        ):
            # When true drone is missed in RGB, inject a low-confidence spurious false-positive box
            spurious_box = (
                float(rng.uniform(120.0, 1160.0)),
                float(rng.uniform(100.0, 620.0)),
                float(rng.uniform(16.0, 42.0)),
                float(rng.uniform(12.0, 28.0)),
                float(rng.uniform(0.18, 0.28)),
            )
            new_rgb = RGBPayload(
                timestamp=cur_pkt.rgb.timestamp,
                frame_idx=cur_pkt.rgb.frame_idx,
                left_img=cur_pkt.rgb.left_img,
                right_img=cur_pkt.rgb.right_img,
                has_stereo=False,
                synthetic_left_bbox=spurious_box,
                synthetic_right_bbox=None,
            )
            changed = True

        if changed:
            cur_pkt = SynchronizedSensorPacket(
                tick_idx=cur_pkt.tick_idx,
                master_timestamp=cur_pkt.master_timestamp,
                availability_mask=cur_pkt.availability_mask,
                sensor_deltas_ms=cur_pkt.sensor_deltas_ms,
                rgb=new_rgb,
                lidar_360=new_lidar,
                radar=cur_pkt.radar,
                audio=cur_pkt.audio,
                sequence_id=cur_pkt.sequence_id,
            )

        degraded.append(cur_pkt)

    return degraded
