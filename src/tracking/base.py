"""Abstract base interface shared by all detection, fusion, and tracking pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.data.streaming import PacketTransport, stream_packets_through_transport
from src.schemas.sensor_packet import SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D


class BaseDronePipeline(ABC):
    """
    Common contract implemented by Model 0 (RGB baseline), Model 1 (LiDAR baseline),
    Strategy A (Late Bayesian Fusion + UKF), and Strategy B (Cross-Modal Attention).
    """

    name: str = "base_pipeline"

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal tracker/filter state prior to a new sequence run."""

    @abstractmethod
    def step(self, packet: SynchronizedSensorPacket) -> Tuple[TrackState3D, TickDiagnostics]:
        """Process a single 10Hz SynchronizedSensorPacket and emit canonical TrackState3D."""

    def process_packets(
        self, packets: Iterable[SynchronizedSensorPacket]
    ) -> Tuple[List[TrackState3D], List[TickDiagnostics]]:
        """Run the pipeline sequentially across a stream of 10Hz sensor packets."""
        self.reset()
        states: List[TrackState3D] = []
        diags: List[TickDiagnostics] = []
        for packet in packets:
            state, diag = self.step(packet)
            states.append(state)
            diags.append(diag)
        return states, diags

    def process_via_transport(
        self,
        packets: Iterable[SynchronizedSensorPacket],
        transport: Optional[PacketTransport] = None,
        paced: bool = False,
        speed: float = 1.0,
    ) -> Tuple[List[TrackState3D], List[TickDiagnostics], Dict[str, Any]]:
        """Run the pipeline through a pluggable PacketTransport (default: InMemoryQueueTransport)."""
        self.reset()
        pairs, stream_stats = stream_packets_through_transport(
            packets=packets,
            consumer_fn=self.step,
            transport=transport,
            paced=paced,
            speed=speed,
        )
        states = [p[0] for p in pairs]
        diags = [p[1] for p in pairs]
        return states, diags, stream_stats
