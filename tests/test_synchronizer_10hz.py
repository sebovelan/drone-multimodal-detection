"""Tests for 10Hz MasterClockSynchronizer, OnlineMasterClockSynchronizer, and PacketTransport."""

from __future__ import annotations

import unittest
import numpy as np

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.streaming import InMemoryQueueTransport, create_transport, stream_packets_through_transport
from src.data.synchronizer import MasterClockSynchronizer, OnlineMasterClockSynchronizer
from src.schemas.sensor_packet import LiDARPayload, RGBPayload


class TestSynchronizerAndTransport(unittest.TestCase):
    def test_10hz_master_clock_grid_and_mask(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(
            duration_sec=5.0,
            dropout_rate=0.0,
            lidar_dropout_rate=0.15,
            include_radar=False,
            seed=7,
        )
        sync = MasterClockSynchronizer(hz=10.0)
        packets, summary = sync.synchronize(loader, load_images=False, load_points=True)

        # 5.0 seconds at 10Hz -> 51 ticks (0.0, 0.1, ..., 5.0)
        self.assertEqual(len(packets), 51)
        self.assertEqual(summary["total_ticks"], 51)

        # Verify strict uniform 0.1s master clock spacing
        times = np.array([p.master_timestamp for p in packets])
        np.testing.assert_allclose(np.diff(times), 0.1, atol=1e-9)

        # Radar disabled -> mask[2] must always be 0 and payload None
        self.assertTrue(all(not p.has_radar and p.radar is None for p in packets))
        # RGB has 0% dropout at 30Hz -> every 10Hz tick must match within 50ms
        self.assertEqual(summary["modalities"]["rgb"]["available_ticks"], 51)
        # LiDAR had ~15% dropout -> some ticks have mask_lidar == 0 while still emitting a packet
        lidar_avail = summary["modalities"]["lidar_360"]["available_ticks"]
        self.assertGreater(lidar_avail, 30)
        self.assertLess(lidar_avail, 51)

    def test_missing_rgb_still_emits_lidar_packets(self) -> None:
        """Unlike colleague's RGB-anchored sync, 10Hz master clock emits LiDAR when RGB is absent."""
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(
            duration_sec=2.0,
            lidar_dropout_rate=0.0,
            include_radar=False,
            include_audio=False,
            seed=11,
        )
        loader.rgb_records = []  # Total RGB outage

        sync = MasterClockSynchronizer(hz=10.0)
        packets, summary = sync.synchronize(loader, load_images=False, load_points=True)
        self.assertEqual(len(packets), 21)
        self.assertEqual(summary["modalities"]["rgb"]["available_ticks"], 0)
        self.assertEqual(summary["modalities"]["lidar_360"]["available_ticks"], 21)
        self.assertTrue(all(p.mask_tuple == (0, 1, 0, 0) for p in packets))

    def test_online_master_clock_synchronizer(self) -> None:
        online = OnlineMasterClockSynchronizer(hz=10.0, wait_ms=50.0, capacity=32)
        for k in range(10):
            t = k * 0.1
            online.push("rgb", RGBPayload(timestamp=t + 0.005, frame_idx=k))
            if k != 4:  # Simulate single missed LiDAR frame at k=4
                online.push("lidar_360", LiDARPayload(timestamp=t - 0.004, frame_idx=k, points=np.zeros((4, 3))))
        online.finish()
        pkts = online.packets
        self.assertEqual(len(pkts), 10)
        self.assertEqual(pkts[4].mask_tuple, (1, 0, 0, 0))
        self.assertEqual(pkts[5].mask_tuple, (1, 1, 0, 0))

    def test_in_memory_transport_block_and_drop_oldest(self) -> None:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(duration_sec=2.0, seed=3)
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(loader, load_images=False)

        bus = create_transport("in_memory", capacity=8, policy="block")
        received, stats = stream_packets_through_transport(packets, lambda p: p.tick_idx, transport=bus)
        self.assertEqual(received, list(range(len(packets))))
        self.assertEqual(stats["published"], len(packets))
        self.assertEqual(stats["consumed"], len(packets))
        self.assertEqual(stats["dropped"], 0)

        # Direct drop-oldest backpressure test when consumer is paused
        q = InMemoryQueueTransport(capacity=2, policy="drop-oldest")
        for p in packets[:5]:
            q.publish(p)
        q_stats = q.stats()
        self.assertEqual(q_stats["dropped"], 3)
        ok, first = q.consume(timeout_sec=0.05)
        self.assertTrue(ok)
        self.assertEqual(first.tick_idx, 3)  # Oldest 0, 1, 2 were dropped


if __name__ == "__main__":
    unittest.main()
