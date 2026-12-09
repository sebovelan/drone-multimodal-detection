"""Contract validation tests for 10Hz SynchronizedSensorPacket and TrackState3D."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.data.calibration import CalibrationRegistry, CameraCalibration, make_se3
from src.schemas.sensor_packet import (
    CANONICAL_MODALITIES,
    LiDARPayload,
    ModalityDetection3D,
    RGBPayload,
    SynchronizedSensorPacket,
)
from src.schemas.state_output import (
    CANONICAL_STATE_COLUMNS,
    TrackState3D,
    load_states_csv,
    save_states_csv,
)


class TestSchemasAndCalibration(unittest.TestCase):
    def test_packet_contract_valid_and_invariants(self) -> None:
        rgb = RGBPayload(timestamp=1.01, frame_idx=10, has_stereo=True)
        lidar = LiDARPayload(timestamp=0.99, frame_idx=3, points=np.zeros((5, 3)))
        pkt = SynchronizedSensorPacket(
            tick_idx=10,
            master_timestamp=1.0,
            availability_mask=np.array([1, 1, 0], dtype=np.uint8),
            sensor_deltas_ms={"rgb": 10.0, "lidar_360": -10.0, "radar": None},
            rgb=rgb,
            lidar_360=lidar,
            radar=None,
        )
        self.assertEqual(pkt.mask_tuple, (1, 1, 0, 0))
        self.assertTrue(pkt.has_rgb)
        self.assertTrue(pkt.has_lidar)
        self.assertFalse(pkt.has_radar)
        self.assertEqual(pkt.active_modalities, ("rgb", "lidar_360"))

        # Mask is immutable
        with self.assertRaises(ValueError):
            pkt.availability_mask[0] = 0

        # Drop RGB -> strict None payload & None delta
        dropped = pkt.with_dropped_modalities(["rgb"])
        self.assertEqual(dropped.mask_tuple, (0, 1, 0, 0))
        self.assertIsNone(dropped.rgb)
        self.assertIsNone(dropped.sensor_deltas_ms["rgb"])
        self.assertIsNotNone(dropped.lidar_360)

    def test_packet_rejects_mask_payload_mismatch(self) -> None:
        rgb = RGBPayload(timestamp=1.0)
        # Mask says present but payload is None
        with self.assertRaises(ValueError):
            SynchronizedSensorPacket(
                tick_idx=0,
                master_timestamp=1.0,
                availability_mask=np.array([1, 0, 0], dtype=np.uint8),
                sensor_deltas_ms={"rgb": 0.0, "lidar_360": None, "radar": None},
                rgb=None,
            )
        # Mask says missing but payload is non-None (stale data forbidden)
        with self.assertRaises(ValueError):
            SynchronizedSensorPacket(
                tick_idx=0,
                master_timestamp=1.0,
                availability_mask=np.array([0, 0, 0], dtype=np.uint8),
                sensor_deltas_ms={"rgb": None, "lidar_360": None, "radar": None},
                rgb=rgb,
            )
        # Non-binary mask forbidden
        with self.assertRaises(ValueError):
            SynchronizedSensorPacket(
                tick_idx=0,
                master_timestamp=1.0,
                availability_mask=np.array([2, 0, 0], dtype=np.uint8),
                sensor_deltas_ms={"rgb": 0.0, "lidar_360": None, "radar": None},
                rgb=rgb,
            )

    def test_track_state_canonical_tuple_and_csv_roundtrip(self) -> None:
        s = TrackState3D(t=1.2, id=1, x=2.5, y=-1.3, z=14.2, vx=0.5, vy=-0.4, vz=0.1, conf=0.87)
        self.assertEqual(len(s.to_tuple()), 9)
        self.assertEqual(CANONICAL_STATE_COLUMNS, ("t", "id", "x", "y", "z", "vx", "vy", "vz", "conf"))
        self.assertEqual(s.to_tuple()[0], 1.2)
        self.assertEqual(s.to_tuple()[1], 1)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "states.csv"
            save_states_csv([s], csv_path)
            header = csv_path.read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(header, "t,id,x,y,z,vx,vy,vz,conf")
            loaded = load_states_csv(csv_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0], s)

        with self.assertRaises(ValueError):
            TrackState3D(t=0.0, id=1, x=0, y=0, z=10, vx=0, vy=0, vz=0, conf=1.5)

    def test_modality_detection_validation(self) -> None:
        det = ModalityDetection3D(
            modality="lidar_360",
            timestamp=1.0,
            position_world=np.array([1.0, 2.0, 10.0]),
            covariance_3d=np.eye(3) * 0.01,
            confidence=0.92,
        )
        self.assertEqual(det.position_world.shape, (3,))
        self.assertEqual(det.covariance_3d.shape, (3, 3))
        self.assertIn(det.modality, CANONICAL_MODALITIES)

    def test_omni_and_fisheye_calibration_roundtrip(self) -> None:
        # 1. Fisheye equidistant roundtrip
        cam_fish = CameraCalibration(
            fx=460.0,
            fy=460.0,
            cx=640.0,
            cy=360.0,
            model="fisheye",
            dist_coeffs=np.array([-0.04, 0.008, -0.001, 0.0]),
        )
        pt = np.array([2.5, -1.8, 12.0])
        u, v, z = cam_fish.project_3d_to_2d(pt)
        xn, yn = cam_fish.undistort_point(u, v)
        self.assertAlmostEqual(xn * z, pt[0], places=3)
        self.assertAlmostEqual(yn * z, pt[1], places=3)

        # 2. Kalibr omni+radtan roundtrip
        cam_omni = CameraCalibration(
            fx=600.0,
            fy=600.0,
            cx=640.0,
            cy=480.0,
            width=1280,
            height=960,
            model="omni",
            distortion_model="radtan",
            xi=1.2,
            dist_coeffs=np.array([-0.15, 0.04, 0.001, -0.001]),
        )
        u2, v2, z2 = cam_omni.project_3d_to_2d(pt)
        xn2, yn2 = cam_omni.undistort_point(u2, v2)
        self.assertAlmostEqual(xn2 * z2, pt[0], places=2)
        self.assertAlmostEqual(yn2 * z2, pt[1], places=2)

        # 3. SE(3) registry roundtrip
        reg = CalibrationRegistry(
            camera=cam_fish,
            T_world_lidar=make_se3(np.eye(3), np.array([0.2, -0.3, 0.1])),
        )
        pt_l = reg.world_to_lidar(pt)
        pt_w_back = reg.lidar_to_world(pt_l)
        np.testing.assert_allclose(pt_w_back, pt, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
