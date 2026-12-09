"""
Unified Multimodal MMAUD Dataset Loader & Synthetic Multimodal Sequence Generator.

Supports three sequence sources through one consistent interface:
1. Native MMAUD V1 filesystem layout (`image/`, `lidar_360/`, optional `radar_enhance_pcl/`, `ground_truth/*.npy`)
2. Legacy folder/CSV layout (`stereo_left/`, `stereo_right/`, `leica_gt.csv`, `calibration.yaml`)
3. Calibrated Multimodal Synthetic Sequence (`--synthetic-demo`) generating:
   - 5Hz Leica MS60 3D Ground Truth [t, x, y, z]
   - 30Hz Stereo Fisheye RGB detections/projections
   - 10Hz Livox Mid-360 3D point clouds (target cluster + static background + clutter)
   - Optional 10Hz Radar 3D detections (disabled by default; radar mask = 0)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import warnings
import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:
    cv2 = None

from src.data.calibration import CalibrationRegistry, CameraCalibration, make_se3
from src.data.mmaud_reader import MMAUDReader
from src.schemas.sensor_packet import AudioPayload, BBox2D, LiDARPayload, RGBPayload, RadarPayload


@dataclasses.dataclass
class RGBRecord:
    """Lazy reference or synthetic container for a single RGB stereo frame."""

    frame_idx: int
    timestamp: float
    left_img_path: Optional[Path] = None
    right_img_path: Optional[Path] = None
    left_img: Optional[np.ndarray] = None
    right_img: Optional[np.ndarray] = None
    synthetic_left_bbox: Optional[BBox2D] = None
    synthetic_right_bbox: Optional[BBox2D] = None
    _loader_fn: Optional[Callable[[], Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = dataclasses.field(
        default=None, repr=False
    )

    def to_payload(self, load_images: bool = True) -> RGBPayload:
        """Materialize an RGBPayload without retaining decoded images on the record."""
        left = self.left_img
        right = self.right_img
        if load_images and left is None:
            if self._loader_fn is not None:
                left, right = self._loader_fn()
            elif self.left_img_path is not None and cv2 is not None:
                left = cv2.imread(str(self.left_img_path))
                if self.right_img_path is not None and self.right_img_path.exists():
                    right = cv2.imread(str(self.right_img_path))
        has_stereo = (right is not None) or (self.synthetic_right_bbox is not None)
        return RGBPayload(
            timestamp=self.timestamp,
            frame_idx=self.frame_idx,
            left_img=left,
            right_img=right,
            has_stereo=has_stereo,
            synthetic_left_bbox=self.synthetic_left_bbox,
            synthetic_right_bbox=self.synthetic_right_bbox,
        )


@dataclasses.dataclass
class LiDARRecord:
    """Lazy reference or synthetic container for a single 360-degree LiDAR scan."""

    frame_idx: int
    timestamp: float
    points_path: Optional[Path] = None
    points: Optional[np.ndarray] = None
    synthetic_clusters: Optional[List[Dict[str, Any]]] = None
    _loader_fn: Optional[Callable[[], np.ndarray]] = dataclasses.field(default=None, repr=False)

    def to_payload(self, load_points: bool = True) -> LiDARPayload:
        pts = self.points
        if load_points and pts is None:
            if self._loader_fn is not None:
                pts = self._loader_fn()
            elif self.points_path is not None:
                raw = np.load(self.points_path, allow_pickle=False)
                pts = np.asarray(raw[:, :3], dtype=np.float64)
        return LiDARPayload(
            timestamp=self.timestamp,
            frame_idx=self.frame_idx,
            points=pts,
            synthetic_clusters=self.synthetic_clusters,
        )


@dataclasses.dataclass
class RadarRecord:
    """Lazy reference or synthetic container for a single mmWave radar scan."""

    frame_idx: int
    timestamp: float
    points_path: Optional[Path] = None
    points: Optional[np.ndarray] = None
    _loader_fn: Optional[Callable[[], np.ndarray]] = dataclasses.field(default=None, repr=False)

    def to_payload(self, load_points: bool = True) -> RadarPayload:
        pts = self.points
        if load_points and pts is None:
            if self._loader_fn is not None:
                pts = self._loader_fn()
            elif self.points_path is not None:
                pts = np.asarray(np.load(self.points_path, allow_pickle=False), dtype=np.float64)
        return RadarPayload(
            timestamp=self.timestamp,
            frame_idx=self.frame_idx,
            points=pts,
        )


@dataclasses.dataclass
class AudioRecord:
    """Lazy reference or synthetic container for a 100 ms 4-channel audio window."""

    frame_idx: int
    timestamp: float
    waveform: Optional[np.ndarray] = None
    sample_rate: int = 16000
    _loader_fn: Optional[Callable[[], np.ndarray]] = dataclasses.field(default=None, repr=False)

    def to_payload(self, load_audio: bool = True) -> AudioPayload:
        wf = self.waveform
        if load_audio and wf is None and self._loader_fn is not None:
            wf = self._loader_fn()
        return AudioPayload(
            timestamp=self.timestamp,
            frame_idx=self.frame_idx,
            waveform=wf,
            sample_rate=self.sample_rate,
        )


class MMAUDSequenceLoader:
    """Unified loader for real MMAUD sequences (native or legacy) and synthetic multimodal demos."""

    LEFT_DIR_CANDIDATES = ("stereo_left", "cam0", "rgb_left", "left", "images_left", "rgb")
    RIGHT_DIR_CANDIDATES = ("stereo_right", "cam1", "rgb_right", "right", "images_right")
    LIDAR_DIR_CANDIDATES = ("lidar_360", "lidar", "velodyne", "mid360")
    RADAR_DIR_CANDIDATES = ("radar_enhance_pcl", "radar")
    GT_FILE_CANDIDATES = (
        "leica_gt.csv",
        "ground_truth.csv",
        "gt.csv",
        "leica_ms60.csv",
        "gt/leica_gt.csv",
        "gt/ground_truth.csv",
    )
    CALIB_FILE_CANDIDATES = (
        "calibration.yaml",
        "calib.yaml",
        "calibration.json",
        "calib/calibration.yaml",
        "calib/camchain.yaml",
    )

    def __init__(
        self,
        sequence_dir: Optional[str | Path] = None,
        calibration_path: Optional[str | Path] = None,
        extrinsics_json: Optional[str | Path] = None,
        audio_dir: Optional[str | Path] = None,
    ) -> None:
        self.sequence_dir = Path(sequence_dir) if sequence_dir else None
        self.audio_dir = Path(audio_dir) if audio_dir else None
        self.registry = CalibrationRegistry()
        self.gt_df: pd.DataFrame = pd.DataFrame(columns=["t", "x", "y", "z"])
        self.rgb_records: List[RGBRecord] = []
        self.lidar_records: List[LiDARRecord] = []
        self.radar_records: List[RadarRecord] = []
        self.audio_records: List[AudioRecord] = []
        self.mmaud_reader: Optional[MMAUDReader] = None
        self.is_synthetic: bool = False
        self.sequence_id: str = self.sequence_dir.name if self.sequence_dir else "synthetic_demo"

        if calibration_path is not None and Path(calibration_path).is_file():
            self.registry = CalibrationRegistry.from_yaml(calibration_path)

        if self.sequence_dir and self.sequence_dir.exists():
            if (self.sequence_dir / "image").is_dir() and (self.sequence_dir / "ground_truth").is_dir():
                self._load_native_mmaud(calibration_path is None)
            else:
                if calibration_path is None:
                    self._load_legacy_calibration()
                self._load_legacy_ground_truth()
                self._discover_legacy_streams()

        if extrinsics_json is not None and Path(extrinsics_json).is_file():
            self.registry.apply_cam_lidar_extrinsics_json(extrinsics_json)

    @property
    def calibration(self) -> CameraCalibration:
        return self.registry.camera

    @calibration.setter
    def calibration(self, value: CameraCalibration) -> None:
        self.registry.camera = value
        self.registry.T_world_cam = value.T_world_cam.copy()

    @property
    def frames(self) -> List[RGBRecord]:
        """Backward-compatible alias for Model 0 RGB records."""
        return self.rgb_records

    def is_valid_sequence(self) -> bool:
        """Return True if sequence contains at least one sensor stream and Leica ground truth."""
        has_sensor = bool(
            self.rgb_records or self.lidar_records or self.radar_records or self.audio_records
        )
        return has_sensor and not self.gt_df.empty

    def _load_native_mmaud(self, autodiscover_calib: bool) -> None:
        assert self.sequence_dir is not None
        reader = MMAUDReader(self.sequence_dir, audio_dir=self.audio_dir)
        self.mmaud_reader = reader
        self.gt_df = reader.load_ground_truth()

        if autodiscover_calib:
            kalibr_yaml = reader.find_kalibr_left_yaml()
            if kalibr_yaml is not None:
                self.registry = CalibrationRegistry.from_yaml(kalibr_yaml)

        if not self.registry.extrinsics_validated:
            warnings.warn(
                "Native MMAUD loaded without validated SE(3) extrinsics; "
                "provide a calibration YAML or fit_extrinsics JSON for verified 3D accuracy.",
                RuntimeWarning,
            )

        for idx, img_path in enumerate(reader.image_files):
            ts = reader._parse_timestamp(img_path)

            def _make_rgb_loader(i: int = idx) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
                f = reader.get_frame(i)
                return f["left_image"], f["right_image"]

            self.rgb_records.append(
                RGBRecord(frame_idx=idx, timestamp=ts, _loader_fn=_make_rgb_loader)
            )

        for idx, l_path in enumerate(reader.lidar_files):
            ts = reader._parse_timestamp(l_path)

            def _make_lidar_loader(i: int = idx) -> np.ndarray:
                return reader.get_lidar(i)["points"]

            self.lidar_records.append(
                LiDARRecord(frame_idx=idx, timestamp=ts, points_path=l_path, _loader_fn=_make_lidar_loader)
            )

        for idx, r_path in enumerate(reader.radar_files):
            ts = reader._parse_timestamp(r_path)

            def _make_radar_loader(i: int = idx) -> np.ndarray:
                return reader.get_radar(i)["points"]

            self.radar_records.append(
                RadarRecord(frame_idx=idx, timestamp=ts, points_path=r_path, _loader_fn=_make_radar_loader)
            )

        origin_t = float(self.gt_df["t"].iloc[0]) if not self.gt_df.empty else None
        for win in reader.load_audio_windows(window_sec=0.1, origin_timestamp=origin_t):
            self.audio_records.append(
                AudioRecord(
                    frame_idx=int(win["frame_idx"]),
                    timestamp=float(win["timestamp"]),
                    waveform=win["waveform"],  # type: ignore[arg-type]
                    sample_rate=int(win["sample_rate"]),
                )
            )

    def _load_legacy_calibration(self) -> None:
        if not self.sequence_dir:
            return
        for rel in self.CALIB_FILE_CANDIDATES:
            cand = self.sequence_dir / rel
            if cand.is_file():
                self.registry = CalibrationRegistry.from_yaml(cand)
                return

    def _load_legacy_ground_truth(self) -> None:
        if not self.sequence_dir:
            return
        gt_path: Optional[Path] = None
        for rel in self.GT_FILE_CANDIDATES:
            cand = self.sequence_dir / rel
            if cand.is_file():
                gt_path = cand
                break
        if gt_path is None:
            matches = list(self.sequence_dir.glob("*gt*.csv")) + list(self.sequence_dir.glob("*leica*.csv"))
            if matches:
                gt_path = matches[0]
        if gt_path is None:
            return

        df = pd.read_csv(gt_path)
        col_map: Dict[str, str] = {}
        for col in df.columns:
            c_low = col.strip().lower()
            if c_low in ("t", "time", "timestamp", "sec", "header.stamp"):
                col_map[col] = "t"
            elif c_low in ("x", "px", "pos_x", "x_m", "leica_x"):
                col_map[col] = "x"
            elif c_low in ("y", "py", "pos_y", "y_m", "leica_y"):
                col_map[col] = "y"
            elif c_low in ("z", "pz", "pos_z", "z_m", "leica_z"):
                col_map[col] = "z"
        df = df.rename(columns=col_map)
        if not {"t", "x", "y", "z"}.issubset(df.columns):
            df = df.iloc[:, :4].copy()
            df.columns = ["t", "x", "y", "z"]
        df = df[["t", "x", "y", "z"]].astype(float).sort_values("t").reset_index(drop=True)
        if len(df) > 1 and df["t"].iloc[0] > 1e14:
            df["t"] = df["t"] * 1e-9
        elif len(df) > 1 and df["t"].iloc[0] > 1e11:
            df["t"] = df["t"] * 1e-3
        self.gt_df = df

    def _discover_legacy_streams(self) -> None:
        if not self.sequence_dir:
            return

        left_dir = next((self.sequence_dir / d for d in self.LEFT_DIR_CANDIDATES if (self.sequence_dir / d).is_dir()), None)
        right_dir = next((self.sequence_dir / d for d in self.RIGHT_DIR_CANDIDATES if (self.sequence_dir / d).is_dir()), None)
        base_t0 = float(self.gt_df["t"].iloc[0]) if not self.gt_df.empty else 0.0

        if left_dir is not None:
            img_exts = {".png", ".jpg", ".jpeg", ".bmp"}
            left_files = sorted([p for p in left_dir.iterdir() if p.suffix.lower() in img_exts])
            right_files = sorted([p for p in right_dir.iterdir() if p.suffix.lower() in img_exts]) if right_dir else []
            ts_path = self.sequence_dir / "timestamps.csv"
            explicit_ts: Optional[List[float]] = None
            if ts_path.is_file():
                explicit_ts = pd.read_csv(ts_path).iloc[:, 0].astype(float).tolist()

            for idx, l_path in enumerate(left_files):
                r_path = right_files[idx] if idx < len(right_files) else None
                if explicit_ts and idx < len(explicit_ts):
                    ts = explicit_ts[idx]
                else:
                    try:
                        ts = MMAUDReader._parse_timestamp(l_path)
                    except ValueError:
                        ts = base_t0 + idx / 30.0
                self.rgb_records.append(
                    RGBRecord(frame_idx=idx, timestamp=ts, left_img_path=l_path, right_img_path=r_path)
                )

        lidar_dir = next((self.sequence_dir / d for d in self.LIDAR_DIR_CANDIDATES if (self.sequence_dir / d).is_dir()), None)
        if lidar_dir is not None:
            lidar_files = sorted(lidar_dir.glob("*.npy"))
            for idx, l_path in enumerate(lidar_files):
                try:
                    ts = MMAUDReader._parse_timestamp(l_path)
                except ValueError:
                    ts = base_t0 + idx / 10.0
                self.lidar_records.append(LiDARRecord(frame_idx=idx, timestamp=ts, points_path=l_path))

    def iter_frames(self, load_images: bool = True) -> Iterator[RGBPayload]:
        """Yield RGBPayloads sequentially without caching decoded images on disk records."""
        for rec in self.rgb_records:
            yield rec.to_payload(load_images=load_images)

    @classmethod
    def generate_synthetic_sequence(
        cls,
        duration_sec: float = 20.0,
        rgb_fps: float = 30.0,
        lidar_hz: float = 10.0,
        radar_hz: float = 15.0,
        audio_hz: float = 10.0,
        gt_hz: float = 5.0,
        dropout_rate: float = 0.06,
        lidar_dropout_rate: float = 0.04,
        radar_dropout_rate: float = 0.05,
        audio_dropout_rate: float = 0.03,
        pixel_noise_std: float = 1.2,
        lidar_noise_std: float = 0.05,
        radar_noise_std: float = 0.18,
        include_radar: bool = True,
        include_audio: bool = True,
        seed: int = 42,
    ) -> "MMAUDSequenceLoader":
        """
        Generate a calibrated multimodal synthetic drone flight sequence:
        - 5Hz Leica MS60 3D Ground Truth (~1.5 mm std)
        - 30Hz Stereo Fisheye RGB projections (with pixel noise & dropouts)
        - 10Hz Livox Mid-360 3D point clouds in native LiDAR frame (drone cluster + static background + clutter)
        - Optional 10Hz Radar detections (disabled by default -> radar availability mask = 0)
        """
        rng = np.random.default_rng(seed)
        loader = cls(sequence_dir=None)
        loader.is_synthetic = True
        loader.sequence_id = f"synthetic_seed{seed}"

        cam_calib = CameraCalibration(
            fx=460.0,
            fy=460.0,
            cx=640.0,
            cy=360.0,
            width=1280,
            height=720,
            model="fisheye",
            distortion_model="equidistant",
            dist_coeffs=np.array([-0.04, 0.008, -0.001, 0.0], dtype=np.float64),
            baseline=0.24,
            T_stereo=np.array([-0.24, 0.0, 0.0], dtype=np.float64),
            assumed_drone_width_m=0.55,
        )

        # Realistic non-identity SE(3) rig offset for LiDAR relative to Leica world frame
        T_world_lidar = make_se3(
            rotation=np.eye(3, dtype=np.float64),
            translation=np.array([0.15, -0.10, 0.08], dtype=np.float64),
        )
        loader.registry = CalibrationRegistry(
            camera=cam_calib,
            T_world_cam=np.eye(4, dtype=np.float64),
            T_world_lidar=T_world_lidar,
            T_world_radar=np.eye(4, dtype=np.float64),
            extrinsics_validated=True,
            provenance="synthetic_exact_calibration",
        )

        def true_trajectory(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Smooth 3D figure-eight ascending/descending drone trajectory above upward rig."""
            omega = 2.0 * np.pi / duration_sec
            x = 4.5 * np.sin(omega * t)
            y = 3.0 * np.sin(2.0 * omega * t)
            z = 12.0 + 3.5 * np.sin(0.5 * omega * t) + 0.15 * t
            return x, y, z

        # 1. 5Hz Leica MS60 Ground Truth
        n_gt = int(round(duration_sec * gt_hz)) + 1
        t_gt = np.linspace(0.0, duration_sec, n_gt)
        x_gt, y_gt, z_gt = true_trajectory(t_gt)
        loader.gt_df = pd.DataFrame(
            {
                "t": t_gt,
                "x": x_gt + rng.normal(0.0, 0.0015, size=n_gt),
                "y": y_gt + rng.normal(0.0, 0.0015, size=n_gt),
                "z": z_gt + rng.normal(0.0, 0.0015, size=n_gt),
            }
        )

        # 2. 30Hz Stereo Fisheye RGB stream
        n_rgb = int(round(duration_sec * rgb_fps)) + 1
        t_rgb = np.linspace(0.0, duration_sec, n_rgb)
        x_rgb, y_rgb, z_rgb = true_trajectory(t_rgb)
        for idx in range(n_rgb):
            t_val = float(t_rgb[idx])
            pt_world = np.array([x_rgb[idx], y_rgb[idx], z_rgb[idx]], dtype=np.float64)
            u_l, v_l, depth_l = cam_calib.project_3d_to_2d(pt_world, right_cam=False)
            u_r, v_r, _ = cam_calib.project_3d_to_2d(pt_world, right_cam=True)

            w_px = cam_calib.fx * cam_calib.assumed_drone_width_m / max(depth_l, 1.0)
            h_px = 0.65 * w_px

            if rng.random() < dropout_rate:
                left_bbox = None
                right_bbox = None
            else:
                conf = float(np.clip(0.88 - 0.012 * depth_l + rng.normal(0.0, 0.04), 0.35, 0.98))
                left_bbox = (
                    float(u_l + rng.normal(0.0, pixel_noise_std)),
                    float(v_l + rng.normal(0.0, pixel_noise_std)),
                    float(max(6.0, w_px + rng.normal(0.0, 0.8))),
                    float(max(4.0, h_px + rng.normal(0.0, 0.8))),
                    conf,
                )
                right_bbox = (
                    float(u_r + rng.normal(0.0, pixel_noise_std)),
                    float(v_r + rng.normal(0.0, pixel_noise_std)),
                    float(max(6.0, w_px + rng.normal(0.0, 0.8))),
                    float(max(4.0, h_px + rng.normal(0.0, 0.8))),
                    conf,
                )

            loader.rgb_records.append(
                RGBRecord(
                    frame_idx=idx,
                    timestamp=t_val,
                    synthetic_left_bbox=left_bbox,
                    synthetic_right_bbox=right_bbox,
                )
            )

        # 3. 10Hz Livox Mid-360 LiDAR stream (in native LiDAR coordinates)
        # Generate static background poles/walls once in native LiDAR frame
        static_bg_world = np.vstack(
            [
                np.column_stack(
                    [
                        rng.uniform(-12.0, -9.0, 25),
                        rng.uniform(-6.0, 6.0, 25),
                        rng.uniform(1.5, 4.0, 25),
                    ]
                ),
                np.column_stack(
                    [
                        rng.uniform(9.0, 12.0, 25),
                        rng.uniform(-6.0, 6.0, 25),
                        rng.uniform(1.5, 4.0, 25),
                    ]
                ),
            ]
        )
        static_bg_lidar = loader.registry.world_to_lidar(static_bg_world)

        n_lidar = int(round(duration_sec * lidar_hz)) + 1
        # Small realistic clock jitter (+/- 8 ms) relative to exact 10Hz ticks
        t_lidar_base = np.linspace(0.0, duration_sec, n_lidar)
        jitter = rng.uniform(-0.008, 0.008, size=n_lidar)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        t_lidar = np.clip(t_lidar_base + jitter, 0.0, duration_sec)
        x_l, y_l, z_l = true_trajectory(t_lidar)

        for idx in range(n_lidar):
            if rng.random() < lidar_dropout_rate:
                continue  # Simulate occasional dropped LiDAR packet (sync mask will become 0)
            t_val = float(t_lidar[idx])
            drone_world = np.array([x_l[idx], y_l[idx], z_l[idx]], dtype=np.float64)
            drone_lidar = loader.registry.world_to_lidar(drone_world)

            # Drone surface returns (8-16 points within ~0.55m span) + range measurement bias
            n_drone_pts = int(rng.integers(8, 17))
            scan_bias = rng.normal(0.0, lidar_noise_std, size=3)
            drone_pts = drone_lidar + scan_bias + rng.normal(0.0, [0.14, 0.14, 0.06], size=(n_drone_pts, 3))

            bg_pts = static_bg_lidar + rng.normal(0.0, 0.02, size=static_bg_lidar.shape)

            clusters = [
                {
                    "cluster_id": 0,
                    "centroid": drone_pts.mean(axis=0).tolist(),
                    "extent": np.ptp(drone_pts, axis=0).tolist(),
                    "voxel_points": n_drone_pts,
                    "is_target": True,
                }
            ]

            point_blocks = [bg_pts, drone_pts]
            # Occasional false-positive clutter cluster far from the drone (for M2/M3 gating tests)
            if rng.random() < 0.25:
                clutter_center = np.array(
                    [rng.uniform(-8.0, 8.0), rng.uniform(-8.0, 8.0), rng.uniform(4.0, 18.0)],
                    dtype=np.float64,
                )
                if np.linalg.norm(clutter_center - drone_lidar) > 4.0:
                    clutter_pts = clutter_center + rng.normal(0.0, 0.12, size=(5, 3))
                    point_blocks.append(clutter_pts)
                    clusters.append(
                        {
                            "cluster_id": 1,
                            "centroid": clutter_pts.mean(axis=0).tolist(),
                            "extent": np.ptp(clutter_pts, axis=0).tolist(),
                            "voxel_points": 5,
                            "is_target": False,
                        }
                    )

            all_pts = np.vstack(point_blocks)
            loader.lidar_records.append(
                LiDARRecord(
                    frame_idx=idx,
                    timestamp=t_val,
                    points=all_pts,
                    synthetic_clusters=clusters,
                )
            )

        # 4. 15Hz mmWave Radar stream (target returns + Doppler + static background clutter)
        if include_radar:
            static_radar_bg = np.column_stack(
                [
                    rng.uniform(-8.0, 8.0, 20),
                    rng.uniform(-6.0, 6.0, 20),
                    rng.uniform(1.0, 3.5, 20),
                    np.zeros(20, dtype=np.float64),  # Zero Doppler static reflectors
                ]
            )
            n_rad = int(round(duration_sec * radar_hz)) + 1
            t_rad = np.linspace(0.0, duration_sec, n_rad)
            x_r, y_r, z_r = true_trajectory(t_rad)
            dt_r = max(1.0 / radar_hz, 1e-3)
            vx_r = np.gradient(x_r, dt_r)
            vy_r = np.gradient(y_r, dt_r)
            vz_r = np.gradient(z_r, dt_r)

            for idx in range(n_rad):
                if rng.random() < radar_dropout_rate:
                    continue
                pos_w = np.array([x_r[idx], y_r[idx], z_r[idx]], dtype=np.float64)
                vel_w = np.array([vx_r[idx], vy_r[idx], vz_r[idx]], dtype=np.float64)
                rng_norm = max(float(np.linalg.norm(pos_w)), 1e-3)
                doppler = float(np.dot(pos_w, vel_w) / rng_norm)
                pos_rad = np.linalg.inv(loader.registry.T_world_radar)[:3, :3] @ (
                    pos_w - loader.registry.T_world_radar[:3, 3]
                )
                n_r_pts = int(rng.integers(5, 11))
                scan_bias = rng.normal(0.0, radar_noise_std, size=3)
                target_xyz = pos_rad + scan_bias + rng.normal(0.0, 0.12, size=(n_r_pts, 3))
                target_dop = np.full((n_r_pts, 1), doppler) + rng.normal(0.0, 0.15, size=(n_r_pts, 1))
                bg_noisy = static_radar_bg.copy()
                bg_noisy[:, :3] += rng.normal(0.0, 0.03, size=(len(bg_noisy), 3))
                pts_4d = np.vstack([bg_noisy, np.hstack([target_xyz, target_dop])])
                loader.radar_records.append(
                    RadarRecord(frame_idx=idx, timestamp=float(t_rad[idx]), points=pts_4d)
                )

        # 5. 10Hz 4-Channel Microphone Array Audio (100 ms windows, 16 kHz, physical TDOA + rotor harmonics)
        if include_audio:
            fs = 16000
            n_samp = int(round(fs / audio_hz))  # 1600 samples per 100 ms window
            t_local = np.arange(n_samp, dtype=np.float64) / fs
            # 4-mic square array (0.20 m aperture) in XY plane around origin
            mic_pos = np.array(
                [[-0.10, -0.10, 0.0], [0.10, -0.10, 0.0], [0.10, 0.10, 0.0], [-0.10, 0.10, 0.0]],
                dtype=np.float64,
            )
            c_sound = 343.0
            n_aud = int(round(duration_sec * audio_hz)) + 1
            t_aud = np.linspace(0.0, duration_sec, n_aud)
            x_a, y_a, z_a = true_trajectory(t_aud)
            for idx in range(n_aud):
                if rng.random() < audio_dropout_rate:
                    continue
                pos_w = np.array([x_a[idx], y_a[idx], z_a[idx]], dtype=np.float64)
                dist = max(float(np.linalg.norm(pos_w)), 1.0)
                u_dir = pos_w / dist
                f0 = 175.0 + 6.0 * np.sin(0.5 * t_aud[idx])
                amp = float(np.clip(2.4 / dist, 0.08, 0.65))
                wf = np.zeros((4, n_samp), dtype=np.float32)
                for ch in range(4):
                    tau = -float(np.dot(mic_pos[ch], u_dir)) / c_sound
                    t_del = t_local - tau
                    sig = (
                        0.50 * np.sin(2.0 * np.pi * f0 * t_del)
                        + 0.30 * np.sin(2.0 * np.pi * 2.0 * f0 * t_del + 0.4)
                        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0 * t_del + 0.9)
                        + 0.08 * np.sin(2.0 * np.pi * 4.0 * f0 * t_del + 1.3)
                    )
                    wf[ch] = (amp * sig + rng.normal(0.0, 0.035, size=n_samp)).astype(np.float32)
                loader.audio_records.append(
                    AudioRecord(frame_idx=idx, timestamp=float(t_aud[idx]), waveform=wf, sample_rate=fs)
                )

        return loader
