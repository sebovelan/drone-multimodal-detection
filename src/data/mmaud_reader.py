"""
Native MMAUD V1 Filesystem Format Reader.

Clean, lazy-loading refactor of colleague's `mmaud_reader.py` supporting:
- `image/*.png`: side-by-side stereo PNG frames (e.g., 2560x960 -> two 1280x960 views)
- `lidar_360/*.npy`: timestamp-named Nx3 Livox Mid-360 point clouds
- `radar_enhance_pcl/*.npy`: optional mmWave radar point clouds
- `ground_truth/*.npy`: 5Hz Leica MS60 3D ground truth XYZ observations
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import wave
import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:
    cv2 = None


class MMAUDReader:
    """Lazy timestamp-sorted reader for native MMAUD V1 filesystem directories."""

    def __init__(self, sequence_dir: str | Path, audio_dir: Optional[str | Path] = None) -> None:
        self.sequence_dir = Path(sequence_dir)
        self.image_dir = self.sequence_dir / "image"
        self.lidar_dir = self.sequence_dir / "lidar_360"
        self.radar_dir = self.sequence_dir / "radar_enhance_pcl"
        self.gt_dir = self.sequence_dir / "ground_truth"
        self.audio_dir = Path(audio_dir) if audio_dir else (self.sequence_dir / "audio")

        self.image_files: List[Path] = self._sorted_files(self.image_dir, "*.png")
        self.lidar_files: List[Path] = self._sorted_files(self.lidar_dir, "*.npy")
        self.radar_files: List[Path] = self._sorted_files(self.radar_dir, "*.npy")
        self.gt_files: List[Path] = self._sorted_files(self.gt_dir, "*.npy")
        self.audio_npy_files: List[Path] = self._sorted_files(self.audio_dir, "*.npy")
        self.audio_wav_files: List[Path] = sorted(self.audio_dir.glob("*.wav")) if self.audio_dir.is_dir() else []

    @staticmethod
    def _sorted_files(directory: Path, pattern: str) -> List[Path]:
        if not directory.is_dir():
            return []
        files = list(directory.glob(pattern))
        try:
            return sorted(files, key=lambda p: float(p.stem))
        except ValueError:
            return sorted(files)

    @staticmethod
    def _parse_timestamp(path: Path) -> float:
        raw = float(path.stem)
        if raw > 1e14:
            return raw * 1e-9
        if raw > 1e11:
            return raw * 1e-3
        return raw

    def __len__(self) -> int:
        return len(self.image_files)

    @property
    def rgb_timestamps(self) -> List[float]:
        return [self._parse_timestamp(p) for p in self.image_files]

    @property
    def lidar_timestamps(self) -> List[float]:
        return [self._parse_timestamp(p) for p in self.lidar_files]

    @property
    def radar_timestamps(self) -> List[float]:
        return [self._parse_timestamp(p) for p in self.radar_files]

    def get_frame(self, index: int) -> Dict[str, object]:
        """Lazily load and split side-by-side stereo PNG frame at `index`."""
        if cv2 is None:
            raise ImportError("opencv-python is required to read PNG image frames.")
        path = self.image_files[index]
        timestamp = self._parse_timestamp(path)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        height, width = image.shape[:2]
        if width < 2 or width % 2 != 0:
            raise ValueError(f"Expected even-width stereo image, got shape {image.shape}")

        mid = width // 2
        left_image = image[:, :mid]
        right_image = image[:, mid:]
        return {
            "frame_idx": index,
            "timestamp": timestamp,
            "left_image": left_image,
            "right_image": right_image,
        }

    def iter_frames(self) -> Iterator[Dict[str, object]]:
        for index in range(len(self.image_files)):
            yield self.get_frame(index)

    def get_lidar(self, index: int) -> Dict[str, object]:
        """Lazily load Nx3 Livox Mid-360 point cloud at `index`."""
        path = self.lidar_files[index]
        points = np.load(path, allow_pickle=False)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"Unexpected LiDAR point cloud shape: {points.shape}")
        return {
            "frame_idx": index,
            "timestamp": self._parse_timestamp(path),
            "points": np.asarray(points[:, :3], dtype=np.float64),
        }

    def iter_lidar(self) -> Iterator[Dict[str, object]]:
        for index in range(len(self.lidar_files)):
            yield self.get_lidar(index)

    def get_radar(self, index: int) -> Dict[str, object]:
        """Lazily load mmWave radar point cloud at `index`."""
        path = self.radar_files[index]
        points = np.load(path, allow_pickle=False)
        if points.ndim == 1 and points.size == 0:
            points = np.empty((0, 3), dtype=np.float64)
        elif points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"Unexpected Radar point cloud shape: {points.shape}")
        return {
            "frame_idx": index,
            "timestamp": self._parse_timestamp(path),
            "points": np.asarray(points, dtype=np.float64),
        }

    def load_audio_windows(
        self,
        window_sec: float = 0.1,
        max_duration_sec: Optional[float] = None,
        origin_timestamp: Optional[float] = None,
    ) -> List[Dict[str, object]]:
        """
        Load 4-channel audio into 100 ms windows aligned to `origin_timestamp`.
        Supports:
          - Pre-windowed timestamped `.npy` arrays of shape (C, N)
          - MMAUD V2/V3 4-file WAV directory (`1.wav`, `2.wav`, `3.wav`, `4.wav`)
        """
        windows: List[Dict[str, object]] = []
        if self.audio_npy_files:
            for idx, p in enumerate(self.audio_npy_files):
                wf = np.load(p, allow_pickle=False)
                if wf.ndim == 1:
                    wf = wf[None, :]
                windows.append(
                    {
                        "frame_idx": idx,
                        "timestamp": self._parse_timestamp(p),
                        "waveform": np.asarray(wf, dtype=np.float32),
                        "sample_rate": int(round(wf.shape[1] / max(window_sec, 1e-4))),
                    }
                )
            return windows

        if not self.audio_wav_files:
            return []

        channels: List[np.ndarray] = []
        sample_rate = 16000
        for wav_path in self.audio_wav_files[:4]:
            with wave.open(str(wav_path), "rb") as wf:
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()
                if max_duration_sec is not None:
                    n_frames = min(n_frames, int(round(max_duration_sec * sample_rate)))
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(n_frames)
                n_ch = wf.getnchannels()
            dtype = np.int16 if sampwidth == 2 else np.int32
            scale = float(2 ** (8 * sampwidth - 1))
            sig = np.frombuffer(raw, dtype=dtype).astype(np.float32) / scale
            if n_ch > 1:
                sig = sig.reshape(-1, n_ch)[:, 0]
            channels.append(sig)

        min_len = min(len(c) for c in channels)
        if min_len == 0:
            return []
        stacked = np.stack([c[:min_len] for c in channels], axis=0)  # (C, total_samples)
        step = max(1, int(round(window_sec * sample_rate)))
        t0 = origin_timestamp if origin_timestamp is not None else (
            self._parse_timestamp(self.image_files[0]) if self.image_files else 0.0
        )
        n_win = min_len // step
        for idx in range(n_win):
            seg = stacked[:, idx * step : (idx + 1) * step]
            windows.append(
                {
                    "frame_idx": idx,
                    "timestamp": float(t0 + idx * window_sec),
                    "waveform": seg,
                    "sample_rate": sample_rate,
                }
            )
        return windows

    def load_ground_truth(self) -> pd.DataFrame:
        """Load 5Hz Leica MS60 ground truth `.npy` files into DataFrame [t, x, y, z]."""
        records: List[Dict[str, float]] = []
        for path in self.gt_files:
            ts = self._parse_timestamp(path)
            pos = np.load(path, allow_pickle=False)
            if pos.shape != (3,):
                raise ValueError(f"Unexpected ground truth shape in {path}: {pos.shape}")
            records.append(
                {
                    "t": float(ts),
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "z": float(pos[2]),
                }
            )
        df = pd.DataFrame(records, columns=["t", "x", "y", "z"])
        if not df.empty:
            df = df.sort_values("t").reset_index(drop=True)
        return df

    def find_kalibr_left_yaml(self) -> Optional[Path]:
        """Locate sibling MMAUD Kalibr left fisheye/omni YAML if directory follows HF layout."""
        candidates = [
            self.sequence_dir / "calibration.yaml",
            self.sequence_dir / "calib" / "camchain.yaml",
            self.sequence_dir.parents[2] / "calibration" / "fisheye" / "left" / "we_want_rgb-camchain.yaml"
            if len(self.sequence_dir.parents) >= 3
            else None,
        ]
        for cand in candidates:
            if cand is not None and cand.is_file():
                return cand
        return None
