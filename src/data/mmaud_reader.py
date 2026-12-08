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
from typing import Dict, Iterator, List, Optional
import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:
    cv2 = None


class MMAUDReader:
    """Lazy timestamp-sorted reader for native MMAUD V1 filesystem directories."""

    def __init__(self, sequence_dir: str | Path) -> None:
        self.sequence_dir = Path(sequence_dir)
        self.image_dir = self.sequence_dir / "image"
        self.lidar_dir = self.sequence_dir / "lidar_360"
        self.radar_dir = self.sequence_dir / "radar_enhance_pcl"
        self.gt_dir = self.sequence_dir / "ground_truth"

        self.image_files: List[Path] = self._sorted_files(self.image_dir, "*.png")
        self.lidar_files: List[Path] = self._sorted_files(self.lidar_dir, "*.npy")
        self.radar_files: List[Path] = self._sorted_files(self.radar_dir, "*.npy")
        self.gt_files: List[Path] = self._sorted_files(self.gt_dir, "*.npy")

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
        """Lazily load optional mmWave radar point cloud at `index`."""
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
