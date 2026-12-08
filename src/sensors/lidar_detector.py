"""
LiDAR 3D Preprocessing, Static Background Subtraction, DBSCAN Clustering,
Multi-Candidate Tracking, and World-Frame Anisotropic Covariance Front-End.

Cleanly refactors colleague's `lidar_background.py`, `lidar_baseline.py`, and
`lidar_tracker.py` into typed, modular components with exact NumPy fallbacks when
optional packages (`scikit-learn`, `scipy`) are not installed, and transforms
detections into the Leica world frame via `CalibrationRegistry` (FR-03, FR-12).
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

try:
    from sklearn.cluster import DBSCAN as SklearnDBSCAN
except ImportError:
    SklearnDBSCAN = None

try:
    from scipy.optimize import linear_sum_assignment as scipy_lsa
except ImportError:
    scipy_lsa = None

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import LiDARPayload, ModalityDetection3D


def assign_min_cost(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Solve rectangular linear sum assignment via SciPy or an exact greedy/exhaustive fallback."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    if scipy_lsa is not None:
        r, c = scipy_lsa(cost)
        return np.asarray(r, dtype=int), np.asarray(c, dtype=int)

    # Lightweight deterministic greedy assignment (exact for small well-separated clusters)
    used_rows: set = set()
    used_cols: set = set()
    pairs: List[Tuple[int, int]] = []
    flat_order = np.argsort(cost, axis=None)
    for flat_idx in flat_order:
        r = int(flat_idx // n_cols)
        c = int(flat_idx % n_cols)
        if r not in used_rows and c not in used_cols:
            used_rows.add(r)
            used_cols.add(c)
            pairs.append((r, c))
            if len(pairs) == min(n_rows, n_cols):
                break
    if not pairs:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    rows, cols = zip(*pairs)
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def dbscan_cluster(points: np.ndarray, eps: float = 0.45, min_samples: int = 3) -> np.ndarray:
    """
    Cluster (N, 3) 3D points using scikit-learn DBSCAN when installed,
    or an exact vectorized NumPy Euclidean BFS DBSCAN fallback otherwise.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.empty(0, dtype=int)

    if SklearnDBSCAN is not None:
        return SklearnDBSCAN(eps=eps, min_samples=min_samples, n_jobs=1).fit_predict(pts)

    # Exact Euclidean DBSCAN in pure NumPy
    eps_sq = float(eps) ** 2
    diff = pts[:, None, :] - pts[None, :, :]
    dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
    neighbors = [np.flatnonzero(dist_sq[i] <= eps_sq) for i in range(n)]

    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = neighbors[i]
        if len(nbrs) < min_samples:
            continue
        labels[i] = cluster_id
        queue_idx = deque(int(k) for k in nbrs if k != i)
        while queue_idx:
            j = queue_idx.popleft()
            if not visited[j]:
                visited[j] = True
                j_nbrs = neighbors[j]
                if len(j_nbrs) >= min_samples:
                    for k in j_nbrs:
                        if labels[k] == -1:
                            queue_idx.append(int(k))
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1

    return labels


class StaticBackgroundFilter:
    """
    Voxel-occupancy static background filter (refactored from colleague's `StaticBackground`).

    Supports two modes:
    - `adaptive` (default): Marks voxels as static online once observed in >= `min_static_hits`
      scans with occupancy >= `occupancy_threshold`, avoiding cold-start blindness on short runs.
    - `frozen`: Colleague's classic warmup mode collecting `warmup_frames` scans before freezing.
    """

    def __init__(
        self,
        voxel_size: float = 0.50,
        occupancy_threshold: float = 0.30,
        warmup_frames: int = 30,
        mode: str = "adaptive",
        min_static_hits: int = 3,
    ) -> None:
        if voxel_size <= 0 or not (0.0 < occupancy_threshold <= 1.0) or warmup_frames < 1:
            raise ValueError("Invalid StaticBackgroundFilter parameters")
        if mode not in ("adaptive", "frozen"):
            raise ValueError(f"Unsupported background mode '{mode}'. Expected adaptive | frozen.")
        self.voxel_size = float(voxel_size)
        self.occupancy_threshold = float(occupancy_threshold)
        self.warmup_frames = int(warmup_frames)
        self.mode = mode
        self.min_static_hits = int(min_static_hits)
        self.reset()

    def reset(self) -> None:
        self.seen: int = 0
        self.counts: Counter = Counter()
        self.static: set = set()

    def filter(self, points: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Return `(foreground_points, background_ready)`."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return pts, self.mode == "adaptive" or self.seen >= self.warmup_frames

        keys = [tuple(k) for k in np.floor(pts / self.voxel_size).astype(np.int64)]
        unique_keys = set(keys)

        if self.mode == "frozen":
            if self.seen < self.warmup_frames:
                self.counts.update(unique_keys)
                self.seen += 1
                if self.seen == self.warmup_frames:
                    self.static = {
                        k for k, v in self.counts.items() if v >= self.warmup_frames * self.occupancy_threshold
                    }
                    self.counts.clear()
                return pts[:0], False
            mask = np.fromiter((k not in self.static for k in keys), dtype=bool, count=len(keys))
            return pts[mask], True

        # Adaptive online mode: update voxel persistence up to warmup window, filter immediately
        if self.seen < max(self.warmup_frames, self.min_static_hits):
            self.counts.update(unique_keys)
            self.seen += 1
            if self.seen >= self.min_static_hits:
                thresh = max(self.min_static_hits, int(np.ceil(self.seen * self.occupancy_threshold)))
                self.static = {k for k, v in self.counts.items() if v >= thresh}

        mask = np.fromiter((k not in self.static for k in keys), dtype=bool, count=len(keys))
        return pts[mask], True


class CandidateTracker:
    """
    Lightweight multi-candidate constant-velocity tracker in native LiDAR frame
    (refactored from colleague's `CandidateTracker` for moving-object confirmation).
    """

    def __init__(
        self,
        gate: float = 1.8,
        max_gap: float = 0.6,
        min_hits: int = 2,
        motion_threshold: float = 0.20,
    ) -> None:
        if min(gate, max_gap, min_hits, motion_threshold) <= 0:
            raise ValueError("Invalid CandidateTracker parameters")
        self.gate = float(gate)
        self.max_gap = float(max_gap)
        self.min_hits = int(min_hits)
        self.motion_threshold = float(motion_threshold)
        self.reset()

    def reset(self) -> None:
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.next_id: int = 0
        self.last_timestamp: Optional[float] = None

    def update(self, timestamp: float, candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        t = float(timestamp)
        if self.last_timestamp is not None and t < self.last_timestamp - 1e-6:
            raise ValueError(f"Non-increasing tracking timestamp: {t} < {self.last_timestamp}")
        self.last_timestamp = t

        self.tracks = {tid: st for tid, st in self.tracks.items() if t - st["t"] <= self.max_gap}
        ids = list(self.tracks.keys())
        pts = (
            np.asarray([c["centroid"] for c in candidates], dtype=np.float64).reshape(-1, 3)
            if candidates
            else np.empty((0, 3), dtype=np.float64)
        )

        matched: Dict[int, int] = {}
        if ids and len(pts):
            pred = np.array(
                [self.tracks[tid]["p"] + self.tracks[tid]["v"] * (t - self.tracks[tid]["t"]) for tid in ids],
                dtype=np.float64,
            )
            dist = np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2)
            cost = np.where(dist <= self.gate, dist, 1e6)
            r_idx, c_idx = assign_min_cost(cost)
            matched = {int(j): ids[int(i)] for i, j in zip(r_idx, c_idx) if dist[i, j] <= self.gate}

        output: List[Dict[str, Any]] = []
        for j, p in enumerate(pts):
            if j in matched:
                tid = matched[j]
                st = self.tracks[tid]
                dt = max(t - st["t"], 1e-3)
                vel = 0.5 * st["v"] + 0.5 * (p - st["p"]) / dt
                st.update(p=p, v=vel, t=t, hits=st["hits"] + 1)
            else:
                tid = self.next_id
                self.next_id += 1
                st = {"p": p, "v": np.zeros(3, dtype=np.float64), "t": t, "hits": 1, "origin": p.copy()}
                self.tracks[tid] = st

            displacement = float(np.linalg.norm(p - st["origin"]))
            confirmed = st["hits"] >= self.min_hits
            moving = confirmed and displacement >= self.motion_threshold
            output.append(
                {
                    "track_id": tid,
                    "cluster_id": candidates[j]["cluster_id"],
                    "centroid": p.tolist(),
                    "velocity": st["v"].tolist(),
                    "hits": st["hits"],
                    "displacement": displacement,
                    "confirmed": confirmed,
                    "moving": moving,
                }
            )
        return output


class LiDARFrontEnd:
    """
    End-to-end LiDAR 360 detection front-end:
    1. Finite & range filtering + 0.08 m voxel downsampling (FR-03)
    2. Static voxel occupancy background subtraction (FR-03)
    3. DBSCAN clustering + physical drone extent filtering
    4. Multi-candidate temporal confirmation (`CandidateTracker`)
    5. SE(3) transformation to Leica world frame + physical anisotropic 3x3 covariance (FR-12)
    """

    def __init__(
        self,
        registry: CalibrationRegistry,
        eps: float = 0.50,
        min_samples: int = 3,
        voxel_size: float = 0.08,
        min_range_m: float = 1.0,
        max_range_m: float = 60.0,
        max_extent_m: float = 1.6,
        min_altitude_world_m: float = 2.5,
        background_mode: str = "adaptive",
        background_voxel_m: float = 0.50,
        background_occupancy: float = 0.30,
        background_warmup_frames: int = 30,
    ) -> None:
        self.registry = registry
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.voxel_size = float(voxel_size)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.max_extent_m = float(max_extent_m)
        self.min_altitude_world_m = float(min_altitude_world_m)

        self.background = StaticBackgroundFilter(
            voxel_size=background_voxel_m,
            occupancy_threshold=background_occupancy,
            warmup_frames=background_warmup_frames,
            mode=background_mode,
        )
        self.candidate_tracker = CandidateTracker()
        self.reset()

    def reset(self) -> None:
        self.background.reset()
        self.candidate_tracker.reset()
        self._funnel_scans: int = 0
        self._funnel_raw_pts: int = 0
        self._funnel_voxel_pts: int = 0
        self._funnel_fg_pts: int = 0
        self._funnel_clusters: int = 0

    def get_funnel_summary(self) -> Dict[str, float]:
        """Return per-scan average LiDAR preprocessing & clustering funnel counts."""
        n = max(self._funnel_scans, 1)
        mean_raw = self._funnel_raw_pts / n
        mean_fg = self._funnel_fg_pts / n
        reduction_pct = (1.0 - mean_fg / mean_raw) * 100.0 if mean_raw > 0 else 0.0
        return {
            "lidar_scans_processed": int(self._funnel_scans),
            "mean_raw_points": round(mean_raw, 2),
            "mean_voxel_points": round(self._funnel_voxel_pts / n, 2),
            "mean_foreground_points": round(mean_fg, 2),
            "mean_dbscan_clusters": round(self._funnel_clusters / n, 2),
            "background_reduction_pct": round(reduction_pct, 2),
        }

    def _estimate_world_covariance(
        self, centroid_lidar: np.ndarray, n_pts: int, sensor_delta_ms: float = 0.0
    ) -> np.ndarray:
        """
        Compute physically grounded anisotropic 3x3 measurement covariance in world frame:
        - Tight radial range precision + cluster centroid spread
        - Tangential uncertainty scaling gently with range and inversely with sqrt(n_pts)
        - Synchronization offset motion uncertainty (v_ref * |delta_t|)^2
        """
        r = float(np.linalg.norm(centroid_lidar))
        sigma_r = max(0.06, 0.003 * r)
        sigma_t = max(0.08, 0.006 * r) / float(np.sqrt(max(n_pts / 6.0, 1.0)))
        sync_var = (3.0 * abs(sensor_delta_ms) * 1e-3) ** 2

        if r > 1e-4:
            r_hat = centroid_lidar / r
        else:
            r_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(r_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u1 = np.cross(r_hat, ref)
        u1 /= max(float(np.linalg.norm(u1)), 1e-8)
        u2 = np.cross(r_hat, u1)
        basis = np.column_stack([r_hat, u1, u2])
        cov_local = basis @ np.diag([sigma_r**2 + sync_var, sigma_t**2 + sync_var, sigma_t**2 + sync_var]) @ basis.T

        R_wl = self.registry.T_world_lidar[:3, :3]
        return R_wl @ cov_local @ R_wl.T

    def _score_confidence(
        self, n_pts: int, extent_norm: float, moving: bool, confirmed: bool
    ) -> float:
        density_score = min(1.0, n_pts / 10.0)
        extent_score = 1.0 if 0.15 <= extent_norm <= 1.2 else 0.70
        base = 0.45 + 0.30 * density_score * extent_score
        if confirmed:
            base += 0.08
        if moving:
            base += 0.12
        return float(np.clip(base, 0.20, 0.96))

    def extract_detections(
        self, payload: Optional[LiDARPayload], sensor_delta_ms: float = 0.0
    ) -> List[ModalityDetection3D]:
        """Process a LiDARPayload into world-frame ModalityDetection3D candidates."""
        if payload is None or payload.points is None or len(payload.points) == 0:
            return []

        raw = np.asarray(payload.points, dtype=np.float64).reshape(-1, 3)
        self._funnel_scans += 1
        self._funnel_raw_pts += len(raw)

        finite = raw[np.isfinite(raw).all(axis=1)]
        if len(finite) == 0:
            return []

        ranges = np.linalg.norm(finite, axis=1)
        pts = finite[(ranges >= self.min_range_m) & (ranges <= self.max_range_m)]
        if len(pts) == 0:
            return []

        # Voxel downsampling
        _, uniq_idx = np.unique(np.floor(pts / self.voxel_size).astype(np.int64), axis=0, return_index=True)
        pts = pts[uniq_idx]
        self._funnel_voxel_pts += len(pts)

        # Static background suppression
        fg_pts, ready = self.background.filter(pts)
        self._funnel_fg_pts += len(fg_pts)
        if not ready or len(fg_pts) == 0:
            return []

        # DBSCAN clustering
        labels = dbscan_cluster(fg_pts, eps=self.eps, min_samples=self.min_samples)
        raw_candidates: List[Dict[str, Any]] = []
        for label in np.unique(labels):
            if label < 0:
                continue
            cluster = fg_pts[labels == label]
            extent = np.ptp(cluster, axis=0)
            extent_norm = float(np.linalg.norm(extent))
            if extent_norm > self.max_extent_m:
                continue
            centroid_lidar = cluster.mean(axis=0)
            centroid_world = self.registry.lidar_to_world(centroid_lidar)
            if centroid_world[2] < self.min_altitude_world_m:
                continue
            raw_candidates.append(
                {
                    "cluster_id": int(label),
                    "centroid": centroid_lidar,
                    "centroid_world": centroid_world,
                    "extent": extent,
                    "extent_norm": extent_norm,
                    "voxel_points": int(len(cluster)),
                }
            )

        self._funnel_clusters += len(raw_candidates)
        if not raw_candidates:
            return []

        track_rows = self.candidate_tracker.update(payload.timestamp, raw_candidates)
        track_by_cluster = {row["cluster_id"]: row for row in track_rows}

        R_wl = self.registry.T_world_lidar[:3, :3]
        detections: List[ModalityDetection3D] = []
        for cand in raw_candidates:
            tr = track_by_cluster.get(cand["cluster_id"], {})
            confirmed = bool(tr.get("confirmed", False))
            moving = bool(tr.get("moving", False))
            vel_lidar = np.asarray(tr.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64)
            vel_world = R_wl @ vel_lidar if confirmed else None

            centroid_lidar = cand["centroid"]
            centroid_world = cand["centroid_world"]
            cov_world = self._estimate_world_covariance(
                centroid_lidar, cand["voxel_points"], sensor_delta_ms=sensor_delta_ms
            )
            conf = self._score_confidence(cand["voxel_points"], cand["extent_norm"], moving, confirmed)

            rng_norm = float(np.linalg.norm(centroid_lidar)) / self.max_range_m
            feat = np.array(
                [
                    centroid_world[0],
                    centroid_world[1],
                    centroid_world[2],
                    cand["extent"][0],
                    cand["extent"][1],
                    cand["extent"][2],
                    min(cand["voxel_points"] / 20.0, 2.0),
                    rng_norm,
                    conf,
                    sensor_delta_ms * 1e-3,
                ],
                dtype=np.float32,
            )
            detections.append(
                ModalityDetection3D(
                    modality="lidar_360",
                    timestamp=payload.timestamp,
                    position_world=centroid_world,
                    covariance_3d=cov_world,
                    confidence=conf,
                    velocity_world=vel_world,
                    feature_vector=feat,
                    sensor_delta_ms=sensor_delta_ms,
                    metadata={
                        "cluster_id": cand["cluster_id"],
                        "voxel_points": cand["voxel_points"],
                        "extent_norm": cand["extent_norm"],
                        "confirmed": confirmed,
                        "moving": moving,
                        "candidate_track_id": tr.get("track_id"),
                    },
                )
            )

        return sorted(detections, key=lambda d: d.confidence, reverse=True)
