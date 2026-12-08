"""
3D Constant-Velocity Kalman Filter (Model 0 RGB Baseline Tracker).

Preserved verbatim in mathematical formulation from `drone-multimodal-detection/src/rgb_baseline.py`:
- State vector x (6x1): [x, y, z, vx, vy, vz]^T
- Measurement vector z (3x1): [x, y, z]^T
- Confidence-scaled measurement covariance: R_eff = R / conf^2
- Coasting confidence decay: 0.90 per missed tick
- Uses `filterpy.kalman.KalmanFilter` when installed, or an exact NumPy linear KF fallback.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

try:
    from filterpy.kalman import KalmanFilter as FilterPyKF
except ImportError:
    FilterPyKF = None


class ConstantVelocityKalmanTracker3D:
    """6-DOF Constant-Velocity 3D Kalman Filter for single-target drone tracking."""

    def __init__(
        self,
        track_id: int = 1,
        class_label: str = "drone",
        process_noise_pos: float = 0.05,
        process_noise_vel: float = 0.80,
        measurement_noise_std: float = 0.25,
    ) -> None:
        self.track_id = int(track_id)
        self.class_label = class_label
        self.process_noise_pos = float(process_noise_pos)
        self.process_noise_vel = float(process_noise_vel)
        self.measurement_noise_std = float(measurement_noise_std)

        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.R = np.eye(3, dtype=np.float64) * (self.measurement_noise_std**2)
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.last_timestamp: Optional[float] = None
        self.last_confidence: float = 0.0
        self.missed_streak: int = 0

        if FilterPyKF is not None:
            self._kf = FilterPyKF(dim_x=6, dim_z=3)
            self._kf.H = self.H.copy()
            self._kf.R = self.R.copy()
        else:
            self._kf = None
            self.x = np.zeros((6, 1), dtype=np.float64)
            self.P = np.eye(6, dtype=np.float64) * 10.0

    def _build_transition_F(self, dt: float) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        return F

    def _build_process_Q(self, dt: float) -> np.ndarray:
        dt2 = dt * dt
        dt3 = dt2 * dt / 2.0
        dt4 = dt2 * dt2 / 4.0
        q_a = self.process_noise_vel
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = dt4 * q_a + self.process_noise_pos * dt
            Q[i, i + 3] = dt3 * q_a
            Q[i + 3, i] = dt3 * q_a
            Q[i + 3, i + 3] = dt2 * q_a
        return Q

    def initialize(self, xyz: np.ndarray, timestamp: float, confidence: float) -> None:
        init_state = np.array([[xyz[0]], [xyz[1]], [xyz[2]], [0.0], [0.0], [0.0]], dtype=np.float64)
        init_P = np.diag([0.2, 0.2, 0.2, 4.0, 4.0, 4.0]).astype(np.float64)
        if self._kf is not None:
            self._kf.x = init_state
            self._kf.P = init_P
        else:
            self.x = init_state
            self.P = init_P
        self.initialized = True
        self.last_timestamp = float(timestamp)
        self.last_confidence = float(np.clip(confidence, 0.0, 1.0))
        self.missed_streak = 0

    def step(
        self,
        timestamp: float,
        measurement_xyz: Optional[np.ndarray] = None,
        confidence: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, bool]:
        """Execute one Predict + Update cycle at `timestamp`."""
        if not self.initialized:
            if measurement_xyz is not None:
                self.initialize(measurement_xyz, timestamp, confidence if confidence is not None else 0.5)
                return self.get_state(), self.last_confidence, True
            return np.zeros(6, dtype=np.float64), 0.0, False

        dt = max(float(timestamp) - (self.last_timestamp or float(timestamp)), 1e-4)
        self.last_timestamp = float(timestamp)
        F = self._build_transition_F(dt)
        Q = self._build_process_Q(dt)

        if self._kf is not None:
            self._kf.F = F
            self._kf.Q = Q
            self._kf.predict()
        else:
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q

        if measurement_xyz is not None:
            z = np.asarray(measurement_xyz, dtype=np.float64).reshape(3, 1)
            conf_val = float(np.clip(confidence if confidence is not None else 0.7, 0.1, 1.0))
            R_eff = self.R / (conf_val**2)

            if self._kf is not None:
                self._kf.R = R_eff
                self._kf.update(z)
            else:
                y = z - (self.H @ self.x)
                S = self.H @ self.P @ self.H.T + R_eff
                K = self.P @ self.H.T @ np.linalg.inv(S)
                self.x = self.x + K @ y
                I = np.eye(6, dtype=np.float64)
                self.P = (I - K @ self.H) @ self.P

            self.last_confidence = conf_val
            self.missed_streak = 0
            return self.get_state(), self.last_confidence, True

        self.missed_streak += 1
        self.last_confidence = float(np.clip(self.last_confidence * 0.90, 0.0, 1.0))
        return self.get_state(), self.last_confidence, False

    def get_state(self) -> np.ndarray:
        if self._kf is not None:
            return self._kf.x.reshape(6).copy()
        return self.x.reshape(6).copy()
