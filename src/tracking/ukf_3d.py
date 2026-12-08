"""
3D Unscented Kalman Filter (UKF) Tracker with Singer Constant-Acceleration Dynamics
and Mahalanobis Clutter Gating (M2 — FR-09, NFR-07).

State vector (9-DOF):
    x = [x, y, z, vx, vy, vz, ax, ay, az]^T
- Uses exponentially damped acceleration (Singer maneuver model, tau_a ~ 1.5 s) so curved
  drone trajectories are tracked with minimal lag and low jerk, while multi-second sensor
  blackouts coast smoothly without quadratic divergence.
- Supports `filterpy.kalman.UnscentedKalmanFilter` + `MerweScaledSigmaPoints` when installed,
  and an exact NumPy Merwe-Scaled UKF implementation otherwise.
- Projects out the canonical 6-DOF `(x, y, z, vx, vy, vz)` for `TrackState3D`.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

try:
    from filterpy.kalman import MerweScaledSigmaPoints as FilterPyMerwe
    from filterpy.kalman import UnscentedKalmanFilter as FilterPyUKF
except ImportError:
    FilterPyMerwe = None
    FilterPyUKF = None


def _safe_cholesky(mat: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factor with automatic symmetric jitter regularization."""
    sym = 0.5 * (mat + mat.T)
    jitter = 1e-9
    for _ in range(8):
        try:
            return np.linalg.cholesky(sym + np.eye(len(sym)) * jitter)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-6)
    rebuilt = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return np.linalg.cholesky(0.5 * (rebuilt + rebuilt.T) + np.eye(len(sym)) * 1e-6)


class UnscentedKalmanTracker3D:
    """9-DOF Singer Constant-Acceleration 3D UKF with Mahalanobis gating."""

    DIM_X = 9
    DIM_Z = 3

    def __init__(
        self,
        track_id: int = 1,
        class_label: str = "drone",
        accel_tau_sec: float = 1.5,
        process_noise_accel: float = 2.0,
        alpha: float = 0.15,
        beta: float = 2.0,
        kappa: float = 0.0,
        gate_chi2_threshold: float = 25.0,
        coast_confidence_decay: float = 0.92,
    ) -> None:
        self.track_id = int(track_id)
        self.class_label = class_label
        self.accel_tau_sec = float(accel_tau_sec)
        self.process_noise_accel = float(process_noise_accel)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.gate_chi2_threshold = float(gate_chi2_threshold)
        self.coast_confidence_decay = float(coast_confidence_decay)

        # Precompute Merwe-Scaled Sigma Point weights
        n = self.DIM_X
        self._lambda = (self.alpha**2) * (n + self.kappa) - n
        c = n + self._lambda
        self._gamma = float(np.sqrt(max(c, 1e-8)))
        self._wm = np.full(2 * n + 1, 0.5 / c, dtype=np.float64)
        self._wc = np.full(2 * n + 1, 0.5 / c, dtype=np.float64)
        self._wm[0] = self._lambda / c
        self._wc[0] = self._lambda / c + (1.0 - self.alpha**2 + self.beta)

        self.reset()

    def reset(self) -> None:
        self.initialized: bool = False
        self.last_timestamp: Optional[float] = None
        self.last_confidence: float = 0.0
        self.missed_streak: int = 0
        self.x = np.zeros(self.DIM_X, dtype=np.float64)
        self.P = np.eye(self.DIM_X, dtype=np.float64) * 5.0
        self._ukf = None
        if FilterPyUKF is not None and FilterPyMerwe is not None:
            pts = FilterPyMerwe(n=self.DIM_X, alpha=self.alpha, beta=self.beta, kappa=self.kappa)
            self._ukf = FilterPyUKF(
                dim_x=self.DIM_X,
                dim_z=self.DIM_Z,
                dt=0.1,
                hx=self._hx,
                fx=self._fx,
                points=pts,
            )

    def _fx(self, state: np.ndarray, dt: float) -> np.ndarray:
        """Singer exponentially-damped constant-acceleration 3D state transition."""
        tau = max(self.accel_tau_sec, 1e-3)
        decay = float(np.exp(-dt / tau))
        out = np.empty(self.DIM_X, dtype=np.float64)
        pos = state[0:3]
        vel = state[3:6]
        acc = state[6:9]
        # Exact Singer integration for exponentially correlated acceleration
        c_v = tau * (1.0 - decay)
        c_p = tau * (dt - c_v)
        out[0:3] = pos + vel * dt + acc * c_p
        out[3:6] = vel + acc * c_v
        out[6:9] = acc * decay
        return out

    @staticmethod
    def _hx(state: np.ndarray) -> np.ndarray:
        """3D Cartesian world position measurement model."""
        return state[0:3].copy()

    def _build_process_Q(self, dt: float) -> np.ndarray:
        q = self.process_noise_accel
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        dt5 = dt4 * dt
        Q = np.zeros((self.DIM_X, self.DIM_X), dtype=np.float64)
        for i in range(3):
            p, v, a = i, i + 3, i + 6
            Q[p, p] = q * dt5 / 20.0 + 1e-4 * dt
            Q[p, v] = Q[v, p] = q * dt4 / 8.0
            Q[p, a] = Q[a, p] = q * dt3 / 6.0
            Q[v, v] = q * dt3 / 3.0 + 1e-3 * dt
            Q[v, a] = Q[a, v] = q * dt2 / 2.0
            Q[a, a] = q * dt
        return Q

    def _sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        n = self.DIM_X
        L = _safe_cholesky(P)
        scaled = self._gamma * L
        sigmas = np.empty((2 * n + 1, n), dtype=np.float64)
        sigmas[0] = x
        for i in range(n):
            sigmas[i + 1] = x + scaled[:, i]
            sigmas[n + 1 + i] = x - scaled[:, i]
        return sigmas

    def initialize(
        self,
        xyz: np.ndarray,
        timestamp: float,
        confidence: float,
        velocity: Optional[np.ndarray] = None,
        pos_cov: Optional[np.ndarray] = None,
    ) -> None:
        pos = np.asarray(xyz, dtype=np.float64).reshape(3)
        vel = np.asarray(velocity, dtype=np.float64).reshape(3) if velocity is not None else np.zeros(3)
        init_x = np.concatenate([pos, vel, np.zeros(3, dtype=np.float64)])
        init_P = np.diag([0.25, 0.25, 0.25, 16.0, 16.0, 16.0, 4.0, 4.0, 4.0]).astype(np.float64)
        if pos_cov is not None:
            init_P[0:3, 0:3] = np.asarray(pos_cov, dtype=np.float64).reshape(3, 3)

        self.x = init_x
        self.P = init_P
        if self._ukf is not None:
            self._ukf.x = init_x.copy()
            self._ukf.P = init_P.copy()
        self.initialized = True
        self.last_timestamp = float(timestamp)
        self.last_confidence = float(np.clip(confidence, 0.0, 1.0))
        self.missed_streak = 0

    def predict(self, timestamp: float) -> Tuple[np.ndarray, np.ndarray]:
        """Advance UKF state and covariance to `timestamp`. Returns `(pred_pos_3d, pred_pos_cov)`."""
        if not self.initialized:
            return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64) * 100.0

        dt = max(float(timestamp) - (self.last_timestamp or float(timestamp)), 1e-4)
        self.last_timestamp = float(timestamp)
        Q = self._build_process_Q(dt)

        if self._ukf is not None:
            self._ukf.Q = Q
            self._ukf.predict(dt=dt)
            self.x = self._ukf.x.copy()
            self.P = 0.5 * (self._ukf.P + self._ukf.P.T)
        else:
            sigmas = self._sigma_points(self.x, self.P)
            sigmas_f = np.array([self._fx(s, dt) for s in sigmas], dtype=np.float64)
            x_pred = np.einsum("i,ij->j", self._wm, sigmas_f)
            dx = sigmas_f - x_pred[None, :]
            P_pred = np.einsum("i,ij,ik->jk", self._wc, dx, dx) + Q
            self.x = x_pred
            self.P = 0.5 * (P_pred + P_pred.T)

        return self.x[0:3].copy(), self.P[0:3, 0:3].copy()

    def mahalanobis_distance_sq(self, measurement_xyz: np.ndarray, measurement_cov: np.ndarray) -> float:
        """Compute squared Mahalanobis innovation distance against the predicted position."""
        z = np.asarray(measurement_xyz, dtype=np.float64).reshape(3)
        R = np.asarray(measurement_cov, dtype=np.float64).reshape(3, 3)
        innov = z - self.x[0:3]
        S = 0.5 * (self.P[0:3, 0:3] + self.P[0:3, 0:3].T) + 0.5 * (R + R.T) + np.eye(3) * 1e-6
        return float(innov.T @ np.linalg.solve(S, innov))

    def is_gated(
        self,
        measurement_xyz: np.ndarray,
        measurement_cov: np.ndarray,
        threshold_override: Optional[float] = None,
    ) -> bool:
        """Return True if measurement passes Mahalanobis gating (relaxed smoothly after blackouts)."""
        if not self.initialized:
            return True
        thresh = threshold_override if threshold_override is not None else self.gate_chi2_threshold
        # Slightly widen gate when recovering from extended blackout
        effective_thresh = thresh * (1.0 + 0.25 * min(self.missed_streak, 12))
        return self.mahalanobis_distance_sq(measurement_xyz, measurement_cov) <= effective_thresh

    def update(
        self,
        measurement_xyz: np.ndarray,
        measurement_cov: np.ndarray,
        confidence: float,
    ) -> Tuple[np.ndarray, float]:
        """Perform UKF measurement update with full 3x3 covariance matrix `R`."""
        z = np.asarray(measurement_xyz, dtype=np.float64).reshape(3)
        R = np.asarray(measurement_cov, dtype=np.float64).reshape(3, 3)
        R = 0.5 * (R + R.T) + np.eye(3) * 1e-6

        if self._ukf is not None:
            self._ukf.R = R
            self._ukf.update(z)
            self.x = self._ukf.x.copy()
            self.P = 0.5 * (self._ukf.P + self._ukf.P.T)
        else:
            sigmas = self._sigma_points(self.x, self.P)
            sigmas_h = np.array([self._hx(s) for s in sigmas], dtype=np.float64)
            z_pred = np.einsum("i,ij->j", self._wm, sigmas_h)
            dz = sigmas_h - z_pred[None, :]
            dx = sigmas - self.x[None, :]
            S = np.einsum("i,ij,ik->jk", self._wc, dz, dz) + R
            S = 0.5 * (S + S.T) + np.eye(3) * 1e-6
            P_xz = np.einsum("i,ij,ik->jk", self._wc, dx, dz)
            K = np.linalg.solve(S, P_xz.T).T
            self.x = self.x + K @ (z - z_pred)
            P_upd = self.P - K @ S @ K.T
            self.P = 0.5 * (P_upd + P_upd.T)

        self.last_confidence = float(np.clip(confidence, 0.0, 1.0))
        self.missed_streak = 0
        return self.get_state_6d(), self.last_confidence

    def coast(self) -> Tuple[np.ndarray, float]:
        """Record a prediction-only tick with smooth confidence decay."""
        self.missed_streak += 1
        self.last_confidence = float(np.clip(self.last_confidence * self.coast_confidence_decay, 0.0, 1.0))
        return self.get_state_6d(), self.last_confidence

    def get_state_6d(self) -> np.ndarray:
        """Return canonical 6-DOF `[x, y, z, vx, vy, vz]`."""
        return self.x[0:6].copy()

    def get_state_9d(self) -> np.ndarray:
        """Return full 9-DOF `[x, y, z, vx, vy, vz, ax, ay, az]`."""
        return self.x.copy()
