"""
4-Channel Microphone Array Audio Front-End (`src/modalities/audio_detector.py`).

Operates on 100 ms 4-channel audio windows aligned to the 10 Hz master clock:
1. Rotor-Harmonic Spectral Analysis:
   - Evaluates a multi-harmonic comb filter over UAV blade-pass fundamentals (120-320 Hz
     plus 2x, 3x, 4x harmonics), rotor-band SNR, RMS energy, and spectral flatness to
     estimate calibrated UAV presence probability in [0.0, 1.0].
2. GCC-PHAT Inter-Channel TDOA & Direction-of-Arrival (DoA):
   - Computes Generalized Cross-Correlation with Phase Transform (GCC-PHAT) across
     orthogonal microphone pairs to estimate horizontal azimuth (DoA) and acoustic
     cross-channel coherence.
3. Emits a standardized `ModalityDetection3D(modality="audio")` carrying calibrated
   presence confidence and a fixed 12-D acoustic feature vector for Strategy B.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from src.schemas.sensor_packet import AudioPayload, ModalityDetection3D


def gcc_phat_tdoa(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sample_rate: int,
    max_tau_sec: float,
) -> Tuple[float, float]:
    """
    Estimate inter-channel time delay (TDOA in seconds) and normalized peak coherence
    between two 1D microphone signals using GCC-PHAT.
    """
    n = len(sig_a) + len(sig_b)
    n_fft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(sig_a, n=n_fft)
    Y = np.fft.rfft(sig_b, n=n_fft)
    R = X * np.conj(Y)
    denom = np.abs(R) + 1e-10
    cc = np.fft.irfft(R / denom, n=n_fft)

    max_shift = min(n_fft // 2, max(1, int(np.ceil(max_tau_sec * sample_rate))))
    cc_shift = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    peak_idx = int(np.argmax(cc_shift))
    peak_val = float(cc_shift[peak_idx])

    # Parabolic sub-sample refinement around peak
    delta = 0.0
    if 0 < peak_idx < len(cc_shift) - 1:
        y0, y1, y2 = float(cc_shift[peak_idx - 1]), peak_val, float(cc_shift[peak_idx + 1])
        d_sub = y0 - 2.0 * y1 + y2
        if abs(d_sub) > 1e-12:
            delta = 0.5 * (y0 - y2) / d_sub
            delta = float(np.clip(delta, -0.5, 0.5))

    lag_samples = (peak_idx - max_shift) + delta
    tau = float(lag_samples / max(sample_rate, 1))
    # Coherence: ratio of GCC-PHAT peak to local RMS of correlation floor
    rms_cc = float(np.sqrt(np.mean(cc_shift**2)) + 1e-9)
    coherence = float(np.clip((peak_val / rms_cc - 1.5) / 6.0, 0.0, 1.0))
    return tau, coherence


class AudioFrontEnd:
    """4-channel UAV acoustic presence & GCC-PHAT Direction-of-Arrival front-end."""

    SPEED_OF_SOUND_MPS = 343.0

    def __init__(
        self,
        mic_aperture_m: float = 0.20,
        presence_threshold: float = 0.50,
        f0_min_hz: float = 120.0,
        f0_max_hz: float = 320.0,
    ) -> None:
        self.mic_aperture_m = float(mic_aperture_m)
        self.presence_threshold = float(presence_threshold)
        self.f0_min_hz = float(f0_min_hz)
        self.f0_max_hz = float(f0_max_hz)
        self.reset()

    def reset(self) -> None:
        self._windows_processed: int = 0
        self._positive_windows: int = 0

    def get_summary(self) -> Dict[str, float]:
        return {
            "audio_windows_processed": int(self._windows_processed),
            "positive_presence_rate": round(
                self._positive_windows / max(self._windows_processed, 1), 4
            ),
        }

    def analyze_window(
        self, payload: Optional[AudioPayload], sensor_delta_ms: float = 0.0
    ) -> Optional[ModalityDetection3D]:
        """Extract UAV rotor-harmonic presence probability & GCC-PHAT DoA from a 100 ms window."""
        if payload is None or payload.waveform is None:
            return None

        wf = np.asarray(payload.waveform, dtype=np.float64)
        if wf.ndim != 2 or wf.shape[0] < 1 or wf.shape[1] < 16:
            return None

        self._windows_processed += 1
        n_ch, n_samp = wf.shape
        fs = int(payload.sample_rate)

        # Remove DC offset & apply Hanning window
        wf = wf - np.mean(wf, axis=1, keepdims=True)
        rms = float(np.sqrt(np.mean(wf**2)))
        win = np.hanning(n_samp)[None, :]
        spec = np.fft.rfft(wf * win, axis=1)
        psd = np.mean(np.abs(spec) ** 2, axis=0)
        freqs = np.fft.rfftfreq(n_samp, d=1.0 / fs)

        # 1. Rotor-harmonic spectral features
        rotor_band = (freqs >= 100.0) & (freqs <= 1400.0)
        noise_band = (freqs >= 2200.0) & (freqs <= min(6000.0, 0.45 * fs))

        rotor_psd = psd[rotor_band] if np.any(rotor_band) else psd
        noise_floor = float(np.median(psd[noise_band])) if np.any(noise_band) else float(np.median(psd))
        noise_floor = max(noise_floor, 1e-12)
        band_snr_db = float(10.0 * np.log10((float(np.mean(rotor_psd)) + 1e-12) / noise_floor))

        # Harmonic comb score over candidate blade-pass fundamentals f0 in [120, 320] Hz
        df = max(freqs[1] - freqs[0], 1e-6) if len(freqs) > 1 else 10.0
        f0_bins = np.arange(
            max(1, int(round(self.f0_min_hz / df))),
            min(len(psd) // 4, int(round(self.f0_max_hz / df))) + 1,
        )
        best_comb = 0.0
        best_f0_hz = 175.0
        med_rotor = max(float(np.median(rotor_psd)), 1e-12)
        weights = (1.0, 0.7, 0.45, 0.25)
        for b in f0_bins:
            comb = 0.0
            for k_idx, w_k in enumerate(weights, start=1):
                bin_k = b * k_idx
                if bin_k < len(psd):
                    lo = max(0, bin_k - 1)
                    hi = min(len(psd), bin_k + 2)
                    comb += w_k * float(np.max(psd[lo:hi]))
            score = comb / (med_rotor * sum(weights))
            if score > best_comb:
                best_comb = score
                best_f0_hz = float(b * df)

        # Spectral flatness (tonal rotor -> low flatness near 0; white noise -> near 1)
        geom = float(np.exp(np.mean(np.log(rotor_psd + 1e-12))))
        arith = float(np.mean(rotor_psd) + 1e-12)
        flatness = float(np.clip(geom / arith, 0.0, 1.0))

        # 2. GCC-PHAT Inter-Channel TDOA & Direction-of-Arrival (DoA)
        max_tau = self.mic_aperture_m / self.SPEED_OF_SOUND_MPS
        if n_ch >= 4:
            # Square array: ch0=(-d/2,-d/2), ch1=(+d/2,-d/2), ch2=(+d/2,+d/2), ch3=(-d/2,+d/2)
            tau_x1, coh_x1 = gcc_phat_tdoa(wf[1], wf[0], fs, max_tau)
            tau_x2, coh_x2 = gcc_phat_tdoa(wf[2], wf[3], fs, max_tau)
            tau_y1, coh_y1 = gcc_phat_tdoa(wf[2], wf[1], fs, max_tau)
            tau_y2, coh_y2 = gcc_phat_tdoa(wf[3], wf[0], fs, max_tau)
            tau_x = 0.5 * (tau_x1 + tau_x2)
            tau_y = 0.5 * (tau_y1 + tau_y2)
            gcc_coh = 0.25 * (coh_x1 + coh_x2 + coh_y1 + coh_y2)
        elif n_ch >= 2:
            tau_x, gcc_coh = gcc_phat_tdoa(wf[1], wf[0], fs, max_tau)
            tau_y = 0.0
        else:
            tau_x, tau_y, gcc_coh = 0.0, 0.0, 0.0

        # Sign convention: tau_x = -(x_mic1 - x_mic0) * u_x / c -> u_x proportional to -tau_x
        azimuth_rad = float(np.arctan2(-tau_y, -tau_x)) if np.hypot(tau_x, tau_y) > 1e-7 else 0.0

        # 3. Calibrated UAV presence confidence combining harmonic comb, band SNR, coherence & flatness
        harmonic_log = float(np.log1p(max(best_comb - 1.0, 0.0)))
        snr_term = float(np.clip(band_snr_db / 10.0, -2.0, 4.0))
        tonality = 1.0 - flatness
        energy_gate = 1.0 if rms >= 1e-3 else 0.0
        logit = (
            -2.4
            + 1.35 * harmonic_log
            + 0.85 * snr_term
            + 1.60 * tonality
            + 1.10 * gcc_coh
        )
        presence_conf = float(energy_gate / (1.0 + np.exp(-np.clip(logit, -25.0, 25.0))))
        if presence_conf >= self.presence_threshold:
            self._positive_windows += 1

        # Fixed 12-D acoustic feature vector matching MODALITY_FEAT_DIM for Strategy B
        feat = np.array(
            [
                np.cos(azimuth_rad),
                np.sin(azimuth_rad),
                tau_x / max(max_tau, 1e-6),
                tau_y / max(max_tau, 1e-6),
                gcc_coh,
                min(harmonic_log / 4.0, 2.0),
                min(max(snr_term, 0.0) / 3.0, 2.0),
                presence_conf,
                sensor_delta_ms * 1e-3,
                tonality,
                min(rms * 5.0, 2.0),
                best_f0_hz / 400.0,
            ],
            dtype=np.float32,
        )

        return ModalityDetection3D(
            modality="audio",
            timestamp=payload.timestamp,
            position_world=np.zeros(3, dtype=np.float64),
            covariance_3d=np.eye(3, dtype=np.float64) * 1e4,
            confidence=presence_conf,
            feature_vector=feat,
            sensor_delta_ms=sensor_delta_ms,
            metadata={
                "present": presence_conf >= self.presence_threshold,
                "azimuth_rad": azimuth_rad,
                "tau_x_ms": tau_x * 1000.0,
                "tau_y_ms": tau_y * 1000.0,
                "gcc_coherence": gcc_coh,
                "harmonic_comb_score": best_comb,
                "dominant_f0_hz": best_f0_hz,
                "band_snr_db": band_snr_db,
                "spectral_flatness": flatness,
                "rms_energy": rms,
            },
        )
