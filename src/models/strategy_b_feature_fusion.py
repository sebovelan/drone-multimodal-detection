"""
Strategy B: 4-Modality Feature-Level Cross-Modal Attention Fusion + 9-DOF 3D UKF Tracker
(RGB + LiDAR + mmWave Radar + 4-Channel Audio with strict `-inf` availability masking).

Architecture:
1. Pre-Encoding Clutter & Background Suppression on RGB, LiDAR, and mmWave Radar, plus
   4-channel Audio spectral harmonic & GCC-PHAT DoA feature extraction.
2. Fixed 12-D modality embeddings for all 4 modalities (`rgb`, `lidar_360`, `radar`, `audio`)
   plus an 8-D motion-prior query token (always valid -> zero NaNs under 100% sensor blackout).
3. Shared 64-D latent projection & 4-head Cross-Modal Attention over all 5 tokens
   `[prior, rgb, lidar_360, radar, audio]` strictly enforcing `-inf` masking on unavailable slots
   (zero leakage guaranteed bit-for-bit).
4. Dual Output Heads:
   - Per-axis spatial attention-gated fusion over active spatial modalities (`rgb`, `lidar_360`, `radar`)
     + bounded latent residual conditioned on all 4 modalities (including audio DoA/presence).
   - Calibrated objectness / confidence head combining latent features + spatial/acoustic evidence
     with `fusion_conf_threshold` false-positive suppression before updating the shared 9-DOF UKF.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from src.data.calibration import CalibrationRegistry
from src.modalities.audio_detector import AudioFrontEnd
from src.modalities.radar_detector import RadarFrontEnd
from src.schemas.sensor_packet import (
    BBox2D,
    CANONICAL_MODALITIES,
    MODALITY_INDEX,
    ModalityDetection3D,
    SynchronizedSensorPacket,
)
from src.schemas.state_output import TickDiagnostics, TrackState3D
from src.sensors.lidar_detector import LiDARFrontEnd
from src.sensors.rgb_detector import Geometry3DLifter, YOLODroneDetector
from src.tracking.base import BaseDronePipeline
from src.tracking.ukf_3d import UnscentedKalmanTracker3D

NUM_MODALITIES = 4  # rgb, lidar_360, radar, audio
NUM_SPATIAL = 3     # rgb, lidar_360, radar
MODALITY_FEAT_DIM = 12
PRIOR_FEAT_DIM = 8
LATENT_DIM = 64
NUM_HEADS = 4
SPATIAL_MODALITIES: Tuple[str, ...] = ("rgb", "lidar_360", "radar")


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def _masked_softmax(logits: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Row-wise softmax where `valid_mask` strictly zeroes masked entries (-inf logits)."""
    masked = np.where(valid_mask, logits, -1e30)
    max_val = np.max(masked, axis=-1, keepdims=True)
    exps = np.where(valid_mask, np.exp(np.clip(masked - max_val, -60.0, 0.0)), 0.0)
    denom = np.sum(exps, axis=-1, keepdims=True)
    return exps / np.maximum(denom, 1e-12)


class CrossModalAttentionNet:
    """
    Deterministic, CPU-fast 4-Modality Multi-Head Cross-Modal Attention Fusion Network.

    Accepts:
      - `prior_feat`: (8,) motion-prior query descriptor
      - `mod_feats`:  (4, 12) raw embeddings in order `(rgb, lidar_360, radar, audio)`
                      (also accepts legacy `(3, 12)` by padding audio=0)
      - `mod_mask`:   (4,) uint8 binary availability mask (also accepts legacy `(3,)`)

    Returns dict:
      - `delta_pos`:    (3,) fused 3D offset relative to prior position
      - `fused_cov`:    (3, 3) diagonal fused measurement covariance
      - `confidence`:   float in [0, 1] calibrated UAV existence/objectness probability
      - `attn_weights`: (5,) mean multi-head attention over `[prior, rgb, lidar, radar, audio]`
      - `axis_gates`:   (3, 3) normalized per-spatial-modality per-axis fusion weights
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        num_heads: int = NUM_HEADS,
        seed: int = 123,
    ) -> None:
        if latent_dim % num_heads != 0:
            raise ValueError("latent_dim must be divisible by num_heads")
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.latent_dim // self.num_heads
        self.seed = int(seed)
        self.params: Dict[str, np.ndarray] = {}
        self._init_parameters(self.seed)

    def _init_parameters(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        D = self.latent_dim

        def _xavier(fan_in: int, fan_out: int, scale: float = 0.6) -> np.ndarray:
            limit = scale * np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float64)

        self.params = {
            "W_prior": _xavier(PRIOR_FEAT_DIM, D),
            "b_prior": np.zeros(D, dtype=np.float64),
            "W_rgb": _xavier(MODALITY_FEAT_DIM, D),
            "b_rgb": np.zeros(D, dtype=np.float64),
            "W_lidar": _xavier(MODALITY_FEAT_DIM, D),
            "b_lidar": np.zeros(D, dtype=np.float64),
            "W_radar": _xavier(MODALITY_FEAT_DIM, D),
            "b_radar": np.zeros(D, dtype=np.float64),
            "W_audio": _xavier(MODALITY_FEAT_DIM, D),
            "b_audio": np.zeros(D, dtype=np.float64),
            # Learnable modality-type embeddings [prior, rgb, lidar, radar, audio]
            "E_type": rng.normal(0.0, 0.05, size=(NUM_MODALITIES + 1, D)).astype(np.float64),
            "ln1_g": np.ones(D, dtype=np.float64),
            "ln1_b": np.zeros(D, dtype=np.float64),
            "W_q": _xavier(D, D),
            "W_k": _xavier(D, D),
            "W_v": _xavier(D, D),
            "W_o": _xavier(D, D),
            "ln2_g": np.ones(D, dtype=np.float64),
            "ln2_b": np.zeros(D, dtype=np.float64),
            "W_ff1": _xavier(D, D),
            "b_ff1": np.zeros(D, dtype=np.float64),
            "W_ff2": _xavier(D, D),
            "b_ff2": np.zeros(D, dtype=np.float64),
            "ln3_g": np.ones(D, dtype=np.float64),
            "ln3_b": np.zeros(D, dtype=np.float64),
            # Per-spatial-modality per-axis precision gate head
            "W_gate": np.zeros((2 * D + 4, 3), dtype=np.float64),
            "b_gate": np.zeros(3, dtype=np.float64),
            "W_res": rng.normal(0.0, 0.005, size=(D, 3)).astype(np.float64),
            "b_res": np.zeros(3, dtype=np.float64),
            "W_var": rng.normal(0.0, 0.02, size=(D, 3)).astype(np.float64),
            "b_var": np.array([-4.5, -4.5, -4.5], dtype=np.float64),
            # Calibrated confidence head: latent (D) + 6 summary scalars (incl. audio presence)
            "W_conf": np.zeros(D + 6, dtype=np.float64),
            "b_conf": np.array([-2.2], dtype=np.float64),
        }

        self.params["W_gate"][2 * D + 0, 0] = 1.0
        self.params["W_gate"][2 * D + 1, 1] = 1.0
        self.params["W_gate"][2 * D + 2, 2] = 1.0
        self.params["W_gate"][2 * D + 3, :] = 0.8

        # Summary scalars: [n_spatial_norm, max_conf, sum_conf, mean_inv_maha, multi_corrob, audio_signed_evidence]
        self.params["W_conf"][D + 0] = 1.5
        self.params["W_conf"][D + 1] = 2.6
        self.params["W_conf"][D + 2] = 1.1
        self.params["W_conf"][D + 3] = 1.4
        self.params["W_conf"][D + 4] = 1.4
        self.params["W_conf"][D + 5] = 0.9

    def _normalize_inputs(
        self, mod_feats: np.ndarray, mod_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw_m = np.asarray(mod_feats, dtype=np.float64)
        raw_mask = np.asarray(mod_mask, dtype=np.uint8).reshape(-1)
        if raw_m.shape == (3, MODALITY_FEAT_DIM) and raw_mask.shape == (3,):
            padded_m = np.zeros((NUM_MODALITIES, MODALITY_FEAT_DIM), dtype=np.float64)
            padded_m[:3] = raw_m
            padded_mask = np.zeros(NUM_MODALITIES, dtype=np.uint8)
            padded_mask[:3] = raw_mask
            return padded_m, (padded_mask != 0).astype(np.uint8)
        return raw_m.reshape(NUM_MODALITIES, MODALITY_FEAT_DIM), (raw_mask.reshape(NUM_MODALITIES) != 0).astype(np.uint8)

    def forward(
        self,
        prior_feat: np.ndarray,
        mod_feats: np.ndarray,
        mod_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Execute one deterministic masked 4-modality Cross-Modal Attention forward pass.
        Guaranteed invariant: entries where `mod_mask[i] == 0` are strictly zeroed BEFORE
        projection AND receive -inf in attention logits (bit-for-bit zero leakage).
        """
        p = self.params
        D = self.latent_dim
        H = self.num_heads
        dh = self.head_dim

        prior_x = np.asarray(prior_feat, dtype=np.float64).reshape(PRIOR_FEAT_DIM)
        raw_m, mask_u8 = self._normalize_inputs(mod_feats, mod_mask)

        # Hard zeroing of unavailable modality inputs BEFORE any linear projection
        clean_m = raw_m * mask_u8[:, None]

        # 1. Modality-specific encoders -> shared latent space D
        h_prior = _gelu(prior_x @ p["W_prior"] + p["b_prior"]) + p["E_type"][0]
        h_rgb = (_gelu(clean_m[0] @ p["W_rgb"] + p["b_rgb"]) + p["E_type"][1]) * mask_u8[0]
        h_lidar = (_gelu(clean_m[1] @ p["W_lidar"] + p["b_lidar"]) + p["E_type"][2]) * mask_u8[1]
        h_radar = (_gelu(clean_m[2] @ p["W_radar"] + p["b_radar"]) + p["E_type"][3]) * mask_u8[2]
        h_audio = (_gelu(clean_m[3] @ p["W_audio"] + p["b_audio"]) + p["E_type"][4]) * mask_u8[3]

        tokens = np.stack([h_prior, h_rgb, h_lidar, h_radar, h_audio], axis=0)  # (5, D)
        tokens_norm = _layer_norm(tokens, p["ln1_g"], p["ln1_b"])
        token_valid = np.array(
            [True, bool(mask_u8[0]), bool(mask_u8[1]), bool(mask_u8[2]), bool(mask_u8[3])],
            dtype=bool,
        )
        tokens_norm = tokens_norm * token_valid[:, None]

        # 2. Multi-Head Cross-Modal Attention (Query = prior, Keys/Values = 5 tokens)
        Q = (tokens_norm[0:1] @ p["W_q"]).reshape(1, H, dh).transpose(1, 0, 2)
        K = (tokens_norm @ p["W_k"]).reshape(5, H, dh).transpose(1, 0, 2)
        V = (tokens_norm @ p["W_v"]).reshape(5, H, dh).transpose(1, 0, 2)

        logits = np.einsum("hqd,hkd->hqk", Q, K) / np.sqrt(float(dh))
        attn = _masked_softmax(logits, token_valid[None, None, :])
        ctx = np.einsum("hqk,hkd->hqd", attn, V).transpose(1, 0, 2).reshape(D)
        ctx_proj = ctx @ p["W_o"]

        # 3. Residual + LayerNorm + FFN
        z_mid = _layer_norm(h_prior + ctx_proj, p["ln2_g"], p["ln2_b"])
        ffn_out = _gelu(z_mid @ p["W_ff1"] + p["b_ff1"]) @ p["W_ff2"] + p["b_ff2"]
        z_lat = _layer_norm(z_mid + ffn_out, p["ln3_g"], p["ln3_b"])

        attn_mean = attn[:, 0, :].mean(axis=0)        # (5,) -> [prior, rgb, lidar, radar, audio]
        mod_attn = attn_mean[1:5] * mask_u8           # (4,)

        # 4. Spatial Attention-Gated Per-Axis Fusion Head (over spatial slots 0, 1, 2)
        spatial_mask = mask_u8[:NUM_SPATIAL]
        active_spatial = np.flatnonzero(spatial_mask)
        axis_gates = np.zeros((NUM_SPATIAL, 3), dtype=np.float64)
        delta_pos = np.zeros(3, dtype=np.float64)

        if len(active_spatial) > 0:
            gate_logits = np.full((NUM_SPATIAL, 3), -1e30, dtype=np.float64)
            raw_stds = np.maximum(clean_m[:NUM_SPATIAL, 3:6], 0.02)
            raw_confs = np.clip(clean_m[:NUM_SPATIAL, 7], 0.05, 0.99)
            for idx in active_spatial:
                h_tok = tokens_norm[idx + 1]
                log_prec = -2.0 * np.log(raw_stds[idx])
                log_conf = np.array([np.log(raw_confs[idx])], dtype=np.float64)
                gate_in = np.concatenate([h_tok, z_lat, log_prec, log_conf])
                attn_bias = 0.25 * float(np.log(max(mod_attn[idx], 1e-4)))
                gate_logits[idx] = gate_in @ p["W_gate"] + p["b_gate"] + attn_bias

            for axis in range(3):
                axis_gates[:, axis] = _masked_softmax(gate_logits[:, axis], spatial_mask.astype(bool))

            weighted_delta = np.sum(axis_gates * clean_m[:NUM_SPATIAL, 0:3], axis=0)
            res_corr = 0.15 * np.tanh(z_lat @ p["W_res"] + p["b_res"])
            delta_pos = weighted_delta + res_corr

            inv_var_sum = np.zeros(3, dtype=np.float64)
            for idx in active_spatial:
                inv_var_sum += raw_confs[idx] / (raw_stds[idx] ** 2)
            base_var = 1.0 / np.maximum(inv_var_sum, 1e-4)
            scale_log = np.clip(z_lat @ p["W_var"] + p["b_var"] + 4.5, -0.7, 0.7)
            fused_var = np.clip(base_var * np.exp(scale_log), 0.025**2, 2.0**2)
            fused_cov = np.diag(fused_var)
        else:
            fused_cov = np.eye(3, dtype=np.float64) * 4.0

        # 5. Calibrated Objectness / Existence Confidence Head (incorporates 4th Audio slot)
        n_spatial = int(len(active_spatial))
        audio_signed = float(2.0 * clean_m[3, 7] - 1.0) if mask_u8[3] == 1 else 0.0
        if n_spatial > 0:
            active_confs = clean_m[active_spatial, 7]
            active_mahas = clean_m[active_spatial, 6]
            conf_summary = np.array(
                [
                    n_spatial / 3.0,
                    float(np.max(active_confs)),
                    float(np.sum(active_confs)) / 2.0,
                    float(np.mean(1.0 / (1.0 + active_mahas))),
                    1.0 if (n_spatial >= 2 or (mask_u8[3] == 1 and clean_m[3, 7] >= 0.5)) else 0.0,
                    audio_signed,
                ],
                dtype=np.float64,
            )
            conf_in = np.concatenate([z_lat, conf_summary])
            conf_logit = float(conf_in @ p["W_conf"] + p["b_conf"][0])
            confidence = float(_sigmoid(conf_logit))
        else:
            confidence = 0.0

        return {
            "delta_pos": delta_pos,
            "fused_cov": fused_cov,
            "confidence": confidence,
            "attn_weights": attn_mean,
            "axis_gates": axis_gates,
            "latent": z_lat,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **self.params)
        return out

    def load(self, path: str | Path) -> None:
        data = np.load(path)
        for key in self.params:
            if key in data and data[key].shape == self.params[key].shape:
                self.params[key] = np.asarray(data[key], dtype=np.float64)


if nn is not None:

    class CrossModalAttentionTorchNet(nn.Module):
        """Optional PyTorch nn.Module mirror supporting all 4 modalities + prior query."""

        def __init__(self, latent_dim: int = LATENT_DIM, num_heads: int = NUM_HEADS) -> None:
            super().__init__()
            self.latent_dim = latent_dim
            self.enc_prior = nn.Sequential(nn.Linear(PRIOR_FEAT_DIM, latent_dim), nn.GELU())
            self.enc_rgb = nn.Sequential(nn.Linear(MODALITY_FEAT_DIM, latent_dim), nn.GELU())
            self.enc_lidar = nn.Sequential(nn.Linear(MODALITY_FEAT_DIM, latent_dim), nn.GELU())
            self.enc_radar = nn.Sequential(nn.Linear(MODALITY_FEAT_DIM, latent_dim), nn.GELU())
            self.enc_audio = nn.Sequential(nn.Linear(MODALITY_FEAT_DIM, latent_dim), nn.GELU())
            self.type_embed = nn.Parameter(torch.randn(1, 5, latent_dim) * 0.05)
            self.ln1 = nn.LayerNorm(latent_dim)
            self.mha = nn.MultiheadAttention(latent_dim, num_heads, batch_first=True)
            self.ln2 = nn.LayerNorm(latent_dim)
            self.ffn = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
            )
            self.ln3 = nn.LayerNorm(latent_dim)
            self.res_head = nn.Linear(latent_dim, 3)
            self.conf_head = nn.Linear(latent_dim, 1)

        def forward(
            self,
            prior_feat: "torch.Tensor",
            mod_feats: "torch.Tensor",
            mod_mask: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            mask_f = (mod_mask > 0).float()
            clean = mod_feats * mask_f.unsqueeze(-1)
            h_p = self.enc_prior(prior_feat) + self.type_embed[:, 0, :]
            h_r = (self.enc_rgb(clean[:, 0, :]) + self.type_embed[:, 1, :]) * mask_f[:, 0:1]
            h_l = (self.enc_lidar(clean[:, 1, :]) + self.type_embed[:, 2, :]) * mask_f[:, 1:2]
            h_d = (self.enc_radar(clean[:, 2, :]) + self.type_embed[:, 3, :]) * mask_f[:, 2:3]
            h_a = (self.enc_audio(clean[:, 3, :]) + self.type_embed[:, 4, :]) * mask_f[:, 3:4]
            tokens = self.ln1(torch.stack([h_p, h_r, h_l, h_d, h_a], dim=1))
            valid = torch.cat([torch.ones_like(mask_f[:, :1]), mask_f], dim=1)
            tokens = tokens * valid.unsqueeze(-1)
            key_padding_mask = valid < 0.5
            ctx, attn_w = self.mha(
                tokens[:, 0:1, :],
                tokens,
                tokens,
                key_padding_mask=key_padding_mask,
                need_weights=True,
            )
            z = self.ln2(h_p + ctx.squeeze(1))
            z = self.ln3(z + self.ffn(z))
            delta = 0.15 * torch.tanh(self.res_head(z))
            conf = torch.sigmoid(self.conf_head(z)).squeeze(-1)
            return delta, conf, attn_w.squeeze(1)


class StrategyBFeatureFusionPipeline(BaseDronePipeline):
    """Strategy B — 4-Modality Cross-Modal Attention Feature Fusion + 9-DOF 3D UKF."""

    name: str = "strategy_b_feature_fusion"

    def __init__(
        self,
        registry: CalibrationRegistry,
        yolo_weights: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        pre_conf_threshold: float = 0.30,
        fusion_conf_threshold: float = 0.50,
        depth_mode: str = "auto",
        device: Optional[str] = "auto",
        imgsz: int = 640,
        use_synthetic_detections: bool = False,
        checkpoint_path: Optional[str | Path] = None,
        init_agreement_gate_m: float = 3.0,
        background_mode: str = "adaptive",
        seed: int = 123,
        track_id: int = 1,
        max_coast_ticks: int = 20,
        enabled_modalities: Iterable[str] = CANONICAL_MODALITIES,
    ) -> None:
        self.registry = registry
        self.max_coast_ticks = int(max_coast_ticks)
        self.use_synthetic_detections = bool(use_synthetic_detections)
        self.pre_conf_threshold = float(pre_conf_threshold)
        self.fusion_conf_threshold = float(fusion_conf_threshold)
        self.init_agreement_gate_m = float(init_agreement_gate_m)
        self.seed = int(seed)
        self.enabled_modalities = frozenset(enabled_modalities)

        self.rgb_detector = YOLODroneDetector(
            weights_path=yolo_weights,
            conf_threshold=conf_threshold,
            device=device,
            imgsz=imgsz,
        )
        self.rgb_lifter = Geometry3DLifter(calibration=registry.camera, mode=depth_mode)
        self.lidar_frontend = LiDARFrontEnd(registry=registry, background_mode=background_mode)
        self.radar_frontend = RadarFrontEnd(registry=registry, background_mode=background_mode)
        self.audio_frontend = AudioFrontEnd()
        self.tracker = UnscentedKalmanTracker3D(track_id=track_id, class_label="drone")
        self.net = CrossModalAttentionNet(latent_dim=LATENT_DIM, num_heads=NUM_HEADS, seed=self.seed)

        if checkpoint_path is not None and Path(checkpoint_path).is_file():
            self.net.load(checkpoint_path)
        self._ticks_processed: int = 0
        self._accepted_detections: int = 0
        self._semantically_verified: bool = False

    def reset(self) -> None:
        self.lidar_frontend.reset()
        self.radar_frontend.reset()
        self.audio_frontend.reset()
        self.tracker.reset()
        self._ticks_processed = 0
        self._accepted_detections = 0
        self._semantically_verified = False

    def get_funnel_summary(self) -> Dict[str, float]:
        funnel = self.lidar_frontend.get_funnel_summary()
        denom = max(self._ticks_processed, 1)
        funnel["mean_accepted_detections"] = round(self._accepted_detections / denom, 3)
        return funnel

    def _extract_rgb(self, packet: SynchronizedSensorPacket) -> List[ModalityDetection3D]:
        if "rgb" not in self.enabled_modalities or not packet.has_rgb or packet.rgb is None:
            return []
        rgb = packet.rgb
        left_bbox: Optional[BBox2D]
        right_bbox: Optional[BBox2D]
        if self.use_synthetic_detections or rgb.left_img is None:
            left_bbox = rgb.synthetic_left_bbox
            right_bbox = rgb.synthetic_right_bbox
        else:
            left_bbox = self.rgb_detector.detect(rgb.left_img)
            right_bbox = self.rgb_detector.detect(rgb.right_img) if rgb.right_img is not None else None

        if left_bbox is None or left_bbox[4] < self.pre_conf_threshold:
            return []
        delta_ms = packet.sensor_deltas_ms.get("rgb") or 0.0
        return [
            self.rgb_lifter.to_modality_detection(
                timestamp=rgb.timestamp,
                left_bbox=left_bbox,
                right_bbox=right_bbox,
                sensor_delta_ms=delta_ms,
            )
        ]

    def _select_gated_by_modality(
        self, by_modality: Dict[str, List[ModalityDetection3D]]
    ) -> Dict[str, Optional[ModalityDetection3D]]:
        selected: Dict[str, Optional[ModalityDetection3D]] = {m: None for m in SPATIAL_MODALITIES}

        if not self.tracker.initialized:
            rgb_dets = [d for d in by_modality.get("rgb", []) if d.confidence >= self.pre_conf_threshold]
            lidar_dets = [d for d in by_modality.get("lidar_360", []) if d.confidence >= self.pre_conf_threshold]
            radar_dets = [d for d in by_modality.get("radar", []) if d.confidence >= self.pre_conf_threshold]

            if rgb_dets:
                rgb_best = rgb_dets[0]
                selected["rgb"] = rgb_best
                if lidar_dets:
                    nearest_l = min(
                        lidar_dets,
                        key=lambda d: float(np.linalg.norm(d.position_world - rgb_best.position_world)),
                    )
                    if float(np.linalg.norm(nearest_l.position_world - rgb_best.position_world)) <= self.init_agreement_gate_m:
                        selected["lidar_360"] = nearest_l
                if radar_dets:
                    ref = (selected["lidar_360"] or rgb_best).position_world
                    nearest_r = min(radar_dets, key=lambda d: float(np.linalg.norm(d.position_world - ref)))
                    if float(np.linalg.norm(nearest_r.position_world - ref)) <= self.init_agreement_gate_m:
                        selected["radar"] = nearest_r
                return selected

            if lidar_dets:
                moving_l = [d for d in lidar_dets if d.metadata.get("moving", False)]
                if moving_l:
                    selected["lidar_360"] = max(
                        moving_l, key=lambda d: (d.metadata.get("voxel_points", 0), d.confidence)
                    )
                    if radar_dets:
                        ref = selected["lidar_360"].position_world
                        nearest_r = min(radar_dets, key=lambda d: float(np.linalg.norm(d.position_world - ref)))
                        if float(np.linalg.norm(nearest_r.position_world - ref)) <= self.init_agreement_gate_m:
                            selected["radar"] = nearest_r
                    return selected

            if radar_dets:
                moving_r = [d for d in radar_dets if d.metadata.get("moving", False)]
                if moving_r:
                    selected["radar"] = max(
                        moving_r, key=lambda d: (d.metadata.get("n_pts", 0), d.confidence)
                    )
            return selected

        for mod in SPATIAL_MODALITIES:
            cands = [d for d in by_modality.get(mod, []) if d.confidence >= self.pre_conf_threshold]
            if not cands:
                continue
            gated = [
                (self.tracker.mahalanobis_distance_sq(d.position_world, d.covariance_3d), d)
                for d in cands
                if self.tracker.is_gated(d.position_world, d.covariance_3d)
            ]
            if gated:
                gated.sort(key=lambda item: item[0])
                selected[mod] = gated[0][1]
        return selected

    def _encode_inputs(
        self,
        selected: Dict[str, Optional[ModalityDetection3D]],
        ref_pos: np.ndarray,
        audio_det: Optional[ModalityDetection3D] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        vel = self.tracker.x[3:6] if self.tracker.initialized else np.zeros(3, dtype=np.float64)
        p_std = (
            np.sqrt(np.maximum(np.diag(self.tracker.P[0:3, 0:3]), 1e-6))
            if self.tracker.initialized
            else np.array([1.0, 1.0, 1.0], dtype=np.float64)
        )
        prior_feat = np.array(
            [
                vel[0] / 10.0,
                vel[1] / 10.0,
                vel[2] / 10.0,
                min(p_std[0], 5.0),
                min(p_std[1], 5.0),
                min(p_std[2], 5.0),
                min(self.tracker.missed_streak / 10.0, 2.0),
                self.tracker.last_confidence,
            ],
            dtype=np.float64,
        )

        mod_feats = np.zeros((NUM_MODALITIES, MODALITY_FEAT_DIM), dtype=np.float64)
        eff_mask = np.zeros(NUM_MODALITIES, dtype=np.uint8)

        for mod in SPATIAL_MODALITIES:
            det = selected.get(mod)
            if det is None:
                continue
            idx = MODALITY_INDEX[mod]
            eff_mask[idx] = 1
            delta_p = det.position_world - ref_pos
            stds = np.sqrt(np.maximum(np.diag(det.covariance_3d), 1e-6))
            maha_norm = (
                min(
                    float(
                        np.sqrt(
                            max(self.tracker.mahalanobis_distance_sq(det.position_world, det.covariance_3d), 0.0)
                        )
                    )
                    / 5.0,
                    2.0,
                )
                if self.tracker.initialized
                else 0.0
            )
            extra = np.zeros(3, dtype=np.float64)
            if mod == "rgb" and det.feature_vector is not None and len(det.feature_vector) >= 8:
                extra[0] = float(det.feature_vector[5])
                extra[1] = float(det.feature_vector[7])
                extra[2] = 1.0 if det.metadata.get("has_stereo", False) else 0.0
            elif mod == "lidar_360":
                extra[0] = min(float(det.metadata.get("voxel_points", 0)) / 16.0, 2.0)
                extra[1] = min(float(det.metadata.get("extent_norm", 0.5)), 2.0)
                extra[2] = 1.0 if det.metadata.get("moving", False) else 0.0
            elif mod == "radar":
                extra[0] = min(float(det.metadata.get("n_pts", 0)) / 12.0, 2.0)
                extra[1] = min(float(det.metadata.get("mean_abs_doppler", 0.0)) / 5.0, 2.0)
                extra[2] = 1.0 if det.metadata.get("moving", False) else 0.0

            mod_feats[idx] = np.array(
                [
                    delta_p[0],
                    delta_p[1],
                    delta_p[2],
                    stds[0],
                    stds[1],
                    stds[2],
                    maha_norm,
                    det.confidence,
                    det.sensor_delta_ms * 1e-3,
                    extra[0],
                    extra[1],
                    extra[2],
                ],
                dtype=np.float64,
            )

        if audio_det is not None and audio_det.feature_vector is not None:
            eff_mask[MODALITY_INDEX["audio"]] = 1
            vec = np.asarray(audio_det.feature_vector, dtype=np.float64).reshape(-1)
            mod_feats[MODALITY_INDEX["audio"], : min(len(vec), MODALITY_FEAT_DIM)] = vec[:MODALITY_FEAT_DIM]

        return prior_feat, mod_feats, eff_mask

    def step(self, packet: SynchronizedSensorPacket) -> Tuple[TrackState3D, TickDiagnostics]:
        t0 = time.perf_counter()

        t_rgb = time.perf_counter()
        rgb_dets = self._extract_rgb(packet)
        rgb_ms = (time.perf_counter() - t_rgb) * 1000.0

        t_lidar = time.perf_counter()
        lidar_dets: List[ModalityDetection3D] = []
        if "lidar_360" in self.enabled_modalities and packet.has_lidar and packet.lidar_360 is not None:
            lidar_dets = self.lidar_frontend.extract_detections(
                packet.lidar_360, sensor_delta_ms=packet.sensor_deltas_ms.get("lidar_360") or 0.0
            )
        lidar_ms = (time.perf_counter() - t_lidar) * 1000.0

        t_radar = time.perf_counter()
        radar_dets: List[ModalityDetection3D] = []
        if "radar" in self.enabled_modalities and packet.has_radar and packet.radar is not None:
            radar_dets = self.radar_frontend.extract_detections(
                packet.radar, sensor_delta_ms=packet.sensor_deltas_ms.get("radar") or 0.0
            )
        radar_ms = (time.perf_counter() - t_radar) * 1000.0

        t_audio = time.perf_counter()
        audio_det: Optional[ModalityDetection3D] = None
        if "audio" in self.enabled_modalities and packet.has_audio and packet.audio is not None:
            audio_det = self.audio_frontend.analyze_window(
                packet.audio, sensor_delta_ms=packet.sensor_deltas_ms.get("audio") or 0.0
            )
        audio_ms = (time.perf_counter() - t_audio) * 1000.0

        by_modality = {"rgb": rgb_dets, "lidar_360": lidar_dets, "radar": radar_dets}

        t_ukf_pred = time.perf_counter()
        if self.tracker.initialized:
            self.tracker.predict(packet.master_timestamp)
        ukf_ms = (time.perf_counter() - t_ukf_pred) * 1000.0

        t_attn = time.perf_counter()
        reinit_semantic = False
        selected = self._select_gated_by_modality(by_modality)
        if (
            self.tracker.initialized
            and not self._semantically_verified
            and rgb_dets
            and selected["rgb"] is None
        ):
            was_init = self.tracker.initialized
            self.tracker.initialized = False
            selected = self._select_gated_by_modality(by_modality)
            self.tracker.initialized = was_init
            if selected["rgb"] is not None:
                reinit_semantic = True

        active_dets = [d for d in selected.values() if d is not None]
        fused_modalities = [d.modality for d in active_dets]
        if audio_det is not None and active_dets:
            fused_modalities.append("audio")

        if self.tracker.initialized and not reinit_semantic:
            ref_pos = self.tracker.x[0:3].copy()
        elif active_dets:
            ref_pos = np.mean([d.position_world for d in active_dets], axis=0)
        else:
            ref_pos = np.zeros(3, dtype=np.float64)

        prior_feat, mod_feats, eff_mask = self._encode_inputs(selected, ref_pos, audio_det=audio_det)
        attn_out = self.net.forward(prior_feat, mod_feats, eff_mask)
        fused_conf = float(attn_out["confidence"])
        attn_ms = (time.perf_counter() - t_attn) * 1000.0

        t_ukf_upd = time.perf_counter()
        passed_threshold = len(active_dets) > 0 and fused_conf >= self.fusion_conf_threshold
        if passed_threshold:
            if selected["rgb"] is not None:
                self._semantically_verified = True
            z_fused = ref_pos + attn_out["delta_pos"]
            R_fused = attn_out["fused_cov"]
            if (not self.tracker.initialized) or reinit_semantic:
                init_vel = next((d.velocity_world for d in active_dets if d.velocity_world is not None), None)
                self.tracker.initialize(
                    xyz=z_fused,
                    timestamp=packet.master_timestamp,
                    confidence=fused_conf,
                    velocity=init_vel,
                    pos_cov=R_fused,
                )
                state_6d = self.tracker.get_state_6d()
                conf_out = self.tracker.last_confidence
            else:
                state_6d, conf_out = self.tracker.update(
                    measurement_xyz=z_fused,
                    measurement_cov=R_fused,
                    confidence=fused_conf,
                )
            detected = True
            note = "attn:" + "+".join(fused_modalities)
        else:
            if self.tracker.initialized:
                state_6d, conf_out = self.tracker.coast()
                if self.tracker.missed_streak >= self.max_coast_ticks:
                    self.tracker.reset()
                    self._semantically_verified = False
            else:
                state_6d = self.tracker.get_state_6d()
                conf_out = 0.0
            detected = False
            note = "suppressed_low_conf" if len(active_dets) > 0 else "coast"
        ukf_ms += (time.perf_counter() - t_ukf_upd) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        self._ticks_processed += 1
        if detected:
            self._accepted_detections += 1

        x, y, z, vx, vy, vz = [float(v) for v in state_6d]
        track_id = self.tracker.track_id if self.tracker.initialized else -1

        state = TrackState3D(
            t=packet.master_timestamp,
            id=track_id,
            x=x,
            y=y,
            z=z,
            vx=vx,
            vy=vy,
            vz=vz,
            conf=float(np.clip(conf_out, 0.0, 1.0)),
        )
        diag = TickDiagnostics(
            t=packet.master_timestamp,
            detected=detected,
            latency_ms=total_ms,
            active_mask=packet.mask_tuple,
            model_name=self.name,
            class_label=self.tracker.class_label,
            heading=state.heading,
            notes=note,
            stage_latencies_ms={
                "rgb": rgb_ms,
                "lidar": lidar_ms,
                "radar": radar_ms,
                "audio": audio_ms,
                "attention": attn_ms,
                "ukf": ukf_ms,
            },
            rgb_bbox=rgb_dets[0].metadata.get("left_bbox") if rgb_dets else None,
        )
        return state, diag
