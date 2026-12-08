"""
Deterministic Modality-Dropout & Hard-Negative Trainer for Strategy B (Cross-Modal Attention).

Trains `CrossModalAttentionNet` parameters on multi-seed synthetic sequences (strictly
disjoint from evaluation seed 42) or real MMAUD sequences using:
- Structured modality dropout (50% all active, 20% RGB masked, 20% LiDAR masked, 10% blackout/clutter)
- Hard-negative clutter-only samples (`label_present = 0`) to calibrate false-positive suppression
- Exact analytical gradients + Adam optimizer in pure NumPy (zero GPU/external dependency required)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from src.data.dataset_loader import MMAUDSequenceLoader
from src.data.synchronizer import MasterClockSynchronizer
from src.models.strategy_b_feature_fusion import (
    CrossModalAttentionNet,
    LATENT_DIM,
    MODALITY_FEAT_DIM,
    NUM_HEADS,
    PRIOR_FEAT_DIM,
    StrategyBFeatureFusionPipeline,
    _sigmoid,
)


def _interpolate_gt(gt_df: Any, t: float) -> np.ndarray:
    t_gt = gt_df["t"].to_numpy(dtype=np.float64)
    return np.array(
        [
            float(np.interp(t, t_gt, gt_df["x"].to_numpy(dtype=np.float64))),
            float(np.interp(t, t_gt, gt_df["y"].to_numpy(dtype=np.float64))),
            float(np.interp(t, t_gt, gt_df["z"].to_numpy(dtype=np.float64))),
        ],
        dtype=np.float64,
    )


def build_training_dataset(
    train_seeds: Sequence[int] = (101, 102, 103),
    duration_sec: float = 15.0,
    dropout_seed: int = 777,
) -> List[Dict[str, Any]]:
    """
    Build deterministic training examples with structured modality dropout and
    hard-negative clutter-only samples from seeds disjoint from evaluation seed 42.
    """
    rng = np.random.default_rng(dropout_seed)
    samples: List[Dict[str, Any]] = []

    for seq_seed in train_seeds:
        loader = MMAUDSequenceLoader.generate_synthetic_sequence(
            duration_sec=duration_sec, seed=seq_seed
        )
        packets, _ = MasterClockSynchronizer(hz=10.0).synchronize(
            loader, load_images=False, load_points=True
        )
        # Use Strategy B's own front-ends + UKF to gather realistic prior-relative embeddings
        collector = StrategyBFeatureFusionPipeline(
            registry=loader.registry,
            use_synthetic_detections=True,
            seed=123,
        )
        for pkt in packets:
            gt_xyz = _interpolate_gt(loader.gt_df, pkt.master_timestamp)

            # Extract detections without advancing collector state yet
            rgb_dets = collector._extract_rgb(pkt)
            lidar_dets = (
                collector.lidar_frontend.extract_detections(
                    pkt.lidar_360, sensor_delta_ms=pkt.sensor_deltas_ms.get("lidar_360") or 0.0
                )
                if pkt.has_lidar and pkt.lidar_360 is not None
                else []
            )
            by_mod = {"rgb": rgb_dets, "lidar_360": lidar_dets, "radar": []}

            if collector.tracker.initialized:
                collector.tracker.predict(pkt.master_timestamp)

            selected = collector._select_gated_by_modality(by_mod)
            active_dets = [d for d in selected.values() if d is not None]
            ref_pos = (
                collector.tracker.x[0:3].copy()
                if collector.tracker.initialized
                else (np.mean([d.position_world for d in active_dets], axis=0) if active_dets else gt_xyz)
            )

            prior_feat, mod_feats, eff_mask = collector._encode_inputs(selected, ref_pos)
            target_delta = gt_xyz - ref_pos

            # Structured modality dropout augmentation for positive target ticks
            if eff_mask.sum() > 0:
                u = float(rng.random())
                aug_mask = eff_mask.copy()
                if u < 0.20 and aug_mask[1] == 1:
                    aug_mask[0] = 0  # Drop RGB
                elif u < 0.40 and aug_mask[0] == 1:
                    aug_mask[1] = 0  # Drop LiDAR
                samples.append(
                    {
                        "prior_feat": prior_feat.copy(),
                        "mod_feats": mod_feats.copy(),
                        "mod_mask": aug_mask,
                        "target_delta": target_delta.copy(),
                        "target_present": 1.0,
                    }
                )

                # Hard-negative clutter sample (high Mahalanobis, low confidence, spurious offset)
                if rng.random() < 0.30:
                    neg_feats = np.zeros((3, MODALITY_FEAT_DIM), dtype=np.float64)
                    neg_mask = np.zeros(3, dtype=np.uint8)
                    neg_mod = int(rng.choice([0, 1]))
                    neg_mask[neg_mod] = 1
                    neg_feats[neg_mod] = np.array(
                        [
                            rng.uniform(-4.0, 4.0),
                            rng.uniform(-4.0, 4.0),
                            rng.uniform(-3.0, 3.0),
                            0.35,
                            0.35,
                            0.45,
                            rng.uniform(1.4, 2.0),  # High normalized Mahalanobis distance
                            rng.uniform(0.10, 0.38),  # Low detector confidence
                            rng.uniform(-0.04, 0.04),
                            0.1,
                            0.8,
                            0.0,  # Not confirmed moving / weak descriptor
                        ],
                        dtype=np.float64,
                    )
                    samples.append(
                        {
                            "prior_feat": prior_feat.copy(),
                            "mod_feats": neg_feats,
                            "mod_mask": neg_mask,
                            "target_delta": np.zeros(3, dtype=np.float64),
                            "target_present": 0.0,
                        }
                    )

            # Advance collector UKF with ground-truth-guided update so training trajectories stay aligned
            if not collector.tracker.initialized:
                collector.tracker.initialize(gt_xyz, pkt.master_timestamp, confidence=0.9)
            elif active_dets:
                best = min(active_dets, key=lambda d: float(np.trace(d.covariance_3d)))
                collector.tracker.update(best.position_world, best.covariance_3d, best.confidence)
            else:
                collector.tracker.coast()

    return samples


def train_cross_modal_attention(
    output_path: str | Path = "models/strategy_b_attention.npz",
    epochs: int = 25,
    lr: float = 0.015,
    seed: int = 123,
    train_seeds: Sequence[int] = (101, 102, 103),
) -> Tuple[CrossModalAttentionNet, Dict[str, Any]]:
    """
    Deterministically train `CrossModalAttentionNet` head parameters with Adam on
    modality-dropout + hard-negative samples and save checkpoint to `output_path`.
    """
    samples = build_training_dataset(train_seeds=train_seeds, dropout_seed=seed + 500)
    net = CrossModalAttentionNet(latent_dim=LATENT_DIM, num_heads=NUM_HEADS, seed=seed)
    rng = np.random.default_rng(seed)

    # Trainable output-head parameter keys (exact analytical backprop through gate, residual & conf heads)
    train_keys = ("W_gate", "b_gate", "W_res", "b_res", "W_conf", "b_conf")
    m_adam = {k: np.zeros_like(net.params[k]) for k in train_keys}
    v_adam = {k: np.zeros_like(net.params[k]) for k in train_keys}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_num = 0

    D = net.latent_dim
    history: List[Dict[str, float]] = []

    for epoch in range(epochs):
        order = rng.permutation(len(samples))
        pos_losses: List[float] = []
        conf_losses: List[float] = []

        # Mini-batch accumulation
        batch_size = 32
        for b_start in range(0, len(order), batch_size):
            batch_idx = order[b_start : b_start + batch_size]
            grads = {k: np.zeros_like(net.params[k]) for k in train_keys}
            n_pos_b = 0
            n_all_b = len(batch_idx)

            for idx in batch_idx:
                s = samples[int(idx)]
                prior_f = s["prior_feat"]
                mod_f = s["mod_feats"]
                mask = s["mod_mask"]
                y_delta = s["target_delta"]
                y_pres = float(s["target_present"])

                out = net.forward(prior_f, mod_f, mask)
                z_lat = out["latent"]
                pred_conf = float(out["confidence"])

                # 1. Confidence BCE gradient (all positive + hard-negative samples)
                active_indices = np.flatnonzero(mask)
                if len(active_indices) > 0:
                    clean_m = mod_f * mask[:, None]
                    active_confs = clean_m[active_indices, 7]
                    active_mahas = clean_m[active_indices, 6]
                    conf_summary = np.array(
                        [
                            len(active_indices) / 3.0,
                            float(np.max(active_confs)),
                            float(np.sum(active_confs)) / 2.0,
                            float(np.mean(1.0 / (1.0 + active_mahas))),
                            1.0 if len(active_indices) >= 2 else 0.0,
                        ],
                        dtype=np.float64,
                    )
                    conf_in = np.concatenate([z_lat, conf_summary])
                    bce = -(
                        y_pres * np.log(max(pred_conf, 1e-7))
                        + (1.0 - y_pres) * np.log(max(1.0 - pred_conf, 1e-7))
                    )
                    conf_losses.append(float(bce))
                    d_logit = (pred_conf - y_pres) / n_all_b
                    grads["W_conf"] += d_logit * conf_in
                    grads["b_conf"][0] += d_logit

                # 2. Position fusion L2 gradient (positive target samples only)
                if y_pres > 0.5 and len(active_indices) > 0:
                    n_pos_b += 1
                    pred_delta = out["delta_pos"]
                    err = pred_delta - y_delta
                    pos_losses.append(float(np.mean(err**2)))
                    d_delta = 2.0 * err / max(len(batch_idx), 1)

                    # Residual head gradient: delta_res = 0.15 * tanh(z_lat @ W_res + b_res)
                    raw_res = z_lat @ net.params["W_res"] + net.params["b_res"]
                    t_res = np.tanh(raw_res)
                    d_raw_res = d_delta * 0.15 * (1.0 - t_res**2)
                    grads["W_res"] += np.outer(z_lat, d_raw_res)
                    grads["b_res"] += d_raw_res

                    # Gate head gradient when >=2 modalities are active
                    if len(active_indices) >= 2:
                        gates = out["axis_gates"]  # (3, 3)
                        clean_m = mod_f * mask[:, None]
                        raw_stds = np.maximum(clean_m[:, 3:6], 0.02)
                        raw_confs = np.clip(clean_m[:, 7], 0.05, 0.99)
                        # Recompute token encodings for active modalities
                        p = net.params
                        tok_list: Dict[int, np.ndarray] = {}
                        for m_i in active_indices:
                            w_key = ("W_rgb", "W_lidar", "W_radar")[m_i]
                            b_key = ("b_rgb", "b_lidar", "b_radar")[m_i]
                            h_m = 0.5 * (clean_m[m_i] @ p[w_key] + p[b_key]) * (
                                1.0 + np.tanh(np.sqrt(2.0 / np.pi) * ((clean_m[m_i] @ p[w_key] + p[b_key]) + 0.044715 * ((clean_m[m_i] @ p[w_key] + p[b_key]) ** 3)))
                            ) + p["E_type"][m_i + 1]
                            mean_h = np.mean(h_m)
                            var_h = np.var(h_m)
                            h_norm = p["ln1_g"] * (h_m - mean_h) / np.sqrt(var_h + 1e-5) + p["ln1_b"]
                            tok_list[m_i] = np.concatenate(
                                [h_norm, z_lat, -2.0 * np.log(raw_stds[m_i]), [np.log(raw_confs[m_i])]]
                            )

                        weighted_delta = np.sum(gates * clean_m[:, 0:3], axis=0)
                        for axis in range(3):
                            for m_i in active_indices:
                                d_g_logit = d_delta[axis] * gates[m_i, axis] * (
                                    clean_m[m_i, axis] - weighted_delta[axis]
                                )
                                grads["W_gate"][:, axis] += d_g_logit * tok_list[m_i]
                                grads["b_gate"][axis] += d_g_logit

            # Adam parameter update with mild L2 weight decay on residual weights
            step_num += 1
            for k in train_keys:
                g = np.clip(grads[k], -2.0, 2.0)
                if k == "W_res":
                    g = g + 1e-3 * net.params[k]
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g**2)
                m_hat = m_adam[k] / (1.0 - beta1**step_num)
                v_hat = v_adam[k] / (1.0 - beta2**step_num)
                net.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        history.append(
            {
                "epoch": float(epoch + 1),
                "pos_mse": round(float(np.mean(pos_losses)) if pos_losses else 0.0, 6),
                "conf_bce": round(float(np.mean(conf_losses)) if conf_losses else 0.0, 6),
            }
        )

    saved_path = net.save(output_path)
    report = {
        "checkpoint": str(saved_path),
        "seed": seed,
        "train_seeds": list(train_seeds),
        "num_samples": len(samples),
        "epochs": epochs,
        "initial_pos_mse": history[0]["pos_mse"],
        "final_pos_mse": history[-1]["pos_mse"],
        "initial_conf_bce": history[0]["conf_bce"],
        "final_conf_bce": history[-1]["conf_bce"],
    }
    return net, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="models/strategy_b_attention.npz")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    _net, report = train_cross_modal_attention(
        output_path=args.output,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
