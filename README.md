# AAU Master's Project — Unified Multimodal Real-Time Drone Detection & Tracking (MMAUD)

Unified monorepo combining a clean single-modality stereo RGB baseline (`Model 0`), a unimodal 360° LiDAR baseline (`Model 1`), **Strategy A** (Confidence-Weighted Bayesian Late Fusion + 9-DOF Singer 3D UKF), and **Strategy B** (Cross-Modal Attention Feature-Level Fusion + 9-DOF UKF) on a strict **10 Hz master-clock streaming architecture** evaluated against **5 Hz Leica MS60 ground truth** for the [NTU-ARIS MMAUD dataset](https://github.com/ntu-aris/MMAUD).

## Architecture & Traceability

- **Project Requirements:** [docs/requirements.md](docs/requirements.md) (`FR-01`–`FR-15`, `NFR-01`–`NFR-08`)
- **Verification Matrix:** [docs/verification_matrix.md](docs/verification_matrix.md) (100% of M1–M4 requirements mapped to `unittest` cases)
- **Shared Contracts:**
  - 10 Hz `SynchronizedSensorPacket` ([src/schemas/sensor_packet.py](src/schemas/sensor_packet.py)): strict binary `availability_mask` (`[rgb, lidar_360, radar]`), zero stale payload leakage, `sequence_id`, and `sensor_deltas_ms`.
  - Canonical 3D Track State (`TrackState3D`): `(t, id, x, y, z, vx, vy, vz, conf)`.
  - Standardized Detection Output (`DetectionOutput3D`): `(t, present, conf, x, y, z)`.
- **Pluggable Streaming Transport** ([src/data/streaming.py](src/data/streaming.py)): Zero-dependency `InMemoryQueueTransport` by default (`block` lossless / `drop-oldest` backpressure), plus optional lazy-imported `ZmqTransport` (`pyzmq`) and `RedisStreamsTransport` (`redis`).

---

## Reproducible Commands

### 1. Run Full `unittest` Suite (All M1–M4 Verification Checks)
```bash
python -m unittest discover -s tests -v
```

### 2. Run 4-Way Side-by-Side Comparison (`--synthetic-demo --via-transport`)
Compares `Model 0 (RGB-Only KF)`, `Model 1 (LiDAR-Only UKF)`, `Strategy A (Bayesian Late Fusion)`, and `Strategy B (Cross-Modal Attention)` on the exact same 10 Hz packet stream and 5 Hz Leica ground truth:
```bash
python -m src.evaluate --synthetic-demo --via-transport --model compare --output-dir results/compare_4way
```

### 3. Run Single Model Evaluation (e.g., Model 0 RGB Baseline)
```bash
python -m src.evaluate --synthetic-demo --via-transport --model model0_rgb --output-dir results/model0_rgb
```

### 4. Retrain Strategy B Cross-Modal Attention Checkpoint (Deterministic, Disjoint Seeds)
```bash
python -m src.models.train_feature_fusion --output models/strategy_b_attention.npz --epochs 25 --seed 123
```

### 5. Run Full M4 Automated Ablation, Sensor-Dropout & Cost-Effectiveness Suite
Runs all 4 models × 10 scenarios (`baseline_full`, sensor removals, 30%/50% LiDAR & RGB dropout, 1.5 s burst blackouts, and elevated clutter) and exports `results/ablation_summary.csv`, `results/ablation_summary.json`, `results/ablation_summary.md`, `results/ablation_rmse_vs_dropout.png`, and `results/cost_effectiveness_tradeoff.png`:
```bash
python -m src.evaluation.ablation_runner --synthetic-demo --via-transport --config configs/ablation_matrix.yaml --output-dir results
```

### 6. Real MMAUD Sequence Calibration Checklist (Mavic3)
To run validated 3D multimodal tracking on a real MMAUD V1 `Mavic3` sequence (once downloaded via `python -m src.tools.download_dataset` with `models/drone_yolov8n.pt` in place):

1. **Populate `configs/correspondences.csv`** from the template (at least 8 non-coplanar `train` and 4 `holdout` 3D LiDAR-to-2D left-RGB point pairs with columns `split,x,y,z,u,v`):
   ```bash
   cp configs/correspondences_template.csv configs/correspondences.csv
   ```
2. **Fit and verify LiDAR-to-Left-Camera SE(3) extrinsics** against the Kalibr `omni+radtan` camera YAML:
   ```bash
   python -m src.tools.fit_extrinsics \
     --correspondences configs/correspondences.csv \
     --camera-yaml data/raw/MMAUD/calibration/fisheye/left/we_want_rgb-camchain.yaml \
     --output configs/extrinsics_mavic3.json
   ```
3. **Run the 4-way benchmark** on the calibrated real Mavic3 sequence (with LiDAR Candidate Funnel telemetry and 5 Hz Leica MS60 ground-truth evaluation):
   ```bash
   python -m src.evaluate \
     --sequence-dir data/raw/MMAUD/V1/filesystem_format/Mavic3 \
     --extrinsics-json configs/extrinsics_mavic3.json \
     --yolo-weights models/drone_yolov8n.pt \
     --model compare \
     --via-transport \
     --output-dir results/mmaud_mavic3
   ```
