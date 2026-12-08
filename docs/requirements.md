# Project Requirements — Multimodal Real-Time Drone Detection & Tracking (MMAUD)

Official Functional and Non-Functional Requirements for the AAU Master's project (`./mmaud-unified`). All modules and `unittest` cases across Milestones M1–M4 trace directly to these Requirement IDs (see [verification_matrix.md](verification_matrix.md)).

---

## Functional Requirements (MoSCoW)

| ID | Priority | Requirement | Target Milestone |
|---|---|---|---|
| **FR-01** | Must | Load and process selected sequences from the MMAUD dataset (plus `--synthetic-demo`). | M1 |
| **FR-02** | Must | Identify the modality, timestamp, and sequence ID associated with each sensor observation. | M1 / M2 |
| **FR-03** | Must | Support preprocessing of the selected sensor modalities (e.g., RGB undistortion, LiDAR voxel/ground filtering). | M1 / M2 |
| **FR-04** | Must | Synchronize observations from different modalities using their timestamps onto a common master clock (10 Hz). | M1 |
| **FR-05** | Must | Handle missing or incomplete sensor observations during data processing via an explicit availability mask. | M1 / M2 |
| **FR-06** | Must | Support independent processing of individual sensor modalities to establish unimodal baselines (RGB-only, LiDAR-only). | M1 / M2 |
| **FR-07** | Must | Implement at least two distinct multimodal sensor fusion strategies (Strategy A: Late/Decision-Level Bayesian Fusion; Strategy B: Feature-Level Attention Fusion) for comparative evaluation. | M2 / M3 |
| **FR-08** | Must | Generate standardized drone detection outputs `(t, present, conf, x, y, z)` based on the selected sensor modalities. | M2 |
| **FR-09** | Must | Support temporal 3D tracking of detected UAVs and produce estimated trajectories `(t, id, x, y, z, vx, vy, vz, conf)`. | M1 / M2 |
| **FR-10** | Must | Compare estimated trajectories and detection outputs against 5 Hz Leica MS60 ground-truth data. | M1 |
| **FR-11** | Must | Store detection results, estimated trajectories (CSV), evaluation metrics (JSON), and trajectory plots. | M1 / M2 |
| **FR-12** | Must | Transform observations from heterogeneous sensors into a common 3D world/ground-truth coordinate frame using extrinsic calibration matrices. | M1 / M2 |
| **FR-13** | Must | Support automated ablation and sensor-dropout experiments (disabling or degrading one or more modalities) to evaluate robustness. | M4 |
| **FR-14** | Could | Provide 3D trajectory visualizations comparing unimodal, fused, and ground-truth tracks. | M2 / M4 |
| **FR-15** | Won't | Physical UAV interdiction, jamming, or autonomous response actuation is explicitly out of scope. | Out of Scope |

---

## Non-Functional Requirements (MoSCoW)

| ID | Priority | Requirement | Target Milestone |
|---|---|---|---|
| **NFR-01** | Must | Ensure experiments are reproducible via documented configs, parameters, seeds, and dataset selections. | M1–M4 |
| **NFR-02** | Must | Maintain temporal consistency (strictly monotonic timestamps, no future-frame leakage) when aligning modalities. | M1 / M2 |
| **NFR-03** | Must | Follow a modular architecture allowing individual detectors, fusion modules, or trackers to be swapped/extended via config. | M1 / M2 |
| **NFR-04** | Must | Record per-stage latency, end-to-end latency (ms), and throughput (FPS / 10 Hz RT compliance). | M1 / M2 |
| **NFR-05** | Should | Support processing larger dataset sequences in a streaming fashion without modifying core architecture or exhausting RAM. | M1 / M2 |
| **NFR-06** | Must | Support decoupled, streaming-compatible execution via a pluggable transport interface (in-memory queue default; optional ZeroMQ/Redis Streams). | M1 |
| **NFR-07** | Must | Degrade gracefully without crashing when a sensor stream drops out, emits empty frames, or has timestamp jitter. | M1–M4 |
| **NFR-08** | Should | Log computational resource usage (CPU/RAM) per sensor configuration to support deployment cost-effectiveness analysis. | M2 / M4 |
