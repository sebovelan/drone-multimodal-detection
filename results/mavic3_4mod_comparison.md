# 4-Modality Comparison Benchmark (Real MMAUD Mavic3 — First 30 s, 10 Hz)

- **10 Hz Modality Availability**: RGB `100.0%` | LiDAR `100.0%` | Radar `100.0%` | Audio `0.0%`

| Model / Modality Combination | Prec% | Rec% | F1% | Full RMSE (m) | Active Median (m) | Z-MAE (m) | Mean Lat (ms) | 10Hz RT% | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 0: RGB-Only (KF) | 93.42 | 48.80 | 64.11 | 8.854 | 1.042 | 1.874 | 65.94 | 99.7 | 78.11 |
| Model 1: LiDAR-Only (UKF) | 6.96 | 4.12 | 5.18 | 11.790 | 10.748 | 0.847 | 45.56 | 99.3 | 3.62 |
| Model 2: Radar-Only (UKF) | 0.00 | 0.00 | 0.00 | 9.371 | 5.721 | 3.928 | 5.27 | 99.7 | 0.62 |
| Model 3: Audio-Only (Presence) | N/A | N/A | N/A | N/A | N/A | N/A | 0.00 | 100.0 | 0.14 |
| Strategy A: RGB + LiDAR | 78.17 | 59.69 | 67.69 | 4.442 | 1.220 | 0.931 | 94.54 | 93.4 | 5.13 |
| Strategy A: RGB + Radar | 94.74 | 49.15 | 64.72 | 8.848 | 1.010 | 1.882 | 57.66 | 99.7 | 3.78 |
| Strategy A: RGB + LiDAR + Radar | 78.17 | 59.69 | 67.69 | 4.442 | 1.220 | 0.931 | 111.65 | 49.8 | 5.06 |
| Strategy A: All 4 (RGB+LiDAR+Radar+Audio) | 78.17 | 59.69 | 67.69 | 4.442 | 1.220 | 0.931 | 112.25 | 49.8 | 5.06 |
| Strategy B: RGB + LiDAR | 89.80 | 46.15 | 60.97 | 18.262 | 1.384 | 1.948 | 95.11 | 93.7 | 5.06 |
| Strategy B: RGB + Radar | 95.68 | 45.08 | 61.29 | 8.924 | 1.041 | 1.968 | 61.62 | 99.7 | 3.77 |
| Strategy B: RGB + LiDAR + Radar | 89.80 | 46.15 | 60.97 | 18.262 | 1.384 | 1.948 | 113.78 | 38.9 | 5.27 |
| Strategy B: All 4 (RGB+LiDAR+Radar+Audio) | 89.80 | 46.15 | 60.97 | 18.262 | 1.384 | 1.948 | 113.03 | 44.2 | 5.06 |

> **Note on Audio Availability (`V1/filesystem_format/Mavic3`):** Per MMAUD's official `ASSET_LAYOUT.md`, `V1/filesystem_format/Mavic3` contains `image`, `lidar_360`, `livox_avia`, `radar_enhance_pcl`, and `ground_truth`, while 4-channel `.wav` microphone recordings reside under `V2_V3/audio/<seq>/1..4.wav`. Consequently, `availability_mask[3]` is strictly `0` on native V1 Mavic3 (confirming zero-leakage invariance in the `All 4` runs), while full 4-channel acoustic presence + GCC-PHAT DoA fusion is verified on `--synthetic-demo` and unit tests.
