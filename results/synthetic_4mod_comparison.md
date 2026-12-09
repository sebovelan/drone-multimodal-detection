# 4-Modality Comparison Benchmark (Synthetic 4-Modality Demo)

- **10 Hz Modality Availability**: RGB `100.0%` | LiDAR `95.0%` | Radar `97.5%` | Audio `97.5%`

| Model / Modality Combination | Prec% | Rec% | F1% | Full RMSE (m) | Active Median (m) | Z-MAE (m) | Mean Lat (ms) | 10Hz RT% | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 0: RGB-Only (KF) | 100.00 | 93.03 | 96.39 | 0.645 | 0.481 | 0.464 | 0.26 | 100.0 | 0.18 |
| Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.081 | 0.074 | 0.030 | 6.14 | 100.0 | 0.73 |
| Model 2: Radar-Only (UKF) | 100.00 | 91.54 | 95.58 | 0.239 | 0.188 | 0.101 | 5.30 | 100.0 | 0.20 |
| Model 3: Audio-Only (Presence) | 100.00 | 100.00 | 100.00 | N/A | N/A | N/A | 2.96 | 100.0 | 0.44 |
| Strategy A: RGB + LiDAR | 100.00 | 99.00 | 99.50 | 0.056 | 0.052 | 0.029 | 6.28 | 100.0 | 0.47 |
| Strategy A: RGB + Radar | 100.00 | 98.51 | 99.25 | 0.139 | 0.102 | 0.103 | 6.17 | 100.0 | 0.26 |
| Strategy A: RGB + LiDAR + Radar | 100.00 | 100.00 | 100.00 | 0.055 | 0.052 | 0.028 | 10.85 | 100.0 | 0.51 |
| Strategy A: All 4 (RGB+LiDAR+Radar+Audio) | 100.00 | 100.00 | 100.00 | 0.055 | 0.052 | 0.028 | 15.20 | 100.0 | 0.80 |
| Strategy B: RGB + LiDAR | 100.00 | 99.00 | 99.50 | 0.095 | 0.085 | 0.056 | 7.98 | 100.0 | 0.46 |
| Strategy B: RGB + Radar | 100.00 | 98.51 | 99.25 | 0.207 | 0.153 | 0.119 | 8.48 | 100.0 | 0.26 |
| Strategy B: RGB + LiDAR + Radar | 100.00 | 100.00 | 100.00 | 0.088 | 0.082 | 0.044 | 12.48 | 100.0 | 0.52 |
| Strategy B: All 4 (RGB+LiDAR+Radar+Audio) | 100.00 | 100.00 | 100.00 | 0.088 | 0.081 | 0.046 | 17.39 | 100.0 | 0.78 |
