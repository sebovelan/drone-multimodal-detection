# M4 Automated Ablation & Sensor-Dropout Summary

| Scenario | Model | Prec% | Rec% | F1% | 3D RMSE (m) | Z-MAE (m) | RMS Jerk (m/s³) | Mean Lat (ms) | P95 Lat (ms) | 10Hz RT% | CPU (ms) | Peak RAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_full` | Model 0: RGB-Only (KF) | 100.00 | 93.03 | 96.39 | 0.6450 | 0.4640 | 143.09 | 0.311 | 0.427 | 100.0 | 78.1 | 0.18 |
| `baseline_full` | Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.0809 | 0.0300 | 35.49 | 2.529 | 3.217 | 100.0 | 515.6 | 0.33 |
| `baseline_full` | Strategy A: Bayesian Late Fusion | 100.00 | 99.00 | 99.50 | 0.0555 | 0.0289 | 24.94 | 3.158 | 3.881 | 100.0 | 640.6 | 0.25 |
| `baseline_full` | Strategy B: Cross-Modal Attention | 100.00 | 99.00 | 99.50 | 0.0930 | 0.0391 | 25.76 | 5.269 | 9.050 | 100.0 | 1062.5 | 0.25 |
| `rgb_only_no_lidar` | Model 0: RGB-Only (KF) | 100.00 | 93.03 | 96.39 | 0.6450 | 0.4640 | 143.09 | 0.598 | 0.902 | 100.0 | 140.6 | 0.15 |
| `rgb_only_no_lidar` | Model 1: LiDAR-Only (UKF) | 0.00 | 0.00 | 0.00 | 16.2209 | 15.7058 | 0.00 | 0.007 | 0.008 | 100.0 | 31.2 | 0.13 |
| `rgb_only_no_lidar` | Strategy A: Bayesian Late Fusion | 100.00 | 93.03 | 96.39 | 0.8069 | 0.6420 | 134.71 | 2.681 | 3.167 | 100.0 | 562.5 | 0.21 |
| `rgb_only_no_lidar` | Strategy B: Cross-Modal Attention | 100.00 | 93.03 | 96.39 | 0.8366 | 0.6667 | 130.81 | 4.741 | 5.448 | 100.0 | 1000.0 | 0.20 |
| `lidar_only_no_rgb` | Model 0: RGB-Only (KF) | 0.00 | 0.00 | 0.00 | 16.2209 | 15.7058 | 0.00 | 0.006 | 0.007 | 100.0 | 15.6 | 0.14 |
| `lidar_only_no_rgb` | Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.0809 | 0.0300 | 35.49 | 5.018 | 6.713 | 100.0 | 1031.2 | 0.25 |
| `lidar_only_no_rgb` | Strategy A: Bayesian Late Fusion | 100.00 | 94.53 | 97.19 | 0.0810 | 0.0300 | 35.26 | 5.425 | 7.744 | 100.0 | 1093.8 | 0.25 |
| `lidar_only_no_rgb` | Strategy B: Cross-Modal Attention | 100.00 | 94.53 | 97.19 | 0.0825 | 0.0333 | 31.71 | 8.012 | 11.345 | 100.0 | 1453.1 | 0.25 |
| `lidar_dropout_30` | Model 0: RGB-Only (KF) | 100.00 | 93.03 | 96.39 | 0.6450 | 0.4640 | 143.09 | 0.602 | 0.874 | 100.0 | 125.0 | 0.15 |
| `lidar_dropout_30` | Model 1: LiDAR-Only (UKF) | 100.00 | 69.15 | 81.76 | 0.1047 | 0.0405 | 40.41 | 4.201 | 7.901 | 100.0 | 812.5 | 0.24 |
| `lidar_dropout_30` | Strategy A: Bayesian Late Fusion | 100.00 | 96.02 | 97.97 | 0.0659 | 0.0386 | 27.03 | 5.603 | 9.484 | 100.0 | 1046.9 | 0.25 |
| `lidar_dropout_30` | Strategy B: Cross-Modal Attention | 100.00 | 96.02 | 97.97 | 0.1272 | 0.0521 | 31.10 | 8.417 | 12.927 | 100.0 | 1593.8 | 0.25 |
| `lidar_dropout_50` | Model 0: RGB-Only (KF) | 100.00 | 93.03 | 96.39 | 0.6450 | 0.4640 | 143.09 | 0.941 | 2.270 | 100.0 | 203.1 | 0.15 |
| `lidar_dropout_50` | Model 1: LiDAR-Only (UKF) | 100.00 | 44.78 | 61.86 | 1.2051 | 0.1763 | 263.50 | 3.413 | 8.360 | 100.0 | 656.2 | 0.24 |
| `lidar_dropout_50` | Strategy A: Bayesian Late Fusion | 100.00 | 96.52 | 98.23 | 0.1042 | 0.0616 | 40.16 | 5.075 | 9.167 | 100.0 | 1015.6 | 0.24 |
| `lidar_dropout_50` | Strategy B: Cross-Modal Attention | 100.00 | 96.52 | 98.23 | 0.1758 | 0.0825 | 39.67 | 7.828 | 12.156 | 100.0 | 1578.1 | 0.24 |
| `rgb_dropout_30` | Model 0: RGB-Only (KF) | 99.25 | 66.00 | 79.28 | 0.7274 | 0.4964 | 157.58 | 0.593 | 1.452 | 100.0 | 156.2 | 0.15 |
| `rgb_dropout_30` | Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.0809 | 0.0300 | 35.49 | 5.994 | 10.763 | 100.0 | 1218.8 | 0.24 |
| `rgb_dropout_30` | Strategy A: Bayesian Late Fusion | 100.00 | 98.01 | 98.99 | 0.0615 | 0.0292 | 27.46 | 6.800 | 10.747 | 100.0 | 1406.2 | 0.25 |
| `rgb_dropout_30` | Strategy B: Cross-Modal Attention | 100.00 | 98.01 | 98.99 | 0.0891 | 0.0382 | 27.44 | 9.655 | 15.917 | 100.0 | 1984.4 | 0.25 |
| `rgb_dropout_50` | Model 0: RGB-Only (KF) | 100.00 | 48.26 | 65.10 | 0.7575 | 0.4584 | 145.65 | 0.387 | 0.910 | 100.0 | 109.4 | 0.15 |
| `rgb_dropout_50` | Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.0809 | 0.0300 | 35.49 | 5.847 | 9.411 | 100.0 | 1187.5 | 0.25 |
| `rgb_dropout_50` | Strategy A: Bayesian Late Fusion | 100.00 | 97.51 | 98.74 | 0.0665 | 0.0300 | 29.90 | 7.138 | 12.703 | 100.0 | 1437.5 | 0.25 |
| `rgb_dropout_50` | Strategy B: Cross-Modal Attention | 100.00 | 97.51 | 98.74 | 0.0850 | 0.0328 | 27.13 | 10.198 | 18.093 | 100.0 | 1968.8 | 0.25 |
| `burst_blackout_lidar_1_5s` | Model 0: RGB-Only (KF) | 100.00 | 93.03 | 96.39 | 0.6450 | 0.4640 | 143.09 | 0.751 | 1.265 | 100.0 | 187.5 | 0.15 |
| `burst_blackout_lidar_1_5s` | Model 1: LiDAR-Only (UKF) | 100.00 | 87.56 | 93.37 | 0.1071 | 0.0447 | 37.32 | 5.614 | 10.463 | 100.0 | 1109.4 | 0.24 |
| `burst_blackout_lidar_1_5s` | Strategy A: Bayesian Late Fusion | 100.00 | 97.51 | 98.74 | 0.1845 | 0.0655 | 38.02 | 6.187 | 7.929 | 100.0 | 1156.2 | 0.25 |
| `burst_blackout_lidar_1_5s` | Strategy B: Cross-Modal Attention | 100.00 | 97.51 | 98.74 | 0.2082 | 0.0772 | 35.70 | 8.739 | 10.672 | 100.0 | 1609.4 | 0.25 |
| `burst_blackout_rgb_1_5s` | Model 0: RGB-Only (KF) | 100.00 | 87.06 | 93.09 | 0.8469 | 0.4884 | 164.40 | 0.561 | 0.805 | 100.0 | 140.6 | 0.15 |
| `burst_blackout_rgb_1_5s` | Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.0809 | 0.0300 | 35.49 | 4.985 | 6.350 | 100.0 | 937.5 | 0.24 |
| `burst_blackout_rgb_1_5s` | Strategy A: Bayesian Late Fusion | 100.00 | 98.51 | 99.25 | 0.0571 | 0.0291 | 24.89 | 6.607 | 9.106 | 100.0 | 1234.4 | 0.25 |
| `burst_blackout_rgb_1_5s` | Strategy B: Cross-Modal Attention | 100.00 | 98.51 | 99.25 | 0.0935 | 0.0386 | 25.35 | 9.431 | 12.951 | 100.0 | 1765.6 | 0.25 |
| `elevated_clutter` | Model 0: RGB-Only (KF) | 100.00 | 95.52 | 97.71 | 0.6567 | 0.4725 | 150.88 | 0.624 | 0.948 | 100.0 | 140.6 | 0.17 |
| `elevated_clutter` | Model 1: LiDAR-Only (UKF) | 100.00 | 94.53 | 97.19 | 0.0809 | 0.0300 | 35.49 | 10.704 | 14.930 | 100.0 | 1953.1 | 0.39 |
| `elevated_clutter` | Strategy A: Bayesian Late Fusion | 100.00 | 99.00 | 99.50 | 0.0555 | 0.0289 | 24.94 | 12.080 | 16.333 | 100.0 | 2062.5 | 0.41 |
| `elevated_clutter` | Strategy B: Cross-Modal Attention | 100.00 | 99.00 | 99.50 | 0.0930 | 0.0391 | 25.76 | 14.041 | 17.509 | 100.0 | 2640.6 | 0.40 |
