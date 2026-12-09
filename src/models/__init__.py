"""Unified 4-modality model zoo (RGB, LiDAR, Radar, Audio baselines + Strategy A & Strategy B)."""

from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.models.model1_lidar_baseline import Model1LiDARBaselinePipeline
from src.models.model2_radar_baseline import Model2RadarBaselinePipeline
from src.models.model3_audio_baseline import Model3AudioBaselinePipeline
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline, bayesian_information_fuse
from src.models.strategy_b_feature_fusion import (
    CrossModalAttentionNet,
    StrategyBFeatureFusionPipeline,
)

__all__ = [
    "Model0RGBBaselinePipeline",
    "Model1LiDARBaselinePipeline",
    "Model2RadarBaselinePipeline",
    "Model3AudioBaselinePipeline",
    "StrategyALateFusionPipeline",
    "bayesian_information_fuse",
    "CrossModalAttentionNet",
    "StrategyBFeatureFusionPipeline",
]
