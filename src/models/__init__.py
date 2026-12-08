"""Unified model zoo: Model 0 (RGB), Model 1 (LiDAR), Strategy A (Bayesian Late), Strategy B (Feature Attention)."""

from src.models.model0_rgb_baseline import Model0RGBBaselinePipeline
from src.models.model1_lidar_baseline import Model1LiDARBaselinePipeline
from src.models.strategy_a_late_fusion import StrategyALateFusionPipeline, bayesian_information_fuse
from src.models.strategy_b_feature_fusion import (
    CrossModalAttentionNet,
    StrategyBFeatureFusionPipeline,
)

__all__ = [
    "Model0RGBBaselinePipeline",
    "Model1LiDARBaselinePipeline",
    "StrategyALateFusionPipeline",
    "bayesian_information_fuse",
    "CrossModalAttentionNet",
    "StrategyBFeatureFusionPipeline",
]
