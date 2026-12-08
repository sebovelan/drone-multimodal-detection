"""Per-modality sensor front-ends (RGB, LiDAR, optional Radar stub)."""

from src.sensors.lidar_detector import CandidateTracker, LiDARFrontEnd, StaticBackgroundFilter, dbscan_cluster
from src.sensors.radar_adapter import RadarFrontEndStub
from src.sensors.rgb_detector import Geometry3DLifter, YOLODroneDetector

__all__ = [
    "YOLODroneDetector",
    "Geometry3DLifter",
    "StaticBackgroundFilter",
    "CandidateTracker",
    "LiDARFrontEnd",
    "dbscan_cluster",
    "RadarFrontEndStub",
]
