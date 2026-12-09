"""Backward-compatible re-export of the real mmWave Radar front-end."""

from src.modalities.radar_detector import RadarFrontEnd

RadarFrontEndStub = RadarFrontEnd

__all__ = ["RadarFrontEnd", "RadarFrontEndStub"]
