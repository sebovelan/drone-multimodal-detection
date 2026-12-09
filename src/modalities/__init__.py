"""Per-modality detection front-ends (mmWave Radar & 4-Channel Audio)."""

from src.modalities.audio_detector import AudioFrontEnd, gcc_phat_tdoa
from src.modalities.radar_detector import RadarFrontEnd

__all__ = ["RadarFrontEnd", "AudioFrontEnd", "gcc_phat_tdoa"]
