"""Streaming audio input and MUSIC localization.

PyAudio is optional and is imported only when opening an audio device.
"""

from .audio import PyAudioCapture, list_devices, play_wav
from .music import LocalizationResult, OnlineMUSIC

__all__ = ["LocalizationResult", "OnlineMUSIC", "PyAudioCapture", "list_devices", "play_wav"]
