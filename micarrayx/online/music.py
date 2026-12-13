"""Incremental STFT and MUSIC using the same spectrum calculation as offline MUSIC."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from micarrayx.localization.localize import detect_peak
from micarrayx.localization.music import EIGENVALUE_WEIGHT_TYPES, STEERING_TYPES, compute_music_spec
from micarrayx.util import make_window


@dataclass
class LocalizationResult:
    """One complete MUSIC window; sample_end is exclusive, relative to capture start."""

    sample_start: int
    sample_end: int
    sample_rate: int
    direction_ids: tuple
    power_db: np.ndarray
    sources: list

    def to_dict(self, *, include_spectrum=False):
        """Return a JSON-serializable detection record."""
        result = {
            "sample_start": self.sample_start,
            "sample_end": self.sample_end,
            "time_start": self.sample_start / self.sample_rate,
            "time_end": self.sample_end / self.sample_rate,
            "sample_rate": self.sample_rate,
            "sources": self.sources,
        }
        if include_spectrum:
            result["direction_ids"] = list(self.direction_ids)
            # Directions outside the azimuth search range are not computed: null.
            result["power_db"] = [None if math.isnan(value) else value for value in self.power_db.tolist()]
        return result


class OnlineMUSIC:
    """Localize consecutive audio blocks while preserving STFT/covariance overlap.

    Call process() with real arrays shaped (channel, sample), preferably scaled
    to [-1, 1]. Blocks may have any length, including less than one FFT window.
    Only complete STFT and MUSIC windows produce results; no tail zero padding
    is performed. State is bounded by one input block and music_win_size frames.

    sample_rate and fft_len default to the HARK archive's samplingRate and nfft.
    Explicit values must agree with archive metadata when it is present.
    Frequency bins use the offline convention [ceil(min/df), floor(max/df)).
    """

    def __init__(self, tf_config, *, sample_rate=None, fft_len=None, stft_step=128,
                 min_freq=500.0, max_freq=2800.0, src_num=1, music_win_size=50,
                 music_step=50, weight_type="uniform", threshold=0.0, steering="amplitude",
                 window="conj", eigenvalue_weight="unnormalized", min_deg=-180.0, max_deg=180.0):
        if not tf_config.get("tf"):
            raise ValueError("tf_config must contain at least one transfer function")
        self.tf_config = tf_config
        self.direction_ids = tuple(tf_config["tf"])
        self._azimuths = np.array([math.degrees(math.atan2(float(entry["position"][1]), float(entry["position"][0])))
                                   for entry in tf_config["tf"].values()])
        matrices = [np.asarray(entry["mat"]) for entry in tf_config["tf"].values()]
        first = matrices[0]
        if first.ndim != 2 or first.shape[0] < 2 or first.shape[1] < 2:
            raise ValueError("Transfer functions must have shape (channels >= 2, frequency bins >= 2)")
        if any(mat.shape != first.shape or not np.isfinite(mat).all() for mat in matrices):
            raise ValueError("Transfer functions must have matching shapes and finite values")
        self.channels = first.shape[0]
        archive_rate = tf_config.get("samplingRate")
        archive_fft = tf_config.get("nfft")
        if sample_rate is None:
            if archive_rate is None:
                raise ValueError("sample_rate is required when the transfer function has no samplingRate")
            sample_rate = int(archive_rate)
        if fft_len is None:
            fft_len = int(archive_fft) if archive_fft is not None else 2 * (first.shape[1] - 1)
        for name, value in (("sample_rate", sample_rate), ("fft_len", fft_len),
                            ("stft_step", stft_step), ("src_num", src_num),
                            ("music_win_size", music_win_size), ("music_step", music_step)):
            if not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if archive_rate is not None and int(archive_rate) != sample_rate:
            raise ValueError("sample_rate must match the transfer function samplingRate")
        if archive_fft is not None and int(archive_fft) != fft_len:
            raise ValueError("fft_len must match the transfer function nfft")
        if stft_step > fft_len:
            raise ValueError("stft_step must not exceed fft_len")
        if not 0 < src_num < self.channels:
            raise ValueError("src_num must be between 1 and the number of channels minus 1")
        if weight_type not in ("uniform", "A"):
            raise ValueError("weight_type must be uniform or A")
        if steering not in STEERING_TYPES:
            raise ValueError("steering must be amplitude or phase")
        if eigenvalue_weight not in EIGENVALUE_WEIGHT_TYPES:
            raise ValueError("eigenvalue_weight must be none, normalized or unnormalized")
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite")
        if not (np.isfinite(min_freq) and np.isfinite(max_freq)
                and 0 <= min_freq < max_freq <= sample_rate / 2):
            raise ValueError("Require 0 <= min_freq < max_freq <= sample_rate / 2")
        self.sample_rate, self.fft_len = int(sample_rate), int(fft_len)
        self.stft_step, self.src_num = int(stft_step), int(src_num)
        self.music_win_size, self.music_step = int(music_win_size), int(music_step)
        self.weight_type, self.threshold = weight_type, float(threshold)
        self.steering = steering
        # "unnormalized" (HARK) scales power with the input level; see compute_music_spec.
        self.eigenvalue_weight = eigenvalue_weight
        self.min_freq, self.max_freq = float(min_freq), float(max_freq)
        self.df = sample_rate / fft_len
        self.min_bin = int(np.ceil(min_freq / self.df))
        self.max_bin = int(np.floor(max_freq / self.df))
        if self.min_bin >= self.max_bin or self.max_bin > first.shape[1]:
            raise ValueError("The requested frequency range is empty or outside the transfer functions")
        if first.shape[1] < fft_len // 2 + 1:
            raise ValueError("Transfer functions do not contain enough bins for fft_len")
        if weight_type == "A" and not (10 <= self.min_bin * self.df
                                        and (self.max_bin - 1) * self.df <= 20000):
            raise ValueError("A weighting requires frequency bins between 10 and 20000 Hz")
        # HARK's default CONJ window; "hamming" restores the previous analysis.
        self.window = str(window).lower()
        self._window = make_window(self.window, self.fft_len)
        self._set_azimuth_range(*self._azimuth_selection(min_deg, max_deg))
        self.reset()

    def reset(self):
        """Discard buffered samples/windows and restart capture-relative timestamps."""
        self._samples = np.empty((self.channels, 0), dtype=float)
        self._spectra = deque(maxlen=self.music_win_size)
        self._frame_count = 0
        self._update_requested = False

    def _azimuth_selection(self, min_deg, max_deg):
        """Return (min_deg, max_deg, mask) of transfer functions within the azimuth range.

        The range is inclusive, -180 <= min_deg < max_deg <= 180; -180 and 180
        are the same direction. Only these transfer functions are used.
        """
        for name, value in (("min_deg", min_deg), ("max_deg", max_deg)):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                    or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not -180 <= min_deg < max_deg <= 180:
            raise ValueError("Require -180 <= min_deg < max_deg <= 180")
        tolerance = 1e-6
        mask = np.zeros(len(self._azimuths), dtype=bool)
        for shift in (-360, 0, 360):
            shifted = self._azimuths + shift
            mask |= (shifted >= min_deg - tolerance) & (shifted <= max_deg + tolerance)
        if not mask.any():
            raise ValueError("The azimuth range contains no transfer-function direction")
        return float(min_deg), float(max_deg), mask

    def _set_azimuth_range(self, min_deg, max_deg, mask):
        self.min_deg, self.max_deg, self._active = min_deg, max_deg, mask
        self._columns = np.flatnonzero(mask)
        ids = [self.direction_ids[column] for column in self._columns]
        self._active_tf = {**self.tf_config, "tf": {key: self.tf_config["tf"][key] for key in ids}}
        # Peaks wrap around +/-180 only when every direction is searched.
        self._circular = bool(mask.all())

    @property
    def active_direction_ids(self):
        """Direction IDs whose transfer functions are used for localization."""
        return tuple(self.direction_ids[column] for column in self._columns)

    def validate_parameters(self, *, min_freq, max_freq, src_num, threshold, min_deg=None, max_deg=None):
        """Validate runtime settings without changing stream state."""
        self._azimuth_selection(self.min_deg if min_deg is None else min_deg,
                                self.max_deg if max_deg is None else max_deg)
        if isinstance(src_num, bool) or not isinstance(src_num, (int, np.integer)) or not 0 < src_num < self.channels:
            raise ValueError("music_src_num must be an integer between 1 and channels - 1")
        if not (np.isfinite(min_freq) and np.isfinite(max_freq)
                and 0 <= min_freq < max_freq <= self.sample_rate / 2):
            raise ValueError("Require 0 <= min_freq < max_freq <= sample_rate / 2")
        low, high = int(np.ceil(min_freq / self.df)), int(np.floor(max_freq / self.df))
        if low >= high:
            raise ValueError("The frequency range must contain at least one FFT bin")
        if self.weight_type == "A" and not (10 <= low * self.df and (high - 1) * self.df <= 20000):
            raise ValueError("A weighting requires frequency bins between 10 and 20000 Hz")
        if not np.isfinite(threshold):
            raise ValueError("thresh must be finite")
        return low, high

    def configure(self, *, min_freq, max_freq, src_num, threshold, min_deg=None, max_deg=None):
        """Apply validated settings while keeping the STFT window and clock."""
        low, high = self.validate_parameters(min_freq=min_freq, max_freq=max_freq,
                                              src_num=src_num, threshold=threshold,
                                              min_deg=min_deg, max_deg=max_deg)
        self._set_azimuth_range(*self._azimuth_selection(self.min_deg if min_deg is None else min_deg,
                                                         self.max_deg if max_deg is None else max_deg))
        self.min_freq, self.max_freq = float(min_freq), float(max_freq)
        self.min_bin, self.max_bin = low, high
        self.src_num, self.threshold = int(src_num), float(threshold)
        self.request_update()

    def request_update(self):
        """Emit a result on the next STFT frame with a complete MUSIC window."""
        self._update_requested = True

    def process(self, samples):
        """Consume a consecutive block and return a list of LocalizationResult objects."""
        samples = np.asarray(samples)
        if samples.ndim != 2 or samples.shape[0] != self.channels:
            raise ValueError(f"samples must have shape ({self.channels}, sample_count)")
        if not np.issubdtype(samples.dtype, np.number) or np.iscomplexobj(samples):
            raise ValueError("samples must contain real numeric audio")
        if not np.isfinite(samples).all():
            raise ValueError("samples must be finite")
        self._samples = np.concatenate((self._samples, samples), axis=1)
        results = []
        offset = 0
        while offset + self.fft_len <= self._samples.shape[1]:
            frame = self._samples[:, offset:offset + self.fft_len] * self._window
            # Retain all bins so a runtime frequency change can use the same
            # complete covariance window immediately, without a warm-up gap.
            spectrum = np.fft.rfft(frame, axis=1)
            self._spectra.append(spectrum)
            self._frame_count += 1
            if (self._frame_count >= self.music_win_size
                    and (self._update_requested
                         or (self._frame_count - self.music_win_size) % self.music_step == 0)):
                results.append(self._localize())
                self._update_requested = False
            offset += self.stft_step
        # copy() prevents a small overlapping tail from retaining a large input allocation.
        self._samples = self._samples[:, offset:].copy()
        return results

    def _localize(self):
        spec = np.stack(self._spectra, axis=1)[:, :, self.min_bin:self.max_bin]
        active = compute_music_spec(
            spec, self.src_num, self._active_tf, self.df, self.min_bin,
            win_size=self.music_win_size, step=self.music_win_size,
            weight_type=self.weight_type, steering=self.steering,
            eigenvalue_weight=self.eigenvalue_weight,
        )[0].real.sum(axis=0)
        active_db = 10 * np.log10(active + 1.0)
        power_db = np.full(len(self.direction_ids), np.nan)
        power_db[self._columns] = active_db
        peaks = [self._columns[k] for k in detect_peak(active_db - self.threshold, self._circular)]
        sources = []
        for column in sorted(peaks, key=lambda k: power_db[k], reverse=True)[:self.src_num]:
            direction_id = self.direction_ids[column]
            position = [float(x) for x in self.tf_config["tf"][direction_id]["position"]]
            x, y, z = position
            sources.append({
                "direction_id": int(direction_id), "position": position,
                "azimuth_deg": math.degrees(math.atan2(y, x)),
                "elevation_deg": math.degrees(math.atan2(z, math.hypot(x, y))),
                "power_db": float(power_db[column]),
            })
        return LocalizationResult(
            sample_start=(self._frame_count - self.music_win_size) * self.stft_step,
            sample_end=(self._frame_count - 1) * self.stft_step + self.fft_len,
            sample_rate=self.sample_rate, direction_ids=self.direction_ids,
            power_db=power_db, sources=sources,
        )
