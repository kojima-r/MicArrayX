"""Streaming STFT, GSC update scheduling and weighted overlap-add synthesis."""

from collections import deque

import numpy as np

from micarrayx.filter import wiener
from micarrayx.filter.gsc import GSCFilter


class OnlineGSC:
    """Turn consecutive (channel, sample) blocks into mono GSC audio.

    GSC equations and coefficients belong to filter.gsc.GSCFilter. This adapter
    retains overlapping samples, schedules fit() on past/current STFT windows,
    and reconstructs audio continuously. flush() pads the final analysis window
    and returns the remaining output, trimmed to the exact input sample count.
    Before the first full training window, the fixed DS beam is used.

    adapt="always" trains on the latest filter_win_size frames whatever they
    contain. adapt="target_absent" trains only on frames the caller has marked
    as free of the target (end_segment), and keeps the coefficients fixed while
    the target is present. The first mode lets the canceller learn the speaker
    itself whenever the target leaks into the blocked references (TF mismatch,
    reverberation); the second cannot, since it never sees the speaker.
    """

    ADAPT_MODES = ("always", "target_absent")

    def __init__(self, tf_config, *, theta=0.0, direction_id=None, mode="ds", sample_rate=None,
                 fft_len=None, stft_step=128, filter_win_size=50, filter_step=10, adapt="always",
                 energy_guard_db=3.0):
        if adapt not in self.ADAPT_MODES:
            raise ValueError("adapt must be always or target_absent")
        if not np.isfinite(energy_guard_db):
            raise ValueError("energy_guard_db must be finite")
        self.adapt = adapt
        self.energy_guard_db = float(energy_guard_db)
        self.filter = GSCFilter(tf_config, theta=theta, direction_id=direction_id,
                                mode=mode, mv_fallback=True)
        self.channels = self.filter.channels
        archive_rate, archive_fft = tf_config.get("samplingRate"), tf_config.get("nfft")
        if sample_rate is None:
            if archive_rate is None:
                raise ValueError("sample_rate is required when samplingRate is missing")
            sample_rate = int(archive_rate)
        if fft_len is None:
            fft_len = int(archive_fft) if archive_fft is not None else 2 * (self.filter.n_frequency_bins - 1)
        for name, value in (("sample_rate", sample_rate), ("fft_len", fft_len),
                            ("stft_step", stft_step), ("filter_win_size", filter_win_size),
                            ("filter_step", filter_step)):
            if not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if filter_win_size < 2:
            raise ValueError("filter_win_size must be at least 2")
        if stft_step > fft_len:
            raise ValueError("stft_step must not exceed fft_len")
        if archive_rate is not None and int(archive_rate) != sample_rate:
            raise ValueError("sample_rate must match the transfer function samplingRate")
        if archive_fft is not None and int(archive_fft) != fft_len:
            raise ValueError("fft_len must match the transfer function nfft")
        if fft_len // 2 + 1 != self.filter.n_frequency_bins:
            raise ValueError("fft_len must match the transfer-function frequency bins")
        self.sample_rate, self.fft_len, self.stft_step = int(sample_rate), int(fft_len), int(stft_step)
        self.filter_win_size, self.filter_step = int(filter_win_size), int(filter_step)
        self.latency_samples = self.fft_len - self.stft_step
        self._window = np.hamming(self.fft_len)
        self.reset()

    def reset(self):
        """Discard stream state and learned coefficients."""
        self.filter.reset()
        self._samples = np.empty((self.channels, 0), float)
        self._spectra = deque(maxlen=self.filter_win_size)
        self._ola = np.zeros(self.fft_len)
        self._weight = np.zeros(self.fft_len)
        # A non-adaptive delay-and-sum beam toward the same direction, synthesized
        # in parallel from the same STFT frames. The adaptive canceller trains on
        # windows that contain the target itself, and with transfer-function
        # mismatch it learns to cancel the speaker (measured: TAMAGO lost ~45 dB
        # after the first fit, leaving only the first ~0.5 s for transcription).
        # take_beam() returns this signal, sample-aligned with process()/flush().
        self._ds_ola = np.zeros(self.fft_len)
        self._ds_pending = []
        # adapt="target_absent": frames since the last end_segment(), the previous
        # segment awaiting confirmation, and the confirmed target-free frames.
        self._segment = deque(maxlen=4 * self.filter_win_size)
        self._unconfirmed = None
        self._noise = deque(maxlen=self.filter_win_size)
        self.input_samples = self.output_samples = self.frame_count = self.updates = 0
        self._flushed = False

    def retarget(self, direction_id):
        """Follow a tracked source without resetting STFT, history or output.

        For an unchanged direction the learned filter remains untouched. A new
        steering vector is fitted from the same retained raw spectra, while
        overlap-add, sample counters and the processor identity are preserved.
        """
        if self._flushed:
            raise RuntimeError("Call reset() before retargeting a finished stream")
        if direction_id == self.filter.src_index:
            return
        history = self._noise if self.adapt == "target_absent" else self._spectra
        trained = len(history) == self.filter_win_size
        spec = np.stack(history, axis=1) if trained else None
        self.filter.retarget(direction_id, training_spec=spec)
        if trained:
            self.updates += 1

    def _frame(self, samples):
        spectrum = np.fft.rfft(samples * self._window, axis=1)
        self._spectra.append(spectrum)
        self.frame_count += 1
        if self.adapt == "target_absent":
            self._segment.append(spectrum)
        elif (self.frame_count >= self.filter_win_size
                and (self.frame_count - self.filter_win_size) % self.filter_step == 0):
            self.filter.fit(np.stack(self._spectra, axis=1))
            self.updates += 1
        filtered = self.filter.apply(spectrum[:, None, :])[0, 0]
        beam = wiener.apply_filter_freq(spectrum[:, None, :], self.filter.phase / self.channels)[0, 0]
        self._ola += np.fft.irfft(filtered, n=self.fft_len) * self._window
        self._ds_ola += np.fft.irfft(beam, n=self.fft_len) * self._window
        self._weight += self._window ** 2
        output = self._normalize(self._ola[:self.stft_step], self._weight[:self.stft_step])
        self._ds_pending.append(self._normalize(self._ds_ola[:self.stft_step], self._weight[:self.stft_step]))
        self._ds_ola[:-self.stft_step] = self._ds_ola[self.stft_step:].copy()
        self._ds_ola[-self.stft_step:] = 0
        self._ola[:-self.stft_step] = self._ola[self.stft_step:].copy()
        self._weight[:-self.stft_step] = self._weight[self.stft_step:].copy()
        self._ola[-self.stft_step:] = 0
        self._weight[-self.stft_step:] = 0
        return output

    @staticmethod
    def _normalize(signal, weights):
        return np.divide(signal, weights, out=np.zeros_like(signal), where=weights > 0)

    def process(self, samples):
        """Consume normalized real audio and return (1, emitted_sample_count)."""
        if self._flushed:
            raise RuntimeError("Call reset() before processing a new stream after flush()")
        samples = np.asarray(samples)
        if samples.ndim != 2 or samples.shape[0] != self.channels:
            raise ValueError(f"samples must have shape ({self.channels}, sample_count)")
        if not np.issubdtype(samples.dtype, np.number) or np.iscomplexobj(samples) or not np.isfinite(samples).all():
            raise ValueError("samples must contain finite real numeric audio")
        self.input_samples += samples.shape[1]
        self._samples = np.concatenate((self._samples, samples), axis=1)
        output = []
        offset = 0
        while offset + self.fft_len <= self._samples.shape[1]:
            output.append(self._frame(self._samples[:, offset:offset + self.fft_len]))
            offset += self.stft_step
        self._samples = self._samples[:, offset:].copy()
        result = np.concatenate(output)[None, :] if output else np.empty((1, 0))
        self.output_samples += result.shape[1]
        return result

    def end_segment(self, target_present):
        """Label the frames since the previous call (adapt="target_absent" only).

        Call at each localization result, which describes the audio just fed. A
        segment is used for training only when this result and the next one
        both find the target absent: detection lags speech onset by up to a
        localization window, so a segment that merely precedes a detection may
        already hold the first syllable. Training frames are confirmed noise;
        the coefficients are refitted when a segment is committed and stay
        fixed in between, in particular for as long as the target is present.

        Localization misses quiet stretches of speech, so a segment whose
        fixed-beam power exceeds that of the confirmed noise by energy_guard_db
        also counts as present (measured: MUSIC lost a talker for 2 s mid-
        sentence, and training on that speech cost 5 dB of the speaker).
        """
        if self.adapt != "target_absent":
            return
        segment, self._segment = list(self._segment), deque(maxlen=4 * self.filter_win_size)
        if self._noise and segment and (self._beam_power(segment) > self._beam_power(self._noise)
                                        * 10 ** (self.energy_guard_db / 10)):
            target_present = True
        if target_present:
            self._unconfirmed = None
            return
        if self._unconfirmed:
            self.add_noise(self._unconfirmed)
        self._unconfirmed = segment

    def _beam_power(self, frames):
        beam = np.einsum("fc,tcf->tf", (self.filter.phase / self.channels).conj(), np.stack(frames))
        return float(np.mean(np.abs(beam) ** 2))

    def noise_frames(self, samples):
        """STFT frames of a separate multichannel excerpt, without touching the stream."""
        samples = np.asarray(samples, float)
        return [np.fft.rfft(samples[:, start:start + self.fft_len] * self._window, axis=1)
                for start in range(0, samples.shape[1] - self.fft_len + 1, self.stft_step)]

    def add_noise(self, frames):
        """Add confirmed target-free STFT frames and refit once enough exist."""
        self._noise.extend(frames)
        if frames and len(self._noise) == self.filter_win_size:
            self.filter.fit(np.stack(self._noise, axis=1))
            self.updates += 1

    def take_beam(self):
        """Return and clear the delay-and-sum samples matching the GSC output so far."""
        beam = np.concatenate(self._ds_pending) if self._ds_pending else np.empty(0)
        self._ds_pending = []
        return beam

    def flush(self):
        """Finish once, including the overlap tail, without adding duration."""
        if self._flushed:
            return np.empty((1, 0))
        output = []
        last_end = (self.frame_count - 1) * self.stft_step + self.fft_len
        if self.input_samples and (self.frame_count == 0 or last_end < self.input_samples):
            padded = np.zeros((self.channels, self.fft_len))
            padded[:, :self._samples.shape[1]] = self._samples
            frame = self._frame(padded)
            count = min(len(frame), self.input_samples - self.output_samples)
            output.append(frame[:count])
            self._ds_pending[-1] = self._ds_pending[-1][:count]
            self.output_samples += count
        remaining = self.input_samples - self.output_samples
        if remaining:
            output.append(self._normalize(self._ola[:remaining], self._weight[:remaining]))
            self._ds_pending.append(self._normalize(self._ds_ola[:remaining], self._weight[:remaining]))
            self.output_samples += remaining
        self._samples = np.empty((self.channels, 0))
        self._flushed = True
        return np.concatenate(output)[None, :] if output else np.empty((1, 0))
