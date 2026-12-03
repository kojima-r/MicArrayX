"""Streaming STFT, GSC update scheduling and weighted overlap-add synthesis."""

from collections import deque

import numpy as np

from micarrayx.filter.gsc import GSCFilter


class OnlineGSC:
    """Turn consecutive (channel, sample) blocks into mono GSC audio.

    GSC equations and coefficients belong to filter.gsc.GSCFilter. This adapter
    retains overlapping samples, schedules fit() on past/current STFT windows,
    and reconstructs audio continuously. flush() pads the final analysis window
    and returns the remaining output, trimmed to the exact input sample count.
    Before the first full training window, the fixed DS beam is used.
    """

    def __init__(self, tf_config, *, theta=0.0, direction_id=None, mode="ds", sample_rate=None,
                 fft_len=None, stft_step=128, filter_win_size=50, filter_step=10):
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
        trained = len(self._spectra) == self.filter_win_size
        spec = np.stack(self._spectra, axis=1) if trained else None
        self.filter.retarget(direction_id, training_spec=spec)
        if trained:
            self.updates += 1

    def _frame(self, samples):
        spectrum = np.fft.rfft(samples * self._window, axis=1)
        self._spectra.append(spectrum)
        self.frame_count += 1
        if (self.frame_count >= self.filter_win_size
                and (self.frame_count - self.filter_win_size) % self.filter_step == 0):
            self.filter.fit(np.stack(self._spectra, axis=1))
            self.updates += 1
        filtered = self.filter.apply(spectrum[:, None, :])[0, 0]
        self._ola += np.fft.irfft(filtered, n=self.fft_len) * self._window
        self._weight += self._window ** 2
        output = self._normalize(self._ola[:self.stft_step], self._weight[:self.stft_step])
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
            self.output_samples += count
        remaining = self.input_samples - self.output_samples
        if remaining:
            output.append(self._normalize(self._ola[:remaining], self._weight[:remaining]))
            self.output_samples += remaining
        self._samples = np.empty((self.channels, 0))
        self._flushed = True
        return np.concatenate(output)[None, :] if output else np.empty((1, 0))
