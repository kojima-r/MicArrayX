"""ALSA device selection, PCM conversion, and bounded PyAudio capture."""

from contextlib import contextmanager
import os
from queue import Empty, Full, Queue
import sys
import wave

import numpy as np


def _pyaudio():
    try:
        import pyaudio
    except ImportError as exc:
        raise RuntimeError(
            "PyAudio is required for audio devices. Install PyMicArrayX[online] "
            "(Linux also needs PortAudio), or conda install -c conda-forge pyaudio."
        ) from exc
    return pyaudio


@contextmanager
def audio_session():
    """Release PortAudio even when device selection or stream opening fails."""
    pa = _pyaudio().PyAudio()
    try:
        yield pa
    finally:
        pa.terminate()


def _device_infos(pa):
    for index in range(pa.get_device_count()):
        info = dict(pa.get_device_info_by_index(index))
        info["index"] = index
        host = pa.get_host_api_info_by_index(info["hostApi"])
        info["hostApiName"] = host["name"]
        yield info


def list_devices():
    """Return PortAudio devices, including their indices and host API names."""
    with audio_session() as pa:
        return list(_device_infos(pa))


def print_devices():
    for info in list_devices():
        print(f'{info["index"]}: {info["name"]} [{info["hostApiName"]}] '
              f'in={info["maxInputChannels"]} out={info["maxOutputChannels"]} '
              f'rate={info["defaultSampleRate"]:g}')


def resolve_device(pa, device, direction):
    """Select an ALSA device by index, exact name, or unique name substring.

    An ambiguous name is an error; the system default is never used implicitly.
    """
    if direction not in ("input", "output"):
        raise ValueError("direction must be input or output")
    key = "maxInputChannels" if direction == "input" else "maxOutputChannels"
    devices = [info for info in _device_infos(pa)
               if info["hostApiName"] == "ALSA" and info[key] > 0]
    query = str(device)
    if query.isdecimal():
        matches = [info for info in devices if info["index"] == int(query)]
    else:
        matches = [info for info in devices if info["name"] == query]
        if not matches:
            matches = [info for info in devices if query.casefold() in info["name"].casefold()]
    if not matches:
        raise ValueError(
            f"ALSA {direction} device {device!r} was not found. Use --list-devices; "
            "check ALSA_CONFIG_PATH and read/write access to /dev/snd/*."
        )
    if len(matches) > 1:
        names = ", ".join(f'{info["index"]}: {info["name"]}' for info in matches)
        raise ValueError(f"Ambiguous {direction} device {device!r}: {names}")
    return matches[0]["index"]


def pcm_to_float(data, channels, sample_width, *, byteorder="="):
    """Decode interleaved PCM into normalized (channel, sample) float64 audio.

    8-bit PCM is unsigned; 16/24/32-bit PCM is signed. PortAudio uses native
    byte order (the default); WAV payloads use byteorder='<'.
    """
    if channels <= 0 or sample_width not in (1, 2, 3, 4):
        raise ValueError("channels must be positive and sample_width must be 1, 2, 3, or 4")
    if len(data) % (channels * sample_width):
        raise ValueError("PCM data must contain complete multichannel frames")
    if sample_width == 1:
        samples = np.frombuffer(data, dtype=np.uint8).astype(float) - 128
    elif sample_width == 3:
        packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        if byteorder == ">" or (byteorder == "=" and sys.byteorder == "big"):
            packed = packed[:, ::-1]
        samples = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        samples = (samples ^ 0x800000) - 0x800000
    else:
        samples = np.frombuffer(data, dtype=f"{byteorder}i{sample_width}")
    return (samples.astype(float) / (1 << (sample_width * 8 - 1))).reshape(-1, channels).T


def play_wav(filename, device="micarrayx_playback", *, chunk_size=1024, loop=False):
    """Send a PCM WAV to ALSA at its original rate, width, and channel order.

    Blocking writes are paced by the audio device. With loop=True the same
    stream remains open across repetitions. Ctrl-C closes all resources.
    At EOF, a buffer of silence pushes the final audio through ALSA before
    stopping; some PortAudio ALSA versions discard pending samples on stop.
    Returns the WAV frame count, excluding this trailing silence.
    """
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    with wave.open(os.fspath(filename), "rb") as wav:
        if wav.getcomptype() != "NONE" or wav.getsampwidth() not in (1, 2, 3, 4):
            raise ValueError("Only uncompressed 8/16/24/32-bit PCM WAV files are supported")
        if wav.getnframes() == 0:
            raise ValueError("The WAV file contains no audio frames")
        width, channels, rate = wav.getsampwidth(), wav.getnchannels(), wav.getframerate()
        with audio_session() as pa:
            index = resolve_device(pa, device, "output")
            stream = pa.open(format=pa.get_format_from_width(width, unsigned=True),
                             channels=channels, rate=rate, output=True,
                             output_device_index=index, frames_per_buffer=chunk_size)
            frames = 0
            try:
                # Before the first write this is the empty device buffer's capacity.
                # PortAudio 19.7's ALSA AlsaStop uses snd_pcm_drop even on normal
                # stops, so stop_stream alone cannot deliver its remaining audio.
                drain_frames = stream.get_write_available() + chunk_size
                while True:
                    data = wav.readframes(chunk_size)
                    if not data:
                        if not loop:
                            break
                        wav.rewind()
                        continue
                    if len(data) % (width * channels):
                        raise ValueError("The WAV file ends with an incomplete PCM frame")
                    # WAV is little endian; PortAudio expects native endian samples.
                    if sys.byteorder == "big" and width > 1:
                        data = np.frombuffer(data, np.uint8).reshape(-1, width)[:, ::-1].tobytes()
                    stream.write(data, exception_on_underflow=True)
                    frames += len(data) // (width * channels)
                silence_frame = bytes([128 if width == 1 else 0]) * width * channels
                for start in range(0, drain_frames, chunk_size):
                    count = min(chunk_size, drain_frames - start)
                    stream.write(silence_frame * count, exception_on_underflow=True)
            finally:
                try:
                    stream.stop_stream()
                finally:
                    stream.close()
    return frames


class PyAudioCapture:
    """Context-managed multichannel ALSA capture with a bounded callback queue.

    Iterate over normalized arrays in (channel, sample) order. The PortAudio
    callback only queues bytes, so MUSIC runs outside the audio thread. An
    overflow or a full queue raises an error instead of hiding missing samples.
    """

    def __init__(self, device="micarrayx_capture", *, channels, sample_rate,
                 sample_width=2, chunk_size=1024, queue_size=64):
        for name, value in (("channels", channels), ("sample_rate", sample_rate),
                            ("chunk_size", chunk_size), ("queue_size", queue_size)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if sample_width not in (1, 2, 3, 4):
            raise ValueError("sample_width must be 1, 2, 3, or 4")
        self.device, self.channels, self.sample_rate = device, channels, sample_rate
        self.sample_width, self.chunk_size = sample_width, chunk_size
        self._queue = Queue(maxsize=queue_size)
        self._error = None
        self._finished = False
        self._pa = self._stream = None

    def _callback(self, data, frame_count, time_info, status):
        pa = _pyaudio()
        if status:
            self._error = RuntimeError(f"Audio capture discontinuity (PortAudio status {status}); "
                                       "increase chunk_size or reduce processing load")
            return None, pa.paAbort
        if data is None or len(data) != frame_count * self.channels * self.sample_width:
            self._error = RuntimeError("Audio capture returned an incomplete PCM block")
            return None, pa.paAbort
        try:
            self._queue.put_nowait(data)
        except Full:
            self._error = RuntimeError("Audio capture queue is full; processing cannot keep up. "
                                       "Increase the processing update interval or queue_size, or reduce the load.")
            return None, pa.paAbort
        return None, pa.paContinue

    def __enter__(self):
        if self._pa is not None:
            raise RuntimeError("Audio capture is already open")
        self._error = None
        self._finished = False
        while not self._queue.empty():
            self._queue.get_nowait()
        self._pa = _pyaudio().PyAudio()
        try:
            index = resolve_device(self._pa, self.device, "input")
            self._stream = self._pa.open(
                format=self._pa.get_format_from_width(self.sample_width, unsigned=True),
                channels=self.channels, rate=self.sample_rate, input=True,
                input_device_index=index, frames_per_buffer=self.chunk_size,
                stream_callback=self._callback, start=False,
            )
            self._stream.start_stream()
        except BaseException:
            self.close()
            raise
        return self

    def __iter__(self):
        if self._stream is None:
            raise RuntimeError("Use PyAudioCapture inside a with statement")
        while self._stream is not None:
            if self._error is not None:
                raise self._error
            try:
                data = self._queue.get(timeout=0.1)
            except Empty:
                if self._finished:
                    return
                if not self._stream.is_active():
                    # The callback may abort the stream right after the check above.
                    raise self._error or RuntimeError("Audio capture stopped unexpectedly")
                continue
            yield pcm_to_float(data, self.channels, self.sample_width)

    def stop(self):
        """Stop acquiring samples; iteration continues until queued blocks are consumed."""
        if self._stream is not None and not self._finished:
            self._stream.stop_stream()
            self._finished = True

    def close(self):
        try:
            if self._stream is not None:
                try:
                    self.stop()
                finally:
                    self._stream.close()
        finally:
            self._stream = None
            if self._pa is not None:
                self._pa.terminate()
                self._pa = None

    def __exit__(self, exc_type, exc, traceback):
        self.close()
