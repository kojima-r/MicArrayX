"""Send mono PCM WAVs to the local server, concurrently if several are given."""

import argparse
import asyncio
import base64
import json
import math
import os
from pathlib import Path
import time
import wave

import numpy as np
from scipy.signal import resample_poly
from websockets.asyncio.client import connect

from .session import MODEL_ALIAS, TRANSCRIPT_EVENT

DEFAULT_URL = "ws://127.0.0.1:8765/v1/realtime?intent=transcription"


def read_wav(filename):
    with wave.open(str(filename), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError("Use a mono PCM16 WAV (an enhanced source, not the multichannel mixture)")
        rate = wav.getframerate()
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not len(audio):
        raise ValueError("WAV file has no samples")
    divisor = math.gcd(rate, 24000)
    if rate != 24000:
        audio = resample_poly(audio, 24000 // divisor, rate // divisor)
    pcm = np.rint(np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
    # Match the minimum manual-commit duration used by the existing client.
    return pcm + bytes(max(0, 4800 - len(pcm)))


async def transcribe(filename, *, url=DEFAULT_URL, realtime=True):
    pcm = read_wav(filename)
    key = os.environ.get("TRANSCRIPTION_SERVER_API_KEY") or "local"
    async with connect(url, additional_headers={"Authorization": f"Bearer {key}"},
                       open_timeout=10, close_timeout=1) as socket:
        await socket.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": MODEL_ALIAS, "delay": "low"}, "turn_detection": None}}}}))
        async def configured():
            while True:
                event = json.loads(await socket.recv())
                if event["type"] == "error":
                    raise RuntimeError(event["error"]["code"])
                if event["type"] == "session.updated":
                    return
        await asyncio.wait_for(configured(), 10)
        started = time.monotonic()
        first_delta = None
        committed_at = None
        deltas = []
        async def receive():
            nonlocal first_delta
            committed_id = None
            while True:
                event = json.loads(await socket.recv())
                if event["type"] == "error" or event["type"] == TRANSCRIPT_EVENT + "failed":
                    raise RuntimeError(event["error"]["code"])
                if event["type"] == "input_audio_buffer.committed":
                    committed_id = event["item_id"]
                if event["type"] == TRANSCRIPT_EVENT + "delta":
                    first_delta = first_delta if first_delta is not None else time.monotonic() - started
                    deltas.append(event["delta"])
                    print(json.dumps({"file": str(filename), "partial": "".join(deltas)}, ensure_ascii=False), flush=True)
                if event["type"] == TRANSCRIPT_EVENT + "completed" and event["item_id"] == committed_id:
                    return {"file": str(filename), "text": event["transcript"], "item_id": committed_id,
                            "audio_seconds": len(pcm) / 48000, "first_delta_seconds": first_delta,
                            "final_delay_seconds": time.monotonic() - committed_at,
                            "partial_text": "".join(deltas)}
        receiver = asyncio.create_task(receive())
        try:
            for offset in range(0, len(pcm), 960):
                if receiver.done():
                    receiver.result()
                await socket.send(json.dumps({"type": "input_audio_buffer.append",
                                              "audio": base64.b64encode(pcm[offset:offset + 960]).decode()}))
                if realtime:
                    due = started + min(offset + 960, len(pcm)) / 48000
                    await asyncio.sleep(max(0, due - time.monotonic()))
            committed_at = time.monotonic()
            await socket.send(json.dumps({"type": "input_audio_buffer.commit"}))
            return await asyncio.wait_for(receiver, 8)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--fast", action="store_true", help="Upload without realtime pacing; final transcript only")
    parser.add_argument("--output", type=Path, help="Write a JSON report of final transcripts and timing")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {path.resolve() for path in args.wav}:
        parser.error("--output must differ from input WAVs")
    async def run():
        return await asyncio.gather(*(transcribe(path, url=args.url, realtime=not args.fast) for path in args.wav))
    try:
        reports = asyncio.run(run())
        print(json.dumps(reports, ensure_ascii=False, indent=2))
        if args.output:
            args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        parser.exit(1, f"WAV transcription failed: {exc}\n")


if __name__ == "__main__":
    main()
