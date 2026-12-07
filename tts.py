"""Kokoro text-to-speech (CPU, via kokoro-onnx)."""
import io
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

MODEL_FILE = "kokoro-v1.0.onnx"
VOICES_FILE = "voices-v1.0.bin"
DEFAULT_VOICE = "af_heart"

# Pace tuning. Kokoro's defaults are speed 1.0, sentence pause 0.25 s, clause pause 0.1 s.
SPEED = 1.15            # 1.0 = normal; Kokoro accepts 0.5-2.0
SENTENCE_PAUSE = 0.08   # silence after . ! ? inside one clip (seconds)
CLAUSE_PAUSE = 0.03     # silence after , ; : inside one clip (seconds)
EDGE_SILENCE = 0.03     # keep this much silence at each end of a clip (seconds)
MAX_PAUSE = 0.12        # the model itself also pauses ~0.2-0.35 s at punctuation; cap any silence at this


def trim_edges(samples: np.ndarray, rate: int, keep: float, threshold: float = 0.01) -> np.ndarray:
    """Cut leading/trailing silence, leaving `keep` seconds at each end, so clips join tightly."""
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if loud.size == 0:
        return samples
    pad = int(keep * rate)
    return samples[max(loud[0] - pad, 0): min(loud[-1] + 1 + pad, len(samples))]


SPEED_RANGE = (0.8, 1.5)
PAUSE_RANGE = (0.04, 0.4)


def clamp_settings(speed, max_pause) -> tuple[float, float]:
    """Keep user-chosen voice settings in a safe range; fall back to defaults on bad input."""
    try:
        speed = min(max(float(speed), SPEED_RANGE[0]), SPEED_RANGE[1])
    except (TypeError, ValueError):
        speed = SPEED
    try:
        max_pause = min(max(float(max_pause), PAUSE_RANGE[0]), PAUSE_RANGE[1])
    except (TypeError, ValueError):
        max_pause = MAX_PAUSE
    return speed, max_pause


def compress_pauses(samples: np.ndarray, rate: int, max_pause: float, threshold: float = 0.01) -> np.ndarray:
    """Shorten every silent stretch longer than `max_pause` down to `max_pause`.

    Works on 10 ms frames so short gaps inside words (stop consonants) are left alone.
    """
    frame = max(1, rate // 100)
    n = len(samples) // frame
    if n == 0:
        return samples
    peaks = np.abs(samples[: n * frame]).reshape(n, frame).max(axis=1)
    silent = peaks <= threshold
    keep_frames = int(round(max_pause * rate / frame))
    keep = np.ones(len(samples), dtype=bool)
    i = 0
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if j - i > keep_frames:  # drop the middle of the long silence
                keep[(i + keep_frames // 2) * frame:(j - (keep_frames - keep_frames // 2)) * frame] = False
            i = j
        else:
            i += 1
    return samples[keep]


class TTS:
    def __init__(self, model_dir: Path):
        model, voices = model_dir / MODEL_FILE, model_dir / VOICES_FILE
        missing = [p.name for p in (model, voices) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Kokoro model files missing in {model_dir}: {', '.join(missing)}. "
                "Run: .venv\\Scripts\\python scripts\\download_models.py"
            )
        self._kokoro = Kokoro(str(model), str(voices))
        self.synth_wav("Ready.", DEFAULT_VOICE)  # warm-up so the first real reply is fast

    def voices(self) -> list[str]:
        """English voices only: a* = American, b* = British."""
        return [v for v in self._kokoro.get_voices() if v[:1] in ("a", "b")]

    def synth_wav(self, text: str, voice: str, speed: float = SPEED, max_pause: float = MAX_PAUSE) -> bytes:
        if voice not in self._kokoro.voices:
            voice = DEFAULT_VOICE
        speed, max_pause = clamp_settings(speed, max_pause)
        samples, rate = self._kokoro.create(
            text, voice=voice, speed=speed, lang="en-us",
            sentence_pause=min(SENTENCE_PAUSE, max_pause), clause_pause=min(CLAUSE_PAUSE, max_pause),
        )
        samples = trim_edges(samples, rate, EDGE_SILENCE)
        samples = compress_pauses(samples, rate, max_pause)
        buf = io.BytesIO()
        sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()
