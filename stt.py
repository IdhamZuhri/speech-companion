"""Speech-to-text: NVIDIA Parakeet (English) through sherpa-onnx, on the CPU, plus Silero voice detection.

Returns exactly what was heard. Nothing rewrites or "cleans up" the words, because Speaking practice
depends on the companion seeing the user's real mistakes.
"""
import threading
from pathlib import Path

import numpy as np

MIN_RATE, MAX_RATE = 8000, 96000  # accepted input rates; sherpa-onnx resamples to the model's 16 kHz
MAX_SECONDS = 180            # one utterance; longer audio is refused
TAIL_PAD = 0.4               # silence added at the end so the last word is never dropped
QUIET_PEAK, TARGET_PEAK = 0.1, 0.5  # quiet recordings are turned up towards this peak...
MAX_GAIN = 8.0                       # ...but never so far that background noise starts to sound like words

VAD_RATE = 16000             # the voice detector hears 16 kHz audio only
MODEL_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")


def model_ready(model_dir: Path) -> bool:
    return all((model_dir / f).is_file() for f in MODEL_FILES)


def prepare(samples: np.ndarray, rate: int) -> np.ndarray:
    """Make a recording safe and easy to decode: finite, in range, loud enough, with a silent tail."""
    x = np.nan_to_num(np.asarray(samples, dtype=np.float32).ravel())
    x = np.clip(x, -1.0, 1.0)
    peak = float(np.abs(x).max()) if x.size else 0.0
    if 0.0 < peak < QUIET_PEAK:
        x = x * min(TARGET_PEAK / peak, MAX_GAIN)
    return np.concatenate([x, np.zeros(int(rate * TAIL_PAD), dtype=np.float32)])


class STT:
    def __init__(self, model_dir: Path, threads: int = 4):
        import sherpa_onnx  # imported here so the rest of the app runs without it

        d = Path(model_dir)
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer", num_threads=threads,
        )
        self._lock = threading.Lock()  # one decode at a time; each takes well under a second

    def transcribe(self, samples: np.ndarray, rate: int) -> str:
        x = prepare(samples, rate)
        if not np.any(x):
            return ""
        with self._lock:
            stream = self._rec.create_stream()
            stream.accept_waveform(rate, x)
            self._rec.decode_stream(stream)
            return stream.result.text.strip()


class SpeechDetector:
    """Is someone talking right now? Silero VAD, for one listener.

    Loudness alone can't tell a voice from a laptop fan or typing (in a noisy room the fan can be
    louder than a soft voice); this model can. Feed it the live mic, 16 kHz, in blocks of any size.
    """

    def __init__(self, model_path: Path):
        import sherpa_onnx

        config = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(model_path), threshold=0.5,
                min_speech_duration=0.15,  # shorter blips (a click, a cough) aren't speech
                min_silence_duration=0.2,  # gaps between words don't end it
                window_size=512, max_speech_duration=60),
            sample_rate=VAD_RATE, num_threads=1)
        self._vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=90)

    def feed(self, samples: np.ndarray) -> bool:
        """Add audio; True while speech is going on."""
        x = np.clip(np.nan_to_num(np.asarray(samples, dtype=np.float32).ravel()), -1.0, 1.0)
        self._vad.accept_waveform(x)
        while not self._vad.empty():  # finished segments aren't needed, only the live state
            self._vad.pop()
        return bool(self._vad.is_speech_detected())

    def reset(self) -> None:
        self._vad.reset()
