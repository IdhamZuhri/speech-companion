"""Speech-to-text: NVIDIA Parakeet (English) through sherpa-onnx, on the CPU.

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
