"""Download the voice (Kokoro), speech-to-text (Parakeet) and voice detection (Silero) models into ./models."""
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

MODELS = Path(__file__).resolve().parent.parent / "models"
sys.path.insert(0, str(MODELS.parent))
from stt import model_ready  # noqa: E402

KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = ["kokoro-v1.0.onnx", "voices-v1.0.bin"]

# The same English model OpenWhispr offers ("Parakeet Unified EN 0.6B"), int8 for fast CPU decoding.
PARAKEET_NAME = "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"
PARAKEET_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{PARAKEET_NAME}.tar.bz2"
PARAKEET_DIR = MODELS / "parakeet"
# Silero VAD (2 MB): tells your voice from fan, typing and room noise, so the companion knows when you stop.
VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
VAD_FILE = MODELS / "silero_vad.onnx"


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def get_kokoro() -> None:
    for name in KOKORO_FILES:
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"ok      {name}")
            continue
        print(f"get     {name} ...", flush=True)
        fetch(KOKORO + name, dest)
        print(f"done    {name} ({dest.stat().st_size // 1_000_000} MB)")


def get_parakeet() -> None:
    if model_ready(PARAKEET_DIR):
        print("ok      parakeet (speech-to-text)")
        return
    print("get     parakeet speech-to-text model (~500 MB download, one time) ...", flush=True)
    archive = MODELS / "parakeet.tar.bz2"
    staging = MODELS / "parakeet.extract"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        fetch(PARAKEET_URL, archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(staging, filter="data")
        shutil.rmtree(PARAKEET_DIR, ignore_errors=True)
        (staging / PARAKEET_NAME).replace(PARAKEET_DIR)
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    print("done    parakeet")


def get_vad() -> None:
    if VAD_FILE.exists() and VAD_FILE.stat().st_size > 0:
        print("ok      silero_vad.onnx (voice detection)")
        return
    print("get     silero_vad.onnx (voice detection, 2 MB) ...", flush=True)
    fetch(VAD_URL, VAD_FILE)
    print("done    silero_vad.onnx")


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    get_kokoro()
    try:
        get_parakeet()
    except Exception as e:  # the app still works without it: type, or use a dictation app
        print(f"[setup] Could not download the speech-to-text model now ({e}); the mic button will be off.")
    try:
        get_vad()
    except Exception as e:  # falls back to loudness, which is fooled by a noisy room
        print(f"[setup] Could not download the voice detection model now ({e}); try again next start.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
