"""Download the Kokoro model files into ./models (run once)."""
from pathlib import Path
import sys
import urllib.request

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = ["kokoro-v1.0.onnx", "voices-v1.0.bin"]
MODELS = Path(__file__).resolve().parent.parent / "models"


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    for name in FILES:
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"ok      {name}")
            continue
        print(f"get     {name} ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(BASE + name, tmp)
        tmp.replace(dest)
        print(f"done    {name} ({dest.stat().st_size // 1_000_000} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
