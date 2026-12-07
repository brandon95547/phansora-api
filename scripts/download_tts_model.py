"""Download the voice engine's model (TTS_MODEL) into the Hugging Face cache.

Run by `make install-tts`, so the first start after a deploy loads the model from disk
instead of downloading ~4.5 GB while requests wait. A model already in the cache is
checked and not downloaded again. TTS_MODEL may also be a local folder, which is used as
it is.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> int:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    model = (os.getenv("TTS_MODEL") or "").strip()
    if not model:
        print("TTS_MODEL is not set in .env (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base).", file=sys.stderr)
        return 1
    if Path(model).is_dir():
        print(f"TTS_MODEL is a local folder, nothing to download: {model}")
        return 0
    from huggingface_hub import snapshot_download

    print(f"==> {model}")
    print(snapshot_download(model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
