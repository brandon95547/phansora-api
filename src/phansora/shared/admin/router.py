"""Admin storage endpoints — disk/cache usage and safe cache deletion.

Guarded by an ``X-Admin-Key`` header matched against ``PHANSORA_ADMIN_KEY``, checked
once for the whole router. Unset key => locked (403). Mounted on the core app in
``phansora.main``:

    GET  /admin/storage/info           -> disk + per-directory sizes
    POST /admin/storage/clear-model-caches   -> delete re-downloadable model caches
    POST /admin/storage/clear-chrono-cache   -> delete only the Chrono trace cache

Deliberately conservative: model-cache clearing only removes caches that
re-download automatically (HuggingFace, torch hub). It NEVER touches the
voice engine's weights (kept even inside the HF cache) or the Chrono cache (that has its own button).
"""
from __future__ import annotations

import hmac
import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException

import phansora
from phansora.shared.paths import runtime_root

logger = logging.getLogger("phansora.admin")

# ---- auth -------------------------------------------------------------------
def require_admin(x_admin_key: Optional[str] = Header(None, alias="X-Admin-Key")) -> None:
    key = os.getenv("PHANSORA_ADMIN_KEY", "").strip()
    if not key or not x_admin_key or not hmac.compare_digest(x_admin_key, key):
        raise HTTPException(status_code=403, detail="Admin key required")


# The key check belongs to the router, not to each route: the AuthGate lets every /admin
# path through on the strength of it, so a route that forgot to call it would be public.
router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


# ---- path resolution --------------------------------------------------------
def _api_dir() -> Path:
    override = os.getenv("PHANSORA_API_DIR")
    if override:
        return Path(override)
    # .../<repo>/src/phansora/__init__.py -> parents[2] == repo root
    return Path(phansora.__file__).resolve().parents[2]


def _frontend_dir() -> Path:
    return Path(os.getenv("PHANSORA_FRONTEND_DIR", "/var/www/phansora"))


def _chrono_cache_dir() -> Path:
    # Read from the environment rather than by importing the product's Settings.
    # shared/ must not depend on products/ (test_smoke guards that direction, and this
    # was the one violation), and the import bought nothing: Chrono's Settings declares
    # no env_prefix, so `chrono_cache_dir` IS os.environ["CHRONO_CACHE_DIR"] with this
    # very default — the try branch and the except branch computed the same path.
    return Path(os.getenv("CHRONO_CACHE_DIR", "./data/chrono_origin/cache")).resolve()


def _hf_cache_dir() -> Path:
    hf = os.getenv("HF_HOME")
    return Path(hf) if hf else Path.home() / ".cache" / "huggingface"


def _torch_cache_dir() -> Path:
    th = os.getenv("TORCH_HOME")
    return Path(th) if th else Path.home() / ".cache" / "torch"


def _tts_model_dir() -> Path:
    # Where the voice engine's weights are: TTS_MODEL is either a local folder or a
    # Hugging Face repo id, which lives in the HF cache. Plain getenv rather than importing
    # the engine client: this module must stay importable on hosts with no TTS stack.
    name = (os.getenv("TTS_MODEL") or "").strip()
    if name and Path(name).is_dir():
        return Path(name)
    repo = name or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    return _hf_cache_dir() / "hub" / ("models--" + repo.replace("/", "--"))


# ---- size / delete helpers --------------------------------------------------
def _dir_size(p: Path) -> Optional[int]:
    """Fast, bounded directory size via `du`. Returns bytes, or None if it times
    out / errors — a huge tree (node_modules, .venv) must not hang the request."""
    try:
        if not p.exists():
            return 0
        if p.is_file():
            return p.stat().st_size
        # `du -sk` is portable (Linux + macOS): summary size in 1K blocks.
        out = subprocess.run(
            ["du", "-sk", str(p)], capture_output=True, text=True, timeout=12
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        return int(out.stdout.split()[0]) * 1024
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return None


def _remove(p: Path) -> int:
    """Delete a file or a whole folder. Returns bytes freed."""
    freed = _dir_size(p) or 0
    try:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("could not remove %s: %s", p, exc)
    return freed


def _clear_contents(p: Path, keep: Optional[Path] = None) -> int:
    """Delete everything inside p (keep the dir), except ``keep`` and the folders that
    lead to it. Returns bytes freed."""
    if not p.is_dir():
        return 0
    freed = 0
    for child in p.iterdir():
        if keep is not None and child == keep:
            continue
        if keep is not None and keep.is_relative_to(child):
            freed += _clear_contents(child, keep)
        else:
            freed += _remove(child)
    return freed


# ---- endpoints --------------------------------------------------------------
@router.get("/storage/info")
def storage_info() -> dict:
    du = shutil.disk_usage("/")
    # (key, label, path, deletable, kind)
    specs = [
        ("frontend", "Frontend", _frontend_dir(), False, ""),
        ("api", "API code + data", _api_dir(), False, ""),
        ("runtime_data", "Runtime data", runtime_root(), False, ""),
        ("chrono_cache", "Chrono-Origin cache", _chrono_cache_dir(), True, "chrono"),
        ("hf_cache", "HuggingFace model cache", _hf_cache_dir(), True, "model"),
        ("torch_cache", "Torch hub cache", _torch_cache_dir(), True, "model"),
        ("tts_model", "Voice engine weights (do not delete)", _tts_model_dir(), False, ""),
    ]
    # Size each dir concurrently so the whole call is bounded by the slowest `du`
    # (~12s), not the sum. bytes=null means it timed out / was too large to size.
    with ThreadPoolExecutor(max_workers=len(specs)) as ex:
        sizes = list(ex.map(lambda s: _dir_size(s[2]), specs))
    entries = [
        {
            "key": key,
            "label": label,
            "path": str(path),
            "exists": path.exists(),
            "bytes": size,
            "deletable": deletable,
            "kind": kind,
        }
        for (key, label, path, deletable, kind), size in zip(specs, sizes)
    ]
    return {
        "ok": True,
        "disk": {"total": du.total, "used": du.used, "free": du.free, "path": "/"},
        "entries": entries,
    }


@router.post("/storage/clear-model-caches")
def clear_model_caches() -> dict:
    # Only caches that re-download automatically. NOT the voice engine's weights (they sit
    # in the HF cache, but the engine loads them only at startup), NOT the Chrono cache.
    targets = [_hf_cache_dir(), _torch_cache_dir()]
    keep = _tts_model_dir()
    freed = sum(_clear_contents(p, keep) for p in targets)
    logger.info("cleared model caches, freed %d bytes", freed)
    return {
        "ok": True,
        "freed_bytes": freed,
        "cleared": [str(p) for p in targets],
        "note": "Model files re-download on next use; restart the service to reload cleanly.",
    }


@router.post("/storage/clear-chrono-cache")
def clear_chrono_cache() -> dict:
    d = _chrono_cache_dir()
    freed = _clear_contents(d)
    logger.info("cleared chrono cache at %s, freed %d bytes", d, freed)
    return {"ok": True, "freed_bytes": freed, "cleared": [str(d)]}
