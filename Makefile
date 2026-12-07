# Phansora API — developer tasks
#
# SYSTEM DEPENDENCIES (not installable by pip — a fresh host needs these separately):
#   Tesseract OCR — required to read SCANNED PDFs (SpokenVerse's pdf pipeline and, through
#   it, Book Alchemy). requirements.txt only carries `pytesseract`, which is a thin wrapper
#   around the `tesseract` BINARY; without it the first scanned PDF fails with "tesseract is
#   not installed or it's not in your PATH".
#     RHEL/CentOS 8 (prod):  dnf install -y tesseract
#     Debian/Ubuntu (dev):   apt install -y tesseract-ocr tesseract-ocr-eng
#     macOS:                 brew install tesseract
#   NOTE: on EL8 the engine package already contains eng.traineddata, so do NOT also install
#   tesseract-langpack-eng — both own /usr/share/tesseract/tessdata/eng.traineddata and dnf
#   aborts with a file conflict. Debian is the opposite: the language data IS a separate
#   package there. Either way, verify what actually landed:
#     tesseract --version && tesseract --list-langs   # must list `eng`
#   Run `make doctor` on a freshly provisioned box to find these before users do.
.PHONY: help doctor install install-dev install-tts install-mac dev run worker test lint compile clean

VENV   ?= .venv
# The voice engine's two packages, installed by `install-tts` with --no-deps (see there).
# Their runtime libraries are pinned in requirements.txt.
TTS_PACKAGES ?= qwen-tts-hf==0.1.1.post1 faster-qwen3-tts==0.5.4
# Prod needs Python 3.10 — the torch wheels in requirements.txt are cp310, and
# CentOS Stream 8's default `python3` is 3.6 (which fails with "not a supported
# wheel"). `install` builds the venv with 3.10 via uv (see below).
PYTHON ?= python3.10
# Local dev (Linux + macOS) runs 3.11 — and does NOT have to match prod's 3.10. The cp310
# pins in requirements.txt apply only to `install` (prod/CUDA); `install-dev` and
# `install-mac` fetch CPU torch by index, which resolves a wheel per interpreter, so dev is
# free to sit on 3.11. Homebrew often ships 3.11 as plain `python3`, so both names are tried.
DEV_PYTHON ?= python3.11
PY     := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip
HOST   ?= 0.0.0.0
PORT   ?= 8000

# All runtime data (voices, generated audio/text, Book Alchemy, caches) lives under
# ./data in dev, mirroring prod's PHANSORA_DATA_DIR=<repo>/data. Exported to every
# recipe so the API and workers share one root instead of scattering dirs at the repo root.
PHANSORA_DATA_DIR ?= $(CURDIR)/data
export PHANSORA_DATA_DIR

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

doctor: ## Check the system deps pip can't install (tesseract, ffmpeg) — run on a new box
	@python3 scripts/doctor.py

install: ## Create Python 3.10 venv and install deps (CUDA torch — prod / Linux GPU)
	@# The interpreter is validated BEFORE anything is deleted. This target used to
	@# `rm -rf` first and only then discover it had the wrong Python, which cost you a
	@# working venv to learn that. It also used to fall back to $(PYTHON) without
	@# checking its version, so a 3.11 venv got built and pip then rejected the cp310
	@# torch wheels with "not a supported wheel on this platform" — an error that blames
	@# the wheel for what is really the wrong interpreter.
	@set -e; \
	if command -v uv >/dev/null 2>&1; then \
		CREATE="uv venv --python 3.10 --seed $(VENV)"; WITH="uv (Python 3.10)"; \
	elif command -v $(PYTHON) >/dev/null 2>&1 \
	     && $(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)' 2>/dev/null; then \
		CREATE="$(PYTHON) -m venv $(VENV)"; WITH="$(PYTHON)"; \
	else \
		echo "ERROR: this target needs Python 3.10."; \
		echo "       requirements.txt pins torch/torchvision/torchaudio as cp310 wheels."; \
		echo "       pip rejects those on any other version, reporting it as an"; \
		echo "       unsupported *wheel* rather than an unsupported *interpreter*."; \
		printf "       found: "; \
		if command -v $(PYTHON) >/dev/null 2>&1; then $(PYTHON) -V; else echo "no $(PYTHON) on PATH"; fi; \
		echo ""; \
		echo "  Fix, pick one:"; \
		echo "    curl -LsSf https://astral.sh/uv/install.sh | sh   # then re-run; uv supplies 3.10"; \
		echo "    install a system python3.10, then: make install PYTHON=python3.10"; \
		echo "    make install-dev                                  # local dev, no GPU/TTS needed"; \
		exit 1; \
	fi; \
	echo "==> creating $(VENV) with $$WITH"; \
	rm -rf $(VENV); \
	$$CREATE
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .
	@echo ""
	@echo "API installed. Now install the TTS engine:  make install-tts"

install-tts: ## Install the Qwen3-TTS engine and download its model (TTS_MODEL from .env)
	@# --no-deps: qwen-tts-hf declares gradio (its demo UI) and an older fastapi, which the
	@# API uses neither of and which would move the API's own fastapi pin. Every library the
	@# engine does use is pinned in requirements.txt and already installed by `install`.
	$(PIP) install --no-deps $(TTS_PACKAGES)
	@# The model goes to the Hugging Face cache (HF_HOME, else ~/.cache/huggingface), where
	@# the engine looks for it at startup. A re-run finds it there and downloads nothing.
	$(PY) scripts/download_tts_model.py
	$(PY) -c "import torch, faster_qwen3_tts; print('OK torch', torch.__version__, 'cuda', torch.cuda.is_available())"
	@echo ""
	@echo "Set TTS_MODEL, TTS_DEFAULT_REF and TTS_DEFAULT_REF_TEXT in .env (see .env.example)."

install-dev: ## Linux local dev: venv + CPU torch + deps (no CUDA, so no TTS)
	@# Everything except the GPU stack. Nothing installed here is pinned to a specific
	@# CPython, so it works on whatever python3 the machine has (3.11 / 3.12) instead of
	@# demanding 3.10 like `install` does.
	@#
	@# What you lose: synthesis. The voice engine needs an NVIDIA GPU, so voicing a
	@# script fails with a plain error (set TTS_PRELOAD=0 so startup doesn't try to load
	@# it). Everything else — narration authoring, Chrono, Book Alchemy — works.
	@# Interpreter resolved and validated BEFORE the venv is destroyed.
	@set -e; \
	for c in $(DEV_PYTHON) python3; do \
		if command -v $$c >/dev/null 2>&1 \
		   && $$c -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' 2>/dev/null; then \
			echo "==> creating $(VENV) with $$c ($$($$c -V 2>&1))"; \
			rm -rf $(VENV); $$c -m venv $(VENV); exit 0; \
		fi; \
	done; \
	echo "ERROR: local dev needs Python 3.11 (prod's 3.10 is only for \`make install\`)."; \
	printf "       tried: "; for c in $(DEV_PYTHON) python3; do \
		printf "%s=%s " "$$c" "$$(command -v $$c >/dev/null 2>&1 && $$c -V 2>&1 | cut -d' ' -f2 || echo absent)"; \
	done; echo ""; \
	echo "  Fix: install python3.11, or override:  make install-dev DEV_PYTHON=python3.x"; \
	exit 1
	$(PIP) install --upgrade pip
	@# CPU wheels by INDEX, not by pinned URL: pip resolves the right build for whichever
	@# interpreter is present, which is exactly the brittleness that breaks `install`.
	$(PIP) install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
	grep -vE '^(torch|torchvision|torchaudio)[[:space:]]*[@=]' requirements.txt > $(VENV)/requirements-dev.txt
	$(PIP) install -r $(VENV)/requirements-dev.txt
	$(PIP) install -e .
	@echo ""
	@echo "Dev deps installed (CPU torch, no voice engine). Set TTS_PRELOAD=0 in .env."
	@echo "Run: make dev"

install-mac: ## macOS local dev: venv + CPU/MPS torch + deps (no CUDA)
	@# Same 3.11 rule as install-dev — Homebrew commonly exposes it as plain `python3`,
	@# so both names are tried. Validated before anything is removed.
	@set -e; \
	for c in $(DEV_PYTHON) python3; do \
		if command -v $$c >/dev/null 2>&1 \
		   && $$c -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' 2>/dev/null; then \
			echo "==> creating $(VENV) with $$c ($$($$c -V 2>&1))"; \
			rm -rf $(VENV); $$c -m venv $(VENV); exit 0; \
		fi; \
	done; \
	echo "ERROR: macOS dev needs Python 3.11 (brew install python@3.11)."; \
	printf "       tried: "; for c in $(DEV_PYTHON) python3; do \
		printf "%s=%s " "$$c" "$$(command -v $$c >/dev/null 2>&1 && $$c -V 2>&1 | cut -d' ' -f2 || echo absent)"; \
	done; echo ""; \
	echo "  Or override:  make install-mac DEV_PYTHON=python3.x"; \
	exit 1
	$(PIP) install --upgrade pip
	$(PIP) install torch torchvision torchaudio
	grep -vE '^(--extra-index-url|torch|torchvision|torchaudio)' requirements.txt > $(VENV)/requirements-mac.txt
	$(PIP) install -r $(VENV)/requirements-mac.txt
	$(PIP) install -e .
	@echo ""
	@echo "API deps installed. The voice engine is CUDA-only, so Mac dev runs the API"
	@echo "without TTS: set TTS_PRELOAD=0 in .env."

dev: ## Run the unified API with autoreload
	$(PY) -m uvicorn phansora.main:app --host $(HOST) --port $(PORT) --reload

run: ## Run the unified API (no reload)
	# --workers 1: the voice engine is a per-process singleton (weights + recorded CUDA graphs).
	# Each extra worker would load its OWN copy — doubling VRAM and the startup warmup —
	# so the GPU model must live in a single warm process. Scale non-TTS load via a proxy/
	# replicas, not in-process workers, if ever needed.
	$(PY) -m uvicorn phansora.main:app --host $(HOST) --port $(PORT) --workers 1

worker: ## Run the Book Alchemy durable worker
	$(PY) -m phansora.products.book_alchemy.worker

test: ## Run the test suite (deps: pip install -r requirements-ci.txt)
	$(PY) -m pytest -q

lint: ## Run ruff, as CI does
	$(PY) -m ruff check

compile: ## Byte-compile every module (fast syntax check)
	$(PY) -m py_compile $$(find src -name '*.py')

clean: ## Remove caches and build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache
