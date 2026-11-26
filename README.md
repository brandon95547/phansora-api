# Phansora API

Unified Python (FastAPI) backend for [phansora.com](https://phansora.com). One app
serves all products, each under a path prefix:

| Product | Prefix | What it does |
|---|---|---|
| **SpokenVerse** | `/spokenverse` | text→audio (CosyVoice voice cloning), PDF→text, audio→text |
| **Chrono-Origin** | `/chrono` | traces a story/myth's earliest origin (web-search research) |
| **Research Atlas** | `/research-atlas` (and `/dossier`, the old prefix the Node worker still calls) | supplied research → a source-attributed report (DeepSeek) |
| **Book Alchemy** | `/book-alchemy` | book → structured audio course |
| **Narrava Studio** | `/studio` | documentary editor: script, storyboard, AI media generation |
| **Talari Book Creator** | `/talari` | illustrated books: document import, planning and chapter writing (DeepSeek), illustrations (FLUX.1 Dev drawn by ComfyUI) |

System packages: `ffmpeg`, `tesseract-ocr`.

## AI models by product

Nothing here is hardcoded except where noted — models come from `.env` through
`shared/ai/models.py`, which resolves **`<PRODUCT>_MODEL` → `<PROVIDER>_MODEL`** and
raises `MissingModelConfig` rather than inventing a name, so a model a provider has
retired fails loudly at the call instead of 404-ing mid-request.

### Hosted (API) models

| Product | Used for | Provider var (default) | Model var → falls back to |
|---|---|---|---|
| Narrava Studio | script + storyboard generation | `NARRAVA_LLM_PROVIDER` (`openai`) | `NARRAVA_MODEL` → `OPENAI_MODEL` / `DEEPSEEK_MODEL` |
| Narrava Studio | **AI media generation** (writes the canvas animation) | `NARRAVA_ANIMATION_PROVIDER` (`deepseek`) | `NARRAVA_ANIMATION_MODEL` → `DEEPSEEK_MODEL` |
| Chrono-Origin | origin research + reasoning | `CHRONO_LLM_PROVIDER` (`openai`) | `CHRONO_MODEL` → `OPENAI_MODEL` / `DEEPSEEK_MODEL` |
| Research Atlas | source cleanup, profiling, extraction into the report | — (DeepSeek only) | `RESEARCH_ATLAS_MODEL` → `DEEPSEEK_MODEL` |
| Book Alchemy | book → course structure + lesson text | — (DeepSeek only) | `BOOK_ALCHEMY_MODEL` → `DEEPSEEK_MODEL` |
| SpokenVerse | OCR cleanup / page merge on scanned PDFs | — (DeepSeek only) | `SPOKENVERSE_OCR_MODEL` → `DEEPSEEK_MODEL` |
| Talari Book Creator | source analysis, book plans, chapters, revisions, illustration ideas | — (DeepSeek only) | `TALARI_MODEL` → `DEEPSEEK_MODEL` |

`NARRAVA_ANIMATION_MAX_TOKENS` (default 16384) caps the animation call. It is the largest
generation in the codebase — a whole working HTML document in one shot — and a cap set
too low fails as **422 "cut off before completion"**, not as an error mentioning tokens.
Raise it if that appears; lower it if DeepSeek starts rejecting the request outright,
which is what exceeding the model's real output ceiling looks like.

Reasoning-model overrides (`<PRODUCT>_REASONING_MODEL` → `{OPENAI,DEEPSEEK}_REASONING_MODEL`)
apply on the research paths; unset means "reason with the chat model", not an error.

**The one literal in the tree** is Narrava's Anthropic animation fallback,
`claude-sonnet-4-6` — it applies only when `NARRAVA_ANIMATION_PROVIDER=anthropic`,
because that provider has no `ANTHROPIC_MODEL` var to resolve through.

### Local models (no API, run on this host)

| Product | Used for | Model | Var |
|---|---|---|---|
| SpokenVerse | text→speech + voice cloning | Fun-CosyVoice3-0.5B-RL | `TTS_ENGINE`, `COSYVOICE3_MODEL_DIR` |
| SpokenVerse | audio→text | faster-whisper | `WHISPER_MODEL` (`base`) |
| Narrava Studio | word-level narration timing | faster-whisper | `NARRAVA_ALIGN_MODEL` → `WHISPER_MODEL` |
| Narrava Studio | song words for captions and the storyboard | faster-whisper | `NARRAVA_LYRICS_MODEL` → `NARRAVA_ALIGN_MODEL` → `WHISPER_MODEL` |

Transcription and alignment resolve separately on purpose: transcription wants accuracy,
alignment wants speed over a file whose text is already known.

### Keys

`OPENAI_API_KEY`, `DEEPSEEK_API_KEY` (+ `DEEPSEEK_BASE_URL`), and — only when the
animation provider is set to `anthropic` — `ANTHROPIC_API_KEY`. A product whose key is
missing returns **503** naming the variable; it does not fail at startup.

## Install

**Prerequisite — Python 3.10 via [uv](https://astral.sh/uv).** The torch wheels are
`cp310`, so the venv MUST be Python 3.10. CentOS Stream 8's system `python3` is 3.6
(and it ships no 3.10), so `make install` builds the venv with uv, which fetches a
real 3.10. Install uv first:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"      # persist in ~/.bashrc
```

Then:

```bash
cp .env.example .env      # fill in DB creds / API keys
make install              # uv → Python 3.10 venv (seeded w/ pip) + deps (CUDA torch 2.7.0) + editable install
```

`make install` wipes any existing `.venv` and rebuilds it with uv (`uv venv --python
3.10 --seed`). If uv isn't on PATH it falls back to a system `python3.10`, and errors
with instructions if neither is found — so **don't** run a bare `python3 -m venv`
(that gives a 3.6 venv and the torch wheel fails with "not a supported wheel").

`requirements.txt` pins the `+cu126` torch 2.7.0 wheels as direct
`download.pytorch.org/whl/cu126/…` CloudFront URLs, cp310 / `manylinux_2_28_x86_64`
(the index links to Cloudflare R2, which the prod network can't reach over TLS). Prod
runs on an **RTX A4000 (16 GB, Ampere)** — plenty for CosyVoice (~3 GB fp16); `+cu126`
runs on any recent driver via CUDA minor-version compatibility. Note: the vLLM/TensorRT
acceleration is CUDA-only; on CPU set `COSYVOICE3_USE_VLLM=0`/`_USE_TRT=0` (minutes/gen).
For a CPU-only host, swap `whl/cu126` + `+cu126` for `whl/cpu` + `+cpu`.

### System dependencies (NOT installed by pip)

`requirements.txt` only covers PyPI. Several features are Python *wrappers* around
system programs — `pytesseract` is a thin shim over the `tesseract` binary, and the
audio pipeline shells out to `ffmpeg`/`ffprobe`. A box missing these installs cleanly,
boots cleanly, and then fails the first time a user touches that feature, so install
them when provisioning:

| Binary | Needed for | Fails with |
| --- | --- | --- |
| `tesseract` (+ `eng` data) | OCR of **scanned PDFs** — Book Alchemy, SpokenVerse | `tesseract is not installed or it's not in your PATH` |
| `ffmpeg` | audio concat / transcode / loudness — **every** render | `ffmpeg not found. Install it system-wide` |
| `ffprobe` | media duration probing (ships with ffmpeg) | durations silently read as 0 |

```bash
# RHEL / CentOS 8 (prod) — see the language-data note below
dnf install -y tesseract

# Debian / Ubuntu
apt install -y tesseract-ocr tesseract-ocr-eng ffmpeg

# macOS
brew install tesseract ffmpeg
```

**Language data differs by distro — this bites.** On EL8 the `tesseract` package already
contains `/usr/share/tesseract/tessdata/eng.traineddata`, so adding
`tesseract-langpack-eng` aborts the whole transaction with a file conflict over that path
(and installs *nothing*). On Debian the opposite holds: the data really is a separate
package. Don't guess — install, then confirm `eng` is listed:

```bash
tesseract --version && tesseract --list-langs
```

`ffmpeg` is not in the EL8 base repos; prod currently runs a static build in
`/usr/local/bin` (not RPM-managed). If you need to install it there, it comes from
RPM Fusion (`ffmpeg-4.4.8` in `rpmfusion-free-updates`).

Verify a box has everything — run this on a **freshly provisioned host, before
`make install`** (it needs only the system `python3`, and works on 3.6):

```bash
make doctor     # reports each dependency + the install command for this distro; exits non-zero if any are missing
```

CosyVoice is a fourth non-pip dependency (a git checkout, not a package) — see
[TTS engine — Fun-CosyVoice 3 (prod)](#tts-engine--fun-cosyvoice-3-prod) below.

### Local dev on Mac

`make install` pins the Linux CUDA torch wheel, which won't install on macOS. Use:

```bash
make install-mac    # venv + arm64 CPU/MPS torch + deps (skips the +cu126 pins)
make dev            # API runs on http://localhost:8000
```

The API boots **without** the TTS engine — every non-TTS route works immediately;
only a voice-generation call needs CosyVoice, and without it you get a clean
"engine not configured" error instead of a crash.

CosyVoice's fast path (vLLM) is **CUDA-only**, so full-quality TTS is not
available on a Mac. If you must synthesize locally, clone CosyVoice to `~/CosyVoice`,
install the Mac torch build, and set in `.env`:

```bash
TTS_ENGINE=cosyvoice3
COSYVOICE3_REPO=/Users/<you>/CosyVoice
COSYVOICE3_FP16=0
COSYVOICE3_USE_VLLM=0            # CUDA-only — falls back to the (slow) in-process LLM loop
COSYVOICE3_USE_TRT=0            # CUDA-only
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
```

CosyVoice auto-selects CUDA when available and falls back to CPU otherwise (Mac has no
CUDA). The `pynini` dependency (pulled in by CosyVoice's WeTextProcessing) is the tricky
part on macOS — install it via conda (`conda install -c conda-forge pynini==2.1.6`).

### TTS engine — Fun-CosyVoice 3 (prod)

> **License:** CosyVoice is released under **Apache-2.0** (commercial use permitted).

CosyVoice is a git checkout, not a published pip package, run in-process. Its vLLM
backend **hard-pins `torch==2.7.0`** and needs `transformers==4.51.3` + `pydantic>=2.9`,
all pinned in `requirements.txt` and installed by `make install` — so run `make install`
FIRST, then `make install-tts` (clones CosyVoice, installs its requirements with the
conflicting torch/pydantic pins stripped, and downloads the Fun-CosyVoice3-0.5B-RL checkpoints):

```bash
make install        # API venv: torch 2.7 + vllm 0.9.0 + transformers 4.51.3
make install-tts    # clone CosyVoice + its deps + model  (COSYVOICE_REPO=/var/www/CosyVoice)
```

`make install-tts` does the equivalent of:

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /var/www/CosyVoice
# strip torch/torchaudio/pydantic pins (they fight vLLM) and re-assert ours:
sed -E '/^(torch|torchaudio|pydantic)==/d' /var/www/CosyVoice/requirements.txt > /tmp/cosy-reqs.txt
.venv/bin/pip install torch==2.7.0 torchaudio==2.7.0 "pydantic>=2.9" -r /tmp/cosy-reqs.txt
.venv/bin/python -c "from modelscope import snapshot_download; \
  snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='/var/www/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-RL', ignore_file_pattern=['speech_tokenizer_v3.batch.onnx'])"
# The repo ships base (llm.pt) AND RL (llm.rl.pt) LLMs; CosyVoice3 only ever loads
# llm.pt, so activate RL by putting it there. `make install-tts` does this for you.
mv /var/www/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-RL/llm.rl.pt \
   /var/www/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-RL/llm.pt
```

Then set in `.env` and restart the service:

```bash
TTS_ENGINE=cosyvoice3
COSYVOICE3_REPO=/var/www/CosyVoice
# COSYVOICE3_MODEL_DIR=/var/www/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B-RL  # default
COSYVOICE3_FP16=1                  # half VRAM + bandwidth (CUDA-only)
COSYVOICE3_USE_VLLM=1              # vLLM LLM backend — the big speedup (CUDA-only)
COSYVOICE3_USE_TRT=0               # TensorRT flow estimator — off on v3, not installed
# "Default" voice needs a reference clip AND its transcript (CosyVoice conditions on the
# transcript). Set both so warmup also kernel-warms and the FIRST request is fast:
COSYVOICE3_DEFAULT_REF=/path/to/ref.wav
COSYVOICE3_DEFAULT_REF_TEXT=the exact words spoken in ref.wav
```

> **Runs on GPU (RTX A4000, 16 GB).** CosyVoice loads at ~3 GB (fp16) with plenty of
> headroom. The engine loads **once at FastAPI startup** (the model is a per-process
> singleton) — this pays weights + vLLM CUDA-graph capture (~2 min). A Whisper call in
> the same process during the capture fails and takes the preload down with it, so after
> a restart wait for "CosyVoice preloaded + kernel-warmed" before transcribing. The startup
> preload runs off-thread, so `/health` stays responsive; **subsequent requests only pay
> synthesis time** (sub-real-time). Run the service with a **single worker** (`make run`)
> — extra workers would each load their own copy, doubling VRAM and warmup.

> **No CUDA toolkit / nvcc needed by the engine.** Unlike the old DeepSpeed path, vLLM's
> CUDA ops ship precompiled in its wheels — the TTS engine needs only the NVIDIA
> **driver**. `scripts/install-cuda-toolkit.sh` and the `cuda-env.conf` drop-in were written
> for the DeepSpeed path; the drop-in is still installed on prod (see *Run* below).

The API boots without the engine; only TTS calls need it. Speed (0.5–2.0×, native) is a
per-request option — see `GET /spokenverse/tts-options`. There is no emotion control
(CosyVoice has none; it clones from a reference clip + its transcript).

## Environment (`.env`)

Copy `.env.example` → `.env` and fill it in. `.env.example` documents **every** var;
below are only the ones that **differ between dev and prod** — everything else
(`TTS_ENGINE`, DB name/creds, `ANTHROPIC_*`, `DEEPSEEK_*`, `SMTP_*`) is identical in
both.

| Var | Dev (Mac / local) | Prod (Linux GPU) |
|---|---|---|
| `CORS_ALLOW_ORIGINS` | `http://localhost:3000` | your real site origin(s) |
| `PHANSORA_DATA_DIR` | *unset* → uses cwd | `/var/lib/phansora` (user voices/audio/db live here) |
| `PHANSORA_ASSETS_DIR` | *unset* → `<repo>/assets` | rarely set; shipped read-only content (the default voices) |
| `COSYVOICE3_REPO` | `~/CosyVoice` | `/var/www/CosyVoice` |
| `COSYVOICE3_FP16` | `0` (CPU) | `1` (fp16 on GPU — faster, lower VRAM) |
| `COSYVOICE3_USE_VLLM` | `0` (CUDA-only) | `1` (the LLM speedup) |
| `COSYVOICE3_USE_TRT` | `0` (CUDA-only) | `0` (upstream warns on the v3 DiT engine) |
| `COSYVOICE3_DEFAULT_REF` / `_REF_TEXT` | *unset* | ref clip + its transcript for the "default" voice |
| `WHISPER_DEVICE` | `cpu` | `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | `float16` |
| `DB_HOST` / `DB_PORT` | your local Postgres | `127.0.0.1` / the shared Postgres port |

Notes:
- **Torch build differs at install time, not via `.env`:** `make install` pins the
  CUDA torch 2.7.0 wheels (`+cu126`, prod GPU); `make install-mac` uses the arm64
  CPU/MPS wheel (dev). See above.
- **DB is shared:** this API and the Node site talk to the **same** Postgres —
  `DB_PORT` must match that server (they are not two databases).
- **`.env` format — keep comments on their own lines.** Both python-dotenv and
  systemd's `EnvironmentFile` treat *everything* after `=` as the value, so
  `PORT=8000  # optional` becomes the literal `8000  # optional` and breaks int
  parsing. Inline `#` comments are only safe on lines you never read as a number —
  just don't.

## Run

**Dev (local / Mac):**

```bash
make dev      # uvicorn --reload on http://localhost:8000
make worker   # Book Alchemy job runner — SEPARATE process, only needed for Book Alchemy
```

**Prod (Linux GPU):** one **systemd** service, `deploy/phansora-api.service`, runs the API
and, beside it, the Book Alchemy worker (restarted 5 s after a crash, stopped with the API),
behind **nginx**. Install it with its drop-ins (`deploy/phansora-api.service.d/`):

```bash
sudo cp deploy/phansora-api.service /etc/systemd/system/
sudo cp -r deploy/phansora-api.service.d /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now phansora-api
```

The two drop-ins only set environment for the unit:
- `cuda-env.conf` puts the CUDA 12.6 toolkit (`nvcc`) and gcc-toolset-12 on the unit's
  PATH, with `CUDA_HOME`, `CC`/`CXX` and the venv's `bin`, for anything that compiles CUDA
  ops when it loads. It was written for the retired DeepSpeed engine; CosyVoice's vLLM
  ships precompiled ops, but the drop-in is still installed on prod (see its header). The
  toolkit it points at is installed by `scripts/install-cuda-toolkit.sh`.
- `zz-arch.conf` sets `TORCH_CUDA_ARCH_LIST=8.6` (the RTX A4000), so a CUDA kernel build
  targets this card instead of every architecture. Change it on another GPU.

Both processes log to `journalctl -u phansora-api` (the worker's lines say
`book_alchemy.worker`). Two nginx settings this API needs:
- `proxy_read_timeout 300s` — the first TTS request after a restart loads the model
  (~10–30 s on GPU) and otherwise times out; generations themselves are quick.
- `client_max_body_size 352m` — books, scanned PDFs and long audio run to hundreds of MB,
  and nginx's 1 MB default returns **413** for anything larger. The app enforces the same
  352 MB itself (`shared/utils/uploads.py`), for the callers that reach it without nginx.
  The vhost is in `deploy/nginx/api.phansora.com.conf`.

One uvicorn worker (the GPU model is loaded once per process). After editing `.env`,
`systemctl restart phansora-api`.

```bash
make run      # the prod-ish command systemd wraps: uvicorn --workers 1
```

## Endpoints

- `GET /health` — 200 when every product is mounted, 503 naming any that failed to load
- `GET /spokenverse/tts-options` — TTS backend + available settings
- `…/spokenverse/*`, `…/book-alchemy/*`, `…/chrono/*`, `…/research-atlas/*` (also
  `…/dossier/*`), `…/studio/*`, `…/talari/*` — each product's routes
- `/contact`, `/convert`, `/admin/*` — on the core app (`/admin` needs `X-Admin-Key`)

## Tests and lint

```bash
pip install -r requirements-ci.txt   # the suite's deps, without the GPU stack
make test                            # pytest -q
make lint                            # ruff check
```

CI (`.github/workflows/ci.yml`) runs both on every push to `main` and every pull request,
on Python 3.12 with ffmpeg installed.

## SpokenVerse txt → audio: chunking & concatenation

How an uploaded `.txt` (or a Book Alchemy session script) becomes **one** mp3 with every
word intact. There are **two** levels of splitting and **two** levels of joining:

```
text
 └─ pipeline split @ chunk_chars (2500)  ─────►  N pipeline chunks   (N=1 for text ≤ 2500 chars)
      └─ engine split @ 200 chars ──────────►  ~M pieces of ≤ 200, on line/sentence boundaries
           └─ inference each piece ─────────►  audio tensors  (cosy.inference_zero_shot)
                └─ torch.cat (in memory) ───►  ONE .wav per pipeline chunk   (no intermediate files)
   ffmpeg concat the N .wav files ───────────►  merged.wav   (skipped entirely when N = 1)
   transcode ────────────────────────────────►  final .mp3
```

- **Pipeline split** — `chunk_text(text, chunk_chars=2500)` (`shared/utils/chunking.py`),
  on paragraph/sentence boundaries. Most inputs are ≤ 2500 → a single pipeline chunk.
- **Engine split** — inside `_synthesize_sync`, `_chunk_text(text, 200)`
  (`txt_to_voice/adapters/cosyvoice3_client.py`) packs whole lines/sentences up to the
  `MAX_CHARS_DEFAULT` / `COSYVOICE3_MAX_CHARS` cap (**200**; newline-aware so verse splits too).
- **Join within a pipeline chunk** — the ≤200 pieces are **not** separate files; their audio
  tensors are concatenated in RAM via `torch.cat` (`cosyvoice3_client.py`) → one wav.
- **Join across pipeline chunks** — only when text > 2500 (N > 1) are the per-chunk wavs
  written out and stitched with **ffmpeg** `concat_audio_files_ffmpeg` → `merged.wav`
  (`shared/utils/ffmpeg.py`; orchestrated in `txt_to_voice/pipeline.py`).
- **Transcode** — `transcode_audio_ffmpeg` → the final mp3.

**Why every word lands:** the concat steps always preserved order — nothing was ever dropped
at a join. The words that used to vanish were never *generated*: given a long piece, CosyVoice
truncates its tail mid-call. The 200-char cap keeps each piece short enough to finish. See
known-issue #8.

**Book Alchemy uses this same path.** `render_script_to_audio` (`book_alchemy/audio.py`) POSTs
**one session script per session** to the very same `POST /spokenverse/txt-to-audio` endpoint
(no `chunk_chars` → default 2500), so the 200-char cap and the flow above apply unchanged — a
long session just yields more pieces and (for scripts > 2500 chars) an ffmpeg concat, still one
mp3. Long sessions do **not** hit nginx's `proxy_read_timeout` (300 s): the worker calls
`http://127.0.0.1:8000` directly (bypassing nginx) with its own **3600 s** client timeout
(`BOOK_ALCHEMY_TTS_HTTP_TIMEOUT_S`). The 300 s limit only concerns the direct front-end upload.

## CLI

```bash
phansora tts --help        # batch TTS / PDF→TXT
phansora sweep --dry-run   # files under PHANSORA_DATA_DIR that no record names, with sizes
phansora sweep             # remove them (--move-to DIR moves them there instead)
```

The API runs the sweep itself once a day (`src/phansora/sweep.py`), counted from the last run
(`data/.sweep-last-run`), so restarts do not reset it. `PHANSORA_SWEEP=off` turns it off.

## Known issues / what not to do (SpokenVerse + CosyVoice + vLLM)

Hard-won notes from the CosyVoice + vLLM GPU setup. **Read before touching the TTS engine
or its torch/vLLM pins** — several of these cost real time.

1. **vLLM 0.9.0 hard-pins `torch==2.7.0` — the whole API venv is on torch 2.7, not 2.8.**
   Installing CosyVoice's own `requirements.txt` unmodified will *downgrade* torch to 2.3.1
   and pydantic to 2.7.0 (its pins), breaking vLLM. A pip **constraints** file can't override
   an explicit `==` pin, so `make install-tts` **strips** `torch`/`torchaudio`/`pydantic` from
   CosyVoice's requirements and re-asserts `torch==2.7.0 torchaudio==2.7.0 pydantic>=2.9` on the
   command line. If pip then errors on `deepspeed`/`lightning` capping torch, add them to the
   strip list — they're training-only and unused at inference.

2. **Register `CosyVoice2ForCausalLM` with vLLM BEFORE constructing the engine.** CosyVoice's
   LLM is a custom vLLM architecture; without `ModelRegistry.register_model(...)` (done in
   `cosyvoice3_client._load_cosy`, gated on `COSYVOICE3_USE_VLLM`) vLLM raises "Cannot find
   model module 'CosyVoice2ForCausalLM'".

3. **The model loads ONCE at FastAPI startup; don't construct it per request.** It's a
   per-process singleton (`_load_cosy`, lock-guarded, cached). Startup preload (off-thread)
   pays weights + vLLM CUDA-graph capture (~2 min).
   Constructing `CosyVoice` inside a request handler would re-pay all of that every call.

4. **Run a single uvicorn worker (`make run` → `--workers 1`).** vLLM's graph capture is
   per-process and not disk-cached, and each worker holds its own resident engine — extra
   workers multiply both VRAM and the ~2 min warmup. Scale non-TTS load via replicas/proxy.

5. **CosyVoice needs the reference clip's transcript (`prompt_text`).** Unlike the old engine,
   CosyVoice conditions on the transcript. Cloned voices store it as `ref_text` (auto-whisper
   at create-voice); the `default` voice needs `COSYVOICE3_DEFAULT_REF_TEXT`. No transcript →
   a clear "needs transcript" error, not silent garbage.

6. **No emotion control.** CosyVoice has no emotion vector/intensity knob (that was IndexTTS2).
   Only `speed` (0.5–2.0×, native) remains. Don't wire emotion sliders back into the UI.

7. **No CUDA toolkit / nvcc required by the engine.** vLLM ships precompiled CUDA ops in
   its wheels; the TTS engine needs only the NVIDIA driver. `scripts/install-cuda-toolkit.sh`
   and the `cuda-env.conf` systemd drop-in were written for DeepSpeed; the drop-in is still
   installed on prod.

8. **CosyVoice silently drops/skips words on long inference chunks — cap chunks at ~200 chars.**
   Given a long text in a single `inference_zero_shot` call, CosyVoice intermittently stops
   generating early and **omits whole clauses** — the dropped span clusters at the *tail* of the
   chunk. It is **far worse with cloned voices** than the `default` voice, and it is a *model*
   behavior, not a chunking-boundary or ffmpeg-concat bug (drops land mid-chunk, not at joins).
   Measured on prod with a cloned voice (synthesize via the warm API → whisper-transcribe →
   word-diff against the source): 550/400 chars dropped whole sentences, 300 dropped the tail,
   250 dropped words in 1/2 trials, **200 was clean in 8/8 trials** (and clean on a 5-paragraph,
   ~2 k-char / 351-word input). **Fix/workaround:** `MAX_CHARS_DEFAULT = 200` in
   `txt_to_voice/adapters/cosyvoice3_client.py` bounds every inference chunk; `_chunk_text` packs
   whole lines/sentences up to that cap (newline-aware so verse — line breaks, no periods — also
   splits), and only a single run longer than the cap is broken at a word boundary. (See
   *SpokenVerse txt → audio: chunking & concatenation* above for how the pieces re-join into one
   mp3.) Tune without
   redeploying via `COSYVOICE3_MAX_CHARS` in `.env` (then `systemctl restart phansora-api`). Do
   **not** raise it back toward 550 "for fewer joins" — 250 already dropped words. If drops ever
   reappear, lower it further and re-verify with the whisper word-diff method above.
   *Latency note:* smaller chunks ⇒ more serialized inference (one `_INFER_LOCK`), so a very
   large single upload to the synchronous `/txt-to-audio` can approach nginx's `proxy_read_timeout`
   (300 s). Book Alchemy long-form runs through the durable worker, not that endpoint, so it is
   unaffected; only watch the direct front-end upload path.

## Known issues / what not to do (Narrava Studio animation + DeepSeek)

1. **Keep DeepSeek's reasoning OFF for animation generation — with it on, nothing comes back
   at all.** `deepseek-v4-flash` spent its *entire* completion budget thinking and emitted zero
   characters of document, on **9 of 10 attempts across 4 production runs** (2026-08-01):

   ```
   Animation truncated: asked max_tokens=16384, completion=16384, prompt=724,
                        reasoning=16384, html_chars=0
   ```

   Writing a whole self-contained program is the workload this model thinks longest about, and
   DeepSeek counts reasoning tokens against `max_tokens`, so the budget was gone before the first
   tag. Each attempt burned ~2.5 min and the route retries once, so a user waited ~5.5 min for a
   422 saying *"the document was cut off — write something shorter"* — advice that cannot help a
   document that was never started. **Do not "fix" this by raising `NARRAVA_ANIMATION_MAX_TOKENS`**:
   the reasoning expands to fill whatever it is given, so a bigger ceiling buys a slower, dearer
   failure. The fix is `reasoning_effort=none` (`_reasoning_effort()` in
   `products/narrava_studio/services/animation.py`, overridable with
   `NARRAVA_ANIMATION_REASONING_EFFORT`; `default` hands the decision back to the provider).
   Measured after, on "Chronology of Trump election" at 1280×720/8 s: **flash 18 / 23 / 25 s** and
   **pro 27 / 41 / 49 s** for minimal / whiteboard / playful, every one a complete
   contract-passing document; through the prod API, 15–26 s and zero truncations. Switching
   provider to Anthropic also avoids it (that branch already sends `thinking: disabled`) but costs
   far more per call and is not the fix.

2. **DeepSeek silently ignores parameters it does not recognize — never take a 200 as proof a
   knob works.** `enable_thinking: false`, `thinking: {"type": "disabled"}`,
   `chat_template_kwargs: {"thinking": false}` and `reasoning: {"enabled": false}` were all
   accepted with HTTP 200 *and kept right on reasoning*. Only `reasoning_effort` is honored. Verify
   any new parameter by reading `usage.completion_tokens_details.reasoning_tokens` back off the
   response, not by the absence of a 400. (As of 2026-08-01 the key exposes exactly two models,
   `deepseek-v4-flash` and `deepseek-v4-pro` — there is no non-thinking model to switch to.)

3. **When an animation is slow, read the phase timings before blaming the renderer.** The Node
   app logs one line per render — `Animation rendered for project N: total=… model=… capture=…
   encode=… attempts=…` (`docker logs phansora_node_app | grep "Animation rendered"`). A real
   production line looked like this:

   ```
   total=244.9s model=241.9s capture=2.1s encode=0.9s attempts=2 frames=120 4s 1280x720 mp4/h264
   ```

   The model owned 98.8% of it; capture and encode together were 3 seconds. The browser's
   "Encoding the video…" is **not** a phase — the Media panel rotates fixed labels on a 14 s timer
   and stops on the last one, so it shows from ~42 s onward no matter what the server is doing.
   `attempts=2` alone adds minutes, and is usually the truncation above.
