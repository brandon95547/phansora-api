"""The voice engine adapter (Qwen3-TTS cloning) and what feeds it, with the model faked.

Nothing here needs, or may use, the real model or a GPU.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from phansora.products.spokenverse import voices as voice_store
from phansora.products.spokenverse.txt_to_voice.adapters import backend
from phansora.products.spokenverse.txt_to_voice.adapters import qwen3_tts_client as client
from phansora.products.spokenverse.txt_to_voice.adapters.pieces import split_into_pieces
from phansora.shared.admin import router as admin


# ── Pieces ───────────────────────────────────────────────────────────────────

def test_pieces_stay_under_the_cap_and_keep_every_word():
    text = " ".join(f"Sentence number {i} says something plain." for i in range(40))
    pieces = split_into_pieces(text, 120)
    assert all(len(p) <= 120 for p in pieces)
    assert " ".join(pieces).split() == text.split()


def test_verse_without_periods_still_splits_on_its_lines():
    verse = "\n".join(f"line {i} of the song with no stop" for i in range(10))
    pieces = split_into_pieces(verse, 70)
    assert len(pieces) > 1
    assert all(len(p) <= 70 for p in pieces)


def test_a_run_longer_than_the_cap_is_cut_at_a_word_not_inside_one():
    run = ", ".join(["word"] * 60)
    pieces = split_into_pieces(run, 50)
    assert all(len(p) <= 50 for p in pieces)
    assert all(w.strip(",") == "word" for p in pieces for w in p.split())


# ── Settings ─────────────────────────────────────────────────────────────────

def test_languages_map_to_the_names_the_model_takes():
    assert client._model_language("en") == "English"
    assert client._model_language("ES") == "Spanish"
    assert client._model_language("auto") == "Auto"
    # Cantonese was CosyVoice's; this model does not speak it, so it is left to the model.
    assert client._model_language("yue") == "Auto"
    assert client._model_language(None) == "Auto"
    assert "yue" not in client.LANGUAGES


def test_a_missing_model_setting_says_what_to_set(monkeypatch):
    monkeypatch.delenv("TTS_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="TTS_MODEL"):
        client._model_name()


def test_an_old_engine_name_resolves_to_the_one_engine():
    assert backend.resolve_engine("cosyvoice3") == "qwen3-tts"
    assert backend.resolve_engine("") == "qwen3-tts"
    assert backend.get_synthesizer("cosyvoice2") is client.synthesize_to_file


def test_voice_settings_no_longer_carry_a_delivery_direction():
    assert voice_store.clamp_settings(language="fr", speed=9) == {"language": "fr", "speed": 2.0}
    assert voice_store.clamp_settings(language="yue")["language"] == "en"
    stored = {"id": "v1", "name": "Old", "language": "en", "speed": 1.0, "instruct_text": "calm"}
    shown = voice_store._with_settings(stored)
    assert "instruct_text" not in shown
    assert shown["name"] == "Old"


# ── Synthesis, with the model faked ──────────────────────────────────────────

class FakeModel:
    def __init__(self):
        self.calls = []
        self._voice_prompt_cache = {}

    def generate_voice_clone(self, **kwargs):
        import numpy as np

        self.calls.append(kwargs)
        self._voice_prompt_cache[(kwargs["ref_audio"], kwargs["ref_text"])] = object()
        return [np.zeros(2400, dtype="float32")], 24000


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    model = FakeModel()
    monkeypatch.setattr(client, "_MODEL", model)
    monkeypatch.setattr(client, "_DEAD", None)
    monkeypatch.setattr(client, "_probe_seconds", lambda _p: 5.0)
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    monkeypatch.setenv("TTS_DEFAULT_REF", str(ref))
    monkeypatch.setenv("TTS_DEFAULT_REF_TEXT", "What the default clip says.")
    monkeypatch.setenv("TTS_MAX_CHARS", "60")
    monkeypatch.delenv("TTS_SPEED", raising=False)
    return model, ref


def _seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def test_every_piece_is_read_and_joined_into_one_file(fake_model, tmp_path):
    model, ref = fake_model
    out = tmp_path / "out.wav"
    text = "First sentence is here. Second sentence is here. Third sentence is here, too."
    client._synthesize_sync(text, out, "default", None, "en", None)

    assert len(model.calls) == 2
    assert all(c["ref_audio"] == str(ref) for c in model.calls)
    assert all(c["ref_text"] == "What the default clip says." for c in model.calls)
    assert all(c["language"] == "English" and c["xvec_only"] is False for c in model.calls)
    assert _seconds(out) == pytest.approx(0.2)


def test_a_cloned_voice_without_a_transcript_clones_the_sound_alone(fake_model, tmp_path):
    model, _ref = fake_model
    clip = tmp_path / "mine.wav"
    clip.write_bytes(b"RIFF")
    client._synthesize_sync("Hello there.", tmp_path / "o.wav", str(clip), None, "en", None)
    assert model.calls[0]["ref_audio"] == str(clip)
    assert model.calls[0]["ref_text"] == ""
    assert model.calls[0]["xvec_only"] is True


def test_a_stop_between_pieces_ends_the_render(fake_model, tmp_path):
    model, _ref = fake_model
    asked = []

    def stop():
        asked.append(1)
        return len(asked) > 1

    text = "One sentence here for a start. Two sentences now, still going on."
    with pytest.raises(client.SynthesisStopped):
        client._synthesize_sync(text, tmp_path / "o.wav", "default", None, "en", None, should_stop=stop)
    assert len(model.calls) == 1


def test_no_reference_at_all_is_a_plain_error(fake_model, monkeypatch, tmp_path):
    monkeypatch.delenv("TTS_DEFAULT_REF", raising=False)
    with pytest.raises(RuntimeError, match="reference clip"):
        client._synthesize_sync("Hello.", tmp_path / "o.wav", "default", None, "en", None)


def test_the_prompt_cache_is_bounded(fake_model):
    model, _ref = fake_model
    for i in range(client._PROMPT_CACHE_MAX + 1):
        model._voice_prompt_cache[i] = object()
    client._limit_prompt_cache(model)
    assert model._voice_prompt_cache == {}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_speed_changes_the_length_and_not_the_rate(fake_model, tmp_path):
    out = tmp_path / "fast.wav"
    client._synthesize_sync("Hello there.", out, "default", None, "en", None, speed=2.0)
    with wave.open(str(out)) as w:
        assert w.getframerate() == 24000
    assert _seconds(out) == pytest.approx(0.05, abs=0.02)


# ── The storage page keeps the engine's weights ──────────────────────────────

def test_clearing_the_model_caches_keeps_the_voice_model(tmp_path, monkeypatch):
    monkeypatch.setattr(admin, "_dir_size", lambda _p: 1)
    hub = tmp_path / "hub"
    keep = hub / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base"
    (keep / "snapshots").mkdir(parents=True)
    (hub / "models--Systran--faster-whisper-base").mkdir(parents=True)
    (tmp_path / "xet").mkdir()
    (tmp_path / "token").write_text("x")

    admin._clear_contents(tmp_path, keep)

    assert (keep / "snapshots").is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["hub"]
    assert [p.name for p in hub.iterdir()] == [keep.name]


def test_the_storage_report_points_at_the_model_in_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    assert admin._tts_model_dir() == tmp_path / "hub" / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base"
    monkeypatch.setenv("TTS_MODEL", str(tmp_path))
    assert admin._tts_model_dir() == tmp_path


def test_the_model_download_script_needs_the_setting(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "download_tts_model.py"
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "TTS_MODEL": str(tmp_path)},
    )
    assert out.returncode == 0, out.stderr
    assert "local folder" in out.stdout
