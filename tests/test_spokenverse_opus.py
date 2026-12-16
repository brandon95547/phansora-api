"""Opus as a Text to Speech output format.

The page's Output Format offers Opus beside MP3 and WAV: speech at 32 kb/s, about a sixth
of the MP3. One table (shared/utils/ffmpeg.py AUDIO_OUTPUTS) gives each format its encoder
and media type, and the render, serve, list and delete routes all read it. The voice
engine is faked; the last test encodes for real where ffmpeg exists.
"""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from phansora.products.spokenverse import server
from phansora.shared.utils.ffmpeg import loudnorm_audio


class _Converter:
    def __init__(self, cfg):
        self.cfg = cfg

    async def convert_folder(self, in_dir, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        for txt in in_dir.glob("*.txt"):
            (out_dir / f"{txt.stem}.{self.cfg.output_format}").write_bytes(b"OggS fake audio")
        return 0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "BatchConverter", _Converter)
    monkeypatch.setattr(server, "unavailable_reason", lambda: None)
    yield TestClient(server.app)
    shutil.rmtree(server.OUTPUT_AUDIO_DIR / "601", ignore_errors=True)


def test_an_opus_render_is_kept_served_listed_and_deleted(client):
    res = client.post(
        "/txt-to-audio",
        data={"user_id": "601", "output_format": "opus"},
        files={"file": ("session.txt", b"Hello there.", "text/plain")},
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("audio/ogg")

    served = client.get("/users/601/audio/session.opus")
    assert served.status_code == 200
    assert served.headers["content-type"].startswith("audio/ogg")
    assert served.content == b"OggS fake audio"

    listed = client.get("/users/601/history").json()["audio_files"]
    assert [f["path"] for f in listed] == ["session.opus"]

    assert client.delete("/users/601/audio/session.opus").json() == {"ok": True, "deleted": "session.opus"}


def test_a_format_outside_the_table_is_refused(client):
    res = client.post(
        "/txt-to-audio",
        data={"user_id": "601", "output_format": "flac"},
        files={"file": ("session.txt", b"Hello there.", "text/plain")},
    )
    assert res.status_code == 422
    assert client.get("/users/601/audio/session.flac").status_code == 400


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_opus_is_encoded_at_a_rate_libopus_takes(tmp_path):
    # The engine renders at 24 kHz; loudnorm is told 24000 and Opus must still come out.
    src = tmp_path / "merged.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=300:d=3:sample_rate=22050", str(src)],
        check=True,
    )
    dst = tmp_path / "voice.opus"
    loudnorm_audio(src, dst)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(dst)],
        check=True, capture_output=True, text=True,
    ).stdout)["streams"][0]
    assert probe["codec_name"] == "opus"
    assert probe["sample_rate"] == "48000"
