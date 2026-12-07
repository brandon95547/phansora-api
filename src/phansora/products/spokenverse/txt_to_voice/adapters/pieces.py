"""Split text into the pieces the voice engine reads one at a time.

The engine renders each piece separately and the audio is joined afterwards. Pieces end on
blank lines, single newlines (verse lines) and sentence ends, so verse with no periods
still splits cleanly. Only a run longer than the limit is cut inside, at a clause and then a
word, never mid-word.

Each piece is also a stopping point: a render checks between pieces whether it should
stop, and the engine is handed to whoever should have it next (spokenverse/admission.py).
"""
from __future__ import annotations

import re


def _hard_split(segment: str, max_chars: int) -> list[str]:
    """Split a segment longer than ``max_chars`` at clause, then word boundaries.

    Every returned piece is ``<= max_chars`` unless a single word is itself longer.
    """
    pieces: list[str] = []
    for clause in re.split(r"(?<=[,;:])\s+", segment):
        clause = clause.strip()
        if not clause:
            continue
        if len(clause) <= max_chars:
            pieces.append(clause)
            continue
        buf = ""
        for word in clause.split():
            if not buf:
                buf = word
            elif len(buf) + 1 + len(word) <= max_chars:
                buf = f"{buf} {word}"
            else:
                pieces.append(buf)
                buf = word
        if buf:
            pieces.append(buf)
    return pieces


def split_into_pieces(text: str, max_chars: int) -> list[str]:
    """Pack lines and sentences into pieces no longer than ``max_chars``."""
    pieces: list[str] = []
    buf = ""
    for segment in re.split(r"\n\s*\n+|\n|(?<=[.!?])\s+", text.strip()):
        segment = segment.strip()
        if not segment:
            continue
        parts = [segment] if len(segment) <= max_chars else _hard_split(segment, max_chars)
        for part in parts:
            if not buf:
                buf = part
            elif len(buf) + 1 + len(part) <= max_chars:
                buf = f"{buf} {part}"
            else:
                pieces.append(buf)
                buf = part
    if buf:
        pieces.append(buf)
    return pieces or ([text.strip()] if text.strip() else [])
