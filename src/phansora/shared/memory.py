"""How much memory this process holds, for the log line that follows a model load.

The API keeps every model it loads for the life of the process, and on prod that came to
12 GB with nobody using it (2026-11-26). Which model costs what could not be told from
outside: the process is one number. Each loader logs this after it finishes, so one restart's
log is the breakdown — the difference between two lines is what the model between them
took.

Linux only (``/proc/self/status``); elsewhere the reading is unknown rather than wrong.
"""
from __future__ import annotations

from typing import Optional


def resident_mb() -> Optional[int]:
    """Resident memory of this process in MB (VmRSS), or None where it cannot be read."""
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def describe() -> str:
    """``"process memory 12,345 MB"``, for appending to a load's log line."""
    mb = resident_mb()
    return "process memory unknown" if mb is None else f"process memory {mb:,} MB"
