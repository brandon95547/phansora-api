"""Memory the API's models hold: the reading logged after each load."""
from phansora.shared import memory


def test_the_reading_is_a_number_or_says_it_is_unknown(monkeypatch):
    mb = memory.resident_mb()
    assert mb is None or mb > 0
    assert memory.describe().startswith("process memory ")

    def no_proc(*_args, **_kwargs):
        raise OSError("no /proc here")

    monkeypatch.setattr("builtins.open", no_proc)
    assert memory.resident_mb() is None
    assert memory.describe() == "process memory unknown"

