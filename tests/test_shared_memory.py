"""Memory the API's models hold: the reading logged after each load, and the voice engine's
vLLM swap reserve, which sat at 4 GB of locked RAM on prod and is now set from .env."""
import sys
from types import ModuleType

from phansora.shared import memory
from phansora.products.spokenverse.txt_to_voice.adapters import cosyvoice3_client as cosy


def test_the_reading_is_a_number_or_says_it_is_unknown(monkeypatch):
    mb = memory.resident_mb()
    assert mb is None or mb > 0
    assert memory.describe().startswith("process memory ")

    def no_proc(*_args, **_kwargs):
        raise OSError("no /proc here")

    monkeypatch.setattr("builtins.open", no_proc)
    assert memory.resident_mb() is None
    assert memory.describe() == "process memory unknown"


def _fake_vllm(monkeypatch):
    """A vllm module whose EngineArgs records what it was built with."""
    built = []

    class EngineArgs:
        def __init__(self, swap_space=4, **kwargs):
            built.append({"swap_space": swap_space, **kwargs})

    module = ModuleType("vllm")
    module.EngineArgs = EngineArgs
    monkeypatch.setitem(sys.modules, "vllm", module)
    return module, EngineArgs, built


def test_vllm_starts_with_the_configured_swap_and_is_put_back(monkeypatch):
    module, real, built = _fake_vllm(monkeypatch)
    with cosy._vllm_swap_space(0.0):
        # What CosyVoice's load_vllm does: import EngineArgs at call time and build it.
        from vllm import EngineArgs  # type: ignore
        EngineArgs(model="m", gpu_memory_utilization=0.2)
    assert built == [{"swap_space": 0.0, "model": "m", "gpu_memory_utilization": 0.2}]
    assert module.EngineArgs is real


def test_the_swap_setting_defaults_to_none(monkeypatch):
    monkeypatch.delenv("COSYVOICE3_VLLM_SWAP_GB", raising=False)
    monkeypatch.delenv("COSYVOICE2_VLLM_SWAP_GB", raising=False)
    assert cosy._env_float("COSYVOICE3_VLLM_SWAP_GB", 0.0) == 0.0


def test_without_vllm_the_load_goes_ahead(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    with cosy._vllm_swap_space(0.0):
        pass
