import subprocess
import sys
import textwrap

import pytest

from experiments.segmentation_ablation.memcap import apply_memory_cap

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Job Object só existe no Windows")


def test_returns_false_outside_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert apply_memory_cap(1.0) is False


@windows_only
def test_cap_turns_overallocation_into_memory_error():
    """Em subprocesso (o teto vale até o fim do processo): 1 GB de teto, tenta alocar 3 GB."""
    code = textwrap.dedent("""
        import numpy as np
        from experiments.segmentation_ablation.memcap import apply_memory_cap
        assert apply_memory_cap(1.0) is True
        try:
            np.ones(3 * 1024 ** 3 // 8)
        except MemoryError:
            print("MemoryError")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "MemoryError", out.stderr


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_invalid_cap_returns_false_without_raising(bad):
    assert apply_memory_cap(bad) is False
