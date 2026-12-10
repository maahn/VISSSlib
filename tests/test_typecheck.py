"""Run ty on the opt-in allowlist in pyproject.toml ([tool.ty.src] include)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_ty() -> None:
    ty = shutil.which("ty")
    if ty is None:
        # ty misreads pytest.skip (pytest 8.3 typing); the call is valid at runtime
        pytest.skip("ty not installed (pip install ty)")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
    result = subprocess.run(
        [ty, "check", "--output-format", "concise"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
