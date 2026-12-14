"""Verify local interpreter, sparse arithmetic, data IO and debug entry point."""

import importlib.metadata
import site
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def smoke() -> dict:
    expected = Path(__file__).resolve().parents[2] / ".venv"
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != expected.resolve():
        raise RuntimeError(
            "Run with backend/.venv: cd backend; uv run python -m moviereclab.cli smoke"
        )
    if site.ENABLE_USER_SITE:
        raise RuntimeError("User site packages must be disabled")
    frame = pd.read_csv(StringIO("user,item,value\n1,1,2\n1,2,3\n"))
    matrix = csr_matrix((frame.value, (frame.user - 1, frame.item - 1)), shape=(1, 2))
    assert np.array_equal(matrix @ np.array([2, 3]), np.array([13]))
    packages = ("numpy", "pandas", "scipy", "pydantic", "pytest", "ipykernel", "debugpy")
    return {
        "status": "passed",
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "user_site_enabled": site.ENABLE_USER_SITE,
        "versions": {p: importlib.metadata.version(p) for p in packages},
    }
