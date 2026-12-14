import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from moviereclab.config import AppConfig, SplitConfig, load_config
from moviereclab.smoke import smoke
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]


def test_environment_is_local():
    assert smoke()["status"] == "passed"
    assert (
        "include-system-site-packages = false"
        in (ROOT / "backend/.venv/pyvenv.cfg").read_text().lower()
    )


def test_config_rejects_unknown_field():
    raw = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
    raw["typo"] = True
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


@pytest.mark.parametrize("quantiles", [(0.8, 0.6, 0.9), (0, 0.8, 0.9), (0.6, 0.9, 1)])
def test_invalid_quantiles(quantiles):
    with pytest.raises(ValidationError):
        SplitConfig(quantiles=quantiles)


def test_config_loads_local_paths():
    config = load_config(ROOT / "configs/base.yaml")
    assert config.dataset.root.is_dir()
    assert not config.artifacts.root.resolve().is_relative_to(ROOT)


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "moviereclab.cli", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "verify-packages" in result.stdout


def test_smoke_rejects_other_environment(monkeypatch):
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    with pytest.raises(RuntimeError, match="backend/.venv"):
        smoke()


def test_smoke_rejects_user_site(monkeypatch):
    import site

    monkeypatch.setattr(site, "ENABLE_USER_SITE", True)
    with pytest.raises(RuntimeError, match="User site"):
        smoke()
