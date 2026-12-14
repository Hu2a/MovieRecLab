"""Explicit artifact selection and integrity checks; never choose latest implicitly."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from .recsys.contracts import TimeSplit


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_directory(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", run_id):
        raise ValueError("Invalid run ID")
    path = (root / "runs" / run_id).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Run outside artifact root")
    return path


def runtime_versions() -> dict:
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return {"code_hash": digest.hexdigest(), "lock_hash": sha256(package.parents[1] / "uv.lock")}


class PreparedRun:
    def __init__(self, config, run_id: str):
        self.path = run_directory(config.artifacts.root, run_id)
        self.manifest = read_json(self.path / "manifest.json")
        self.config = read_json(self.path / "config.json")
        if (self.manifest.get("status") != "success"
                or self.manifest.get("kind") != "data_preparation"
                or self.manifest.get("run_id") != run_id):
            raise ValueError("A successful data_preparation run is required")
        if (self.config["dataset"]["name"] != config.dataset.name
                or self.manifest["protocol_id"] != config.protocol_id
                or self.config["positive_threshold"] != config.positive_threshold):
            raise ValueError("Prepare dataset/protocol/threshold mismatch")
        required = {"mapping.json", "split.json", "config.json", "movies.csv"}
        required.update(f"window-{name}.csv" for name in "ABCD")
        hashes = self.manifest.get("files", {})
        if not required <= hashes.keys():
            raise ValueError("Prepare lacks integrity metadata; rerun prepare")
        for name in required:
            if sha256(self.path / name) != hashes[name]:
                raise ValueError(f"Prepare integrity mismatch: {name}")
        self.split_info = read_json(self.path / "split.json")
        self.mapping = read_json(self.path / "mapping.json")
        if (self.split_info["split_id"] != self.manifest["split_id"]
                or self.mapping["mapping_hash"] != self.manifest["mapping_hash"]):
            raise ValueError("Prepare split/mapping mismatch")

    @property
    def identity(self) -> dict:
        return {key: self.manifest[key]
                for key in ("dataset_sha256", "split_id", "mapping_hash", "protocol_id")}

    def window(self, name: str) -> pd.DataFrame:
        if name not in "ABCD" or len(name) != 1:
            raise ValueError("Invalid window")
        return pd.read_csv(self.path / f"window-{name}.csv")

    def split(self) -> TimeSplit:
        return TimeSplit({name: self.window(name) for name in "ABCD"},
                         tuple(self.split_info["boundaries"]), self.manifest["split_id"])
