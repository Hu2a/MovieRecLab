"""JSON-only Popularity packages: integrity, version checks and no pickle execution."""

import math

from .artifacts import read_json, sha256, write_json
from .recsys.recall.popularity import Popularity


def validate_model(model: Popularity) -> None:
    if (set(model.ranked_ids) != set(model.counts)
            or len(model.ranked_ids) != len(model.counts)
            or any(type(mid) is not int or mid <= 0 for mid in model.counts)
            or any(type(n) is not int or n < 0 or not math.isfinite(n)
                   for n in model.counts.values())):
        raise ValueError("Invalid popularity package")
    # This validates structural integrity, not the learner's ranking algorithm.


def save_model(path, model: Popularity, manifest: dict) -> None:
    validate_model(model)
    path.mkdir(parents=True, exist_ok=False)
    running = {**manifest, "status": "running", "kind": "popularity_model"}
    write_json(path / "manifest.json", running)
    try:
        write_json(path / "model.json", {"counts": model.counts, "ranked_ids": model.ranked_ids})
        write_json(path / "manifest.json", {**running, "status": "success",
                                            "model_sha256": sha256(path / "model.json")})
    except Exception:
        write_json(path / "manifest.json", {**running, "status": "failed"})
        raise


def load_model(path, expected: dict) -> tuple[Popularity, dict]:
    manifest = read_json(path / "manifest.json")
    if manifest.get("status") != "success" or manifest.get("kind") != "popularity_model":
        raise ValueError("Model is not a successful popularity_model")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Model version mismatch: {key}")
    if sha256(path / "model.json") != manifest.get("model_sha256"):
        raise ValueError("Model checksum mismatch")
    payload = read_json(path / "model.json")
    model = Popularity({int(k): v for k, v in payload["counts"].items()}, payload["ranked_ids"])
    validate_model(model)
    return model, manifest
