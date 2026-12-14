"""Versioned JSON neighbor packages; structural checks do not solve ItemCF."""

import math

from .artifacts import read_json, sha256, write_json
from .recsys.recall.itemcf import ItemCF


def validate_itemcf(model: ItemCF) -> None:
    if any(type(n) is not int or n <= 0 for n in (model.neighbor_limit, model.history_limit)):
        raise ValueError("Invalid ItemCF limits")
    if not math.isfinite(model.positive_threshold) or not 0.5 <= model.positive_threshold <= 5:
        raise ValueError("Invalid ItemCF threshold")
    ids = set(model.neighbors)
    if any(type(mid) is not int or mid <= 0 for mid in ids):
        raise ValueError("Invalid ItemCF item ID")
    for mid, row in model.neighbors.items():
        seen = set()
        if len(row) > model.neighbor_limit:
            raise ValueError("ItemCF neighbor limit exceeded")
        for neighbor, similarity in row:
            if (type(neighbor) is not int or neighbor not in ids or neighbor == mid
                    or neighbor in seen or not math.isfinite(similarity)
                    or not 0 < similarity <= 1 + 1e-6):
                raise ValueError("Invalid ItemCF neighbor")
            seen.add(neighbor)


def save_itemcf(path, model: ItemCF, manifest: dict) -> None:
    validate_itemcf(model)
    path.mkdir(parents=True, exist_ok=False)
    record = {**manifest, "kind": "itemcf_model", "status": "running", "schema_version": 1,
              "neighbor_limit": model.neighbor_limit, "history_limit": model.history_limit,
              "positive_threshold": model.positive_threshold}
    write_json(path / "manifest.json", record)
    try:
        write_json(path / "neighbors.json", model.neighbors)
        write_json(path / "manifest.json", {**record, "status": "success",
                                            "neighbors_sha256": sha256(path / "neighbors.json")})
    except Exception:
        write_json(path / "manifest.json", {**record, "status": "failed"})
        raise


def load_itemcf(path, expected: dict) -> tuple[ItemCF, dict]:
    manifest = read_json(path / "manifest.json")
    if (manifest.get("status") != "success" or manifest.get("kind") != "itemcf_model"
            or manifest.get("schema_version") != 1):
        raise ValueError("Not a successful ItemCF schema v1 package")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"ItemCF model version mismatch: {key}")
    if sha256(path / "neighbors.json") != manifest.get("neighbors_sha256"):
        raise ValueError("ItemCF checksum mismatch")
    payload = read_json(path / "neighbors.json")
    if not isinstance(payload, dict):
        raise ValueError("Invalid ItemCF neighbor payload")
    for mid, row in payload.items():
        if (not isinstance(mid, str) or not mid.isdigit() or str(int(mid)) != mid
                or not isinstance(row, list)
                or any(not isinstance(pair, list) or len(pair) != 2 for pair in row)):
            raise ValueError("Invalid ItemCF neighbor payload")
    model = ItemCF({int(mid): [(pair[0], pair[1]) for pair in row]
                    for mid, row in payload.items()}, manifest["neighbor_limit"],
                   manifest["history_limit"], manifest["positive_threshold"])
    validate_itemcf(model)
    return model, manifest
