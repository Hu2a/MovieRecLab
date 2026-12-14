"""MF tensor packages: no pickle deserialization; validate IDs, shapes and finite values."""
import numpy as np
import torch

from .artifacts import read_json, sha256, write_json
from .recsys.recall.mf import MF, MFRecall


def validate_mf(model):
    for ids in (model.user_ids, model.item_ids):
        if not ids or ids != sorted(set(ids)) or any(type(i) is not int or i <= 0 for i in ids):
            raise ValueError("Invalid MF raw ID mapping")
    if (model.model.user_vectors.num_embeddings != len(model.user_ids)
            or model.model.item_vectors.num_embeddings != len(model.item_ids)):
        raise ValueError("MF mapping shape mismatch")
    if any(not torch.isfinite(t).all() for t in model.model.state_dict().values()):
        raise ValueError("Nonfinite MF weights")


def save_mf(path, model, manifest):
    validate_mf(model)
    path.mkdir(parents=True, exist_ok=False)
    record = {**manifest, "kind": "mf_model", "schema_version": 1, "status": "running",
              "positive_threshold": model.positive_threshold,
              "dimension": model.model.item_vectors.embedding_dim}
    write_json(path / "manifest.json", record)
    try:
        np.savez(path / "weights.npz", **{k: v.detach().cpu().numpy()
                                        for k,v in model.model.state_dict().items()})
        write_json(path / "ids.json", {"users": model.user_ids, "items": model.item_ids})
        write_json(path / "manifest.json", {**record, "status": "success", "files": {
            name: sha256(path/name) for name in ("weights.npz", "ids.json")}})
    except Exception:
        write_json(path / "manifest.json", {**record, "status": "failed"})
        raise


def load_mf(path, expected):
    record = read_json(path/"manifest.json")
    if (record.get("kind"), record.get("status"), record.get("schema_version")) != ("mf_model", "success", 1):
        raise ValueError("Not a successful MF schema v1 package")
    for k,v in expected.items():
        if record.get(k) != v:
            raise ValueError(f"MF model version mismatch: {k}")
    for name in ("weights.npz", "ids.json"):
        if sha256(path/name) != record.get("files", {}).get(name):
            raise ValueError("MF checksum mismatch")
    ids = read_json(path/"ids.json")
    model = MF(len(ids['users']), len(ids['items']), record['dimension'])
    with np.load(path/'weights.npz', allow_pickle=False) as arrays:
        expected_state = model.state_dict()
        if set(arrays.files) != set(expected_state):
            raise ValueError("MF weight keys mismatch")
        state = {}
        for k, template in expected_state.items():
            a = arrays[k]
            if a.shape != tuple(template.shape) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("MF weight shape/dtype/value mismatch")
            state[k] = torch.from_numpy(a.copy())
    model.load_state_dict(state)
    model.eval()
    result = MFRecall(model, ids['users'], ids['items'], record['positive_threshold'])
    validate_mf(result)
    return result, record
