"""Synthetic transport/persistence checks; substitutes do not implement learner logic."""

import copy
from argparse import Namespace

import pytest
from fastapi.testclient import TestClient
from moviereclab.api.app import create_app
from moviereclab.artifacts import read_json, runtime_versions, sha256, write_json
from moviereclab.day03 import execute
from moviereclab.itemcf_store import load_itemcf, save_itemcf
from moviereclab.recsys.contracts import RecallHit
from moviereclab.recsys.recall.itemcf import Contribution, ItemCF
from test_day02 import app as app
from test_day02 import login
from test_day02 import prepared as prepared


def package(prepared, name="synthetic-itemcf"):
    config, run = prepared
    ids = [int(mid) for mid in run.mapping["movie_to_index"]]
    neighbors = {mid: [] for mid in ids}
    neighbors[ids[0]] = [(ids[1], .5)]
    model = ItemCF(neighbors)
    path = config.artifacts.root / "runs" / name
    save_itemcf(path, model, {**run.identity, **runtime_versions(), "run_id": name,
                            "dataset_id": config.dataset.name, "positive_threshold": 4.})
    return path, model


def test_neighbors_package_roundtrip_versions_and_corruption(prepared):
    path, original = package(prepared)
    restored, manifest = load_itemcf(path, {"mapping_hash": prepared[1].identity["mapping_hash"]})
    assert restored.neighbors == original.neighbors
    assert restored.history_limit == 100 and manifest["schema_version"] == 1
    with pytest.raises(ValueError, match="version mismatch"):
        load_itemcf(path, {"mapping_hash": "wrong"})
    (path / "neighbors.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_itemcf(path, {})


@pytest.mark.parametrize("neighbors", [
    {10: [(10, .5)]}, {10: [(999, .5)]}, {10: [(20, .5), (20, .4)], 20: []},
    {10: [(20, float("nan"))], 20: []}, {10: [(20, 1.2)], 20: []},
])
def test_package_rejects_invalid_structure(tmp_path, neighbors):
    with pytest.raises(ValueError):
        save_itemcf(tmp_path / "bad", ItemCF(neighbors), {})
    assert not (tmp_path / "bad/manifest.json").exists()


def test_package_rejects_failed_and_old_schema(prepared):
    path, _ = package(prepared)
    original = read_json(path / "manifest.json")
    for change in ({"status": "failed"}, {"schema_version": 999}, {"kind": "popularity_model"}):
        write_json(path / "manifest.json", {**original, **change})
        with pytest.raises(ValueError, match="successful"):
            load_itemcf(path, {})


def test_itemcf_train_todo_records_failure_and_resources(prepared, monkeypatch):
    config, run = prepared

    def incomplete(*args):
        raise NotImplementedError("build_neighbors synthetic fixture")

    monkeypatch.setattr(ItemCF, "fit", incomplete)
    with pytest.raises(NotImplementedError):
        execute(Namespace(command="train", prepare_run=run.path.name), config)
    manifest = next(config.artifacts.root.glob("runs/itemcf-*/manifest.json"))
    assert read_json(manifest)["error_code"] == "learning_incomplete"
    assert read_json(manifest)["status"] == "failed"
    assert read_json(manifest.parent / "resources.json")["status"] == "failed"
    assert not (manifest.parent / "neighbors.json").exists()


def test_train_passes_only_a_and_records_roundtrip(prepared, monkeypatch):
    config, run = prepared
    captured = []

    def synthetic_fit(a, config):
        captured.append(a.copy())
        return ItemCF({int(mid): [] for mid in a.movie_raw_id})

    monkeypatch.setattr(ItemCF, "fit", synthetic_fit)
    assert execute(Namespace(command="train", prepare_run=run.path.name), config) == 0
    assert captured[0].equals(run.window("A"))
    path = next(config.artifacts.root.glob("runs/itemcf-*/neighbors.json")).parent
    assert load_itemcf(path, run.identity)[0].neighbors
    assert read_json(path / "resources.json")["wall_seconds"] >= 0


def test_itemcf_strategy_incomplete_and_unknown_not_fallback(app, monkeypatch):
    def incomplete(*args):
        raise NotImplementedError("Day03 synthetic fixture")
    monkeypatch.setattr(ItemCF, "fit", incomplete)
    with TestClient(app) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        response = client.get("/api/admin/stages?strategy=itemcf")
        assert response.status_code == 503 and response.json()["code"] == "learning_incomplete"
        assert "items" not in response.json()
        assert client.get("/api/admin/stages?strategy=random").status_code == 422
        assert client.get("/api/admin/stages?strategy=itemcf&user_id=1").status_code == 422




def test_itemcf_http_service_parity_current_account_evidence_and_trace(app):
    class TransportOnly:
        def recall(self, context, limit, as_of):
            assert context.dataset_user_id == 1
            assert context.history.event_time_utc.max() < as_of
            return [RecallHit(18, "itemcf", .5, 1, (Contribution(10, .5, 1., .5),))]

    service = app.state.recommendation
    service.itemcf_model = TransportOnly()
    service.itemcf_model_run = "synthetic-itemcf-test-only"
    with TestClient(app) as client:
        login(client)
        from test_day02 import promote
        promote(client)
        client.put("/api/me/demo-profile", json={"ml_user_id": 1})
        response = client.get("/api/admin/stages?strategy=itemcf&k=10")
        assert response.status_code == 200
        data = response.json()
        assert data["items"] == service.recommend(user_id=1, k=10, strategy="itemcf")["items"]
        evidence = data["items"][0]["evidence"]
        assert evidence[0]["seed_movie_id"] == 10 and evidence[0]["seed_title"] == "Toy Story (1995)"
        assert sum(e["contribution"] for e in evidence) == data["items"][0]["raw_score"]
        assert data["trace_id"] == data["request_id"] and data["fallback"] == "none"
        assert data["stages"] == [{"stage": "recall", "source": "itemcf", "requested": 10, "returned": 1}]




def test_itemcf_package_load_health_and_missing_package(app, prepared):
    config, run = prepared
    path, _ = package(prepared)
    with TestClient(create_app(config, run.path.name, itemcf_model_run=path.name)) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get("/api/health").json()["itemcf_status"] == "loaded"
    with TestClient(create_app(config, run.path.name, itemcf_model_run="missing")) as client:
        from test_day02 import admin_login
        admin_login(client)
        from test_day02 import promote
        promote(client)
        assert client.get("/api/health").json()["itemcf_status"] == "invalid"
        assert client.get("/api/admin/stages?strategy=itemcf").status_code == 503




def test_itemcf_genre_filter_preserves_neighbor_graph(app, monkeypatch):
    model = ItemCF({10: [(18, .5)], 18: [], 19: []})
    before = copy.deepcopy(model.neighbors)
    service = app.state.recommendation
    service.itemcf_model = model
    service.itemcf_model_run = "synthetic-filter"

    def fake_recall(self, context, limit, as_of):
        assert self.neighbors == before
        assert self.allowed_ids == {10, 18, 19}
        return []

    monkeypatch.setattr(ItemCF, "recall", fake_recall)
    assert service.recommend(genres=["Drama"], strategy="itemcf")["items"] == []
    assert model.neighbors == before


def test_neighbor_payload_revalidated_even_with_matching_checksum(prepared):
    path, _ = package(prepared)
    write_json(path / "neighbors.json", {"10": [[10, .5]]})
    manifest = read_json(path / "manifest.json")
    manifest["neighbors_sha256"] = sha256(path / "neighbors.json")
    write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="neighbor"):
        load_itemcf(path, {})


def test_admin_stages_requires_role_and_only_own_profile(app):
    with TestClient(app) as client:
        assert client.get("/api/admin/stages").status_code == 401
        login(client)
        assert client.get("/api/admin/stages").status_code == 403
        with app.state.store.connect() as db:
            db.execute("UPDATE accounts SET role='admin' WHERE username_norm='alice'")
        # No model is selected; this checks access, not recommendation quality.
        assert client.get("/api/admin/stages").status_code == 503
        assert client.get("/api/admin/stages?user_id=9").status_code == 422



def test_evaluation_compares_same_c_protocol_and_records_failure(prepared, monkeypatch):
    import moviereclab.day03 as day03
    from moviereclab.model_store import save_model
    from moviereclab.recsys.recall.popularity import Popularity

    config, run = prepared
    path, _ = package(prepared)
    baseline_path = config.artifacts.root / "runs" / "synthetic-baseline"
    save_model(baseline_path, Popularity({10: 1}, [10]), {
        **run.identity, **runtime_versions(), "run_id": baseline_path.name,
        "dataset_id": config.dataset.name, "positive_threshold": 4.})
    args = Namespace(command="evaluate", prepare_run=run.path.name, model_run=path.name,
                     baseline_model_run=baseline_path.name)
    # Return recorded synthetic metrics to test orchestration, not to implement evaluate.
    captured = []

    def transport_evaluate(model, split, threshold):
        captured.append(split)
        return {key: .25 for key in ("recall@10", "recall@20", "ndcg@10", "ndcg@20")}, []

    monkeypatch.setattr(day03, "evaluate", transport_evaluate)
    assert execute(args, config) == 0
    assert len(captured) == 2 and captured[0] is captured[1]
    path = next(config.artifacts.root.glob("runs/itemcf-evaluation-*/comparison.json"))
    assert read_json(path)["delta_itemcf_minus_popularity"]["ndcg@20"] == 0.

    def failed(*args):
        raise NotImplementedError("synthetic evaluation failure")

    monkeypatch.setattr(day03, "evaluate", failed)
    with pytest.raises(NotImplementedError):
        execute(args, config)
    statuses = {read_json(p)["status"] for p in
                config.artifacts.root.glob("runs/itemcf-evaluation-*/manifest.json")}
    assert statuses == {"success", "failed"}
