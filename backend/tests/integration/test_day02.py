"""Engineering acceptance using synthetic data; no learner reference implementation."""

from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from moviereclab.api.app import create_app
from moviereclab.artifacts import PreparedRun, read_json, runtime_versions, sha256, write_json
from moviereclab.config import load_config
from moviereclab.day02 import execute
from moviereclab.db.store import Store
from moviereclab.model_store import load_model, save_model
from moviereclab.recsys.contracts import RecallHit
from moviereclab.recsys.data.mapping import build_mappings
from moviereclab.recsys.data.split import split_by_time
from moviereclab.recsys.recall.popularity import Popularity


@pytest.fixture
def prepared(tmp_path, tiny_frames):
    root = Path(__file__).resolve().parents[3]
    config = load_config(root / "configs/base.yaml").model_copy(deep=True)
    config.artifacts.root = tmp_path / "artifacts"
    output = config.artifacts.root / "runs" / "synthetic-prepare"
    output.mkdir(parents=True)
    split = split_by_time(tiny_frames.ratings)
    mapping = build_mappings(split.windows["A"])
    movies = tiny_frames.movies.copy()
    movies.loc[0, "title"] = "Toy Story (1995)"
    movies.loc[1, "title"] = "100%_Film"
    movies.to_csv(output / "movies.csv", index=False)
    write_json(output / "config.json", config.model_dump(mode="json"))
    write_json(output / "mapping.json", asdict(mapping))
    write_json(output / "split.json", {"boundaries": split.boundaries, "split_id": split.split_id})
    for name, window in split.windows.items():
        window.to_csv(output / f"window-{name}.csv", index=False)
    manifest = {"status": "success", "kind": "data_preparation", "run_id": output.name,
                "dataset_sha256": "synthetic-hash", "protocol_id": config.protocol_id,
                "mapping_hash": mapping.mapping_hash, "split_id": split.split_id,
                "files": {p.name: sha256(p) for p in output.iterdir()}}
    write_json(output / "manifest.json", manifest)
    return config, PreparedRun(config, output.name)


@pytest.fixture
def app(prepared):
    config, run = prepared
    store = Store(config.artifacts.root / "day02" / config.dataset.name / "catalog.sqlite3")
    store.import_prepared(run, config)
    return create_app(config, run.path.name)


def login(client, username="alice"):
    body = {"username": username, "password": "safe-password-123"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    response = client.post("/api/auth/login", json=body)
    assert response.status_code == 200
    return response



def promote(client):
    account = client.get('/api/me').json()
    with client.app.state.store.connect() as db:
        db.execute("UPDATE accounts SET role='admin' WHERE id=?", (account['id'],))


def admin_login(client):
    if client.get('/api/me').status_code == 401:
        login(client, 'adminfixture_' + __import__('uuid').uuid4().hex[:8])
    promote(client)


def test_import_idempotent_preserves_accounts(app, prepared):
    config, run = prepared
    store = app.state.store
    uid = store.register("retained", "safe-password-123")
    assert store.import_prepared(run, config)["status"] == "unchanged"
    assert store.list_movies()["total"] == 10
    with store.connect() as db:
        assert db.execute("SELECT id FROM accounts").fetchone()[0] == uid
        assert db.execute("SELECT count(*) FROM ml_ratings").fetchone()[0] == 8


def test_import_rollback(prepared, tmp_path):
    config, run = prepared
    store = Store(tmp_path / "rollback.sqlite3")
    original = run.window

    def invalid_window(name):
        df = original(name).copy()
        if name == "A":
            df.loc[df.index[0], "movie_raw_id"] = 9999
        return df

    run.window = invalid_window
    with pytest.raises(KeyError):
        store.import_prepared(run, config)
    assert store.metadata() == {} and store.list_movies()["total"] == 0


def test_import_rejects_snapshot_replacement(app, prepared):
    config, run = prepared
    run.manifest["split_id"] = "changed"
    with pytest.raises(ValueError, match="different snapshot"):
        app.state.store.import_prepared(run, config)
    assert app.state.store.list_movies()["total"] == 10


def test_dataset_isolation(prepared):
    config, run = prepared
    changed = config.model_copy(deep=True)
    changed.dataset.name = "ml-latest-small"
    with pytest.raises(ValueError, match="mismatch"):
        PreparedRun(changed, run.path.name)


def test_prepare_integrity_and_run_path(prepared):
    config, run = prepared
    with pytest.raises(ValueError, match="Invalid run"):
        PreparedRun(config, "../escape")
    (run.path / "window-A.csv").write_text("broken", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        PreparedRun(config, run.path.name)


def test_catalog_search_pagination_and_literal_wildcards(app):
    with TestClient(app) as client:
        listing = client.get("/api/movies?page_size=3").json()
        assert listing["total"] == 10 and len(listing["items"]) == 3
        second = client.get("/api/movies?page=2&page_size=3").json()
        assert {m["movie_id"] for m in listing["items"]}.isdisjoint(m["movie_id"] for m in second["items"])
        assert client.get("/api/movies?q=toy").json()["total"] == 1
        assert client.get("/api/movies?q=%25_").json()["total"] == 1
        assert client.get("/api/movies?q=' OR 1=1 --").json()["total"] == 0
        assert client.get("/api/movies?genres=Comedy").json()["total"] == 0
        movie = client.get("/api/movies/1").json()
        assert movie["raw_id"] == 10 and movie["movie_id"] == 1
        assert movie["metadata_missing"] and movie["overview"] is None
        assert client.get("/api/movies/999").status_code == 404


@pytest.mark.parametrize("url", ["/api/movies?page=0", "/api/movies?page_size=51",
                                  "/api/movies/no", "/api/recommendations?k=0",
                                  "/api/recommendations?user_id=9"])
def test_invalid_api_parameters(app, url):
    with TestClient(app) as client:
        response = client.get(url)
        assert response.status_code == 422
        assert set(response.json()) == {"code", "message", "request_id"}


def test_auth_sessions_profile_isolation(app):
    with TestClient(app) as a, TestClient(app) as b:
        assert a.put("/api/me/demo-profile", json={"ml_user_id": 1}).status_code == 401
        response = login(a, "Alice")
        from test_day02 import promote
        promote(a)
        assert "httponly" in response.headers["set-cookie"].lower()
        assert "samesite=lax" in response.headers["set-cookie"].lower()
        assert a.post("/api/auth/register", json={"username": "ALICE", "password": "safe-password-123"}).status_code == 409
        login(b, "bob")
        from test_day02 import promote
        promote(b)
        bound = a.put("/api/me/demo-profile", json={"ml_user_id": 1}).json()
        assert bound["ml_user_id"] == 1 and bound["version"] == 1
        assert a.put("/api/me/demo-profile", json={"ml_user_id": 1}).json()["version"] == 1
        assert b.get("/api/me").json()["ml_user_id"] is None
        assert a.put("/api/me/demo-profile", json={"ml_user_id": 999}).status_code == 404
        assert a.put("/api/me/demo-profile", json={"ml_user_id": True}).status_code == 422
        assert a.put("/api/me/demo-profile", json={"ml_user_id": None}).json()["version"] == 2
        token = a.cookies.get("mrl_session")
        assert app.state.store.account(token) is not None
        assert a.post("/api/auth/logout").status_code == 200
        assert app.state.store.account(token) is None
        assert a.get("/api/me").status_code == 401
        assert b.get("/api/me").status_code == 200
        with app.state.store.connect() as db:
            assert db.execute("SELECT password_hash FROM accounts LIMIT 1").fetchone()[0].startswith("$argon2")
            assert all(row[0] != token for row in db.execute("SELECT token_hash FROM sessions"))



def test_expired_session_and_origin_check(app):
    with TestClient(app) as client:
        login(client)
        with app.state.store.connect() as db:
            db.execute("UPDATE sessions SET expires_at=0")
        assert client.get("/api/me").status_code == 401
        assert client.post("/api/auth/login", json={"username": "alice", "password": "incorrect"}).status_code == 401
        assert client.post("/api/auth/logout", headers={"origin": "https://evil.example"}).status_code == 403
        assert client.post("/api/auth/logout", headers={"origin": "http://127.0.0.1:5173"}).status_code == 200


def test_unimplemented_recommendation_has_no_fake_items(app, monkeypatch):
    def incomplete(*args):
        raise NotImplementedError("synthetic learning_incomplete fixture")
    monkeypatch.setattr(Popularity, "fit", incomplete)
    with TestClient(app) as client:
        response = client.get("/api/recommendations")
        assert response.status_code == 503 and response.json()["code"] == "learning_incomplete"
        assert "items" not in response.json()
        assert response.headers["x-request-id"] == response.json()["request_id"]


def test_no_model_when_learning_fit_completed(app, monkeypatch):
    monkeypatch.setattr(Popularity, "fit", lambda *args: Popularity({}, []))
    with TestClient(app) as client:
        assert client.get("/api/recommendations").status_code == 503


def test_model_roundtrip_and_incompatible_package(prepared, tmp_path):
    config, run = prepared
    model = Popularity({10: 2, 11: 1}, [10, 11])
    path = tmp_path / "model"
    model.save(path, {**run.identity, "mapping_hash": "expected"})
    restored = Popularity.load(path, "expected")
    assert restored.counts == model.counts and restored.ranked_ids == model.ranked_ids
    with pytest.raises(ValueError, match="mapping_hash"):
        Popularity.load(path, "wrong")
    (path / "model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_model(path, {})


def test_http_cli_service_parity_with_explicit_synthetic_recall(app):
    class SyntheticRecall:
        """Only a transport fixture, not a popularity implementation."""
        def recall(self, context, limit, as_of):
            assert context.as_of == as_of == 90
            assert context.history.event_time_utc.max() < as_of
            return [RecallHit(18, "synthetic_test_only", 1., 1)]

    service = app.state.recommendation
    service.model = SyntheticRecall()
    service.model_run = "synthetic-test-only"
    with TestClient(app) as client:
        login(client)
        from test_day02 import promote
        promote(client)
        client.put("/api/me/demo-profile", json={"ml_user_id": 1})
        http = client.get("/api/admin/stages?k=2").json()
        cli = service.recommend(user_id=1, k=2)
        assert http["items"] == cli["items"]
        assert http["shortfall_reason"] == "insufficient_available_candidates"
        assert http["mode"] == "historical_demo"




def test_missing_and_incompatible_models_yield_503(app, prepared):
    config, run = prepared
    invalid = create_app(config, run.path.name, "does-not-exist")
    with TestClient(invalid) as client:
        assert client.get("/api/recommendations").status_code == 503
        assert client.get("/api/health").json()["model_status"] == "invalid"
    output = config.artifacts.root / "runs" / "test-model"
    save_model(output, Popularity({10: 1}, [10]), {**run.identity, **runtime_versions(),
               "mapping_hash": "wrong", "run_id": output.name})
    with TestClient(create_app(config, run.path.name, output.name)) as client:
        assert client.get("/api/recommendations").status_code == 503


def test_model_failed_state_rejected(tmp_path):
    output = tmp_path / "failed"
    save_model(output, Popularity({10: 1}, [10]), {})
    manifest = read_json(output / "manifest.json")
    manifest["status"] = "failed"
    write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="not a successful"):
        load_model(output, {})


def test_train_todo_records_failure_not_success(prepared, monkeypatch):
    def incomplete(*args):
        raise NotImplementedError("fit_counts synthetic failure fixture")
    monkeypatch.setattr(Popularity, "fit", incomplete)
    config, run = prepared
    with pytest.raises(NotImplementedError, match="fit_counts"):
        execute(Namespace(command="train", prepare_run=run.path.name), config)
    models = list((config.artifacts.root / "runs").glob("popularity-*/manifest.json"))
    assert len(models) == 1
    assert read_json(models[0])["status"] == "failed"
    assert read_json(models[0])["error_code"] == "learning_incomplete"
    assert not (models[0].parent / "model.json").exists()


def test_demo_user_suggestions_and_unknown_route(app):
    with TestClient(app) as client:
        users = client.get("/api/demo-users").json()["items"]
        assert users[0] == {"ml_user_id": 1, "history_events": 6}
        assert client.get("/api/demo-users?limit=0").status_code == 422
        response = client.get("/api/not-a-route")
        assert response.status_code == 404
        assert set(response.json()) == {"code", "message", "request_id"}
