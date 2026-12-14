"""Dataset-local SQLite catalog and account store. No algorithm implementation."""

import hashlib
import json
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from ..artifacts import write_json
from .models import INTERACTION_SCHEMA

SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS movies(
 id INTEGER PRIMARY KEY, dataset_id TEXT NOT NULL, raw_id INTEGER NOT NULL,
 title TEXT NOT NULL, year INTEGER, genres TEXT NOT NULL, UNIQUE(dataset_id,raw_id));
CREATE INDEX IF NOT EXISTS movies_title ON movies(title COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS ml_users(raw_id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS ml_ratings(
 source_row INTEGER PRIMARY KEY, user_raw_id INTEGER NOT NULL,
 movie_id INTEGER NOT NULL REFERENCES movies(id), rating REAL NOT NULL,
 event_time_utc INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS ratings_user_time ON ml_ratings(user_raw_id,event_time_utc);
CREATE TABLE IF NOT EXISTS accounts(
 id INTEGER PRIMARY KEY, username_norm TEXT UNIQUE NOT NULL,
 password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user', created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
 token_hash TEXT PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES accounts(id),
 expires_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS profile_bindings(
 account_id INTEGER PRIMARY KEY REFERENCES accounts(id), ml_user_id INTEGER,
 version INTEGER NOT NULL DEFAULT 0);
"""


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.executescript(INTERACTION_SCHEMA)
        from ..metadata import initialize as initialize_metadata
        from ..services.online import initialize as initialize_online
        initialize_metadata(self)
        initialize_online(self)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=5000")
        try:
            with db:
                yield db
        finally:
            db.close()

    def metadata(self) -> dict:
        with self.connect() as db:
            return {row["key"]: json.loads(row["value"])
                    for row in db.execute("SELECT * FROM metadata")}

    def import_prepared(self, prepared, config) -> dict:
        identity = {**prepared.identity, "dataset_id": config.dataset.name}
        movies = pd.read_csv(prepared.path / "movies.csv", keep_default_na=False)
        # Only pre-C events enter the service's historical profile table.
        history = pd.concat([prepared.window("A"), prepared.window("B")], ignore_index=True)
        users = set()
        for name in "ABC":
            users.update(int(x) for x in prepared.window(name).user_raw_id.unique())
        with self.connect() as db:
            existing = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if existing:
                if json.loads(existing[0]) != identity:
                    raise ValueError("Database belongs to a different snapshot; use a separate DB")
                return {"status": "unchanged", "movies": db.execute(
                    "SELECT count(*) FROM movies").fetchone()[0]}
            for row in movies.itertuples(index=False):
                match = re.search(r"\((\d{4})\)\s*$", row.title)
                db.execute("INSERT INTO movies(dataset_id,raw_id,title,year,genres) VALUES(?,?,?,?,?)",
                           (row.dataset_id, int(row.movie_raw_id), row.title,
                            int(match[1]) if match else None, row.genres))
            ids = {row["raw_id"]: row["id"] for row in db.execute("SELECT id,raw_id FROM movies")}
            db.executemany("INSERT INTO ml_users VALUES(?)", [(uid,) for uid in sorted(users)])
            db.executemany("INSERT INTO ml_ratings VALUES(?,?,?,?,?)", [
                (int(r.source_row), int(r.user_raw_id), ids[int(r.movie_raw_id)],
                 float(r.rating), int(r.event_time_utc)) for r in history.itertuples(index=False)])
            values = {"identity": identity, "as_of": int(prepared.split_info["boundaries"][1]),
                      "prepare_run": prepared.manifest["run_id"]}
            db.executemany("INSERT INTO metadata VALUES(?,?)",
                           [(key, json.dumps(value)) for key, value in values.items()])
        return {"status": "imported", "movies": len(movies), "history_events": len(history)}

    def movie(self, row) -> dict:
        with self.connect() as db:
            enrichment = db.execute('SELECT * FROM movie_metadata WHERE movie_id=?', (row['id'],)).fetchone()
        extra = json.loads(enrichment['payload']) if enrichment and enrichment['status'] == 'complete' else {}
        return {**extra, "movie_id": row["id"], "dataset_id": row["dataset_id"],
                "raw_id": row["raw_id"], "title": row["title"], "year": row["year"],
                "genres": row["genres"].split("|"), "overview": extra.get('overview'),
                "poster_url": f"/api/movies/{row['id']}/poster" if extra.get('poster_cached') else None,
                "metadata_missing": not bool(extra)}

    def list_movies(self, q="", genres=(), page=1, page_size=20) -> dict:
        # Escape LIKE wildcards: a user's % or _ is literal search text.
        escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where = ["title LIKE ? ESCAPE '\\' COLLATE NOCASE"]
        params = [f"%{escaped}%"]
        for genre in genres:
            where.append("instr('|' || genres || '|', ?) > 0")
            params.append(f"|{genre}|")
        clause = " AND ".join(where)
        with self.connect() as db:
            total = db.execute(f"SELECT count(*) FROM movies WHERE {clause}", params).fetchone()[0]
            rows = db.execute(f"SELECT * FROM movies WHERE {clause} ORDER BY raw_id LIMIT ? OFFSET ?",
                              [*params, page_size, (page - 1) * page_size]).fetchall()
        return {"items": [self.movie(r) for r in rows], "total": total,
                "page": page, "page_size": page_size}

    def get_movie(self, movie_id: int) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM movies WHERE id=?", (movie_id,)).fetchone()
        return self.movie(row) if row else None

    def genres(self) -> list[str]:
        with self.connect() as db:
            return sorted({g for r in db.execute("SELECT DISTINCT genres FROM movies")
                           for g in r[0].split("|")})

    def history(self, user_id: int | None) -> pd.DataFrame:
        from ..recsys.contracts import RATING_COLUMNS
        if user_id is None:
            return pd.DataFrame(columns=RATING_COLUMNS)
        with self.connect() as db:
            rows = db.execute("""SELECT m.dataset_id,r.user_raw_id,m.raw_id AS movie_raw_id,
                r.rating,r.event_time_utc,r.source_row FROM ml_ratings r
                JOIN movies m ON m.id=r.movie_id WHERE user_raw_id=?
                ORDER BY event_time_utc,source_row""", (user_id,)).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=RATING_COLUMNS)

    def has_user(self, user_id: int) -> bool:
        with self.connect() as db:
            return db.execute("SELECT 1 FROM ml_users WHERE raw_id=?", (user_id,)).fetchone() is not None

    def demo_users(self, limit: int = 20) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute("""SELECT u.raw_id AS ml_user_id,
                count(r.source_row) AS history_events FROM ml_users u
                LEFT JOIN ml_ratings r ON r.user_raw_id=u.raw_id
                GROUP BY u.raw_id ORDER BY (count(r.source_row)>0) DESC,u.raw_id LIMIT ?""", (limit,))]

    def register(self, username: str, password: str) -> int:
        hashed = PasswordHasher().hash(password)
        with self.connect() as db:
            account = db.execute("INSERT INTO accounts(username_norm,password_hash,created_at) "
                                 "VALUES(?,?,?)", (username.strip().casefold(), hashed, int(time.time())))
            uid = account.lastrowid
            db.execute("INSERT INTO profile_bindings(account_id) VALUES(?)", (uid,))
            return uid

    def login(self, username: str, password: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM accounts WHERE username_norm=?",
                             (username.strip().casefold(),)).fetchone()
            if row is None:
                return None
            try:
                PasswordHasher().verify(row["password_hash"], password)
            except VerificationError:
                return None
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO sessions VALUES(?,?,?)",
                       (self.token_hash(token), row["id"], int(time.time()) + 86400))
            return token

    @staticmethod
    def token_hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def account(self, token: str | None) -> dict | None:
        if not token:
            return None
        with self.connect() as db:
            row = db.execute("""SELECT a.id,a.username_norm,a.role,b.ml_user_id,b.version
                FROM sessions s JOIN accounts a ON a.id=s.account_id
                JOIN profile_bindings b ON b.account_id=a.id
                WHERE s.token_hash=? AND s.expires_at>?""",
                             (self.token_hash(token), int(time.time()))).fetchone()
        return dict(row) if row else None

    def logout(self, token: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (self.token_hash(token),))

    def bind(self, account_id: int, user_id: int | None) -> None:
        with self.connect() as db:
            if user_id is not None and not db.execute(
                "SELECT 1 FROM ml_users WHERE raw_id=?", (user_id,)
            ).fetchone():
                raise ValueError("Historical user does not exist")
            db.execute("UPDATE profile_bindings SET ml_user_id=?, version=version+1 "
                       "WHERE account_id=? AND ml_user_id IS NOT ?", (user_id, account_id, user_id))

    def export_summary(self, path: Path) -> None:
        write_json(path, {"metadata": self.metadata(), "catalog": self.list_movies(page_size=1)["total"]})
