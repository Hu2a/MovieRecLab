"""Day08 不可变当前状态及增量建表；不复制历史评分。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MovieState:
    liked: bool = False
    favorited: bool = False
    rating: float | None = None


INTERACTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS interaction_events(
 event_id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES accounts(id),
 movie_id INTEGER NOT NULL REFERENCES movies(id), kind TEXT NOT NULL,
 value_json TEXT NOT NULL, ts INTEGER NOT NULL, idempotency_key TEXT NOT NULL,
 response_json TEXT NOT NULL, UNIQUE(account_id,idempotency_key));
CREATE INDEX IF NOT EXISTS events_account ON interaction_events(account_id,event_id);
CREATE TABLE IF NOT EXISTS user_movie_state(
 account_id INTEGER NOT NULL REFERENCES accounts(id),
 movie_id INTEGER NOT NULL REFERENCES movies(id), liked INTEGER NOT NULL CHECK(liked IN (0,1)),
 favorited INTEGER NOT NULL CHECK(favorited IN (0,1)),
 rating REAL CHECK(rating IS NULL OR (rating>=0.5 AND rating<=5)),
 updated_at INTEGER NOT NULL, PRIMARY KEY(account_id,movie_id));
"""
