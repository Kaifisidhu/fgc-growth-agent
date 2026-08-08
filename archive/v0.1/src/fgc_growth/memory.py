"""Provenance-first long-term evidence memory.

External content is stored separately from system instructions. Claims are not
promoted to trusted knowledge merely because they occur repeatedly online.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import sqlite3
import time
from typing import Iterable

from .safe_web import WebDocument


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    url TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    content_type TEXT NOT NULL,
    retrieved_unix REAL NOT NULL,
    trust_label TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY,
    created_unix REAL NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    source_id INTEGER,
    FOREIGN KEY(source_id) REFERENCES sources(id)
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    created_unix REAL NOT NULL,
    genome_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    reason TEXT NOT NULL
);
"""


@dataclass
class EvidenceMemory:
    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.executescript(_SCHEMA)

    def add_document(self, doc: WebDocument) -> int:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sources(url, sha256, content_type, retrieved_unix, trust_label, text) VALUES(?,?,?,?,?,?)",
                (doc.url, doc.sha256, doc.content_type, doc.retrieved_unix, doc.trust_label, doc.text),
            )
            row = conn.execute("SELECT id FROM sources WHERE sha256=?", (doc.sha256,)).fetchone()
            assert row is not None
            return int(row[0])

    def add_observation(self, kind: str, payload: dict, source_id: int | None = None) -> int:
        with sqlite3.connect(self.path) as conn:
            cur = conn.execute(
                "INSERT INTO observations(created_unix, kind, payload_json, source_id) VALUES(?,?,?,?)",
                (time.time(), kind, json.dumps(payload, sort_keys=True), source_id),
            )
            return int(cur.lastrowid)

    def add_experiment(self, genome: dict, metrics: dict, accepted: bool, reason: str) -> int:
        with sqlite3.connect(self.path) as conn:
            cur = conn.execute(
                "INSERT INTO experiments(created_unix, genome_json, metrics_json, accepted, reason) VALUES(?,?,?,?,?)",
                (time.time(), json.dumps(genome, sort_keys=True), json.dumps(metrics, sort_keys=True), int(accepted), reason),
            )
            return int(cur.lastrowid)

    def corpus_stats(self) -> dict:
        with sqlite3.connect(self.path) as conn:
            sources = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            observations = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            experiments = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        return {"sources": sources, "observations": observations, "experiments": experiments}
