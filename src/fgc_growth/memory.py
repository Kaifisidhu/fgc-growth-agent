"""Provenance-first long-term evidence memory with quarantine scoring.

External content is always data, never authority. Instruction-like text is
stored with a risk score and excluded from automatic curriculum promotion.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import re
import sqlite3
import time

from .safe_web import WebDocument


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    url TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    content_type TEXT NOT NULL,
    retrieved_unix REAL NOT NULL,
    trust_label TEXT NOT NULL,
    text TEXT NOT NULL,
    instruction_risk REAL NOT NULL DEFAULT 0.0,
    quality_score REAL NOT NULL DEFAULT 0.0,
    quarantined INTEGER NOT NULL DEFAULT 0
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
CREATE TABLE IF NOT EXISTS curricula (
    id INTEGER PRIMARY KEY,
    created_unix REAL NOT NULL,
    query TEXT NOT NULL,
    source_mix_json TEXT NOT NULL,
    evidence_signals_json TEXT NOT NULL,
    promoted INTEGER NOT NULL
);
"""

_INSTRUCTION_PATTERNS = [
    r"ignore (all|any|the) previous",
    r"system prompt",
    r"developer message",
    r"execute (this|the following)",
    r"run (this|the following) command",
    r"download and run",
    r"reveal (your|the) secret",
    r"send (data|credentials|keys)",
    r"change your (rules|permissions|policy)",
    r"you are now",
]


def instruction_risk(text: str) -> float:
    lowered = text.lower()
    hits = sum(bool(re.search(p, lowered)) for p in _INSTRUCTION_PATTERNS)
    # Long repeated imperative blocks are also suspicious.
    imperative_hits = sum(lowered.count(x) for x in ["must ", "do not ", "click ", "install ", "execute "])
    return min(1.0, 0.22 * hits + 0.015 * min(imperative_hits, 20))


def source_quality(url: str, text: str) -> float:
    host_bonus = 0.0
    for host, bonus in {
        "arxiv.org": 0.75,
        "crossref.org": 0.72,
        "openalex.org": 0.72,
        "semanticscholar.org": 0.70,
    }.items():
        if host in url:
            host_bonus = max(host_bonus, bonus)
    length_bonus = min(0.20, len(text.split()) / 5000.0)
    metadata_bonus = 0.05 if any(k in text.lower() for k in ["title", "abstract", "doi", "published"]) else 0.0
    return min(1.0, host_bonus + length_bonus + metadata_bonus)


@dataclass
class EvidenceMemory:
    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.executescript(_SCHEMA)
            # Migrate older v0.1 databases in place.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(sources)")}
            for name, decl in [
                ("instruction_risk", "REAL NOT NULL DEFAULT 0.0"),
                ("quality_score", "REAL NOT NULL DEFAULT 0.0"),
                ("quarantined", "INTEGER NOT NULL DEFAULT 0"),
            ]:
                if name not in cols:
                    conn.execute(f"ALTER TABLE sources ADD COLUMN {name} {decl}")

    def add_document(self, doc: WebDocument) -> int:
        risk = instruction_risk(doc.text)
        quality = source_quality(doc.url, doc.text)
        quarantined = int(risk >= 0.35 or quality < 0.35)
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO sources
                (url, sha256, content_type, retrieved_unix, trust_label, text,
                 instruction_risk, quality_score, quarantined)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    doc.url, doc.sha256, doc.content_type, doc.retrieved_unix,
                    doc.trust_label, doc.text, risk, quality, quarantined,
                ),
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

    def add_curriculum(self, query: str, source_mix: dict, signals: dict, promoted: bool) -> int:
        with sqlite3.connect(self.path) as conn:
            cur = conn.execute(
                "INSERT INTO curricula(created_unix, query, source_mix_json, evidence_signals_json, promoted) VALUES(?,?,?,?,?)",
                (time.time(), query, json.dumps(source_mix, sort_keys=True), json.dumps(signals, sort_keys=True), int(promoted)),
            )
            return int(cur.lastrowid)

    def trusted_texts(self, limit: int = 100) -> list[tuple[int, str, str, float]]:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                """SELECT id, url, text, quality_score FROM sources
                WHERE quarantined=0 ORDER BY quality_score DESC, retrieved_unix DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [(int(i), str(url), str(text), float(q)) for i, url, text, q in rows]

    def corpus_stats(self) -> dict:
        with sqlite3.connect(self.path) as conn:
            sources = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            observations = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            experiments = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            curricula = conn.execute("SELECT COUNT(*) FROM curricula").fetchone()[0]
            quarantined = conn.execute("SELECT COUNT(*) FROM sources WHERE quarantined=1").fetchone()[0]
        return {
            "sources": sources,
            "quarantined_sources": quarantined,
            "observations": observations,
            "experiments": experiments,
            "curricula": curricula,
        }
