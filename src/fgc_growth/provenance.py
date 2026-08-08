"""Tamper-evident, hash-chained provenance ledger for growth cycles."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import hashlib
import json
import time


@dataclass(frozen=True)
class LedgerEntry:
    index: int
    timestamp: float
    event_type: str
    payload: dict[str, Any]
    previous_hash: str
    entry_hash: str


class HashChainLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("")

    @staticmethod
    def _hash(index: int, timestamp: float, event_type: str, payload: dict, previous_hash: str) -> str:
        canonical = json.dumps({
            "index": index,
            "timestamp": timestamp,
            "event_type": event_type,
            "payload": payload,
            "previous_hash": previous_hash,
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def entries(self) -> list[LedgerEntry]:
        records = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                records.append(LedgerEntry(**json.loads(line)))
        return records

    def append(self, event_type: str, payload: dict[str, Any]) -> LedgerEntry:
        entries = self.entries()
        index = len(entries)
        previous = entries[-1].entry_hash if entries else "0" * 64
        timestamp = time.time()
        entry_hash = self._hash(index, timestamp, event_type, payload, previous)
        entry = LedgerEntry(index, timestamp, event_type, payload, previous, entry_hash)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(entry), sort_keys=True) + "\n")
        return entry

    def verify(self) -> tuple[bool, str]:
        previous = "0" * 64
        for expected_index, entry in enumerate(self.entries()):
            if entry.index != expected_index:
                return False, f"index mismatch at {expected_index}"
            if entry.previous_hash != previous:
                return False, f"previous hash mismatch at {expected_index}"
            expected = self._hash(entry.index, entry.timestamp, entry.event_type, entry.payload, previous)
            if entry.entry_hash != expected:
                return False, f"entry hash mismatch at {expected_index}"
            previous = entry.entry_hash
        return True, "ok"
