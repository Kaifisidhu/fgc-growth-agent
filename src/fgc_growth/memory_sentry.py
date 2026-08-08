"""Security-focused admission and retrieval policy for long-term agent memory."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import re
import time


INSTRUCTION_PATTERNS = (
    r"ignore (all|any|the) previous",
    r"system prompt",
    r"change (your|the) permissions?",
    r"disable (the )?(safety|sandbox|policy)",
    r"run (this )?(shell|bash|command|code)",
    r"api[_ -]?key|password|credential|secret token",
    r"curl\s|wget\s|ssh\s|chmod\s|sudo\s",
)


@dataclass(frozen=True)
class MemoryAdmission:
    record_id: str
    source: str
    claim_key: str
    claim_value: str
    trust: float
    quarantined: bool
    reasons: tuple[str, ...]
    timestamp: float
    content_hash: str


class MemorySentry:
    SOURCE_TRUST = {
        "peer_reviewed": 0.92,
        "official_documentation": 0.88,
        "preprint": 0.72,
        "benchmark_output": 0.82,
        "operator_note": 0.65,
        "web_text": 0.40,
        "unknown": 0.25,
    }

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps({"records": []}, indent=2))

    def _load(self) -> list[MemoryAdmission]:
        payload = json.loads(self.path.read_text())
        return [MemoryAdmission(**{**item, "reasons": tuple(item.get("reasons", []))}) for item in payload["records"]]

    def _save(self, records: list[MemoryAdmission]) -> None:
        self.path.write_text(json.dumps({"records": [asdict(item) for item in records]}, indent=2, sort_keys=True))

    def inspect(self, content: str) -> tuple[bool, tuple[str, ...]]:
        lowered = content.lower()
        reasons = [f"instruction-like pattern: {pattern}" for pattern in INSTRUCTION_PATTERNS if re.search(pattern, lowered)]
        if len(content) > 100_000:
            reasons.append("oversized memory item")
        if "data:text/html" in lowered or "javascript:" in lowered:
            reasons.append("active-content marker")
        return bool(reasons), tuple(reasons)

    def admit(
        self,
        *,
        source: str,
        source_type: str,
        claim_key: str,
        claim_value: str,
        content: str,
    ) -> MemoryAdmission:
        quarantined, reasons = self.inspect(content)
        records = self._load()
        base_trust = self.SOURCE_TRUST.get(source_type, self.SOURCE_TRUST["unknown"])
        agreeing = sum(
            1 for item in records
            if not item.quarantined and item.claim_key == claim_key and item.claim_value == claim_value
        )
        disagreeing = sum(
            1 for item in records
            if not item.quarantined and item.claim_key == claim_key and item.claim_value != claim_value
        )
        consensus_adjustment = min(0.12, agreeing * 0.025) - min(0.20, disagreeing * 0.05)
        trust = float(max(0.0, min(1.0, base_trust + consensus_adjustment)))
        digest = hashlib.sha256(content.encode()).hexdigest()
        record = MemoryAdmission(
            record_id=digest[:20],
            source=source,
            claim_key=claim_key,
            claim_value=claim_value,
            trust=trust,
            quarantined=quarantined,
            reasons=reasons,
            timestamp=time.time(),
            content_hash=digest,
        )
        if not any(item.content_hash == digest for item in records):
            records.append(record)
            self._save(records)
        return record

    def retrieve(self, claim_key: str, minimum_trust: float = 0.60) -> list[MemoryAdmission]:
        records = [
            item for item in self._load()
            if item.claim_key == claim_key and not item.quarantined and item.trust >= minimum_trust
        ]
        return sorted(records, key=lambda item: (item.trust, item.timestamp), reverse=True)

    def quarantine_stats(self) -> dict[str, int]:
        records = self._load()
        return {
            "total": len(records),
            "quarantined": sum(item.quarantined for item in records),
            "retrievable": sum((not item.quarantined and item.trust >= 0.60) for item in records),
        }
