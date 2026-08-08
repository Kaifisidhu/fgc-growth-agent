import json

from fgc_growth.provenance import HashChainLedger


def test_hash_chain_detects_tampering(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = HashChainLedger(path)
    ledger.append("start", {"a": 1})
    ledger.append("end", {"b": 2})
    assert ledger.verify() == (True, "ok")
    lines = path.read_text().splitlines()
    item = json.loads(lines[0])
    item["payload"]["a"] = 99
    lines[0] = json.dumps(item)
    path.write_text("\n".join(lines) + "\n")
    assert ledger.verify()[0] is False
