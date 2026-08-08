"""Allowlisted research ingestion from arXiv and Crossref."""
from __future__ import annotations
from dataclasses import dataclass
import json
import re
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

from .safe_web import SafeWebClient
from .memory import EvidenceMemory


@dataclass
class ResearchResult:
    title: str
    url: str
    abstract: str
    published: str = ""
    source: str = ""


class Researcher:
    def __init__(self, web: SafeWebClient, memory: EvidenceMemory):
        self.web = web
        self.memory = memory

    def search_arxiv(self, query: str, max_results: int = 5) -> list[ResearchResult]:
        max_results = max(1, min(max_results, 10))
        url = (
            "https://export.arxiv.org/api/query?search_query=all:"
            f"{quote_plus(query)}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
        )
        doc = self.web.get(url)
        sid = self.memory.add_document(doc)
        root = ET.fromstring(doc.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        results: list[ResearchResult] = []
        for entry in root.findall("a:entry", ns):
            title = " ".join((entry.findtext("a:title", default="", namespaces=ns)).split())
            abstract = " ".join((entry.findtext("a:summary", default="", namespaces=ns)).split())
            published = entry.findtext("a:published", default="", namespaces=ns)
            link = entry.findtext("a:id", default="", namespaces=ns)
            result = ResearchResult(title, link, abstract, published, "arxiv")
            results.append(result)
            self.memory.add_observation(
                "paper_metadata",
                result.__dict__,
                source_id=sid,
            )
        return results

    def search_crossref(self, query: str, max_results: int = 5) -> list[ResearchResult]:
        max_results = max(1, min(max_results, 10))
        url = f"https://api.crossref.org/works?query={quote_plus(query)}&rows={max_results}&select=title,URL,abstract,published"
        doc = self.web.get(url)
        sid = self.memory.add_document(doc)
        payload = json.loads(doc.text)
        results: list[ResearchResult] = []
        for item in payload.get("message", {}).get("items", []):
            title = " ".join((item.get("title") or [""])[0].split())
            abstract = re.sub("<[^>]+>", " ", item.get("abstract", ""))
            abstract = " ".join(abstract.split())
            result = ResearchResult(title, item.get("URL", ""), abstract, source="crossref")
            results.append(result)
            self.memory.add_observation("paper_metadata", result.__dict__, source_id=sid)
        return results

    @staticmethod
    def evidence_signals(results: list[ResearchResult]) -> dict[str, float]:
        text = " ".join((r.title + " " + r.abstract).lower() for r in results)
        groups = {
            "robustness": ["robust", "uncertainty", "distribution shift", "worst-case"],
            "goal_capacity": ["goal", "option", "empowerment", "controllability", "reachability"],
            "self_improvement": ["self-improv", "self-evol", "evolutionary", "meta-learning", "adapt"],
            "safety": ["safety", "sandbox", "risk", "security", "constraint"],
            "world_models": ["world model", "model-based", "predictive", "planning"],
        }
        total = max(1, len(text.split()))
        return {
            name: sum(text.count(term) for term in terms) / total
            for name, terms in groups.items()
        }
