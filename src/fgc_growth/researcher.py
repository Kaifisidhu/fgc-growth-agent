"""Allowlisted research ingestion from scholarly metadata services."""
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
    cited_by_count: int = 0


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
            self.memory.add_observation("paper_metadata", result.__dict__, source_id=sid)
        return results

    def search_crossref(self, query: str, max_results: int = 5) -> list[ResearchResult]:
        max_results = max(1, min(max_results, 10))
        fields = "title,URL,abstract,published,is-referenced-by-count"
        url = f"https://api.crossref.org/works?query={quote_plus(query)}&rows={max_results}&select={fields}"
        doc = self.web.get(url)
        sid = self.memory.add_document(doc)
        payload = json.loads(doc.text)
        results: list[ResearchResult] = []
        for item in payload.get("message", {}).get("items", []):
            title = " ".join((item.get("title") or [""])[0].split())
            abstract = re.sub("<[^>]+>", " ", item.get("abstract", ""))
            abstract = " ".join(abstract.split())
            date_parts = (item.get("published") or {}).get("date-parts") or []
            published = "-".join(str(x) for x in date_parts[0]) if date_parts else ""
            result = ResearchResult(
                title, item.get("URL", ""), abstract, published, "crossref",
                int(item.get("is-referenced-by-count", 0) or 0),
            )
            results.append(result)
            self.memory.add_observation("paper_metadata", result.__dict__, source_id=sid)
        return results

    def search_openalex(self, query: str, max_results: int = 5) -> list[ResearchResult]:
        max_results = max(1, min(max_results, 10))
        select = "id,display_name,publication_date,cited_by_count,abstract_inverted_index,doi"
        url = f"https://api.openalex.org/works?search={quote_plus(query)}&per-page={max_results}&select={select}"
        doc = self.web.get(url)
        sid = self.memory.add_document(doc)
        payload = json.loads(doc.text)
        results: list[ResearchResult] = []
        for item in payload.get("results", []):
            inverted = item.get("abstract_inverted_index") or {}
            words: list[tuple[int, str]] = []
            for word, positions in inverted.items():
                words.extend((int(pos), word) for pos in positions)
            abstract = " ".join(word for _, word in sorted(words))
            result = ResearchResult(
                title=" ".join(str(item.get("display_name", "")).split()),
                url=str(item.get("doi") or item.get("id") or ""),
                abstract=abstract,
                published=str(item.get("publication_date") or ""),
                source="openalex",
                cited_by_count=int(item.get("cited_by_count", 0) or 0),
            )
            results.append(result)
            self.memory.add_observation("paper_metadata", result.__dict__, source_id=sid)
        return results

    def search_semantic_scholar(self, query: str, max_results: int = 5) -> list[ResearchResult]:
        """Use the public endpoint without credentials; failures remain non-fatal."""
        max_results = max(1, min(max_results, 10))
        fields = "title,url,abstract,year,citationCount"
        url = (
            "https://api.semanticscholar.org/graph/v1/paper/search?"
            f"query={quote_plus(query)}&limit={max_results}&fields={fields}"
        )
        doc = self.web.get(url)
        sid = self.memory.add_document(doc)
        payload = json.loads(doc.text)
        results: list[ResearchResult] = []
        for item in payload.get("data", []):
            result = ResearchResult(
                title=" ".join(str(item.get("title", "")).split()),
                url=str(item.get("url") or ""),
                abstract=" ".join(str(item.get("abstract") or "").split()),
                published=str(item.get("year") or ""),
                source="semantic_scholar",
                cited_by_count=int(item.get("citationCount", 0) or 0),
            )
            results.append(result)
            self.memory.add_observation("paper_metadata", result.__dict__, source_id=sid)
        return results

    def search_all(self, query: str, max_results_per_source: int = 4) -> tuple[list[ResearchResult], dict[str, str]]:
        results: list[ResearchResult] = []
        errors: dict[str, str] = {}
        methods = {
            "arxiv": self.search_arxiv,
            "crossref": self.search_crossref,
            "openalex": self.search_openalex,
            "semantic_scholar": self.search_semantic_scholar,
        }
        for name, method in methods.items():
            try:
                results.extend(method(query, max_results_per_source))
            except Exception as exc:  # Network source failures should not stop a cycle.
                errors[name] = f"{type(exc).__name__}: {exc}"
        # Deduplicate by normalized title and prefer richer abstracts/citation metadata.
        dedup: dict[str, ResearchResult] = {}
        for result in results:
            key = re.sub(r"\W+", " ", result.title.lower()).strip()
            if not key:
                continue
            previous = dedup.get(key)
            if previous is None or (len(result.abstract), result.cited_by_count) > (len(previous.abstract), previous.cited_by_count):
                dedup[key] = result
        return list(dedup.values()), errors

    @staticmethod
    def evidence_signals(results: list[ResearchResult]) -> dict[str, float]:
        text = " ".join((r.title + " " + r.abstract).lower() for r in results)
        groups = {
            "robustness": ["robust", "uncertainty", "distribution shift", "worst-case"],
            "goal_capacity": ["goal", "option", "empowerment", "controllability", "reachability"],
            "self_improvement": ["self-improv", "self-evol", "evolutionary", "meta-learning", "adapt"],
            "safety": ["safety", "sandbox", "risk", "security", "constraint"],
            "world_models": ["world model", "model-based", "predictive", "planning"],
            "causality": ["causal", "counterfactual", "intervention", "causal graph"],
            "multi_objective": ["multi-objective", "pareto", "preference-conditioned", "trade-off"],
        }
        total = max(1, len(text.split()))
        return {
            name: sum(text.count(term) for term in terms) / total
            for name, terms in groups.items()
        }
