"""Read-only, allowlisted web retrieval with SSRF, quota, and trust boundaries."""
from __future__ import annotations
from dataclasses import dataclass
from html.parser import HTMLParser
import hashlib
import ipaddress
import socket
import time
from urllib.parse import urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError

from .policy import CapabilityLease, CapabilityPolicy


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "redirect disabled by capability policy", headers, fp)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._ignored += 1

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._ignored:
            self._ignored -= 1

    def handle_data(self, data):
        if not self._ignored:
            cleaned = " ".join(data.split())
            if cleaned:
                self.parts.append(cleaned)

    def text(self) -> str:
        return "\n".join(self.parts)


@dataclass(frozen=True)
class WebDocument:
    url: str
    content_type: str
    text: str
    sha256: str
    retrieved_unix: float
    trust_label: str = "external_untrusted_data"


class SafeWebClient:
    """Small, read-only client governed by a per-cycle capability lease."""

    def __init__(self, policy: CapabilityPolicy, lease: CapabilityLease | None = None):
        self.policy = policy
        self.lease = lease or policy.issue_lease()
        self._requests = 0
        self._bytes = 0
        self._opener = build_opener(_NoRedirect())
        self._last_request_by_domain: dict[str, float] = {}

    @property
    def usage(self) -> dict[str, int | bool]:
        return {
            "requests": self._requests,
            "bytes": self._bytes,
            "lease_active": self.lease.active(),
        }

    def _validate(self, url: str, method: str) -> str:
        if not self.policy.network_enabled:
            raise PermissionError("network disabled")
        if not self.lease.active():
            raise PermissionError("capability lease expired")
        if self._requests >= min(self.policy.max_requests_per_cycle, self.lease.request_budget):
            raise PermissionError("network request budget exhausted")
        if method.upper() not in self.policy.allowed_methods:
            raise PermissionError("HTTP method not allowed")
        parsed = urlparse(url)
        if parsed.scheme.lower() not in self.policy.allowed_schemes:
            raise PermissionError("URL scheme not allowed")
        if parsed.username or parsed.password:
            raise PermissionError("credentials in URLs are forbidden")
        if not parsed.hostname or not self.policy.allows_domain(parsed.hostname):
            raise PermissionError(f"domain not allowlisted: {parsed.hostname}")
        if parsed.port not in (None, 443):
            raise PermissionError("non-HTTPS port forbidden")
        for item in socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM):
            ip = ipaddress.ip_address(item[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise PermissionError(f"unsafe resolved address: {ip}")
        return parsed.hostname.lower()

    def _respect_interval(self, hostname: str) -> None:
        interval = (
            self.policy.arxiv_min_request_interval_seconds
            if hostname.endswith("arxiv.org")
            else self.policy.min_request_interval_seconds
        )
        last = self._last_request_by_domain.get(hostname)
        if last is not None:
            delay = interval - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last_request_by_domain[hostname] = time.monotonic()

    def request(self, url: str, method: str = "GET") -> WebDocument:
        method = method.upper()
        hostname = self._validate(url, method)
        self._respect_interval(hostname)
        req = Request(
            url,
            method=method,
            headers={
                "User-Agent": self.policy.user_agent,
                "Accept": "text/html,application/json,application/atom+xml,text/plain;q=0.9",
                "Cookie": "",
            },
        )
        self._requests += 1
        try:
            with self._opener.open(req, timeout=self.policy.timeout_seconds) as response:
                ctype = response.headers.get_content_type()
                if ctype not in {
                    "text/html", "text/plain", "application/json",
                    "application/atom+xml", "application/xml", "text/xml",
                }:
                    raise ValueError(f"content type not allowed: {ctype}")
                if method == "HEAD":
                    data = b""
                    raw = ""
                else:
                    remaining = min(
                        self.policy.max_response_bytes,
                        self.lease.byte_budget - self._bytes,
                        self.policy.max_bytes_per_cycle - self._bytes,
                    )
                    if remaining <= 0:
                        raise PermissionError("network byte budget exhausted")
                    data = response.read(remaining + 1)
                    if len(data) > remaining:
                        raise ValueError("response exceeds byte budget")
                    self._bytes += len(data)
                    charset = response.headers.get_content_charset() or "utf-8"
                    raw = data.decode(charset, errors="replace")
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"safe fetch failed: {exc}") from exc

        if ctype == "text/html":
            parser = _TextExtractor()
            parser.feed(raw)
            text = parser.text()
        else:
            text = raw
        text = text[: self.policy.max_response_bytes]
        return WebDocument(
            url=url,
            content_type=ctype,
            text=text,
            sha256=hashlib.sha256(data).hexdigest(),
            retrieved_unix=time.time(),
        )

    def get(self, url: str) -> WebDocument:
        return self.request(url, "GET")

    def head(self, url: str) -> WebDocument:
        return self.request(url, "HEAD")
