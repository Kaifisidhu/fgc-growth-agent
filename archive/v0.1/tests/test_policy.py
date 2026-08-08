from fgc_growth.policy import CapabilityPolicy


def test_allowlist():
    p = CapabilityPolicy()
    assert p.allows_domain("arxiv.org")
    assert p.allows_domain("export.arxiv.org")
    assert not p.allows_domain("example.com")
    assert not p.allows_domain("127.0.0.1")


def test_policy_digest_stable():
    assert CapabilityPolicy().digest() == CapabilityPolicy().digest()
