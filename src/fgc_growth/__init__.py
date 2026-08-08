"""FGC Growth Agent: bounded research, memory, and empirical self-improvement."""
from .policy import CapabilityPolicy
from .memory import EvidenceMemory
from .safe_web import SafeWebClient
from .evolution import EvolutionEngine, CandidateGenome, AcceptanceDecision

__all__ = [
    "CapabilityPolicy",
    "EvidenceMemory",
    "SafeWebClient",
    "EvolutionEngine",
    "CandidateGenome",
    "AcceptanceDecision",
]

__version__ = "0.5.0"
