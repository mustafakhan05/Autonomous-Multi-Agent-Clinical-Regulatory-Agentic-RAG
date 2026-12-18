"""Safety module: Hallucination guardrails and abstention mechanism.

As required by the CEP: The safety module implements guardrails to detect
hallucinations and trigger abstention when evidence is insufficient or a query
is out-of-scope. The abstention mechanism ensures the system never generates
 unverified claims and clearly indicates when answers cannot be grounded in the
corpus. This includes confidence thresholds, abstention logic, and verification
checks integrated across the agent workflow.
"""

from .guardrails import AbstentionGuard, CitationVerifier, HallucinationDetector
from . import guardrails

__all__ = [
    "AbstentionGuard",
    "CitationVerifier", 
    "HallucinationDetector",
    "guardrails",
]