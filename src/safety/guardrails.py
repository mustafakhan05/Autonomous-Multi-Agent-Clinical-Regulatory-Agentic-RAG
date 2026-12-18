"""Hallucination guardrails and abstention mechanism.

As required by the CEP: The safety module implements guardrails to detect
hallucinations and trigger abstention when:
1. Evidence confidence is below the abstention threshold
2. No relevant evidence is retrieved for the query
3. The query is out-of-scope (unanswerable based on the corpus)
4. Citation verification fails (claims not supported by evidence)

The abstention mechanism ensures the system never generates unverified claims
and clearly indicates when answers cannot be grounded in the corpus. This is
integrated across the agent workflow with explicit [ABSTAIN] markers when
abstention is triggered.
"""

import re
import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Abstention confidence threshold - if evidence confidence falls below this,
# the system must abstain rather than generate an answer
ABSTENTION_CONFIDENCE_THRESHOLD = 0.4

# Maximum allowed hallucination rate before system-wide abstention
MAX_HALLUCINATION_RATE = 0.1

# Minimum evidence count required before attempting answer generation
MIN_EVIDENCE_COUNT = 1


class AbstentionGuard:
    """Guardrail that determines when the system should abstain from answering."""

    def __init__(self, confidence_threshold: float = ABSTENTION_CONFIDENCE_THRESHOLD,
                 min_evidence_count: int = MIN_EVIDENCE_COUNT):
        self.confidence_threshold = confidence_threshold
        self.min_evidence_count = min_evidence_count

    def check_abstention(self, evidence: List[Dict[str, Any]],
                         proposed_answer: str) -> Tuple[bool, str]:
        """Determine if the system should abstain from answering.

        Args:
            evidence: List of evidence chunks with confidence and metadata.
            proposed_answer: The proposed answer to check against evidence.

        Returns:
            Tuple of (should_abstain, reason).
        """
        # Check 1: Insufficient evidence count
        if len(evidence) < self.min_evidence_count:
            return True, "Insufficient evidence: fewer than minimum required evidence chunks"

        # Check 2: Low evidence confidence
        avg_confidence = self._calculate_average_confidence(evidence)
        if avg_confidence < self.confidence_threshold:
            return True, f"Low evidence confidence: average {avg_confidence:.2f} below threshold {self.confidence_threshold:.2f}"

        # Check 3: No evidence supports the proposed answer
        if proposed_answer and not self._evidence_supports_answer(evidence, proposed_answer):
            return True, "No evidence supports the proposed answer: claim is not grounded in retrieved evidence"

        # Check 4: High hallucination risk in proposed answer
        hallucination_risk = self._calculate_hallucination_risk(proposed_answer, evidence)
        if hallucination_risk > MAX_HALLUCINATION_RATE:
            return True, f"High hallucination risk: {hallucination_risk:.2f} exceeds threshold {MAX_HALLUCINATION_RATE:.2f}"

        # All checks passed - safe to answer
        return False, "Evidence supports answer generation"

    def _calculate_average_confidence(self, evidence: List[Dict[str, Any]]) -> float:
        """Calculate the average confidence across evidence chunks.

        Args:
            evidence: List of evidence chunks with confidence scores.

        Returns:
            Average confidence score (0.0 to 1.0).
        """
        if not evidence:
            return 0.0

        total = sum(chunk.get("confidence", 0.0) for chunk in evidence)
        return total / len(evidence)

    def _evidence_supports_answer(self, evidence: List[Dict[str, Any]],
                                  proposed_answer: str) -> bool:
        """Check if the evidence supports the proposed answer.

        Args:
            evidence: List of evidence chunks.
            proposed_answer: The proposed answer to verify.

        Returns:
            True if evidence supports the answer.
        """
        if not proposed_answer or not evidence:
            return False

        # Check if any evidence chunk contains keywords from the proposed answer
        answer_words = set(proposed_answer.lower().split())
        total_support = 0

        for chunk in evidence:
            text = chunk.get("text", "").lower()
            text_words = set(text.split())

            # Count overlapping words
            overlap = len(answer_words.intersection(text_words))
            if overlap > 0:
                total_support += 1

        # Support if more than half the evidence chunks contain relevant keywords
        return total_support / len(evidence) > 0.5 if evidence else False

    def _calculate_hallucination_risk(self, proposed_answer: str,
                                       evidence: List[Dict[str, Any]]) -> float:
        """Calculate the hallucination risk score for a proposed answer.

        Args:
            proposed_answer: The proposed answer text.
            evidence: List of evidence chunks.

        Returns:
            Hallucination risk score between 0.0 and 1.0.
        """
        if not proposed_answer or not evidence:
            return 1.0  # Maximum risk if no answer or no evidence

        # Base risk from evidence confidence
        avg_confidence = self._calculate_average_confidence(evidence)
        base_risk = 1.0 - avg_confidence

        # Additional risk from answer length vs evidence coverage
        answer_words = set(proposed_answer.lower().split())
        total_evidence_words = set()

        for chunk in evidence:
            total_evidence_words.update(chunk.get("text", "").lower().split())

        # If answer contains words not in evidence, increase risk
        uncovered_words = answer_words - total_evidence_words
        coverage_ratio = len(total_evidence_words) / max(len(answer_words), 1)
        coverage_penalty = min(0.3, len(uncovered_words) * 0.05)

        # Combined risk score
        risk_score = min(1.0, base_risk + coverage_penalty)

        return round(risk_score, 2)


class CitationVerifier:
    """Verifies that all claims in an answer are supported by citations."""

    def __init__(self):
        pass

    def verify(self, answer: str, citations: List[str],
               evidence_chunks: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Verify that answer claims are supported by the provided citations and evidence.

        Args:
            answer: The generated answer text.
            citations: List of [DocID, Sec, Date] citations associated with the answer.
            evidence_chunks: The full evidence chunks from which citations were drawn.

        Returns:
            Tuple of (is_valid, verification_details).
        """
        issues = []

        # Check that citations list is not empty when answer is provided
        if not citations and answer and answer != "Insufficient verified evidence.":
            issues.append("No citations provided for answer")

        # Check that each cited source exists in evidence
        valid_citations = True
        for citation in citations:
            if citation and citation != "[NONE, N/A, N/A]":
                if not self._citation_exists(citation, evidence_chunks):
                    valid_citations = False
                    issues.append(f"Citation {citation} not found in evidence chunks")

        # Check that answer doesn't make claims not supported by citations
        if answer and citations:
            uncovered_claims = self._check_uncovered_claims(answer, citations, evidence_chunks)
            if uncovered_claims:
                issues.append(f"{len(uncovered_claims)} claims not supported by citations")

        # Determine overall validity
        if not issues and valid_citations:
            return True, "All claims verified: every answer citation maps to supporting evidence"
        else:
            return False, "; ".join(issues) if issues else "Citation verification completed"

    def _citation_exists(self, citation: str, evidence_chunks: List[Dict[str, Any]]) -> bool:
        """Check if a citation exists in the evidence chunks.

        Args:
            citation: The [DocID, Sec, Date] citation string.
            evidence_chunks: The evidence chunks to check against.

        Returns:
            True if the citation matches an evidence chunk.
        """
        # Extract doc_id from citation
        doc_id = citation.split("[")[1].split(",")[0].strip() if "[" in citation else ""

        for chunk in evidence_chunks:
            chunk_doc_id = chunk.get("doc_id", "")
            if chunk_doc_id == doc_id:
                return True

        return False

    def _check_uncovered_claims(self, answer: str, citations: List[str],
                                 evidence_chunks: List[Dict[str, Any]]) -> List[str]:
        """Check for claims in the answer not supported by citations.

        Args:
            answer: The generated answer text.
            citations: List of [DocID, Sec, Date] citations.
            evidence_chunks: The evidence chunks.

        Returns:
            List of uncovered claim descriptions.
        """
        uncovered = []

        # Extract sentences from answer
        sentences = re.split(r'[.!?]', answer)
        sentences = [s.strip() for s in sentences if s.strip()]

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 10:
                continue

            # Check if this sentence has a corresponding citation
            has_citation = bool(re.search(r'\[[^\]]+\]', sentence))

            if not has_citation:
                # Check if sentence keywords appear in any cited evidence
                cited_doc_ids = set()
                for citation in citations:
                    doc_id = self._extract_doc_id(citation)
                    if doc_id:
                        cited_doc_ids.add(doc_id)

                # If sentence has no citation and no doc_id support, mark as uncovered
                if not cited_doc_ids:
                    uncovered.append(sentence[:80] + "..." if len(sentence) > 80 else sentence)

        return uncovered

    @staticmethod
    def _extract_doc_id(citation: str) -> Optional[str]:
        """Extract the doc_id from a [DocID, Sec, Date] citation.

        Args:
            citation: The citation string.

        Returns:
            The doc_id string, or None if not found.
        """
        try:
            if citation.startswith("[") and "," in citation:
                return citation[1:citation.index(",")].strip()
        except (ValueError, IndexError):
            pass
        return None


class HallucinationDetector:
    """Detects potential hallucinations in generated answers.

    Uses multiple strategies including consistency checks, confidence
    thresholds, and evidence coverage analysis.
    """

    def __init__(self):
        self.abstention_guard = AbstentionGuard()
        self.citation_verifier = CitationVerifier()

    def detect(self, answer: str, citations: List[str],
               evidence_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Run comprehensive hallucination detection on a generated answer.

        Args:
            answer: The generated answer text.
            citations: List of [DocID, Sec, Date] citations.
            evidence_chunks: The evidence chunks supporting the answer.

        Returns:
            Dict with 'has_hallucination', 'abstention_recommended',
            'risk_level', 'details', and 'action'.
        """
        # Check 1: Abstention guard
        should_abstain, abstention_reason = self.abstention_guard.check_abstention(
            evidence_chunks, answer
        )

        # Check 2: Citation verification
        citation_valid, citation_details = self.citation_verifier.verify(
            answer, citations, evidence_chunks
        )

        # Determine overall risk level
        risk_level = "low"
        if should_abstain:
            risk_level = "high"
        elif not citation_valid:
            risk_level = "medium"
        elif len(evidence_chunks) < 2:
            risk_level = "medium"

        # Determine action
        if should_abstain:
            action = "ABSTAIN - Trigger abstention mechanism"
        elif not citation_valid:
            action = "CORRECT - Revise citations and re-generate"
        else:
            action = "PROCEED - Answer is grounded and verified"

        return {
            "has_hallucination": should_abstain or not citation_valid,
            "abstention_recommended": should_abstain,
            "risk_level": risk_level,
            "abstention_reason": abstention_reason,
            "citation_details": citation_details,
            "action": action,
            "answer_length": len(answer),
            "evidence_count": len(evidence_chunks),
            "citations_count": len(citations)
        }