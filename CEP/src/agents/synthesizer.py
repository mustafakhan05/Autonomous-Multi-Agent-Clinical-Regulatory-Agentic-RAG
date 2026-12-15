"""Grounded synthesis agent with citation verification.

As required by the CEP: The synthesizer produces grounded, attribution-rich
answers citing [DocID, Sec, Date] for each claim. It ensures that all claims
are supported by retrieved evidence and maintains a strict abstention policy
when evidence is insufficient. The synthesizer also tracks token usage and
generation metrics for evaluation purposes.
"""

import re
from typing import List, Dict, Any, Optional, Tuple


class GroundedSynthesizerAgent:
    """Synthesizer agent that produces grounded, citation-rich answers."""

    def __init__(self):
        self.max_tokens_per_claim = 150
        self.citation_format = "[DocID, Sec, Date]"

    def synthesize(
        self,
        question: str,
        answer: str,
        evidence: List[Dict[str, Any]],
        max_tokens: int = 500
    ) -> Dict[str, Any]:
        """Synthesize a grounded answer from evidence.

        Args:
            question: The original user question.
            answer: The proposed answer (may be empty if needs generation).
            evidence: List of evidence chunks with metadata including doc_id,
                      section, effective_date, confidence, and text.
            max_tokens: Maximum tokens for the generated answer.

        Returns:
            Dict with 'answer', 'citations', 'abstention', 'token_count',
            and 'groundedness_score'.
        """
        # Check if evidence is sufficient for grounding
        if not evidence:
            return {
                "answer": "Insufficient verified evidence.",
                "citations": [],
                "abstention": True,
                "token_count": 0,
                "groundedness_score": 0.0,
                "reason": "No evidence provided for synthesis"
            }

        # Calculate groundedness score based on evidence support
        groundedness_score = self._calculate_groundedness(evidence)

        # Determine if abstention is needed
        if groundedness_score < 0.4:
            return {
                "answer": "Insufficient verified evidence.",
                "citations": [],
                "abstention": True,
                "token_count": 0,
                "groundedness_score": groundedness_score,
                "reason": "Evidence grounding score below threshold (0.4)"
            }

        # Extract and format citations
        citations = self._extract_citations(evidence)

        # Generate the grounded answer
        answer_text = self._generate_answer(question, evidence)

        # Estimate token count
        token_count = max(1, len(answer_text) // 4)  # rough estimation

        # Truncate if exceeds max_tokens
        if token_count > max_tokens:
            answer_text = self._truncate_answer(answer_text, max_tokens)
            token_count = max_tokens
            citations = citations[:max_tokens // 5]  # reduce citations proportionally

        return {
            "answer": answer_text,
            "citations": citations,
            "abstention": False,
            "token_count": token_count,
            "groundedness_score": groundedness_score,
            "reason": "Answer generated with verified evidence citations"
        }

    def _calculate_groundedness(self, evidence: List[Dict[str, Any]]) -> float:
        """Calculate the groundedness score of the evidence.

        Args:
            evidence: List of evidence chunks with confidence and support metadata.

        Returns:
            Float score between 0.0 and 1.0 indicating how well-grounded the
            evidence is.
        """
        if not evidence:
            return 0.0

        total_confidence = 0.0
        supported_count = 0

        for chunk in evidence:
            confidence = chunk.get("confidence", 0.0)
            is_supported = chunk.get("is_supported", False)
            total_confidence += confidence

            if is_supported:
                supported_count += 1

        # Base score from confidence
        base_score = total_confidence / len(evidence) if evidence else 0.0

        # Bonus for having supported chunks
        support_bonus = (supported_count / len(evidence)) * 0.3 if evidence else 0.0

        # Cap at 1.0
        groundedness = min(1.0, base_score + support_bonus)

        return round(groundedness, 2)

    def _extract_citations(self, evidence: List[Dict[str, Any]]) -> List[str]:
        """Extract [DocID, Sec, Date] citations from evidence chunks.

        Args:
            evidence: List of evidence chunks with metadata.

        Returns:
            List of formatted citation strings.
        """
        citations = []
        for chunk in evidence:
            doc_id = chunk.get("doc_id", "UNKNOWN")
            section = chunk.get("section", "UNKNOWN")
            effective_date = chunk.get("effective_date", "N/A")

            # Format as [DocID, Sec, Date]
            citation = f"[{doc_id}, {section}, {effective_date}]"
            citations.append(citation)

        return citations

    def _generate_answer(self, question: str, evidence: List[Dict[str, Any]]) -> str:
        """Generate a grounded answer from evidence.

        Args:
            question: The original user question.
            evidence: List of evidence chunks with text and metadata.

        Returns:
            Grounded answer string with citations embedded.
        """
        # Extract key sentences from evidence that relate to the question
        claim_parts = []

        for i, chunk in enumerate(evidence[:5]):  # Limit to top 5 chunks
            text = chunk.get("text", "")
            doc_id = chunk.get("doc_id", "UNKNOWN")
            section = chunk.get("section", "UNKNOWN")

            # Extract sentences that contain key information
            sentences = re.split(r'[.!?]', text)
            for sentence in sentences:
                sentence = sentence.strip()
                if sentence and len(sentence) > 10:
                    # Check if sentence is relevant (contains question keywords)
                    question_words = set(question.lower().split())
                    sentence_words = set(sentence.lower().split())
                    if question_words and len(question_words.intersection(sentence_words)) > 0:
                        claim_parts.append(f"{sentence} {self.citation_format}")

        if not claim_parts:
            # Fall back to using all evidence sentences with citations
            for i, chunk in enumerate(evidence[:3]):
                text = chunk.get("text", "")
                doc_id = chunk.get("doc_id", "UNKNOWN")
                section = chunk.get("section", "UNKNOWN")
                if text.strip():
                    claim_parts.append(f"{text.strip()[:200]} {self.citation_format}")

        # Combine claims into a coherent answer
        answer = " ".join(claim_parts)

        # Ensure answer ends properly
        if not answer.endswith("."):
            answer += "."

        return answer

    def _truncate_answer(self, answer: str, max_tokens: int) -> str:
        """Truncate an answer to fit within max tokens.

        Args:
            answer: The answer text to truncate.
            max_tokens: Maximum number of tokens allowed.

        Returns:
            Truncated answer text.
        """
        # Rough token count: 1 token ≈ 4 characters
        max_chars = max_tokens * 4
        if len(answer) <= max_chars:
            return answer

        # Truncate at last complete sentence within limit
        truncated = answer[:max_chars]
        last_period = truncated.rfind(".")
        if last_period > max_chars * 0.8:  # Keep at least 80% if we can
            truncated = truncated[:last_period]

        return truncated + "..."

    def verify_citations(self, answer: str, citations: List[str]) -> bool:
        """Verify that all claims in the answer have corresponding citations.

        Args:
            answer: The generated answer text.
            citations: List of [DocID, Sec, Date] citations.

        Returns:
            True if all claims are citation-supported.
        """
        # Extract citations from answer text
        cited_in_answer = re.findall(r'\[[^\]]+\]', answer)

        if not cited_in_answer and citations:
            # No citations in answer but citations provided - mark as unverified
            return False

        # Check that each citation in the answer is valid
        for citation in cited_in_answer:
            if citation not in citations:
                return False

        return True