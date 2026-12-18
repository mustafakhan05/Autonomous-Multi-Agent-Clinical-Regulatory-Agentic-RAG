"""Evidence grader agent with maximum iteration limit.

As required by the CEP: The grader agent assesses whether retrieved evidence
supports the query answer, with a maximum of 3 iterations of retrieval-grade-
synthesis cycle. This prevents infinite loops and ensures bounded execution.

The grader returns a verdict of 'supported', 'not_supported', or 'insufficient'
along with a confidence score and specific feedback for the synthesizer.
"""

from typing import Dict, Any, Optional, Tuple


class RelevanceGraderAgent:
    """Grader agent that evaluates evidence relevance and support."""

    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations
        self.iteration_count = 0

    def grade_evidence(
        self,
        question: str,
        answer: str,
        evidence_chunks: List[Dict[str, Any]],
        iteration: int = 0
    ) -> Tuple[str, float, str, int]:
        """Grade whether evidence supports the answer.

        Args:
            question: The original user question.
            answer: The proposed answer to grade evidence against.
            evidence_chunks: List of retrieved evidence chunks with metadata.
            iteration: Current iteration number (0-indexed).

        Returns:
            Tuple of (verdict, confidence, feedback, iteration_count).
            verdict is one of: 'supported', 'not_supported', 'insufficient'
        """
        self.iteration_count = iteration + 1

        # Enforce max iterations limit
        if self.iteration_count > self.max_iterations:
            return "insufficient", 0.0, (
                f"Maximum iterations ({self.max_iterations}) exceeded. "
                "Unable to verify evidence support within iteration limit."
            ), self.iteration_count

        if not evidence_chunks:
            return "insufficient", 0.0, "No evidence chunks provided for grading", self.iteration_count

        # Grade each evidence chunk
        supported_count = 0
        not_supported_count = 0
        insufficient_count = 0
        total_confidence = 0.0

        for chunk in evidence_chunks:
            confidence = chunk.get("confidence", 0.0)
            total_confidence += confidence
            text = chunk.get("text", "").lower()

            # Check for direct support
            if self._check_direct_support(question, answer, text):
                supported_count += 1
            # Check for contradiction
            elif self._check_contradiction(question, answer, text):
                not_supported_count += 1
            # Check if evidence is relevant but inconclusive
            elif self._check_relevant_inconclusive(question, text):
                insufficient_count += 1
            else:
                insufficient_count += 1

        # Determine verdict based on evidence balance
        total = len(evidence_chunks)

        if supported_count > 0 and not_supported_count == 0:
            if supported_count / total >= 0.6:
                verdict = "supported"
                confidence = total_confidence / total if total > 0 else 0.0
            else:
                verdict = "insufficient"
                confidence = total_confidence / total if total > 0 else 0.0
        elif not_supported_count > supported_count:
            verdict = "not_supported"
            confidence = total_confidence / total if total > 0 else 0.0
        elif supported_count > 0 and not_supported_count > 0:
            # Conflicting evidence - depends on preponderance
            if supported_count >= not_supported_count:
                verdict = "supported"
                confidence = (supported_count * 0.8 + not_supported_count * 0.2) / total
            else:
                verdict = "not_supported"
                confidence = (not_supported_count * 0.8 + supported_count * 0.2) / total
        else:
            verdict = "insufficient"
            confidence = 0.0

        # Generate feedback
        feedback = self._generate_feedback(
            verdict, supported_count, not_supported_count, insufficient_count,
            total, total_confidence
        )

        return verdict, confidence, feedback, self.iteration_count

    def _check_direct_support(self, question: str, answer: str, text: str) -> bool:
        """Check if evidence text directly supports the answer.

        Args:
            question: The original question.
            answer: The proposed answer.
            text: The evidence text to check.

        Returns:
            True if evidence directly supports the answer.
        """
        # Simple keyword overlap check
        answer_words = set(answer.lower().split())
        text_words = set(text.split())

        if not answer_words:
            return False

        overlap = len(answer_words.intersection(text_words))
        overlap_ratio = overlap / len(answer_words) if answer_words else 0

        # Direct support if >50% of answer words appear in evidence
        return overlap_ratio > 0.5

    def _check_contradiction(self, question: str, answer: str, text: str) -> bool:
        """Check if evidence text contradicts the answer.

        Args:
            question: The original question.
            answer: The proposed answer.
            text: The evidence text to check.

        Returns:
            True if evidence contradicts the answer.
        """
        # Look for contradiction markers
        contradiction_markers = ["however", "contrary", "despite", "not", "without",
                                  "no evidence", "refutes", "against", "prevented"]
        text_lower = text.lower()

        has_contradiction_marker = any(marker in text_lower for marker in contradiction_markers)

        # Also check if the text directly negates the answer
        answer_keywords = set(answer.lower().split())
        text_keywords = set(text_lower.split())

        if not answer_keywords:
            return False

        # If a significant portion of negation markers exist alongside
        # answer keywords, it may indicate contradiction
        negation_count = sum(1 for w in text_lower.split() if w in ["not", "no", "never"])
        keyword_overlap = len(answer_keywords.intersection(text_keywords))

        return has_contradiction_marker and keyword_overlap > 0

    def _check_relevant_inconclusive(self, question: str, text: str) -> bool:
        """Check if evidence is relevant but inconclusive.

        Args:
            question: The original question.
            text: The evidence text to check.

        Returns:
            True if evidence is relevant but inconclusive.
        """
        # Check if the text contains relevant keywords but doesn't directly
        # support or contradict the answer
        question_words = set(question.lower().split())
        text_words = set(text.lower().split())

        if not question_words:
            return False

        relevance = len(question_words.intersection(text_words)) / len(question_words) if question_words else 0

        # Relevant if >30% of question words appear, but inconclusive if
        # no direct answer support is found
        return 0.3 < relevance < 0.7

    def _generate_feedback(
        self,
        verdict: str,
        supported_count: int,
        not_supported_count: int,
        insufficient_count: int,
        total: int,
        total_confidence: float
    ) -> str:
        """Generate human-readable feedback for the grading decision.

        Args:
            verdict: The grading verdict.
            supported_count: Number of chunks supporting the answer.
            not_supported_count: Number of chunks contradicting the answer.
            insufficient_count: Number of inconclusive chunks.
            total: Total number of chunks evaluated.
            total_confidence: Sum of confidence scores across chunks.

        Returns:
            String feedback describing the grading rationale.
        """
        if verdict == "supported":
            avg_conf = total_confidence / total if total > 0 else 0.0
            return (f"Evidence supports the answer: {supported_count}/{total} chunks "
                    f"provide direct support (avg confidence: {avg_conf:.2f})")
        elif verdict == "not_supported":
            avg_conf = total_confidence / total if total > 0 else 0.0
            return (f"Evidence does not support the answer: {not_supported_count}/{total} "
                    f"chunks provide contradictory information, "
                    f"{supported_count}/{total} provide support. "
                    f"Avg confidence: {avg_conf:.2f}")
        elif verdict == "insufficient":
            if self.iteration_count >= self.max_iterations:
                return (f"Insufficient evidence after {self.iteration_count}/"
                        f"{self.max_iterations} iterations. "
                        "Unable to verify claim with available evidence.")
            else:
                return (f"Insufficient evidence: {insufficient_count}/{total} chunks "
                        f"are inconclusive, {supported_count}/{total} provide support, "
                        f"{not_supported_count}/{total} contradict. "
                        f"Consider re-querying or additional retrieval.")
        else:
            return "Unable to determine grading feedback."

    def reset_iterations(self) -> None:
        """Reset the iteration counter."""
        self.iteration_count = 0