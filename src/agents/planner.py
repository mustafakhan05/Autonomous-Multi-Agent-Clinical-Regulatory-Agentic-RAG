"""Planner agent for query classification and decomposition.

As required by the CEP: The planner analyzes incoming queries, classifies them
into categories (single-hop factual, multi-hop synthesis, temporal conflict,
unanswerable), and decomposes complex queries into sub-components for routed
processing through the multi-agent workflow.
"""

import re
from typing import List, Dict, Any, Optional


class PlannerAgent:
    """Planner agent that classifies and decomposes queries."""

    def __init__(self):
        self.category_keywords = {
            "single_hop": [
                "maximum dosage", "minimum dosage", "recommended dosage",
                "contraindication", "side effects", "drug interactions",
                "pharmacological table", "elimination half-life",
                "first-line therapy", "treatment recommended",
                "monitoring frequency", "renal dosing", "pediatric dosing",
                "loading dose", "treatment duration"
            ],
            "multi_hop": [
                "compare", "synthesis", "combination", "protocol",
                "bridging", "switching", "alternative", "transition",
                "in addition to", "along with", "concurrent use",
                "versus", "compared to", "difference between"
            ],
            "temporal": [
                "current", "most recent", "changed from", "updated",
                "previously", "earlier guideline", "2019 vs 2023",
                "evolution", "over time", "since 20",
                "original guidance", "later guidance"
            ],
            "unanswerable": [
                "what should I take", "I think I have", "diagnosis code",
                "for my cat", "veterinary", "recreational use",
                "during my first trimester", "pregnancy advice",
                "mix this medication with", "severe headache"
            ]
        }

    def classify_query(self, question: str) -> Dict[str, str]:
        """Classify a question into a category and identify decomposition needs.

        Args:
            question: The user's question to classify.

        Returns:
            Dict with 'category', 'decomposition', and 'abstention' keys.
        """
        question_lower = question.lower()

        # Check unanswerable indicators first
        for keyword in self.category_keywords["unanswerable"]:
            if keyword in question_lower:
                return {
                    "category": "unanswerable",
                    "decomposition": [],
                    "abstention": True,
                    "reason": f"Query contains unanswerable indicator: {keyword}"
                }

        # Check temporal indicators
        temporal_count = sum(1 for kw in self.category_keywords["temporal"] if kw in question_lower)
        if temporal_count >= 1:
            return {
                "category": "temporal",
                "decomposition": self._decompose_temporal(question),
                "abstention": False,
                "reason": f"Query classified as temporal ({temporal_count} temporal indicators found)"
            }

        # Check single-hop factual indicators
        single_hop_count = sum(1 for kw in self.category_keywords["single_hop"] if kw in question_lower)
        if single_hop_count >= 1:
            return {
                "category": "single_hop",
                "decomposition": [],
                "abstention": False,
                "reason": f"Query classified as single-hop factual ({single_hop_count} indicators found)"
            }

        # Check multi-hop synthesis indicators
        multi_hop_count = sum(1 for kw in self.category_keywords["multi_hop"] if kw in question_lower)
        if multi_hop_count >= 1:
            return {
                "category": "multi_hop",
                "decomposition": self._decompose_multi_hop(question),
                "abstention": False,
                "reason": f"Query classified as multi-hop synthesis ({multi_hop_count} indicators found)"
            }

        # Default to unanswerable if no category matches
        return {
            "category": "unanswerable",
            "decomposition": [],
            "abstention": True,
            "reason": "Query could not be classified into any known category"
        }

    def _decompose_temporal(self, question: str) -> List[str]:
        """Decompose a temporal query into sub-components.

        Args:
            question: The temporal question to decompose.

        Returns:
            List of sub-question strings.
        """
        parts = []
        # Extract time periods mentioned
        time_patterns = re.findall(r'(?:20\d{2}|per|annually|monthly|weekly|daily)', question)
        if time_patterns:
            parts.append(f"Time period analysis: {', '.join(time_patterns)}")

        # Extract comparison elements
        comparison_match = re.search(r'(?:changed from|updated|versus|compared to|original)', question)
        if comparison_match:
            parts.append(f"Guideline evolution: {comparison_match.group(0)}")

        if not parts:
            parts.append("Temporal conflict resolution required")
        return parts

    def _decompose_multi_hop(self, question: str) -> List[str]:
        """Decompose a multi-hop query into sub-questions.

        Args:
            question: The multi-hop question to decompose.

        Returns:
            List of sub-question strings.
        """
        parts = []
        # Extract key entities/concepts mentioned
        entity_patterns = re.findall(r'(?:Warfarin|aspirin|apixaban|rivaroxaban|clopidogrel|atorvastatin|simvastatin|statin|DOAC|anticoagulant|antiplatelet)', question, re.IGNORECASE)
        if entity_patterns:
            unique_entities = list(dict.fromkeys([e.lower() for e in entity_patterns]))
            parts.append(f"Drug/entity analysis: {', '.join(unique_entities[:5])}")

        # Extract relationship indicators
        rel_patterns = re.findall(r'(?:and|also|with|plus|while|compared to)', question)
        if rel_patterns:
            parts.append(f"Relationship analysis: {len(rel_patterns)} connecting terms identified")

        if not parts:
            parts.append("Cross-document synthesis required")
        return parts

    def plan(self, question: str) -> Dict[str, Any]:
        """Plan the processing pipeline for a given question.

        Args:
            question: The user's question to plan for.

        Returns:
            Dict with planning information including category, sub-components,
            and recommended agent routing.
        """
        classification = self.classify_query(question)
        decomposition = classification.get("decomposition", [])

        routing_plan = {
            "category": classification["category"],
            "abstention": classification["abstention"],
            "requires_retrieval": classification["category"] != "unanswerable",
            "decomposition": decomposition,
            "routing": self._determine_routing(classification["category"]),
            "max_iterations": 3 if classification["category"] == "multi_hop" else 1
        }

        return routing_plan

    def _determine_routing(self, category: str) -> str:
        """Determine the recommended routing for a classified query.

        Args:
            category: The query category.

        Returns:
            Routing string indicating the next agent or processing step.
        """
        routing_map = {
            "single_hop": "synthesizer",
            "multi_hop": "grader -> synthesizer",
            "temporal": "grader -> synthesizer",
            "unanswerable": "abstention"
        }
        return routing_map.get(category, "synthesizer")