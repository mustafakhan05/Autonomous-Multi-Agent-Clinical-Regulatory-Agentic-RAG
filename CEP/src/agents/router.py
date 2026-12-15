"""Router agent for tool selection and query routing.

As required by the CEP: The router determines which tools or agents should
process a given query based on its classified category. It selects between
retrieval agents, the grader for evidence validation, the synthesizer for
grounded answer generation, and the abstention mechanism for out-of-scope queries.
"""

from typing import Dict, Any, Optional


class ToolRouterAgent:
    """Router agent that selects appropriate tools/agents for query processing."""

    def __init__(self):
        self.routing_rules = {
            "single_hop": {
                "primary": "synthesizer",
                "fallback": ["metadata_filter", "synthesizer"],
                "abstention_trigger": False
            },
            "multi_hop": {
                "primary": "grader",
                "fallback": ["grader", "synthesizer"],
                "abstention_trigger": False,
                "max_iterations": 3
            },
            "temporal": {
                "primary": "grader",
                "fallback": ["grader", "synthesizer"],
                "abstention_trigger": False,
                "max_iterations": 3
            },
            "unanswerable": {
                "primary": "abstention",
                "fallback": ["abstention"],
                "abstention_trigger": True
            }
        }

    def route(self, classification: Dict[str, Any]) -> Dict[str, Any]:
        """Determine the routing path for a classified query.

        Args:
            classification: The query classification from the planner.

        Returns:
            Dict with routing decisions including primary agent, fallback agents,
            abstention flag, and max iterations.
        """
        category = classification.get("category", "unanswerable")

        rule = self.routing_rules.get(category, self.routing_rules["unanswerable"])

        routing_decision = {
            "primary_agent": rule["primary"],
            "fallback_agents": rule.get("fallback", []),
            "abstention": rule.get("abstention_trigger", False),
            "max_iterations": rule.get("max_iterations", 1),
            "category": category
        }

        return routing_decision

    def adjust_route_based_on_evidence(
        self,
        routing_decision: Dict[str, Any],
        evidence_quality: str
    ) -> Dict[str, Any]:
        """Adjust routing based on evidence quality assessment.

        Args:
            routing_decision: The current routing decision.
            evidence_quality: Assessment of evidence quality ('high', 'medium', 'low').

        Returns:
            Adjusted routing decision.
        """
        if evidence_quality == "low" and not routing_decision["abstention"]:
            # Shift to abstention if evidence is insufficient
            routing_decision["primary_agent"] = "abstention"
            routing_decision["abstention"] = True
            routing_decision["fallback_agents"] = ["abstention"]
            routing_decision["max_iterations"] = 0

        elif evidence_quality == "medium" and routing_decision["category"] in ("multi_hop", "temporal"):
            # Reduce max iterations for medium evidence
            routing_decision["max_iterations"] = min(
                routing_decision["max_iterations"], 2
            )

        return routing_decision