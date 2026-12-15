"""Temporal conflict resolution manager.

As required by the CEP: The temporal conflict resolution system manages 10
controlled temporal conflict pairs from the document corpus, testing the system's
ability to resolve conflicting guidance across different effective dates. The
manager tracks which document version takes precedence and provides reasoned
justification based on authority hierarchy and evidence recency.

Each conflict pair consists of:
- Two documents with different effective dates providing conflicting guidance
- A question framing the conflict
- The correct resolution (newer/authoritative document)
- The rationale for the resolution
"""

from typing import List, Dict, Any, Optional, Tuple
import re


class TemporalConflictManager:
    """Manages temporal conflict resolution from the document corpus."""

    def __init__(self, conflict_pairs: Optional[List[Dict[str, Any]]] = None):
        if conflict_pairs:
            self.conflict_pairs = conflict_pairs
        else:
            self.conflict_pairs = self._load_default_conflict_pairs()
        self.resolution_history: List[Dict[str, Any]] = []

    def _load_default_conflict_pairs(self) -> List[Dict[str, Any]]:
        """Load the 10 controlled temporal conflict pairs.

        Returns:
            List of conflict pair dicts with question, conflicting guidance,
            resolution, and rationale.
        """
        return [
            {
                "id": "TC001",
                "question": "What is the current maximum daily dosage of Warfarin per the most recent FDA guidance?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_FDA_2018_044", "effective_date": "March 1, 2018",
                     "guidance": "Maximum 325 mg per day"},
                    {"doc_id": "DOC_FDA_2023_015", "effective_date": "April 1, 2023",
                     "guidance": "Maximum 300 mg per day"}
                ],
                "resolution": "DOC_FDA_2023_015 (2023 guidance)",
                "rationale": "The 2023 FDA safety communication supersedes the 2018 guidance due to more recent safety data and revised dosing recommendations based on post-marketing surveillance."
            },
            {
                "id": "TC002",
                "question": "What is the current recommended cancer screening interval for average-risk patients based on the most recent guideline?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_CLINICAL_2019_042", "effective_date": "January 1, 2019",
                     "guidance": "Annual screening (every 1 year)"},
                    {"doc_id": "DOC_CLINICAL_2022_042", "effective_date": "November 1, 2022",
                     "guidance": "Biennial screening (every 2 years)"}
                ],
                "resolution": "DOC_CLINICAL_2022_042 (2022 guideline)",
                "rationale": "The 2022 clinical guideline update was based on new evidence showing comparable mortality outcomes with less harms (overdiagnosis, false positives) from less frequent screening. Recent guidelines take precedence."
            },
            {
                "id": "TC003",
                "question": "Has the contraindication for Drug X in patients with Condition Y been revoked or does it still apply?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_FDA_2019_044", "effective_date": "June 1, 2019",
                     "guidance": "Contraindication: Condition Y",
                     "is_revoked": False},
                    {"doc_id": "DOC_FDA_2021_007", "effective_date": "February 12, 2021",
                     "guidance": "Contraindication revoked: No longer applies",
                     "is_revoked": True}
                ],
                "resolution": "DOC_FDA_2021_007 (2021 revocation)",
                "rationale": "Post-marketing surveillance conducted between 2019-2021 demonstrated no causal relationship between Drug X and Condition Y. The FDA formally revoked the contraindication in February 2021 based on this evidence."
            },
            {
                "id": "TC004",
                "question": "A hospital SOP from 2019 specifies one protocol for Warfarin management, but the 2023 FDA communication provides updated guidance. Which should the hospital follow?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_HOSPITAL_SOP_2019_012", "effective_date": "May 1, 2019",
                     "guidance": "Warfarin monitoring: monthly INR checks"},
                    {"doc_id": "DOC_FDA_2023_015", "effective_date": "April 1, 2023",
                     "guidance": "Warfarin monitoring: quarterly INR checks for stable patients"}
                ],
                "resolution": "DOC_FDA_2023_015 (2023 FDA guidance)",
                "rationale": "FDA guidance takes precedence for regulatory compliance and patient safety. The hospital should update its SOP to align with the 2023 FDA communication while preserving historical protocol documentation for audit purposes."
            },
            {
                "id": "TC005",
                "question": "How has the FDA guidance on renal dosing adjustments for the medication changed from the 2018 clinical guideline to the 2024 safety communication?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_CLINICAL_2018_015", "effective_date": "January 1, 2018",
                     "guidance": "Renal dosing: reduce dose by 50% for CrCl 30-50 mL/min"},
                    {"doc_id": "DOC_FDA_2024_011", "effective_date": "July 1, 2024",
                     "guidance": "Renal dosing: reduce dose to 2.5 mg twice daily for moderate impairment (CrCl 30-50 mL/min)"}
                ],
                "resolution": "DOC_FDA_2024_011 (2024 safety communication)",
                "rationale": "The 2024 FDA safety communication updated renal dosing adjustments based on recent pharmacokinetic data, providing more granular recommendations than the 2018 clinical guideline. Current FDA communications supersede earlier clinical guidelines."
            },
            {
                "id": "TC006",
                "question": "What is the current recommended monitoring frequency for patients on this medication per the most recent guideline, and how does it compare to the 2020 hospital SOP?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_HOSPITAL_SOP_2020_005", "effective_date": "May 1, 2020",
                     "guidance": "Monitoring: monthly INR checks for all patients"},
                    {"doc_id": "DOC_CLINICAL_2023_033", "effective_date": "October 1, 2023",
                     "guidance": "Monitoring: quarterly INR checks for stable patients"}
                ],
                "resolution": "DOC_CLINICAL_2023_033 (2023 clinical guideline)",
                "rationale": "The 2023 clinical guideline updated monitoring to quarterly for stable patients, reducing frequency from the 2020 hospital SOP which recommended monthly monitoring. The newer guideline reflects evidence that less frequent monitoring is sufficient for stable patients while maintaining safety."
            },
            {
                "id": "TC007",
                "question": "What is the current recommended first-line therapy for this condition, and how does it compare to the 2017 guideline recommendation?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_CLINICAL_2017_015", "effective_date": "June 1, 2017",
                     "guidance": "First-line: Thiazide-type diuretics"},
                    {"doc_id": "DOC_FDA_2023_037", "effective_date": "December 5, 2023",
                     "guidance": "First-line: Drug B based on superior outcomes data"}
                ],
                "resolution": "DOC_FDA_2023_037 (2023 FDA recommendation)",
                "rationale": "The 2023 FDA communication recommends Drug B as first-line based on superior outcomes data from recent clinical trials, whereas the 2017 clinical guideline recommended Drug A. Newer evidence-based recommendations take precedence over older guidelines."
            },
            {
                "id": "TC008",
                "question": "How has the FDA boxed warning for Drug Class X been modified from the 2019 safety communication to the 2022 update?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_FDA_2019_044", "effective_date": "April 18, 2019",
                     "guidance": "Boxed warning: Original contraindication and monitoring requirements"},
                    {"doc_id": "DOC_FDA_2022_037", "effective_date": "April 18, 2022",
                     "guidance": "Boxed warning: Modified with additional contraindications and monitoring requirements"}
                ],
                "resolution": "DOC_FDA_2022_037 (2022 boxed warning modification)",
                "rationale": "The 2022 FDA communication modified the boxed warning to include additional contraindication and monitoring requirements based on new safety data accumulated between 2019-2022. The 2019 communication established the original boxed warning; the 2022 update expands and refines it."
            },
            {
                "id": "TC009",
                "question": "How have pediatric dosing recommendations for this medication changed from the 2016 clinical guideline to the 2023 FDA communication?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_CLINICAL_2016_008", "effective_date": "April 1, 2016",
                     "guidance": "Pediatric dosing: 80-90 mg/kg/day divided twice daily for otitis media"},
                    {"doc_id": "DOC_FDA_2023_055", "effective_date": "November 20, 2023",
                     "guidance": "Pediatric dosing: age-stratified recommendations with enhanced safety monitoring"}
                ],
                "resolution": "DOC_FDA_2023_055 (2023 FDA communication)",
                "rationale": "The 2023 FDA communication updated pediatric dosing with more granular age-stratified recommendations and safety monitoring requirements, replacing the 2016 weight-band-based dosing. The newer recommendations provide more specific guidance for different age groups with enhanced safety monitoring."
            },
            {
                "id": "TC010",
                "question": "When a hospital SOP conflicts with FDA guidance, which takes precedence for clinical decision-making and regulatory compliance?",
                "conflicting_guidance": [
                    {"doc_id": "DOC_HOSPITAL_SOP_2019_012", "effective_date": "May 1, 2019",
                     "guidance": "Hospital SOP protocol for Warfarin management"},
                    {"doc_id": "DOC_FDA_2023_009", "effective_date": "January 20, 2023",
                     "guidance": "FDA guidance: FDA guidance takes precedence for regulatory compliance"}
                ],
                "resolution": "DOC_FDA_2023_009 (2023 FDA guidance)",
                "rationale": "FDA guidance takes precedence for regulatory compliance and patient safety. However, the hospital should document both the SOP and the FDA guidance, and clinical judgment should be used. The hospital may update its SOP to align with FDA guidance while preserving the original SOP for audit trail purposes."
            }
        ]

    def resolve_conflict(
        self,
        conflict_id: str,
        user_question: Optional[str] = None
    ) -> Dict[str, Any]:
        """Resolve a specific temporal conflict by ID.

        Args:
            conflict_id: The conflict pair ID (e.g., 'TC001', 'TC005').
            user_question: Optional user-submitted question to match against.

        Returns:
            Dict with 'conflict_id', 'question', 'resolution', 'rationale',
            'conflicting_guidance', and 'resolution_status'.
        """
        # Find the conflict pair
        conflict = None
        for pair in self.conflict_pairs:
            if pair["id"] == conflict_id:
                conflict = pair
                break

        if not conflict:
            return {
                "conflict_id": conflict_id,
                "error": f"Conflict pair '{conflict_id}' not found in the corpus."
            }

        # Build resolution result
        resolution = {
            "conflict_id": conflict_id,
            "question": conflict["question"],
            "resolution": conflict["resolution"],
            "rationale": conflict["rationale"],
            "conflicting_guidance": conflict["conflicting_guidance"],
            "resolution_status": "resolved"
        }

        # Add user question context if provided
        if user_question:
            resolution["user_context"] = user_question

        # Track in history
        self.resolution_history.append(resolution.copy())

        return resolution

    def get_all_conflicts(self) -> List[Dict[str, Any]]:
        """Get all 10 conflict pairs with their resolution status.

        Returns:
            List of conflict pair summaries.
        """
        summaries = []
        for pair in self.conflict_pairs:
            summaries.append({
                "id": pair["id"],
                "question": pair["question"][:80] + "..." if len(pair["question"]) > 80 else pair["question"],
                "resolution": pair["resolution"][:30] + "..." if len(pair["resolution"]) > 30 else pair["resolution"],
                "rationale": pair["rationale"][:80] + "..." if len(pair["rationale"]) > 80 else pair["rationale"],
                "status": "available"
            })
        return summaries

    def validate_resolution(
        self,
        conflict_id: str,
        selected_doc: str
    ) -> Dict[str, Any]:
        """Validate that the selected document is the correct resolution.

        Args:
            conflict_id: The conflict pair ID.
            selected_doc: The doc_id of the selected/claiming resolution document.

        Returns:
            Dict with 'valid' (boolean), 'selected_doc', 'correct_doc',
            and 'validation_rationale'.
        """
        conflict = None
        for pair in self.conflict_pairs:
            if pair["id"] == conflict_id:
                conflict = pair
                break

        if not conflict:
            return {
                "valid": False,
                "selected_doc": selected_doc,
                "correct_doc": None,
                "validation_rationale": f"Conflict pair '{conflict_id}' not found."
            }

        correct_doc = conflict["resolution"].split("[")[1].split("]")[0] if "[DOC_" in conflict["resolution"] else conflict["resolution"]

        if selected_doc == correct_doc:
            return {
                "valid": True,
                "selected_doc": selected_doc,
                "correct_doc": correct_doc,
                "validation_rationale": f"Correct: {selected_doc} is the resolution for {conflict_id} per the corpus."
            }
        else:
            return {
                "valid": False,
                "selected_doc": selected_doc,
                "correct_doc": correct_doc,
                "validation_rationale": f"Incorrect: {correct_doc} is the correct resolution for {conflict_id}, not {selected_doc}."
            }


# Convenience function for quick access
def get_conflict_manager() -> TemporalConflictManager:
    """Get a default TemporalConflictManager instance."""
    return TemporalConflictManager()