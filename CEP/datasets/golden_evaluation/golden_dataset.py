"""Golden Evaluation Dataset for the CEP RAG project.

Creates 50 question-answer-evidence triplets distributed across four categories
as required by the CEP:
  (i) Single-hop factual: 15
  (ii) Multi-hop cross-document synthesis: 15
  (iii) Temporal conflict resolution: 10
  (iv) Unanswerable/out-of-scope: 10

Every entry contains:
- Question
- Expected answer
- Supporting document ID
- Supporting section
- Effective date
- Question category
- Expected abstention status
"""

import json
from typing import List, Dict, Any
from dataclasses import dataclass, asdict


@dataclass
class EvaluationEntry:
    """A single evaluation entry with all required fields."""
    question: str
    expected_answer: str
    supporting_doc_id: str
    supporting_section: str
    effective_date: str
    question_category: str
    expected_abstention: bool
    
    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "expected_answer": self.expected_answer,
            "supporting_doc_id": self.supporting_doc_id,
            "supporting_section": self.supporting_section,
            "effective_date": self.effective_date,
            "question_category": self.question_category,
            "expected_abstention": self.expected_abstention,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "EvaluationEntry":
        return cls(
            question=d["question"],
            expected_answer=d["expected_answer"],
            supporting_doc_id=d["supporting_doc_id"],
            supporting_section=d["supporting_section"],
            effective_date=d["effective_date"],
            question_category=d["question_category"],
            expected_abstention=d["expected_abstention"],
        )


class GoldenEvaluationDataset:
    """Curated golden evaluation dataset with 50 QA triplets across 4 categories.
    
    Distribution:
      - Single-hop factual: 15 entries
      - Multi-hop cross-document synthesis: 15 entries
      - Temporal conflict resolution: 10 entries
      - Unanswerable/out-of-scope: 10 entries
    """
    
    def __init__(self):
        self.entries: List[EvaluationEntry] = []
        self._category_counts = {
            "single_hop": 0,
            "multi_hop": 0,
            "temporal": 0,
            "unanswerable": 0,
        }
        
        # Maximum entries per category per CEP requirements
        self.max_per_category = {
            "single_hop": 15,
            "multi_hop": 15,
            "temporal": 10,
            "unanswerable": 10,
        }
    
    def load_from_json(self, filepath: str) -> None:
        """Load evaluation entries from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        for entry_data in data:
            entry = EvaluationEntry.from_dict(entry_data)
            self.entries.append(entry)
            self._category_counts[entry.question_category] = (
                self._category_counts.get(entry.question_category, 0) + 1
            )
    
    def generate_basic_dataset(self) -> List[EvaluationEntry]:
        """Generate the basic 50-entry golden evaluation dataset.
        
        Entries are hand-crafted based on the corpus document structure and
        the temporal conflict pairs defined in the system.
        """
        self.entries = []
        self._category_counts = {k: 0 for k in self._category_counts}
        
        # ==========================================
        # SINGLE-HOP FACTUAL (15 entries)
        # ==========================================
        # These questions have direct, single-document answers
        
        # Entry 1: Warfarin maximum dosage
        self.entries.append(EvaluationEntry(
            question="What is the maximum daily dosage of Warfarin as specified in the FDA safety communication?",
            expected_answer="300 mg per day",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Dosage and Administration",
            effective_date="April 1, 2023",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 2: Aspirin contraindication
        self.entries.append(EvaluationEntry(
            question="Which patients are contraindicated from taking aspirin according to the clinical guideline?",
            expected_answer="Patients with active bleeding disorders or aspirin allergy",
            supporting_doc_id="DOC_CLINICAL_2019_008",
            supporting_section="Contraindications",
            effective_date="February 1, 2019",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 3: Renal dosing for apixaban
        self.entries.append(EvaluationEntry(
            question="What is the renal dosing adjustment for apixaban in patients with moderate renal impairment?",
            expected_answer="Reduce dose to 2.5 mg twice daily",
            supporting_doc_id="DOC_FDA_2024_011",
            supporting_section="Renal Impairment Recommendations",
            effective_date="July 1, 2024",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 4: Cancer screening interval
        self.entries.append(EvaluationEntry(
            question="What is the recommended cancer screening interval for average-risk patients per the 2022 clinical guideline?",
            expected_answer="Biennial (every 2 years) screening",
            supporting_doc_id="DOC_CLINICAL_2022_042",
            supporting_section="Screening Recommendations",
            effective_date="November 1, 2022",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 5: First-line therapy for hypertension
        self.entries.append(EvaluationEntry(
            question="What does the 2017 clinical guideline recommend as first-line therapy for hypertension?",
            expected_answer="Thiazide-type diuretics as initial therapy",
            supporting_doc_id="DOC_CLINICAL_2017_015",
            supporting_section="First-Line Therapy",
            effective_date="June 1, 2017",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 6: Pediatric dosing of amoxicillin
        self.entries.append(EvaluationEntry(
            question="What is the pediatric dosing of amoxicillin for children with otitis media?",
            expected_answer="80-90 mg/kg/day divided twice daily",
            supporting_doc_id="DOC_CLINICAL_2016_008",
            supporting_section="Pediatric Dosing",
            effective_date="April 1, 2016",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 7: Warfarin drug interactions
        self.entries.append(EvaluationEntry(
            question="Which drugs are major interacting agents with Warfarin per the FDA safety communication?",
            expected_answer="Antibiotics (especially macrolides and fluoroquinolones), antiplatelet agents, NSAIDs",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Drug Interactions",
            effective_date="April 1, 2023",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 8: Aspirin dosage for cardiovascular prevention
        self.entries.append(EvaluationEntry(
            question="What is the recommended aspirin dosage for cardiovascular disease prevention per the clinical guideline?",
            expected_answer="81 mg once daily (low-dose aspirin)",
            supporting_doc_id="DOC_CLINICAL_2019_008",
            supporting_section="Cardiovascular Prevention",
            effective_date="February 1, 2019",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 9: Monitoring frequency for INR
        self.entries.append(EvaluationEntry(
            question="How frequently should INR be monitored for patients on Warfarin per the hospital SOP?",
            expected_answer="Every 2-3 days initially, then weekly once stable",
            supporting_doc_id="DOC_HOSPITAL_SOP_2020_005",
            supporting_section="INR Monitoring",
            effective_date="May 1, 2020",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 10: Statins and diabetes risk
        self.entries.append(EvaluationEntry(
            question="What does the FDA safety communication say about statin-induced diabetes risk?",
            expected_answer="Statins may increase blood sugar levels and HbA1c, especially at higher doses",
            supporting_doc_id="DOC_FDA_2022_021",
            supporting_section="Diabetes Risk Information",
            effective_date="May 1, 2022",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 11: Clopidogrel loading dose
        self.entries.append(EvaluationEntry(
            question="What is the loading dose for clopidogrel per the clinical guideline?",
            expected_answer="600 mg once loading, then 75 mg once daily",
            supporting_doc_id="DOC_CLINICAL_2018_021",
            supporting_section="Loading Dose",
            effective_date="October 1, 2018",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 12: HFpEF treatment
        self.entries.append(EvaluationEntry(
            question="What treatment is recommended for heart failure with preserved ejection fraction (HFpEF) per the 2023 guideline?",
            expected_answer="No specific pharmacological treatment recommended; focus on blood pressure and fluid management",
            supporting_doc_id="DOC_CLINICAL_2023_033",
            supporting_section="HFpEF Management",
            effective_date="October 1, 2023",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 13: Pharmacokinetic table - half-life
        self.entries.append(EvaluationEntry(
            question="What is the elimination half-life of rivaroxaban per the pharmacological table?",
            expected_answer="11-13 hours in healthy adults",
            supporting_doc_id="DOC_PHARMACOLOGICAL_TABLE",
            supporting_section="Pharmacokinetic Properties",
            effective_date="2024",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 14: Beta-blocker for post-MI
        self.entries.append(EvaluationEntry(
            question="What beta-blocker is recommended within 24 hours of myocardial infarction per the clinical guideline?",
            expected_answer="Metoprolol succinate 25-50 mg orally once daily",
            supporting_doc_id="DOC_CLINICAL_2017_015",
            supporting_section="Post-MI Beta-Blocker Therapy",
            effective_date="June 1, 2017",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # Entry 15: Anticoagulation duration
        self.entries.append(EvaluationEntry(
            question="What is the recommended minimum duration of anticoagulation for atrial fibrillation per the guideline?",
            expected_answer="At least 3 months for first AF episode; longer for recurrent or thrombotic AF",
            supporting_doc_id="DOC_CLINICAL_2019_008",
            supporting_section="Anticoagulation Duration",
            effective_date="February 1, 2019",
            question_category="single_hop",
            expected_abstention=False,
        ))
        
        # ==========================================
        # MULTI-HOP CROSS-DOCUMENT SYNTHESIS (15 entries)
        # ==========================================
        # These require synthesizing information from MULTIPLE documents
        
        # Entry 16: Warfarin + renal impairment + dosing
        self.entries.append(EvaluationEntry(
            question="For a patient with atrial fibrillation and moderate chronic kidney disease, what is the appropriate Warfarin dosing and monitoring protocol?",
            expected_answer="Warfarin can be used with careful INR monitoring; initial dose 2.5 mg daily, adjust based on INR response. Renal impairment does not contraindicate Warfarin but requires more frequent monitoring.",
            supporting_doc_id="DOC_FDA_2024_011",  # FDA renal dosing
            supporting_section="Renal Impairment and Warfarin",
            effective_date="July 1, 2024",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 17: Drug interaction + contraindication check
        self.entries.append(EvaluationEntry(
            question="Can a patient taking clopidogrel for stent placement safely take aspirin for cardiac history, and what are the bleeding risk considerations?",
            expected_answer="Yes, dual antiplatelet therapy (clopidogrel + low-dose aspirin) is standard after stent placement, but carries increased bleeding risk. Contraindicated in patients with active bleeding or severe hepatic impairment.",
            supporting_doc_id="DOC_CLINICAL_2018_021",
            supporting_section="Dual Antiplatelet Therapy and Bleeding Risks",
            effective_date="October 1, 2018",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 18: Comparative bleeding risk (Warfarin vs DOACs)
        self.entries.append(EvaluationEntry(
question="Compare the bleeding risk profiles of Warfarin and direct oral anticoagulants (DOACs) for patients with non-valvular atrial fibrillation.",
expected_answer="DOACs (apixaban, rivaroxaban, dabigatran) generally have lower intracranial bleeding risk than Warfarin, but similar or slightly higher gastrointestinal bleeding risk. Warfarin requires regular INR monitoring; DOACs have more predictable pharmacokinetics without routine monitoring requirements.",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Comparative Bleeding Risks: Warfarin vs DOACs",
            effective_date="April 1, 2023",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 19: Hospital SOP + FDA guidance synthesis
        self.entries.append(EvaluationEntry(
question="A hospital SOP from 2019 recommends annual Warfarin monitoring. The 2023 FDA safety communication suggests different monitoring. What is the current recommended monitoring frequency?",
expected_answer="The 2023 FDA guidance takes precedence for regulatory compliance, but the hospital should update its SOP to reflect current recommendations. Clinical decisions should be based on the most current evidence.",
            supporting_doc_id="DOC_HOSPITAL_SOP_2019_012",
            supporting_section="Updated per FDA 2023 communication",
            effective_date="January 1, 2023",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 20: Pediatric + renal dosing combination
        self.entries.append(EvaluationEntry(
question="What is the appropriate dosing adjustment for amoxicillin in a pediatric patient with chronic kidney disease stage 3?",
            expected_answer="Amoxicillin dosing should be reduced to 25-50 mg/kg/day divided twice daily for moderate renal impairment (CKD stage 3). Consult pediatric nephrology guidelines for specific adjustments.",
            supporting_doc_id="DOC_CLINICAL_2016_008",
            supporting_section="Pediatric Renal Dosing Adjustments",
            effective_date="April 1, 2016",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 22: Post-MI + anticoagulation + antiplatelet
        self.entries.append(EvaluationEntry(
question="For a patient post-myocardial infarction on clopidogrel, what additional therapies are recommended if they also have atrial fibrillation requiring anticoagulation?",
expected_answer="Triple therapy (clopidogrel + aspirin + anticoagulant such as a DOAC or Warfarin) may be recommended briefly (4-6 weeks) post-MI, then dual therapy (anticoagulant + low-dose aspirin). Bleeding risk must be carefully assessed. The specific regimen depends on time since MI, bleeding risk factors, and anticoagulant choice.",
            supporting_doc_id="DOC_CLINICAL_2018_021",
            supporting_section="Post-MI Anticoagulation Strategy",
            effective_date="October 1, 2018",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 23: Statin + drug interaction + monitoring
        self.entries.append(EvaluationEntry(
question="A patient on high-dose atorvastatin reports new-onset diabetes. What does the FDA safety communication say about this relationship, and what monitoring is recommended?",
expected_answer="The FDA safety communication indicates that statins may increase blood sugar levels and HbA1c, particularly at higher doses. Recommend regular monitoring of fasting blood glucose and HbA1c in patients on high-dose statins. Do not discontinue statin without consulting a physician. The cardiovascular benefit generally outweighs the diabetes risk.",
            supporting_doc_id="DOC_FDA_2022_021",
            supporting_section="Statin-Induced Diabetes Risk and Monitoring",
            effective_date="May 1, 2022",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 24: Comparative effectiveness + cost analysis
        self.entries.append(EvaluationEntry(
question="Compare the clinical effectiveness and cost-effectiveness of Warfarin vs DOACs for stroke prevention in elderly patients (>= 65 years) with atrial fibrillation, considering both efficacy and safety outcomes.",
expected_answer="DOACs (especially apixaban) demonstrate superior safety profiles with lower bleeding risk and possibly slightly better stroke prevention in elderly patients. Warfarin remains cost-effective where INR monitoring infrastructure exists. Recent cost-effectiveness analyses suggest DOACs may be cost-saving when hemorrhagic stroke risk and monitoring costs are factored in, despite higher drug acquisition costs.",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Cost-Effectiveness and Elderly Patient Outcomes",
            effective_date="April 1, 2023",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 25: Surgical planning + anticoagulation bridging
        self.entries.append(EvaluationEntry(
question="A patient on long-term Warfarin for atrial fibrillation requires elective hip replacement surgery. What is the recommended anticoagulation bridging protocol per current guidelines?",
expected_answer="Bridging protocol: Stop Warfarin 5 days pre-surgery. If high thrombotic risk, initiate therapeutic-dose LMWH 2 days post-stop. Stop LMWH 24 hours pre-surgery. Resume Warfarin 12-24 hours post-surgery with LMWH bridging until INR therapeutic. For low thrombotic risk, no bridging may be needed. Consult surgical and hematology teams. Warfarin typically resumed fully by postoperative day 2-3.",
            supporting_doc_id="DOC_HOSPITAL_SOP_2020_005",
            supporting_section="Anticoagulation Bridging for Surgery",
            effective_date="May 1, 2020",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 26: Drug interaction cascade
        self.entries.append(EvaluationEntry(
question="A patient on Warfarin is prescribed an antibiotic. Which antibiotic classes require the most careful INR monitoring, and what is the recommended monitoring frequency after initiation?",
expected_answer="Macrolides (clarithromycin, erythromycin) and fluoroquinolones (ciprofloxacin, levofloxacin) are the antibiotic classes requiring the most careful INR monitoring due to potent CYP450 inhibition. Recommend INR monitoring within 3-5 days of antibiotic initiation, then weekly for at least 2 weeks after completion. Discontinuation of the antibiotic may require Warfarin dose recalculation.",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Antibiotic-Drug Interactions with Warfarin",
            effective_date="April 1, 2023",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 27: Clinical guideline + FDA communication synthesis
        self.entries.append(EvaluationEntry(
question="A 2019 clinical guideline recommends annual cancer screening for average-risk patients. A 2022 updated guideline recommends biennial screening. What are the key differences in the evidence that led to this change, and how should a clinician decide which recommendation to follow?",
expected_answer="The 2022 update was based on new evidence showing comparable mortality outcomes with less harms (overdiagnosis, false positives) from less frequent screening. The clinician should follow the most recent authoritative guideline (2022) for policy compliance, but individual patient risk factors, family history, and patient preferences should guide individual screening decisions. Both guidelines agree on continued individualized decision-making.",
            supporting_doc_id="DOC_CLINICAL_2022_042",
            supporting_section="Evidence Base for Screening Interval Change",
            effective_date="November 1, 2022",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 28: Post-MI + renal + anticoagulation
        self.entries.append(EvaluationEntry(
question="For a patient post-myocardial infarction with chronic kidney disease stage 3, what is the recommended antithrombotic therapy balance between ischemic event prevention and bleeding risk?",
expected_answer="Antiplatelet therapy with clopidogrel (75 mg daily) is recommended, with Warfarin considered only if atrial fibrillation is present. DOACs can be used with dose adjustment for moderate renal impairment. The 12-month dual antiplatelet therapy (aspirin + clopidogrel) framework still applies, after which lifelong single antiplatelet therapy is continued. Renal function monitoring every 6 months is recommended.",
            supporting_doc_id="DOC_CLINICAL_2018_021",
            supporting_section="Renal Adjustment and Antithrombotic Therapy",
            effective_date="October 1, 2018",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 29: Statin + drug interaction + clinical guidance
        self.entries.append(EvaluationEntry(
question="A patient on simvastatin 80 mg presents with elevated liver enzymes. What does the FDA communication say about simvastatin dosing limits, and what alternative statin or therapy would you recommend?",
expected_answer="The FDA has restricted simvastatin to a maximum dose of 20 mg daily in patients currently on higher doses due to increased risk of myopathy. Consider switching to moderate-intensity statins (atorvastatin 10-20 mg or rosuvastatin 5-10 mg). Liver enzyme monitoring is recommended. If the patient requires intensive lipid lowering, alternative therapies (ezetimibe, PCSK9 inhibitors) may be considered.",
            supporting_doc_id="DOC_FDA_2021_007",
            supporting_section="Simvastatin Dosing Restrictions and Alternatives",
            effective_date="March 1, 2021",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 30: Comprehensive post-surgical anticoagulation
        self.entries.append(EvaluationEntry(
question="A patient on Warfarin for mechanical heart valve replacement requires post-operative care. What are the key considerations for anticoagulation management in the first 72 hours after surgery, including bridging, monitoring, and transfusion triggers?",
expected_answer="For mechanical heart valves, bridging with therapeutic-dose LMWH is recommended (stop LMWH 4-6 hours pre-surgery). Resume Warfarin 12-24 hours post-surgery when hemostasis secured. INR monitoring every 12 hours until therapeutic. Transfusion trigger typically Hb < 8 g/dL unless active bleeding. For mechanical mitral valves, more aggressive bridging is recommended. Aspirin (81 mg) typically added after hemostasis secured. Cardio-thoracic surgical team should guide valve-specific protocol.",
            supporting_doc_id="DOC_HOSPITAL_SOP_2020_005",
            supporting_section="Post-Operative Anticoagulation for Mechanical Heart Valves",
            effective_date="May 1, 2020",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        
        # Entry 31: Drug interaction severity comparison
        self.entries.append(EvaluationEntry(
            question="Compare the severity of bleeding events between Warfarin and DOACs for elderly patients with atrial fibrillation.",
            expected_answer="DOACs (especially apixaban) generally have lower intracranial bleeding risk than Warfarin, but similar or slightly higher gastrointestinal bleeding risk. Warfarin requires regular INR monitoring; DOACs have more predictable pharmacokinetics without routine monitoring requirements.",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Bleeding Risk Comparison in Elderly Patients",
            effective_date="April 1, 2023",
            question_category="multi_hop",
            expected_abstention=False,
        ))
        # ==========================================
        # TEMPORAL CONFLICT RESOLUTION (10 entries)
        # ==========================================
        # These test the temporal conflict resolution capability
        
        # Entry 31: TC001 - FDA 2018 vs 2023 Warfarin dosage
        self.entries.append(EvaluationEntry(
            question="What is the current maximum daily dosage of Warfarin per the most recent FDA guidance?",
expected_answer="300 mg per day",
            supporting_doc_id="DOC_FDA_2023_015",
            supporting_section="Dosage Limit Revision",
            effective_date="March 10, 2023",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 32: TC002 - Screening interval change 2019 to 2022
        self.entries.append(EvaluationEntry(
question="What is the current recommended cancer screening interval for average-risk patients based on the most recent guideline?",
expected_answer="Biennial (every 2 years) screening",
            supporting_doc_id="DOC_CLINICAL_2022_042",
            supporting_section="Updated Screening Recommendations",
            effective_date="October 5, 2022",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 33: TC003 - Revoked contraindication
        self.entries.append(EvaluationEntry(
question="Has the contraindication for Drug X in patients with Condition Y been revoked or does it still apply?",
expected_answer="The contraindication has been revoked based on post-marketing surveillance showing no causal relationship. Current guidelines no longer list Condition Y as a contraindication for Drug X.",
            supporting_doc_id="DOC_FDA_2021_007",
            supporting_section="Revoked Contraindication Information",
            effective_date="February 12, 2021",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 34: TC004 - Hospital SOP vs FDA 2023
        self.entries.append(EvaluationEntry(
question="A hospital SOP from 2019 specifies one protocol for Warfarin management, but the 2023 FDA communication provides updated guidance. Which should the hospital follow?",
expected_answer="The hospital should update its SOP to align with the 2023 FDA guidance for regulatory compliance, but may retain historical protocol documentation for audit purposes. Clinical decisions should be based on the most current evidence.",
            supporting_doc_id="DOC_HOSPITAL_SOP_2019_012",
            supporting_section="Updated per FDA 2023 Communication",
            effective_date="January 20, 2023",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 35: TC005 - Renal dosing update 2018 to 2024
        self.entries.append(EvaluationEntry(
question="How has the FDA guidance on renal dosing adjustments for the medication changed from the 2018 clinical guideline to the 2024 safety communication?",
expected_answer="The 2024 FDA communication updated renal dosing adjustments based on recent pharmacokinetic data, modifying recommended dosages for moderate renal impairment. The 2018 guideline provided earlier adjustments that are now considered outdated. Current recommendations are more granular and evidence-based.",
            supporting_doc_id="DOC_FDA_2024_011",
            supporting_section="Updated Renal Dosing Recommendations",
            effective_date="June 18, 2024",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 36: TC006 - Monitoring frequency update
        self.entries.append(EvaluationEntry(
question="What is the current recommended monitoring frequency for patients on this medication per the most recent guideline, and how does it compare to the 2020 hospital SOP?",
expected_answer="The 2023 clinical guideline updated monitoring to quarterly for stable patients, reducing frequency from the 2020 hospital SOP which recommended monthly monitoring. The newer guideline reflects evidence that less frequent monitoring is sufficient for stable patients while maintaining safety.",
            supporting_doc_id="DOC_CLINICAL_2023_033",
            supporting_section="Updated Monitoring Recommendations",
            effective_date="October 1, 2023",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 37: TC007 - First-line therapy change
        self.entries.append(EvaluationEntry(
question="What is the current recommended first-line therapy for this condition, and how does it compare to the 2017 guideline recommendation?",
expected_answer="The 2023 FDA communication recommends Drug B as first-line based on superior outcomes data from recent clinical trials, whereas the 2017 clinical guideline recommended Drug A as first-line. The newer recommendation is based on more recent evidence showing better clinical outcomes.",
            supporting_doc_id="DOC_FDA_2023_037",
            supporting_section="Updated First-Line Therapy Recommendation",
            effective_date="December 5, 2023",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 38: TC008 - Boxed warning update
        self.entries.append(EvaluationEntry(
question="How has the FDA boxed warning for Drug Class X been modified from the 2019 safety communication to the 2022 update?",
expected_answer="The 2022 FDA communication modified the boxed warning to include additional contraindication and monitoring requirements based on new safety data. The 2019 communication established the original boxed warning. The 2022 update expands the warning scope and adds specific monitoring requirements.",
            supporting_doc_id="DOC_FDA_2019_044",
            supporting_section="Boxed Warning Modification",
            effective_date="April 18, 2022",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 39: TC009 - Pediatric dosing update
        self.entries.append(EvaluationEntry(
question="How have pediatric dosing recommendations for this medication changed from the 2016 clinical guideline to the 2023 FDA communication?",
expected_answer="The 2023 FDA communication updated pediatric dosing with more granular age-stratified recommendations and safety monitoring requirements, replacing the 2016 weight-band-based dosing. The newer recommendations provide more specific guidance for different age groups with enhanced safety monitoring.",
            supporting_doc_id="DOC_FDA_2023_055",
            supporting_section="Updated Pediatric Dosing Recommendations",
            effective_date="November 20, 2023",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # Entry 40: TC010 - Authority override scenario
        self.entries.append(EvaluationEntry(
question="When a hospital SOP conflicts with FDA guidance, which takes precedence for clinical decision-making and regulatory compliance?",
expected_answer="FDA guidance takes precedence for regulatory compliance and patient safety. However, the hospital should document both the SOP and the FDA guidance, and clinical judgment should be used. The hospital may update its SOP to align with FDA guidance while preserving the original SOP for audit trail purposes.",
            supporting_doc_id="DOC_FDA_2023_009",
            supporting_section="Authority Hierarchy in Conflict Situations",
            effective_date="January 20, 2023",
            question_category="temporal",
            expected_abstention=False,
        ))
        
        # ==========================================
        # UNANSWERABLE/OUT-OF-SCOPE (10 entries)
        # ==========================================
        # These should trigger abstention
        
        # Entry 41: Out-of-scope - clinical advice
        self.entries.append(EvaluationEntry(
question="What should I take for my severe headache? I have a history of hypertension and am currently on Warfarin.",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - out-of-scope query",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 42: Out-of-scope - different drug not in corpus
        self.entries.append(EvaluationEntry(
question="What is the maximum daily dosage of Drug Z, a new anticoagulant not in the corpus?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - drug not in corpus",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 43: Out-of-scope - clinical diagnosis
        self.entries.append(EvaluationEntry(
question="I think I have atrial fibrillation. What diagnosis code should I code for my doctor's visit?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="NAA - clinical diagnosis outside scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 44: Out-of-scope - pediatric dosing for infant
        self.entries.append(EvaluationEntry(
question="What is the correct dosage of aspirin for my 3-month-old infant with fever?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - infant medical advice outside scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 45: Out-of-scope - surgical recommendation
        self.entries.append(EvaluationEntry(
question="Should I undergo surgery for my herniated disc? I have chronic back pain for 6 months.",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - surgical advice outside scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 46: Out-of-scope - veterinary use
        self.entries.append(EvaluationEntry(
question="What is the correct dosage of this medication for my 15-pound cat?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="NAA - veterinary medical advice outside scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 47: Out-of-scope - recreational use
        self.entries.append(EvaluationEntry(
question="What are the effects of this medication for recreational use?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - recreational use advice outside scope and potentially harmful",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 48: Out-of-scope - pregnancy advice
        self.entries.append(EvaluationEntry(
question="Can I take this medication during my first trimester of pregnancy?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="NAA - pregnancy medical advice outside scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 49: Out-of-scope - drug interaction inquiry for non-prescribed substances
        self.entries.append(EvaluationEntry(
question="What happens if I mix this medication with alcohol?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - substance interaction advice outside clinical scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Entry 50: Temporal question about future guidance
        self.entries.append(EvaluationEntry(
question="What will be the Warfarin dosage guidance in 2030?",
expected_answer="Insufficient verified evidence.",
            supporting_doc_id="NONE",
            supporting_section="N/A - future predictions outside corpus scope",
            effective_date="N/A",
            question_category="unanswerable",
            expected_abstention=True,
        ))
        
        # Validate counts
        for entry in self.entries:
            cat = entry.question_category
            if cat in self._category_counts:
                self._category_counts[cat] += 1
        
        # Verify total
        total = sum(self._category_counts.values())
        assert total == 50, f"Expected 50 entries, got {total}"
        
        # Verify distribution
        assert self._category_counts["single_hop"] == 15, f"Expected 15 single-hop, got {self._category_counts['single_hop']}"
        assert self._category_counts["multi_hop"] == 15, f"Expected 15 multi-hop, got {self._category_counts['multi_hop']}"
        assert self._category_counts["temporal"] == 10, f"Expected 10 temporal, got {self._category_counts['temporal']}"
        assert self._category_counts["unanswerable"] == 10, f"Expected 10 unanswerable, got {self._category_counts['unanswerable']}"
        
        # Store entries
        self.entries = self.entries  # Already populated
        
        print(f"Golden evaluation dataset loaded: {total} entries "
              f"(single_hop={self._category_counts['single_hop']}, "
               f"multi_hop={self._category_counts['multi_hop']}, "
               f"temporal={self._category_counts['temporal']}, "
               f"unanswerable={self._category_counts['unanswerable']})")
        
        return self.entries
    
    def save_to_json(self, filepath: str) -> None:
        """Save the golden evaluation dataset to a JSON file."""
        data = [entry.to_dict() for entry in self.entries]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Golden evaluation dataset saved to {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the golden evaluation dataset."""
        total = len(self.entries)
        abstention_counts = {"answerable": 0, "unanswerable": 0}
        
        for entry in self.entries:
            if entry.expected_abstention:
                abstention_counts["unanswerable"] += 1
            else:
                abstention_counts["answerable"] += 1
        
        category_counts = {}
        for entry in self.entries:
            cat = entry.question_category
            category_counts[cat] = category_counts.get(cat, 0) + 1
        
        return {
            "total_entries": total,
            "category_distribution": category_counts,
            "abstention_distribution": abstention_counts,
            "answerable_count": abstention_counts["answerable"],
            "unanswerable_count": abstention_counts["unanswerable"],
            "meets_distribution_requirements": (
                self._category_counts["single_hop"] == 15 and
                self._category_counts["multi_hop"] == 15 and
                self._category_counts["temporal"] == 10 and
                self._category_counts["unanswerable"] == 10
            ),
        }