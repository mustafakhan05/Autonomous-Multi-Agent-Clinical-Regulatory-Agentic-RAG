"""Test import functionality for CEP project modules."""

import sys
import os

PROJECT_ROOT = r'C:\Users\javai\Desktop\CEPlab\CEP'
sys.path.insert(0, PROJECT_ROOT)

# Test imports
import_tests = [
    ("chunk_schema", "CEP.src.ingestion.chunk_schema"),
    ("pdf_extractor", "CEP.src.ingestion.pdf_extractor"),
    ("ingestion_pipeline", "CEP.src.ingestion.ingestion"),
    ("DenseRetriever", "CEP.src.retrieval.dense_retriever"),
    ("BM25Retriever", "CEP.src.retrieval.bm25_retriever"),
    ("CrossEncoderReranker", "CEP.src.retrieval.cross_encoder_reranker"),
    ("MetadataFilter", "CEP.src.retrieval.metadata_filter"),
    ("PlannerAgent", "CEP.src.agents.planner"),
    ("ToolRouterAgent", "CEP.src.agents.router"),
    ("RelevanceGraderAgent", "CEP.src.agents.grader"),
    ("GroundedSynthesizerAgent", "CEP.src.agents.synthesizer"),
    ("TemporalConflictManager", "CEP.src.temporal.conflict_pairs"),
    ("GoldenEvaluationDataset", "CEP.datasets.golden_evaluation.golden_dataset"),
    ("AblationStudy", "CEP.src.evaluation.ablation_study"),
    ("AbstentionGuard", "CEP.src.safety.guardrails"),
    ("CitationVerifier", "CEP.src.safety.guardrails"),
    ("HallucinationDetector", "CEP.src.safety.guardrails"),
]

all_ok = True
for name, import_path in import_tests:
    try:
        __import__(import_path)
        print(f"  [OK]  {name}")
    except ImportError as e:
        all_ok = False
        print(f"  [FAIL] {name}: {e}")

print()
if all_ok:
    print("ALL IMPORTS PASSED")
else:
    print("SOME IMPORTS FAILED")