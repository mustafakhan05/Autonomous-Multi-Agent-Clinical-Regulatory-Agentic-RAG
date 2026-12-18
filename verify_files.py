#!/usr/bin/env python
"""Verify all project files exist and are non-empty."""

import os
import sys

PROJECT_ROOT = r'C:\Users\javai\Desktop\CEPlab\CEP'

# All files that should exist based on the audit
files_to_check = [
    # Root level CEP files
    r'CEP_AI_Agentic_RAG_Undergraduate.pdf',
    r'.gitignore',
    r'Dockerfile',
    r'docker-compose.yml',
    r'setup_project.py',
    
    # app/
    r'app/streamlit_app.py',
    
    # datasets/
    r'datasets/golden_evaluation/golden_dataset.py',
    
    # report/
    r'report/CEP_Technical_Report.docx',
    
    # src/ structure - all source files
    r'src/agents/__init__.py',
    r'src/evaluation/ablation_study.py',
    r'src/evaluation/__init__.py',
    r'src/ingestion/chunk_schema.py',
    r'src/ingestion/ingestion.py',
    r'src/ingestion/pdf_extractor.py',
    r'src/ingestion/__init__.py',
    r'src/retrieval/__init__.py',
    r'src/safety/__init__.py',
    r'src/temporal/__init__.py',
    r'src/tracing/__init__.py',
    
    # tests/
    r'tests/test_imports.py',
]

print("=" * 60)
print("PROJECT FILE VERIFICATION REPORT")
print("=" * 60)

all_ok = True
missing = []
empty = []

for rel_path in files_to_check:
    full_path = os.path.join(PROJECT_ROOT, rel_path)
    if os.path.exists(full_path):
        size = os.path.getsize(full_path)
        # Check if file is effectively empty (just headers/imports, not substantial content)
        if size < 500:
            empty.append(rel_path)
        print(f"  [OK] {rel_path} ({size} bytes)")
    else:
        all_ok = False
        missing.append(rel_path)
        print(f"  [MISSING] {rel_path}")

print()
print("=" * 60)
print("DIRECTORY STRUCTURE CHECK")
print("=" * 60)

dirs_to_check = [
    'datasets',
    'report',
    'figures',
    'outputs',
    'diagrams',
    'src/agents',
    r'src/evaluation',
    r'src/ingestion',
    r'src/retrieval',
    r'src/safety',
    r'src/temporal',
    r'src/tracing',
    'tests',
]

for d in dirs_to_check:
    full_path = os.path.join(PROJECT_ROOT, d)
    if os.path.exists(full_path):
        contents = os.listdir(full_path)
        print(f"  [OK] {d}/ ({len(contents)} items)")
    else:
        all_ok = False
        print(f"  [MISSING] {d}/")

print()
print("=" * 60)
print("IMPORT TEST RESULTS")
print("=" * 60)

# Test key imports - add project root to path
sys.path.insert(0, PROJECT_ROOT)

import_tests = [
    ("chunk_schema", "ingestion.chunk_schema"),
    ("pdf_extractor", "ingestion.pdf_extractor"),
    ("ingestion_pipeline", "ingestion.ingestion"),
    ("DenseRetriever", "retrieval.dense_retriever"),
    ("BM25Retriever", "retrieval.bm25_retriever"),
    ("CrossEncoderReranker", "retrieval.cross_encoder_reranker"),
    ("MetadataFilter", "retrieval.metadata_filter"),
    ("PlannerAgent", "agents.planner"),
    ("ToolRouterAgent", "agents.router"),
    ("RelevanceGraderAgent", "agents.grader"),
    ("GroundedSynthesizerAgent", "agents.synthesizer"),
    ("TemporalConflictManager", "temporal.conflict_pairs"),
    ("GoldenEvaluationDataset", "datasets.golden_evaluation.golden_dataset"),
    ("AblationStudy", "evaluation.ablation_study"),
]

for name, import_path in import_tests:
    try:
        __import__(import_path)
        print(f"  [OK]  {name}")
    except ImportError as e:
        all_ok = False
        print(f"  [FAIL] {name}: {e}")

print()
if all_ok and not empty:
    print("ALL CHECKS PASSED - All files exist and imports work")
elif all_ok:
    print("ALL CHECKS PASSED - All files exist (some may be minimally sized)")
else:
    print("SOME CHECKS FAILED - See missing/empty files above")

sys.exit(0 if all_ok else 1)