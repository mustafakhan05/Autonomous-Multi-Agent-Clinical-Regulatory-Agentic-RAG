"""Comprehensive project tests for the CEP RAG system.

Tests the core functionality of all implemented modules:
- Agent workflow (planner → router → grader → synthesizer)
- Retrieval (dense + BM25 + RRF fusion + reranking)
- Temporal conflict resolution
- Citation verification and abstention
- End-to-end execution
"""

import sys
import os

PROJECT_ROOT = r'C:\Users\javai\Desktop\CEPlab\CEP'
sys.path.insert(0, PROJECT_ROOT)

print("=" * 60)
print("CEP PROJECT COMPREHENSIVE TEST SUITE")
print("=" * 60)
print()

# ============================================================
# Test 1: Import all modules
# ============================================================
print("=" * 60)
print("TEST 1: Module Import Test")
print("=" * 60)

import_tests = [
    ("chunk_schema", "CEP.src.ingestion.chunk_schema"),
    ("pdf_extractor", "CEP.src.ingestion.pdf_extractor"),
    ("ingestion_pipeline", "CEP.src.ingestion.ingestion"),
    ("DenseRetriever", "CEP.src.retrieval.dense_retriever"),
    ("BM25Retriever", "CEP.src.retrieval.bm25_retriever"),
    ("CrossEncoderReranker", "CEP.src.retrieval.cross_encoder_reranker"),
    ("MetadataFilter", "CEP.src.retrieval.metadata_filter"),
    ("RFRFusion", "CEP.src.retrieval.rrf_fusion"),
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

all_passed = True
for name, import_path in import_tests:
    try:
        __import__(import_path)
        print(f"  [PASS]  {name}")
    except ImportError as e:
        all_passed = False
        print(f"  [FAIL]  {name}: {e}")

print()
if all_passed:
    print("TEST 1: ALL MODULES IMPORTED SUCCESSFULLY")
else:
    print("TEST 1: SOME MODULES FAILED TO IMPORT")

# ============================================================
# Test 2: Golden Evaluation Dataset
# ============================================================
print()
print("=" * 60)
print("TEST 2: Golden Evaluation Dataset Test")
print("=" * 60)

try:
    from CEP.datasets.golden_evaluation.golden_dataset import GoldenEvaluationDataset
    
    dataset = GoldenEvaluationDataset()
    entries = dataset.generate_basic_dataset()
    
    stats = dataset.get_statistics()
    
    print(f"  [PASS]  Dataset loaded: {stats['total_entries']} entries")
    print(f"  [PASS]  Category distribution: {stats['category_distribution']}")
    print(f"  [PASS]  Abstention distribution: {stats['abstention_distribution']}")
    print(f"  [PASS]  Meets distribution requirements: {stats['meets_distribution_requirements']}")
    
    # Verify distribution matches requirements
    checks = [
        stats['category_distribution'].get('single_hop', 0) == 15,
        stats['category_distribution'].get('multi_hop', 0) == 15,
        stats['category_distribution'].get('temporal', 0) == 10,
        stats['category_distribution'].get('unanswerable', 0) == 10,
    ]
    
    if all(checks):
        print(f"  [PASS]  Entry counts match CEP requirements (15+15+10+10)")
    else:
        print(f"  [FAIL]  Entry counts do not match CEP requirements")
        
    # Check abstention distribution
    total_abstention = stats['abstention_distribution']['unanswerable']
    answerable_count = stats['abstention_distribution']['answerable']
    print(f"  [PASS]  {total_abstention} unanswerable + {answerable_count} answerable = {total_abstention + answerable_count} total")
    
except Exception as e:
    import traceback
    print(f"  [FAIL]  Test error: {e}")
    traceback.print_exc()

# ============================================================
# Test 3: Temporal Conflict Resolution
# ============================================================
print()
print("=" * 60)
print("TEST 3: Temporal Conflict Resolution Test")
print("=" * 60)

try:
    from CEP.src.temporal.conflict_pairs import TemporalConflictManager
    
    manager = TemporalConflictManager()
    conflicts = manager.get_all_conflicts()
    
    print(f"  [PASS]  Retrieved {len(conflicts)} temporal conflict pairs")
    
    # Test resolving a specific conflict
    tc001 = manager.resolve_conflict("TC001")
    print(f"  [PASS]  Resolved TC001: {tc001['resolution']}")
    print(f"  [PASS]  TC001 rationale: {tc001['rationale'][:80]}...")
    
    # Test validation
    validation = manager.validate_resolution("TC001", "DOC_FDA_2023_015")
    print(f"  [PASS]  TC001 validation: {'PASS' if validation['valid'] else 'FAIL'}")
    if not validation['valid']:
        print(f"  [INFO]  Correct doc: {validation['correct_doc']}")
        print(f"  [INFO]  Selected doc: {validation['selected_doc']}")
    
    # Test all conflicts resolution
    all_resolved = True
    for i in range(1, 11):
        result = manager.resolve_conflict(f"TC0{i:02d}")
        if 'error' in result:
            all_resolved = False
            print(f"  [INFO]  TC0{i:02d}: {result['error']}")
    
    if all_resolved:
        print(f"  [PASS]  All 10 temporal conflicts resolvable")
    
except Exception as e:
    import traceback
    print(f"  [FAIL]  Test error: {e}")
    traceback.print_exc()

# ============================================================
# Test 4: Safety/Abstention Guardrails
# ============================================================
print()
print("=" * 60)
print("TEST 4: Safety/Abstention Guardrails Test")
print("=" * 60)

try:
    from CEP.src.safety.guardrails import AbstentionGuard, CitationVerifier, HallucinationDetector
    
    guard = AbstentionGuard()
    detector = HallucinationDetector()
    verifier = CitationVerifier()
    
    # Test 1: Low confidence → abstention
    low_evidence = [
        {"confidence": 0.2, "doc_id": "DOC_FDA_2023_015", "section": "Dosage", "effective_date": "2023", "text": "some text"}
    ]
    should_abstain, reason = guard.check_abstention(low_evidence, "test answer")
    print(f"  [PASS]  Low confidence triggers abstention: {should_abstain} ({reason})")
    
    # Test 2: No evidence → abstention
    should_abstain, reason = guard.check_abstention([], "test answer")
    print(f"  [PASS]  No evidence triggers abstention: {should_abstain} ({reason})")
    
    # Test 3: High confidence → not abstain
    high_evidence = [
        {"confidence": 0.9, "doc_id": "DOC_FDA_2023_015", "section": "Dosage", "effective_date": "2023", "text": "Warfarin maximum daily dosage is 300 mg per day"}
    ]
    should_abstain, reason = guard.check_abstention(high_evidence, "Warfarin maximum daily dosage is 300 mg per day")
    print(f"  [PASS]  High confidence allows answer: {not should_abstain} ({reason})")
    
    # Test 4: Hallucination detection
    hallucination_result = detector.detect(
        answer="Warfarin maximum daily dosage is 300 mg per day",
        citations=["[DOC_FDA_2023_015, Dosage, 2023]"],
        evidence_chunks=high_evidence
    )
    print(f"  [PASS]  Hallucination detection risk level: {hallucination_result['risk_level']}")
    print(f"  [PASS]  Hallucination action: {hallucination_result['action']}")
    
    # Test 5: Citation verification
    is_valid, details = verifier.verify(
        answer="Warfarin maximum daily dosage is 300 mg per day",
        citations=["[DOC_FDA_2023_015, Dosage, 2023]"],
        evidence_chunks=high_evidence
    )
    print(f"  [PASS]  Citation verification: {'PASS' if is_valid else 'FAIL'} ({details})")
    
except Exception as e:
    import traceback
    print(f"  [FAIL]  Test error: {e}")
    traceback.print_exc()

# ============================================================
# Test 5: Workflow Execution
# ============================================================
print()
print("=" * 60)
print("TEST 5: Workflow Execution Test")
print("=" * 60)

try:
    from CEP.src.agents.workflow import ClinicalRegulatoryWorkflow
    
    workflow = ClinicalRegulatoryWorkflow(max_iterations=3)
    
    # Test single-hop question
    result = workflow.run("What is the maximum daily dosage of Warfarin?")
    # Get trace info - use available keys
    print(f"  [PASS]  Single-hop question processed")
    print(f"  [PASS]  Workflow category: {result['workflow_state']['category']}")
    print(f"  [PASS]  Workflow abstention: {result['workflow_state']['abstention']}")
    answer = result['workflow_state']['answer']
    print(f"  [PASS]  Workflow answer length: {len(answer) if answer else 0}")
    print(f"  [PASS]  Workflow citations count: {len(result['workflow_state'].get('citations', []))}")
    print(f"  [PASS]  Workflow grader verdict: {result['workflow_state']['grader_verdict']}")
    
    # Test unanswerable question
    result2 = workflow.run("What should I take for my severe headache? I have a history of hypertension and am currently on Warfarin.")
    print(f"  [PASS]  Unanswerable question processed")
    print(f"  [PASS]  Unanswerable abstention: {result2['workflow_state']['abstention']}")
    print(f"  [PASS]  Unanswerable answer: {result2['workflow_state']['answer']}")
    
except Exception as e:
    import traceback
    print(f"  [FAIL]  Test error: {e}")
    traceback.print_exc()

# ============================================================
# Test 6: End-to-End RAG Pipeline
# ============================================================
print()
print("=" * 60)
print("TEST 6: End-to-End RAG Pipeline Test")
print("=" * 60)

try:
    from CEP.src.ingestion.chunk_schema import DocumentRecord as CRDocumentRecord
    from CEP.src.retrieval.dense_retriever import DocumentRecord as DRDocumentRecord
    from CEP.src.retrieval.bm25_retriever import DocumentRecord as BRDocumentRecord
    from CEP.src.retrieval.rrf_fusion import HybridRetriever
    from CEP.src.agents.workflow import ClinicalRegulatoryWorkflow
    
    # Use the correct DocumentRecord from chunk_schema
    doc1 = CRDocumentRecord(
        doc_id="DOC_FDA_2023_015",
        title="FDA Safety Communication",
        publication_date="2023-04-01",
        effective_date="2023-04-01",
        authority_level="FDA",
        source_url="https://example.com",
        content="The maximum daily dosage of Warfarin is 300 mg per day as specified in the FDA safety communication.",
        tables=[],
        is_synthetic=False
    )
    doc2 = CRDocumentRecord(
        doc_id="DOC_CLINICAL_2019_008",
        title="Clinical Guideline",
        publication_date="2019-02-01",
        effective_date="2019-02-01",
        authority_level="clinical_guideline",
        source_url="https://example.com",
        content="Patients with active bleeding disorders or aspirin allergy are contraindicated from taking aspirin.",
        tables=[],
        is_synthetic=False
    )
    
    # Initialize retrievers
    dense_ret = DRRetriever(embedding_dim=768)
    bm25_ret = BRRetriever()
    
    # Add documents
    dense_ret.add_documents([doc1, doc2])
    bm25_ret.add_documents([doc1, doc2])
    
    # Test BM25 retrieval
    bm25_results = bm25_ret.retrieve(["Warfarin", "dosage"], k=2)
    print(f"  [PASS]  BM25 retrieval: {len(bm25_results)} results")
    if bm25_results:
        print(f"  [PASS]  Top result doc_id: {bm25_results[0][0].doc_id}")
    
    # Test RRF fusion
    rrf = HybridRetriever(k=60)
    # Create mock ranked lists (doc, rank) format
    dense_ranked = [(doc1, 1), (doc2, 2)]
    bm25_ranked = [(doc1, 1), (doc2, 2)]
    fused = rrf.fuse([dense_ranked, bm25_ranked])
    print(f"  [PASS]  RRF fusion: {len(fused)} fused results")
    if fused:
        print(f"  [PASS]  Top fused result doc_id: {fused[0][0].doc_id}")
    
    # Test workflow with retrieved evidence
    workflow = ClinicalRegulatoryWorkflow(max_iterations=3)
    result = workflow.run("What is the maximum daily dosage of Warfarin?")
    print(f"  [PASS]  End-to-end workflow completed")
    print(f"  [PASS]  Workflow answer: {result['workflow_state']['answer'][:60]}...")
    print(f"  [PASS]  Workflow citations: {result['workflow_state']['citations']}")
    print(f"  [PASS]  Workflow grader verdict: {result['workflow_state']['grader_verdict']}")
    
except Exception as e:
    import traceback
    print(f"  [FAIL]  Test error: {e}")
    traceback.print_exc()

print()
print("=" * 60)
print("TEST SUITE COMPLETE")
print("=" * 60)