"""Basic import tests for the CEP RAG system."""

import sys
import os

PROJECT_ROOT = r'C:\Users\javai\Desktop\CEPlab\CEP'
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
# Also add project root for datasets/evaluation imports
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def test_chunk_schema_imports():
    """Test that chunk schema modules import correctly."""
    from ingestion.chunk_schema import ChunkMetadata, DocumentRecord, AuthorityLevel, DocumentCategory
    assert AuthorityLevel.FEDERAL_REGISTER.value == "federal_register"
    assert DocumentCategory.GUIDELINE.value == "guideline"
    print("  [PASS] chunk_schema imports")


def test_pdf_extractor_imports():
    """Test that PDF extractor modules import correctly."""
    from ingestion.pdf_extractor import LayoutAwarePDFExtractor
    print("  [PASS] pdf_extractor imports")


def test_ingestion_pipeline_imports():
    """Test that ingestion pipeline imports correctly."""
    from ingestion.ingestion import CorpusIngestionPipeline
    print("  [PASS] ingestion pipeline imports")


def test_dense_retriever_imports():
    """Test that dense retriever imports correctly."""
    from retrieval.dense_retriever import DenseRetriever
    print("  [PASS] dense retriever imports")


def test_bm25_retriever_imports():
    """Test that BM25 retriever imports correctly."""
    from retrieval.bm25_retriever import BM25Retriever
    print("  [PASS] BM25 retriever imports")


def test_rrf_fusion_imports():
    """Test that RRF fusion imports correctly."""
    from retrieval.rrf_fusion import HybridRetriever as RRFHybrid
    print("  [PASS] RRF fusion imports")


def test_cross_encoder_reranker_imports():
    """Test that cross-encoder reranker imports correctly."""
    from retrieval.cross_encoder_reranker import CrossEncoderReranker
    print("  [PASS] cross-encoder reranker imports")


def test_metadata_filter_imports():
    """Test that metadata filter imports correctly."""
    from retrieval.metadata_filter import MetadataFilter
    print("  [PASS] metadata filter imports")


def test_planner_agent_imports():
    """Test that planner agent imports correctly."""
    from agents.planner import PlannerAgent
    print("  [PASS] planner agent imports")


def test_router_agent_imports():
    """Test that router agent imports correctly."""
    from agents.router import ToolRouterAgent
    print("  [PASS] router agent imports")


def test_grader_agent_imports():
    """Test that grader agent imports correctly."""
    from agents.grader import RelevanceGraderAgent
    print("  [PASS] grader agent imports")


def test_synthesizer_agent_imports():
    """Test that synthesizer agent imports correctly."""
    from agents.synthesizer import GroundedSynthesizerAgent
    print("  [PASS] synthesizer agent imports")


def test_temporal_conflict_imports():
    """Test that temporal conflict imports correctly."""
    from temporal.conflict_pairs import TemporalConflictManager
    print("  [PASS] temporal conflict imports")


def test_agents_workflow_imports():
    """Test that agents workflow imports correctly."""
    from agents.workflow import ClinicalRegulatoryWorkflow
    print("  [PASS] agents workflow imports")


def test_golden_dataset_imports():
    """Test that golden dataset imports correctly."""
    from datasets.golden_evaluation.golden_dataset import GoldenEvaluationDataset, EvaluationEntry
    print("  [PASS] golden dataset imports")


def test_evaluation_imports():
    """Test that evaluation modules import correctly."""
    import evaluation.ablation_study
    print("  [PASS] evaluation imports")


def run_all_tests():
    """Run all import tests."""
    tests = [
        test_chunk_schema_imports,
        test_pdf_extractor_imports,
        test_ingestion_pipeline_imports,
        test_dense_retriever_imports,
        test_bm25_retriever_imports,
        test_rrf_fusion_imports,
        test_cross_encoder_reranker_imports,
        test_metadata_filter_imports,
        test_planner_agent_imports,
        test_router_agent_imports,
        test_grader_agent_imports,
        test_synthesizer_agent_imports,
        test_temporal_conflict_imports,
        test_agents_workflow_imports,
        test_golden_dataset_imports,
        test_evaluation_imports,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test_fn.__name__} FAILED: {e}")
            failed += 1

    print(f"\nResults: {passed} passed, {failed} failed out of {len(tests)} tests")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)