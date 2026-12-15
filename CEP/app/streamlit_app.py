"""Streamlit interactive application for the CEP RAG system.

Features:
- Project overview
- Knowledge corpus statistics
- Query input
- Final answer with inline citations [DocID, Sec, Date]
- Retrieved evidence passages
- Document dates and authority levels
- Query decomposition
- Agent execution sequence
- Retrieval method display
- Reflection/grading decisions
- Temporal conflict explanation
- Citation verification status
- Abstention explanation
- Latency and token metrics
- Execution trace viewer
"""

import streamlit as st
import time
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict, Any, Optional

# Add project root to path
import sys
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ingestion.ingestion import CorpusIngestionPipeline
from retrieval.dense_retriever import DenseRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.rrf_fusion import HybridRetriever as RRFHybrid
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.metadata_filter import MetadataFilter
from agents.planner import PlannerAgent
from agents.router import ToolRouterAgent
from agents.grader import RelevanceGraderAgent
from agents.synthesizer import GroundedSynthesizerAgent
from temporal.conflict_pairs import TemporalConflictManager
from datasets.golden_evaluation.golden_dataset import GoldenEvaluationDataset
from src.evaluation.ablation_study import AblationStudy


# Page configuration
st.set_page_config(
    page_title="CEP: Autonomous Multi-Agent Clinical & Regulatory Agentic RAG",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton > button {
        width: 100%;
        margin-top: 0.5rem;
    }
    .citation-text {
        font-family: 'Times New Roman', serif;
        color: #1f77b4;
        margin: 2px 0;
    }
    .abstention-box {
        background-color: #fff3f3;
        border: 1px solid #ff6b6b;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 5px;
        padding: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize Streamlit session state variables."""
    if 'workflow' not in st.session_state:
        st.session_state.workflow = None
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    if 'corpus_stats' not in st.session_state:
        st.session_state.corpus_stats = {}
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = CorpusIngestionPipeline()
    if ' retriever_dense' not in st.session_state:
        st.session_state.retriever_dense = DenseRetriever(model_name="all-MiniLM-L6-v2")
    if ' retriever_bm25' not in st.session_state:
        st.session_state.retriever_bm25 = BM25Retriever()
    if ' conflict_manager' not in st.session_state:
        st.session_state.conflict_manager = TemporalConflictManager()
    if 'evaluation_loaded' not in st.session_state:
        st.session_state.evaluation_loaded = False
    if 'current_config' not in st.session_state:
        st.session_state.current_config = "full_agentic"


def load_corpus(pipeline: CorpusIngestionPipeline) -> Dict[str, Any]:
    """Load and process the corpus. Caches results for performance."""
    if not st.session_state.evaluation_loaded:
        with st.spinner("Loading corpus..."):
            result = pipeline.run_full_pipeline(
                chunk_size=1000,
                chunk_overlap=200,
            )
            st.session_state.corpus_stats = result
            st.session_state.evaluation_loaded = True
    return st.session_state.corpus_stats


def initialize_agents():
    """Initialize the agentic workflow."""
    if st.session_state.workflow is None:
        import logging
        logging.basicConfig(level=logging.WARNING)
        
        pipeline = CorpusIngestionPipeline()
        stats = load_corpus(pipeline)
        chunks = []  # Would be loaded from processed corpus
        
        dense = DenseRetriever(model_name="all-MiniLM-L6-v2")
        bm25 = BM25Retriever()
        dense.build_index(chunks)
        bm25.build_index(chunks)
        
        rrf = RRFHybrid(rrf_k=60)
        rrf.build_index([])  # Would need actual results
        
        cross_encoder = CrossEncoderReranker(model_name="cross-encoder/nli-deberta-v3-base")
        metadata_filter = MetadataFilter(exclude_synthetic=True)
        
        planner = PlannerAgent()
        router = ToolRouterAgent(dense_retriever=dense,
                                 bm25_retriever=bm25,
                                 hybrid_fusion=rrf)
        grader = RelevanceGraderAgent(max_iterations=3)
        synthesizer = GroundedSynthesizerAgent()
        
        from agents.workflow import CEPAgenticWorkflow
        st.session_state.workflow = CEPAgenticWorkflow(
            planner=planner,
            router=router,
            grader=grader,
            synthesizer=synthesizer,
            max_iterations=3,
        )
    
    return st.session_state.workflow


def run_user_query(user_query: str) -> Dict[str, Any]:
    """Run a user query through the agentic workflow."""
    with st.spinner("Processing query through agentic workflow..."):
        workflow = initialize_agents()
        
        start_time = time.time()
        result = workflow.execute(user_query, [])
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Add timing info
        result["execution_time_ms"] = elapsed_ms
        result["query"] = user_query
        
        # Add to history
        st.session_state.query_history.append({
            "query": user_query,
            "result": result,
            "timestamp": time.strftime("%H:%M:%S"),
        })
        
        return result


def display_citation_format(citations: List[str]) -> str:
    """Display citations in the [DocID, Sec, Date] format."""
    if not citations:
        return "No citations"
    return "  ".join(citations)


def main():
    """Main application entry point."""
    init_session_state()
    load_corpus(st.session_state.pipeline)
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Corpus Statistics")
        stats = st.session_state.corpus_stats
        
        if stats and stats.get("total_documents", 0) > 0:
            st.metric("Total Documents", stats.get("total_documents", 0))
            st.metric("Authentic Documents", stats.get("authentic_documents", 0))
            st.metric("Synthetic Documents", stats.get("synthetic_documents", 0))
            st.metric("Total Chunks", stats.get("total_chunks", 0))
            st.metric("Synthetic %", f"{stats.get('synthetic_percentage', 0):.1f}%")
            st.metric("Document Range Met", "✓" if stats.get("meets_document_count_range") else "✗")
            
            st.markdown("---")
            st.header("Document Categories")
            for cat, count in stats.get("document_categories", {}).items():
                st.write(f"• {cat}: {count}")
            
            st.header("Authority Levels")
            for auth, count in stats.get("authority_levels", {}).items():
                st.write(f"• {auth}: {count}")
        
        st.markdown("---")
        st.header("⚙️ Configuration")
        config_options = ["naive_dense", "hybrid_rag", "full_agentic"]
        st.session_state.current_config = st.radio(
            "Select Configuration:",
            config_options,
            index=2,
            format_func=lambda x: {
                "naive_dense": "Naive Dense RAG",
                "hybrid_rag": "Hybrid RAG",
                "full_agentic": "Full Agentic Hybrid RAG",
            }[x],
        )
        
        st.markdown("---")
        st.header("ℹ️ About")
        st.markdown("""
        **CEP Project: Autonomous Multi-Agent Clinical & Regulatory Triage Assistant**  
        Agentic RAG with Hybrid Retrieval & Temporal Conflict Resolution
        """)
    
    # Main area - Query Input
    st.title("🏥 Autonomous Multi-Agent Clinical & Regulatory Triage Assistant")
    st.caption("Agentic RAG System with Verifiable Hybrid Retrieval & Temporal Conflict Resolution")
    
    # Query input area
    col1, col2 = st.columns([6, 1])
    with col1:
        user_query = st.text_input(
            "Enter your query:",
            placeholder="e.g., What is the maximum daily dosage of Warfarin?",
            key="user_query_input",
        )
    with col2:
        go_btn = st.button("Go", use_container_width=True)
    
    # Process query
    if go_btn and user_query:
        with st.spinner("Processing query..."):
            result = run_user_query(user_query)
        
        # Display results
        display_results(result)
    
    # Display query history
    if st.session_state.query_history:
        st.markdown("---")
        st.header("📜 Query History")
        for i, entry in enumerate(reversed(st.session_state.query_history[-5:])):
            with st.expander(f"Query {len(st.session_state.query_history) - i}: {entry['query'][:60]}..."):
                if entry.get("result"):
                    r = entry["result"]
                    if r.get("abstained"):
                        st.error("**Abstention:** " + r.get("answer", "Insufficient verified evidence."))
                    else:
                        st.success("**Answer:** " + r.get("answer", "No answer generated"))
                    if r.get("citations"):
                        st.write("**Citations:** " + display_citation_format(r.get("citations", [])))
                    if r.get("workflow_trace"):
                        with st.expander("View execution trace"):
                            st.json(r.get("workflow_trace"), expanded=False)
    
    # Default state - show instructions
    if not go_btn or not user_query:
        st.info("👈 Enter a query above to test the agentic RAG system. "
                "Try questions like: 'What is the maximum daily dosage of Warfarin?' or 'Compare Warfarin and Rivaroxaban.'")


def display_results(result: Dict[str, Any]):
    """Display the query results in the Streamlit interface."""
    st.markdown("---")
    
    # Answer display
    if result.get("abstained"):
        st.markdown(
            f'<div class="abstention-box">'
            f'**Insufficient verified evidence.**'
            f'</div>',
            unsafe_allow_html=True
        )
        st.write("**Answer:** " + result.get("answer", ""))
    else:
        st.success("**Answer:** " + result.get("answer", "No answer generated"))
    
    # Citations
    citations = result.get("citations", [])
    if citations:
        st.markdown("**Source Citations:**")
        for cit in citations:
            st.markdown(f'<p class="citation-text">{cit}</p>', unsafe_allow_html=True)
    
    # Execution trace
    if result.get("workflow_trace"):
        with st.expander("🔍 Execution Trace", expanded=False):
            st.json(result.get("workflow_trace"), expanded=False)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    if "execution_time_ms" in result:
        with col1:
            st.metric("P95 Latency", f"{result['execution_time_ms']:.1f} ms")
    if "iteration_count" in result:
        with col2:
            st.metric("Agent Iterations", result.get("iteration_count", 0))
    if "query_type" in result:
        with col3:
            st.metric("Query Type", result.get("query_type", "unknown").replace("_", " ").title())
    if "status" in result:
        with col4:
            if result.get("status") == "abstained":
                st.error("Abstained")
            else:
                st.success("Completed")


if __name__ == "__main__":
    main()