"""Ablation study module: Evaluates three configurations (Naive Dense RAG, Hybrid RAG, 
Full Agentic Hybrid RAG) on the Golden Evaluation Dataset.

As required by the CEP: Evaluate all three configurations on the same Golden Evaluation 
Dataset. Calculate retrieval metrics, generation metrics, and operational metrics.
"""

import os
import sys

# Add project root to path so we can import sibling packages
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import time
from typing import List, Dict, Any, Tuple
from collections import defaultdict

import json
import time
from typing import List, Dict, Any, Tuple
from collections import defaultdict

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
from datasets.golden_evaluation.golden_dataset import GoldenEvaluationDataset, EvaluationEntry