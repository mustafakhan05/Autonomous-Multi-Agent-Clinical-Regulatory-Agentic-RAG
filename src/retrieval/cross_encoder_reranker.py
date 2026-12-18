"""Cross-encoder reranker for improving retrieval ranking.

As required by the CEP: The cross-encoder reranker uses a cross-encoder model
to re-rank the initial retrieval results from dense and BM25 retrievers.
Cross-encoders process the question and document together, producing a relevance
score that captures interaction features between the query and document content.
This reranking step significantly improves precision over un reranked results.
"""

from typing import List, Dict, Any, Tuple
from collections import defaultdict

try:
    from transformers import CrossEncoder
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    CrossEncoder = None


class DocumentScore:
    """A document with its reranker score."""
    
    def __init__(self, document: Any, score: float):
        self.document = document
        self.score = score
    
    def __lt__(self, other):
        return self.score < other.score


class CrossEncoderReranker:
    """Cross-encoder reranker for improving retrieval ranking."""
    
    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base",
                 max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self.model = None
        
        if TRANSFORMERS_AVAILABLE:
            try:
                self.model = CrossEncoder(model_name)
            except Exception as e:
                print(f"Warning: Could not load cross-encoder model: {e}")
                TRANSFORMERS_AVAILABLE = False
                self.model = None
        else:
            print("Warning: transformers not available. Using fallback ranking.")
    
    def rerank(self, query: str, initial_results: List[Tuple[Any, float]], 
               k: int = 5) -> List[Tuple[Any, float]]:
        """Rerank initial retrieval results using cross-encoder.
        
        Args:
            query: The original user query.
            initial_results: List of (document, initial_score) tuples from
                           dense/BM25 retriever.
            k: Number of top results to return after reranking.
            
        Returns:
            Reranked list of (document, reranker_score) tuples.
        """
        if self.model is None:
            # Fallback: return initial results if cross-encoder not available
            return initial_results[:k]
        
        # Rerank using cross-encoder
        rerank_scores = []
        
        for doc, initial_score in initial_results:
            # Get the document text
            doc_text = getattr(doc, 'text', str(doc))
            
            # Query the cross-encoder: [question, document]
            try:
                scores = self.model.predict([(query, doc_text)], max_length=self.max_length)
                rerank_score = float(scores[0])
            except Exception:
                # Fall back to initial score if cross-encoder fails
                rerank_score = initial_score
            
            rerank_scores.append((doc, rerank_score))
        
        # Sort by reranker score descending
        rerank_scores.sort(key=lambda x: x[1], reverse=True)
        
        return rerank_scores[:k]