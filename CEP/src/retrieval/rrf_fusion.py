"""Reciprocal Rank Fusion (RRF) for combining dense and BM25 retrieval results.

As required by the CEP: The RRF fusion module combines results from dense
semantic retrieval and sparse BM25 lexical retrieval using reciprocal rank
fusion. This approach leverages the complementary strengths of both retrieval
methods: dense retrieval captures semantic similarity while BM25 captures
lexical matching. RRF assigns a fused score to each document based on its
rank across both rankings, promoting documents that appear highly ranked in
either method.
"""

from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict


DEFAULT_RRF_K = 60  # Default constant for RRF formula


class HybridRetriever:
    """Hybrid retriever using Reciprocal Rank Fusion (RRF).
    
    This class is the primary interface for RRF fusion, matching the import
    expected by the ablation study module.
    """
    
    def __init__(self, k: int = DEFAULT_RRF_K):
        self.k = k
    
    def fuse(self, rankings: List[List[Tuple[Any, int]]]) -> List[Tuple[Any, float]]:
        """Fuse multiple ranked lists using Reciprocal Rank Fusion.
        
        Args:
            rankings: List of ranked lists, where each inner list contains
                     (document, rank) tuples, with rank being 1-based position.
                     
        Returns:
            List of (document, fused_score) tuples sorted by fused score
            descending.
        """
        # Accumulate fusion scores
        fusion_scores: Dict[Any, float] = defaultdict(float)
        doc_ranks: Dict[Any, List[int]] = defaultdict(list)
        
        for rank_list in rankings:
            for rank, (doc, _) in enumerate(rank_list, 1):
                # RRF formula: 1 / (k + rank)
                fusion_scores[doc] += 1.0 / (self.k + rank)
                doc_ranks[doc].append(rank)
        
        # Sort by fused score descending
        fused_results = [(doc, score) for doc, score in fusion_scores.items()]
        fused_results.sort(key=lambda x: x[1], reverse=True)
        
        return fused_results
    
    def fuse_with_scores(
        self, 
        dense_results: List[Tuple[Any, float]], 
        bm25_results: List[Tuple[Any, float]],
        k: int = None
    ) -> List[Tuple[Any, float]]:
        """Fuse dense and BM25 results using RRF.
        
        Args:
            dense_results: List of (document, score) from dense retriever.
            bm25_results: List of (document, score) from BM25 retriever.
            k: RRF constant (defaults to DEFAULT_RRF_K).
            
        Returns:
            Fused list of (document, fused_score) sorted by fused score.
        """
        if k is None:
            k = self.k
        
        # Convert results to rank-based format
        # Sort each by score descending and assign ranks
        dense_sorted = sorted(dense_results, key=lambda x: x[1], reverse=True)
        bm25_sorted = sorted(bm25_results, key=lambda x: x[1], reverse=True)
        
        # Assign 1-based ranks
        dense_ranks = [(doc, rank) for rank, (doc, _) in enumerate(dense_sorted, 1)]
        bm25_ranks = [(doc, rank) for rank, (doc, _) in enumerate(bm25_sorted, 1)]
        
        # Fuse
        fused = self.fuse([dense_ranks, bm25_ranks])
        
        # Normalize fused scores to [0, 1] range
        if fused:
            max_score = fused[0][1]
            min_score = fused[-1][1]
            range_score = max_score - min_score if max_score != min_score else 1.0
            
            normalized = [(doc, (score - min_score) / range_score) for doc, score in fused]
            return normalized
        
        return fused


# Convenience function for standalone use
def fuse_rrf(rankings: List[List[Tuple[Any, int]]], k: int = DEFAULT_RRF_K) -> List[Tuple[Any, float]]:
    """Fuse rankings using Reciprocal Rank Fusion.
    
    Args:
        rankings: List of ranked lists (document, rank) tuples.
        k: RRF constant.
        
    Returns:
        Fused (document, score) list sorted by score descending.
    """
    fusion = HybridRetriever(k=k)
    return fusion.fuse(rankings)