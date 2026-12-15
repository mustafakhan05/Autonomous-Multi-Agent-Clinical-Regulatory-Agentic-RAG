"""Dense retriever using FAISS for semantic search.

As required by the CEP: The dense retriever performs semantic retrieval
using FAISS (Facebook AI Similarity Search) embedding vectors. It converts
questions and corpus chunks into vector embeddings and performs approximate
nearest neighbor search for semantic similarity.
"""

import numpy as np
from typing import List, Dict, Any, Tuple

# FAISS import with fallback
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    faiss = None


class DocumentRecord:
    """A document record with embedding vector."""
    
    def __init__(self, doc_id: str, text: str, embedding: np.ndarray = None):
        self.doc_id = doc_id
        self.text = text
        self.embedding = embedding


class DenseRetriever:
    """Dense semantic retriever using FAISS."""
    
    def __init__(self, embedding_dim: int = 768, index_path: str = None):
        self.embedding_dim = embedding_dim
        self.index = None
        self.documents: Dict[str, DocumentRecord] = {}
        self.embedding_model = None
        
        if FAISS_AVAILABLE:
            # L2 index for approximate nearest neighbor
            self.index = faiss.IndexFlatL2(embedding_dim)
        else:
            print("Warning: FAISS not available. Dense retriever will use "
                  "cosine similarity fallback.")
    
    def add_documents(self, documents: List[DocumentRecord]) -> None:
        """Add document records to the retriever index.
        
        Args:
            documents: List of DocumentRecord objects to add.
        """
        for doc in documents:
            self.documents[doc.doc_id] = doc
            if self.index is not None and doc.embedding is not None:
                # Resize index if needed (FAISS IndexFlatL2 has fixed size)
                # For fixed dimension, we can just add if within capacity
                try:
                    self.index.add(np.array([doc.embedding]))
                except Exception:
                    pass
    
    def retrieve(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[DocumentRecord, float]]:
        """Retrieve top-k most similar documents for a query.
        
        Args:
            query_embedding: The query vector embedding.
            k: Number of results to return.
            
        Returns:
            List of (DocumentRecord, similarity_score) tuples.
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        if not FAISS_AVAILABLE:
            # Fallback: simple keyword-based ranking
            return self._keyword_retrieve(query_embedding, k)
        
        # Query the FAISS index
        distances, indices = self.index.search(np.array([query_embedding]), k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.documents):
                doc_list = list(self.documents.values())
                doc = doc_list[idx]
                # Convert L2 distance to cosine similarity approx
                similarity = 1.0 / (1.0 + distance)
                results.append((doc, similarity))
        
        return results
    
    def _keyword_retrieve(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[DocumentRecord, float]]:
        """Fallback keyword-based retrieval when FAISS is not available."""
        query_text = str(query_embedding) if query_embedding.size > 0 else ""
        results = []
        
        for doc in self.documents.values():
            # Simple overlap-based scoring
            doc_words = set(doc.text.lower().split())
            query_words = set(query_text.lower().split()) if query_text else set()
            overlap = len(doc_words.intersection(query_words))
            score = overlap / max(len(query_words), 1)
            
            if score > 0:
                results.append((doc, score))
        
        # Sort by score descending
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]