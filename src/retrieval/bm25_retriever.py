"""BM25 sparse lexical retriever.

As required by the CEP: The BM25 retriever performs sparse lexical retrieval
using the BM25 (Best Mutualistic 25) ranking function. It tokenizes questions
and corpus chunks, computes BM25 scores for term frequency normalization, and
returns ranked results based on lexical matching rather than semantic similarity.
"""

from typing import List, Dict, Any, Tuple, Optional
import re


class DocumentRecord:
    """A document record for BM25 retrieval."""
    
    def __init__(self, doc_id: str, text: str):
        self.doc_id = doc_id
        self.text = text
        # Pre-computed BM25 fields
        self.tokens = self._tokenize(text)
        self.doc_len = len(self.tokens)
        self.term_freq: Dict[str, int] = {}
        for token in self.tokens:
            self.term_freq[token] = self.term_freq.get(token, 0) + 1
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize text into lowercase alphanumeric tokens."""
        tokens = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        return tokens


class BM25Retriever:
    """BM25 sparse lexical retriever."""
    
    def __init__(self, corpus_documents: List[DocumentRecord] = None,
                 k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.idf: Dict[str, float] = {}
        self.documents: Dict[str, DocumentRecord] = {}
        
        if corpus_documents:
            self.add_documents(corpus_documents)
    
    def add_documents(self, documents: List[DocumentRecord]) -> None:
        """Add document records to the BM25 index.
        
        Args:
            documents: List of DocumentRecord objects to add.
        """
        self.documents = {doc.doc_id: doc for doc in documents}
        self.corpus_size = len(documents)
        
        if self.corpus_size > 0:
            self.avg_doc_len = sum(d.doc_len for d in documents) / self.corpus_size
            
            # Compute IDF (Inverse Document Frequency)
            doc_freq: Dict[str, int] = {}
            for doc in documents:
                unique_tokens = set(doc.tokens)
                for token in unique_tokens:
                    doc_freq[token] = doc_freq.get(token, 0) + 1
            
            for token, freq in doc_freq.items():
                # IDF = log((N - n_t + 0.5) / (n_t + 0.5) + 1)
                self.idf[token] = max(0, 
                    __import__('math').log((self.corpus_size - freq + 0.5) / 
                                          (freq + 0.5) + 1))
    
    def retrieve(self, query_tokens: List[str], k: int = 5) -> List[Tuple[DocumentRecord, float]]:
        """Retrieve top-k documents matching the query tokens.
        
        Args:
            query_tokens: List of tokens from the query.
            k: Number of results to return.
            
        Returns:
            List of (DocumentRecord, BM25_score) tuples, sorted by score descending.
        """
        if self.corpus_size == 0:
            return []
        
        # Compute BM25 scores for each document
        scores: Dict[str, float] = {}
        
        for doc_id, doc in self.documents.items():
            score = 0.0
            
            # Count query token occurrences in document
            token_counts: Dict[str, int] = {}
            for token in query_tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
            
            # Compute BM25 score
            for token, q_freq in token_counts.items():
                if token in self.idf:
                    df = sum(1 for d in self.documents.values() if token in d.tokens)
                    idf = self.idf.get(token, 0)
                    
                    # BM25 formula
                    tf = doc.term_freq.get(token, 0)
                    denom = self.k1 * ((1 - self.b) + self.b * doc.doc_len / self.avg_doc_len) + tf
                    score += idf * ( (self.k1 + 1) * tf / denom ) * idf
            
            scores[doc_id] = score
        
        # Sort documents by score descending
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # Return top-k as (DocumentRecord, score) tuples
        results = []
        for doc_id, score in sorted_docs[:k]:
            if doc_id in self.documents:
                results.append((self.documents[doc_id], max(0, score)))
        
        return results