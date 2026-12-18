"""Main document ingestion pipeline for the CEP project.

Handles corpus construction, PDF extraction, structure-aware chunking,
and metadata attachment as required by the university specification.
"""

import os
import glob
import json
from typing import List, Dict, Any, Optional
from pathlib import Path

from .chunk_schema import DocumentRecord, ChunkMetadata, AuthorityLevel, DocumentCategory
from .pdf_extractor import LayoutAwarePDFExtractor


class CorpusIngestionPipeline:
    """Pipeline for ingesting and processing the document corpus."""

    def __init__(self, raw_corpus_dir: str = "CEP/corpus/raw",
                 processed_dir: str = "CEP/corpus/processed"):
        self.raw_corpus_dir = Path(raw_corpus_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.raw_docs: List[Path] = []
        self.document_records: List[DocumentRecord] = []
        self.all_chunks: List[ChunkMetadata] = []

        # Statistics tracking (for README and evaluation)
        self.stats = {
            "total_documents": 0,
            "authentic_docs": 0,
            "synthetic_docs": 0,
            "total_chunks": 0,
            "tables_preserved": 0,
            "document_categories": {},
            "authority_levels": {},
        }

    def discover_documents(self, pattern: str = "*.pdf") -> List[Path]:
        """Discover all PDF documents in the raw corpus directory.

        As per CEP requirements: label synthetic documents and never misrepresent
        them as authentic publications.
        """
        self.raw_docs = sorted(list(self.raw_corpus_dir.glob(pattern)))
        return self.raw_docs

    def process_document(self, pdf_path: Path) -> DocumentRecord:
        """Process a single PDF document through the extraction pipeline."""
        extractor = LayoutAwarePDFExtractor(str(pdf_path))
        doc = extractor.extract()

        # Determine if synthetic
        is_synthetic = extractor._is_synthetic_pdf()
        doc.is_synthetic = is_synthetic

        if is_synthetic:
            doc.document_category = DocumentCategory.SYNTHETIC
            self.stats["synthetic_docs"] += 1
        else:
            self.stats["authentic_docs"] += 1

        # Track authority level
        auth_key = doc.authority_level.value
        self.stats["authority_levels"][auth_key] = self.stats["authority_levels"].get(auth_key, 0) + 1

        # Track document category
        cat_key = doc.document_category.value
        self.stats["document_categories"][cat_key] = self.stats["document_categories"].get(cat_key, 0) + 1

        self.document_records.append(doc)
        return doc

    def chunk_all_documents(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[ChunkMetadata]:
        """Chunk all processed documents using structure-aware chunking."""
        self.all_chunks = []

        for i, doc in enumerate(self.document_records):
            chunks = doc.chunk_document(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            # Attach the document's full metadata to each chunk
            for chunk in chunks:
                chunk.authority_level = doc.authority_level
                chunk.document_category = doc.document_category
                chunk.is_synthetic = doc.is_synthetic
                chunk.publication_date = doc.publication_date
                chunk.effective_date = doc.effective_date
                chunk.title = doc.title
                chunk.doc_id = doc.doc_id

            self.all_chunks.extend(chunks)

            # Track tables preserved
            if doc.tables:
                self.stats["tables_preserved"] += len(doc.tables)

        self.stats["total_documents"] = len(self.document_records)
        self.stats["total_chunks"] = len(self.all_chunks)

        return self.all_chunks

    def save_processed_chunks(self, output_dir: str = "CEP/corpus/processed") -> str:
        """Save all processed chunks to JSON for later retrieval."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save chunks as JSON
        chunks_data = [chunk.to_dict() for chunk in self.all_chunks]
        chunks_path = output_path / "chunks.json"
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, indent=2)

        # Save document records
        docs_data = [doc.to_dict() for doc in self.document_records]
        docs_path = output_path / "documents.json"
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(docs_data, f, indent=2)

        return str(output_path)

    def generate_corpus_statistics(self) -> Dict[str, Any]:
        """Generate statistics about the corpus for the interactive UI."""
        # Calculate percentage of synthetic docs
        total = self.stats["total_documents"]
        if total > 0:
            self.stats["synthetic_percentage"] = (
                (self.stats["synthetic_docs"] / total) * 100
            )
        else:
            self.stats["synthetic_percentage"] = 0.0

        # Ensure we have at least 40-60 documents per CEP requirements
        self.stats["meets_document_count"] = 40 <= total <= 60

        # Ensure at least some synthetic docs are identifiable
        self.stats["has_synthetic_labels"] = self.stats["synthetic_docs"] > 0

        return self.stats

    def run_full_pipeline(self,
                         chunk_size: int = 1000,
                         chunk_overlap: int = 200,
                         output_dir: str = "CEP/corpus/processed") -> Dict[str, Any]:

        # Step 1: Discover documents
        docs = self.discover_documents()

        # CEP requirement: 40-60 authentic documents
        # Also include synthetic hospital SOPs as example corpus source
        # Document synthetic labeling explicitly

        # Step 2: Process each document
        for pdf_path in docs:
            self.process_document(pdf_path)

        # Step 3: Chunk all documents
        chunks = self.chunk_all_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Step 4: Save processed output
        saved_path = self.save_processed_chunks(output_dir)

        # Step 5: Generate statistics
        stats = self.generate_corpus_statistics()

        return {
            "total_documents": len(self.document_records),
            "authentic_documents": self.stats["authentic_docs"],
            "synthetic_documents": self.stats["synthetic_docs"],
            "total_chunks": len(self.all_chunks),
            "synthetic_percentage": self.stats.get("synthetic_percentage", 0),
            "meets_document_count_range": stats["meets_document_count"],
            "has_synthetic_labels": stats["has_synthetic_labels"],
            "chunks_output_path": saved_path,
            "statistics": stats,
        }