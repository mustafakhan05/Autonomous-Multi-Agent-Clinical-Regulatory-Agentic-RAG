"""Layout-aware PDF text extraction preserving tables, multi-column text, and structure."""

from dataclasses import dataclass
import re
import os
import hashlib
from typing import List, Optional, Dict, Any
import pdfplumber

from ingestion.chunk_schema import DocumentRecord, ChunkMetadata, AuthorityLevel, DocumentCategory


@dataclass
class ExtractedTable:
    """Preserved table structure from a PDF page."""
    table_id: str
    rows: int
    cols: int
    headers: List[str]
    data: List[List[str]]
    page_number: int


class LayoutAwarePDFExtractor:
    """Extract text and tables from PDFs preserving layout structure."""

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.pages_text: List[str] = []
        self.tables: List[ExtractedTable] = []
        self.page_to_table_map: Dict[int, List[int]] = {}

    def extract(self) -> DocumentRecord:
        """Extract full document content with tables and metadata."""
        document = pdfplumber.open(self.pdf_path)

        full_text_parts = []
        all_tables = []

        for page_num, page in enumerate(document.pages, start=1):
            # Extract text preserving order (multi-column support)
            text = page.extract_text(x_tolerance=1.0, y_tolerance=1.0)
            if text:
                full_text_parts.append(f"--- Page {page_num} ---\n{text}")

            # Extract tables
            try:
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables):
                    if table and len(table) > 1:
                        headers = [str(h).strip() if h else "" for h in table[0]]
                        data = [[str(cell).strip() if cell else "" for cell in row] for row in table[1:]]

                        table_obj = ExtractedTable(
                            table_id=f"table_{page_num}_{table_idx}",
                            rows=len(data),
                            cols=len(headers),
                            headers=headers,
                            data=data,
                            page_number=page_num,
                        )
                        all_tables.append(table_obj)
                        self.page_to_table_map[page_num] = self.page_to_table_map.get(page_num, []) + [len(all_tables) - 1]
            except Exception:
                pass

        document.close()

        # Combine all text
        full_text = "\n\n".join(full_text_parts)

        # Build document record
        doc_id = self._generate_doc_id()
        title = self._extract_title(full_text)
        publication_date = self._extract_publication_date(full_text)
        effective_date = self._extract_effective_date(full_text)
        authority_level = self._extract_authority_level(full_text)
        document_category = self._classify_document(full_text, all_tables)

        doc = DocumentRecord(
            doc_id=doc_id,
            title=title,
            publication_date=publication_date,
            effective_date=effective_date,
            authority_level=authority_level,
            source_url=self.pdf_path,
            content=full_text,
            tables=[t.data for t in all_tables],
            is_synthetic=self._is_synthetic_pdf(),
        )

        return doc

    def _generate_doc_id(self) -> str:
        """Generate unique document ID from the file path."""
        basename = os.path.basename(self.pdf_path)
        doc_id = hashlib.sha256(basename.encode()).hexdigest()[:12]
        return f"DOC_{doc_id}"

    def _extract_title(self, full_text: str) -> str:
        """Extract title from the first line of text or filename."""
        if full_text.strip():
            first_line = full_text.strip().split("\n")[0]
            if len(first_line) > 3 and len(first_line) < 200:
                return first_line
        return os.path.basename(self.pdf_path).replace(".pdf", "").replace(".PDF", "")

    def _extract_publication_date(self, text: str) -> str:
        """Extract publication date from document text."""
        patterns = [
            r"(\d{4}\s*(?:January|February|March|April|May|June|July|August|September|October|November|December))",
            r"(\d{4}-\d{2}-\d{2})",
            r"(Published\s+on\s+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4})",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return "2024-01-01"

    def _extract_effective_date(self, text: str) -> str:
        """Extract effective date from document text."""
        patterns = [
            r"(\d{4}-\d{2}-\d{2})\s*(?:effective|from)",
            r"(Effective\s+date:\s*\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4})",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return "2024-01-01"

    def _extract_authority_level(self, text: str) -> AuthorityLevel:
        """Extract authority level from document text."""
        lower = text.lower()
        if "federal register" in lower:
            return AuthorityLevel.FEDERAL_REGISTER
        if "fda" in lower and "safety communication" in lower:
            return AuthorityLevel.FDA_SAFETY_COMMUNICATION
        if "clinical guideline" in lower:
            return AuthorityLevel.CLINICAL_GUIDELINE
        if "hospital sops" in lower or "hospital standard operating procedure" in lower:
            return AuthorityLevel.HOSPITAL_SOP
        if "pharmacological table" in lower or "pharmacokinetic" in lower:
            return AuthorityLevel.PHARMACOLOGICAL_TABLE
        return AuthorityLevel.CLINICAL_GUIDELINE

    def _classify_document(self, text: str, tables: List[ExtractedTable]) -> DocumentCategory:
        """Classify document category."""
        lower = text.lower()
        if "synthetic" in lower or "hospital sop" in lower:
            return DocumentCategory.SYNTHETIC
        if tables and len(tables) > 0:
            return DocumentCategory.TABLE
        if "clinical guideline" in lower or "treatment protocol" in lower:
            return DocumentCategory.GUIDELINE
        if "safety communication" in lower:
            return DocumentCategory.SAFETY_COMM
        return DocumentCategory.GUIDELINE

    def _is_synthetic_pdf(self) -> bool:
        """Check if this PDF is a synthetic SOP (as identified in the CEP corpus)."""
        lower = self.pdf_path.lower()
        return "synthetic" in lower or "hospital_sop" in lower or "sop_synthetic" in lower

    def chunk_document(self, doc: DocumentRecord, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[ChunkMetadata]:
        """Structure-aware chunking that preserves section headings and table references."""
        import re

        chunks = []
        content = doc.content

        # Identify section headings
        sections = self._identify_sections(content)

        if sections:
            for section_name, section_text, section_start, section_end in sections:
                section_chunks = self._chunk_text(
                    section_text, chunk_size, chunk_overlap,
                    doc.doc_id, section_name
                )
                chunks.extend(section_chunks)
        else:
            text_chunks = self._chunk_text(
                content, chunk_size, chunk_overlap,
                doc.doc_id, "full_document"
            )
            chunks.extend(text_chunks)

        return chunks

    def _identify_sections(self, content: str) -> List[tuple]:
        """Identify section headings in the document text."""
        sections = []

        # Pattern 1: Markdown headings
        markdown_headings = re.finditer(r'^(###|\##)\s+(.+)$', content, re.MULTILINE)
        for match in markdown_headings:
            level = len(match.group(1))
            heading = match.group(2).strip()
            start = match.start()
            sections.append((heading, content[start:start + 3000], start, start + 3000))

        # Pattern 2: All-caps header lines
        caps_lines = re.finditer(r'^([A-Z][A-Z\s]{10,}$)', content, re.MULTILINE)
        for match in caps_lines:
            line = match.group(1).strip()
            if len(line) > 10 and len(line) < 100:
                start = match.start()
                sections.append((line, content[start:start + 3000], start, start + 3000))

        # Pattern 3: "Section X:" or "Chapter X:"
        section_patterns = re.finditer(r'(?:Section|Chapter)\s+\d+[:\s]+(.+?)$', content, re.MULTILINE)
        for match in section_patterns:
            line = match.group(1).strip()
            if len(line) > 3 and len(line) < 200:
                start = match.start()
                sections.append((line, content[start:start + 3000], start, start + 3000))

        if not sections:
            return []

        # Sort by start position and deduplicate
        sections.sort(key=lambda x: x[2])

        filtered = []
        last_end = -1
        for heading, text, start, end in sections:
            if start > last_end:
                filtered.append((heading, text, start, end))
                last_end = end

        return filtered

    def _chunk_text(self, text: str, chunk_size: int, chunk_overlap: int,
                    doc_id: str, section_name: str) -> List[ChunkMetadata]:
        """Split text into overlapping chunks."""
        text = re.sub(r'\s+', ' ', text).strip()

        chunks = []
        if len(text) <= chunk_size:
            metadata = ChunkMetadata(
                doc_id=doc_id,
                title=doc.title,
                publication_date=doc.publication_date,
                effective_date=doc.effective_date,
                authority_level=doc.authority_level,
                document_category=doc.document_category,
                section_path=section_name,
            )
            chunks.append(metadata)
        else:
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunk_text = text[start:end]

                metadata = ChunkMetadata(
                    doc_id=doc_id,
                    title=doc.title,
                    publication_date=doc.publication_date,
                    effective_date=doc.effective_date,
                    authority_level=doc.authority_level,
                    document_category=doc.document_category,
                    section_path=section_name,
                )
                chunks.append(metadata)

                start = end - chunk_overlap
                if start <= 0 or start >= end:
                    start = end

        return chunks