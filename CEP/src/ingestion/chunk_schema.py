from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum

class AuthorityLevel(Enum):
    FEDERAL_REGISTER = "federal_register"
    FDA_SAFETY_COMMUNICATION = "fda_safety_communication"
    CLINICAL_GUIDELINE = "clinical_guideline"
    HOSPITAL_SOP = "hospital_sop"
    PHARMACOLOGICAL_TABLE = "pharmacological_table"
    RESEARCH_PAPER = "research_paper"
    INTERNAL_MEMORANDUM = "internal_memorandum"

class DocumentCategory(Enum):
    GUIDELINE = "guideline"
    SAFETY_COMM = "safety_communication"
    TABLE = "table"
    SOP = "sop"
    RESEARCH = "research"
    SYNTHETIC = "synthetic"

@dataclass
class ChunkMetadata:
    doc_id: str
    title: str
    publication_date: str
    effective_date: str
    authority_level: AuthorityLevel
    document_category: DocumentCategory
    source_url: str = ""
    section_path: str = ""
    table_index: Optional[int] = None
    row_index: Optional[int] = None
    column_index: Optional[int] = None
    is_synthetic: bool = False

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "publication_date": self.publication_date,
            "effective_date": self.effective_date,
            "authority_level": self.authority_level.value,
            "document_category": self.document_category.value,
            "source_url": self.source_url,
            "section_path": self.section_path,
            "table_index": self.table_index,
            "row_index": self.row_index,
            "column_index": self.column_index,
            "is_synthetic": self.is_synthetic,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkMetadata":
        authority_map = {e.value: e for e in AuthorityLevel}
        category_map = {e.value: e for e in DocumentCategory}
        auth = authority_map.get(d.get("authority_level", "clinical_guideline"), AuthorityLevel.CLINICAL_GUIDELINE)
        cat = category_map.get(d.get("document_category", "guideline"), DocumentCategory.GUIDELINE)
        return cls(
            doc_id=d["doc_id"],
            title=d["title"],
            publication_date=d["publication_date"],
            effective_date=d["effective_date"],
            authority_level=auth,
            document_category=cat,
            source_url=d.get("source_url", ""),
            section_path=d.get("section_path", ""),
            table_index=d.get("table_index"),
            row_index=d.get("row_index"),
            column_index=d.get("column_index"),
            is_synthetic=d.get("is_synthetic", False),
        )

@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    publication_date: str
    effective_date: str
    authority_level: AuthorityLevel
    source_url: str
    content: str = ""
    tables: List[str] = field(default_factory=list)
    is_synthetic: bool = False

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "publication_date": self.publication_date,
            "effective_date": self.effective_date,
            "authority_level": self.authority_level.value,
            "source_url": self.source_url,
            "content": self.content,
            "tables": self.tables,
            "is_synthetic": self.is_synthetic,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentRecord":
        auth_map = {e.value: e for e in AuthorityLevel}
        auth = auth_map.get(d.get("authority_level", "clinical_guideline"), AuthorityLevel.CLINICAL_GUIDELINE)
        return cls(
            doc_id=d["doc_id"],
            title=d["title"],
            publication_date=d["publication_date"],
            effective_date=d["effective_date"],
            authority_level=auth,
            source_url=d.get("source_url", ""),
            content=d.get("content", ""),
            tables=d.get("tables", []),
            is_synthetic=d.get("is_synthetic", False),
        )
