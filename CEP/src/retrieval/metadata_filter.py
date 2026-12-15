"""Metadata filter for structured document filtering.

As required by the CEP: The metadata filter allows structured filtering of
retrieved results based on document metadata such as effective date, document
type, authority level, and document category. This enables temporal filtering,
authority-based filtering, and category-specific retrieval essential for
clinical and regulatory compliance queries.
"""

from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MetadataRange:
    """A range for metadata filtering."""
    min_value: Optional[Any] = None
    max_value: Optional[Any] = None
    inclusive_min: bool = True
    inclusive_max: bool = True


@dataclass
class MetadataFilterResult:
    """Result of metadata filtering."""
    passed: bool
    reason: str


class MetadataFilter:
    """Metadata filter for structured document filtering."""
    
    def __init__(self):
        self.metadata_schemas: Dict[str, Any] = {}
    
    def set_document_metadata(self, doc_id: str, metadata: Dict[str, Any]) -> None:
        """Set metadata for a document.
        
        Args:
            doc_id: The document identifier.
            metadata: Dict of metadata key-value pairs (e.g., effective_date, 
                      authority_level, document_category).
        """
        if not hasattr(self, 'document_metadata'):
            self.document_metadata = {}
        self.document_metadata[doc_id] = metadata
    
    def filter(self, documents: List[Any], 
               filters: Dict[str, Any]) -> List[Any]:
        """Filter documents based on metadata criteria.
        
        Supported filter keys:
        - effective_date: Filter by document effective date (MetadataRange)
        - authority_level: Filter by authority level (list of acceptable levels)
        - document_category: Filter by document category (list of acceptable categories)
        - Any other metadata key: Exact match filtering
        
        Args:
            documents: List of document objects/records to filter.
            filters: Dict of filter key-value pairs or MetadataRange objects.
            
        Returns:
            List of documents that pass all filter criteria.
        """
        if not hasattr(self, 'document_metadata'):
            return documents
        
        passed_documents = []
        
        for doc in documents:
            doc_id = getattr(doc, 'doc_id', None)
            if doc_id is None or doc_id not in self.document_metadata:
                # If no metadata for this doc, apply loose filtering
                # (pass if no conflicting filters)
                meets_all = True
                for key, filter_val in filters.items():
                    if key not in self.document_metadata.get(doc_id, {}):
                        # Check if it's a range filter
                        if isinstance(filter_val, MetadataRange):
                            continue  # Range not applicable, pass
                        else:
                            meets_all = False
                            break
                if meets_all:
                    passed_documents.append(doc)
                continue
            
            doc_metadata = self.document_metadata[doc_id]
            meets_all = True
            
            for key, filter_val in filters.items():
                if key not in doc_metadata:
                    meets_all = False
                    break
                
                doc_val = doc_metadata[key]
                
                if isinstance(filter_val, MetadataRange):
                    # Range filter
                    if filter_val.inclusive_min and doc_val < filter_val.min_value:
                        meets_all = False
                        break
                    if filter_val.inclusive_max and doc_val > filter_val.max_value:
                        meets_all = False
                        break
                    if not filter_val.inclusive_min and doc_val <= filter_val.min_value:
                        meets_all = False
                        break
                    if not filter_val.inclusive_max and doc_val >= filter_val.max_value:
                        meets_all = False
                        break
                
                elif isinstance(filter_val, list):
                    # List filter (acceptable values)
                    if doc_val not in filter_val:
                        meets_all = False
                        break
                
                else:
                    # Exact match filter
                    if doc_val != filter_val:
                        meets_all = False
                        break
            
            if meets_all:
                passed_documents.append(doc)
        
        return passed_documents