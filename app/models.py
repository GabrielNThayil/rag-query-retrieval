"""
Core data models for the RAG system.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum


class DocumentType(str, Enum):
    """Supported document types."""
    PDF = "pdf"
    DOCX = "docx"
    EMAIL = "email"


class ProcessingStatus(str, Enum):
    """Document processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DecisionType(str, Enum):
    """Answer decision classifications."""
    COVERED = "covered"
    EXCLUDED = "excluded"
    CONDITIONAL = "conditional"
    UNCLEAR = "unclear"


class RetrievalMethod(str, Enum):
    """Retrieval method types."""
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


@dataclass
class DocumentContent:
    """Represents extracted document content with metadata."""
    text: str
    metadata: Dict[str, Any]
    document_type: DocumentType
    source_path: str
    extracted_at: datetime = field(default_factory=datetime.utcnow)
    document_id: Optional[str] = None


@dataclass
class ChunkMetadata:
    """Metadata associated with a text chunk."""
    document_id: str
    page_number: int
    heading: str
    section: str
    chunk_index: int
    token_count: int
    document_type: DocumentType
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Chunk:
    """Represents a text chunk with metadata and optional embedding."""
    id: str
    text: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None
    
    def __post_init__(self):
        """Validate chunk data after initialization."""
        if not self.text.strip():
            raise ValueError("Chunk text cannot be empty")
        if self.metadata.token_count <= 0:
            raise ValueError("Token count must be positive")


@dataclass
class EmbeddedChunk:
    """Represents a chunk with its embedding vector."""
    chunk: Chunk
    embedding: List[float]
    embedding_model: str
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class RetrievalResult:
    """Result from retrieval operation."""
    chunk_id: str
    text: str
    similarity_score: float
    metadata: ChunkMetadata
    retrieval_method: RetrievalMethod
    
    def __post_init__(self):
        """Validate retrieval result."""
        if not 0.0 <= self.similarity_score <= 1.0:
            raise ValueError("Similarity score must be between 0.0 and 1.0")


@dataclass
class RankedClause:
    """Clause ranked by relevance and confidence."""
    chunk_id: str
    content: str  # Using 'content' to match existing usage
    similarity_score: float
    metadata: ChunkMetadata
    rank: int = 1
    source_document: Optional[str] = None
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    
    # Backward compatibility properties
    @property
    def text(self) -> str:
        """Backward compatibility for text attribute."""
        return self.content
    
    @property
    def relevance_score(self) -> float:
        """Backward compatibility for relevance_score attribute."""
        return self.similarity_score
    
    @property
    def confidence_score(self) -> float:
        """Backward compatibility for confidence_score attribute."""
        return self.similarity_score
    
    def __post_init__(self):
        """Validate ranked clause."""
        if not 0.0 <= self.similarity_score <= 1.0:
            raise ValueError("Similarity score must be between 0.0 and 1.0")


@dataclass
class ValidatedClause:
    """Clause that has passed validation rules."""
    ranked_clause: RankedClause
    validation_rules_passed: List[str]
    validation_score: float
    
    @property
    def chunk_id(self) -> str:
        return self.ranked_clause.chunk_id
    
    @property
    def text(self) -> str:
        return self.ranked_clause.text
    
    @property
    def metadata(self) -> ChunkMetadata:
        return self.ranked_clause.metadata


@dataclass
class QueryContext:
    """Context information for query processing."""
    query: str
    intent: Optional[str] = None
    entities: List[Dict[str, Any]] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


@dataclass
class HierarchyInfo:
    """Document hierarchy information."""
    headings: List[Dict[str, Any]] = field(default_factory=list)
    sections: List[Dict[str, Any]] = field(default_factory=list)
    page_breaks: List[int] = field(default_factory=list)
    table_of_contents: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ExtractedContent:
    """Content extracted from a document."""
    text: str
    metadata: Dict[str, Any]
    hierarchy: Optional[HierarchyInfo] = None
    images: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DocumentContext:
    """Context for document processing."""
    document_id: str
    document_type: DocumentType
    source_path: str
    processing_config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenUsageStats:
    """Token usage and cost tracking."""
    retrieval_tokens: int = 0
    llm_tokens: int = 0
    embedding_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    
    def __post_init__(self):
        """Calculate total tokens."""
        self.total_tokens = self.retrieval_tokens + self.llm_tokens + self.embedding_tokens


@dataclass
class ProcessingMetrics:
    """Metrics for processing operations."""
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    items_processed: int = 0
    errors_count: int = 0
    success_rate: float = 0.0
    
    def complete(self):
        """Mark processing as complete and calculate metrics."""
        self.end_time = datetime.utcnow()
        self.duration_seconds = (self.end_time - self.start_time).total_seconds()
        if self.items_processed > 0:
            self.success_rate = (self.items_processed - self.errors_count) / self.items_processed