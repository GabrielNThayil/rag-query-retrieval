from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any, Union

class SupportingClause(BaseModel):
    """A clause supporting the answer, with metadata and similarity score."""
    clause_id: str
    page: int
    heading: str
    excerpt: str
    similarity: float
    
    @validator("similarity")
    def validate_similarity(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("Similarity must be between 0.0 and 1.0")
        return v
    
    @validator("page")
    def validate_page(cls, v):
        if v < 1:
            raise ValueError("Page number must be positive")
        return v

class TokenUsage(BaseModel):
    """Token and cost statistics for the answer."""
    retrieval_tokens: Optional[int] = None
    llm_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    
    @validator("retrieval_tokens", "llm_tokens")
    def validate_token_counts(cls, v):
        if v is not None and v < 0:
            raise ValueError("Token counts cannot be negative")
        return v
    
    @validator("cost_usd")
    def validate_cost(cls, v):
        if v is not None and v < 0:
            raise ValueError("Cost cannot be negative")
        return v

class Answer(BaseModel):
    """A structured answer to a user question, with rationale and supporting clauses."""
    question: str
    answer: str
    decision: str = Field(..., description="covered | excluded | conditional | unclear")
    conditions: List[str] = Field(default_factory=list)
    supporting_clauses: List[SupportingClause] = Field(default_factory=list)
    token_usage: Optional[TokenUsage] = None
    
    @validator("decision")
    def validate_decision(cls, v):
        valid_decisions = ["covered", "excluded", "conditional", "unclear"]
        if v not in valid_decisions:
            raise ValueError(f"Decision must be one of {valid_decisions}")
        return v
    
    @validator("question", "answer")
    def validate_non_empty_strings(cls, v):
        if not v or not v.strip():
            raise ValueError("Question and answer cannot be empty")
        return v.strip()

class RunRequest(BaseModel):
    """Request payload for /hackrx/run: documents and questions."""
    documents: Union[str, List[str]] = Field(..., description="Single document URL/path or list of URLs/paths")
    questions: List[str] = Field(..., description="List of questions to answer")
    
    @validator("documents")
    def validate_documents(cls, v):
        if isinstance(v, str):
            if not v.strip():
                raise ValueError("Document URL/path cannot be empty")
            return v.strip()
        elif isinstance(v, list):
            if not v:
                raise ValueError("Documents list cannot be empty")
            validated = []
            for doc in v:
                if not isinstance(doc, str) or not doc.strip():
                    raise ValueError("All documents must be non-empty strings")
                validated.append(doc.strip())
            return validated
        else:
            raise ValueError("Documents must be a string or list of strings")
    
    @validator("questions")
    def validate_questions(cls, v):
        if not v:
            raise ValueError("Questions list cannot be empty")
        if len(v) > 50:
            raise ValueError("Maximum 50 questions allowed")
        
        validated = []
        for question in v:
            if not isinstance(question, str) or not question.strip():
                raise ValueError("All questions must be non-empty strings")
            if len(question.strip()) < 5:
                raise ValueError("Questions must be at least 5 characters long")
            if len(question.strip()) > 1000:
                raise ValueError("Questions must be less than 1000 characters")
            validated.append(question.strip())
        return validated

class RunResponse(BaseModel):
    """Response payload for /hackrx/run: list of answers."""
    answers: List[str] = Field(..., description="List of answer strings matching the hackathon format")
    
    @validator("answers")
    def validate_answers(cls, v):
        if not isinstance(v, list):
            raise ValueError("Answers must be a list")
        return v

# Alternative detailed response model for internal use
class DetailedRunResponse(BaseModel):
    """Detailed response with full Answer objects for internal processing."""
    answers: List[Answer] = Field(..., description="List of detailed answer objects")

class ErrorResponse(BaseModel):
    """Error response format."""
    error: Dict[str, Any] = Field(..., description="Error details")
    
class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Response timestamp")
    version: str = Field(..., description="Service version")
    dependencies: Dict[str, str] = Field(default_factory=dict, description="Dependency status")

class DocumentUploadResponse(BaseModel):
    """Response for document upload."""
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    document_type: str = Field(..., description="Detected document type")
    chunks_created: int = Field(..., description="Number of chunks created")
    embeddings_generated: int = Field(..., description="Number of embeddings generated")
    processing_time: float = Field(..., description="Processing time in seconds")
    status: str = Field(..., description="Processing status") 