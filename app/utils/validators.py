"""
Validation utilities for the RAG system.
"""
import re
import mimetypes
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse
from pathlib import Path

from app.models import DocumentType
from app.utils.errors import ValidationError


def validate_url(url: str) -> bool:
    """Validate if a string is a valid URL."""
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except Exception:
        return False


def validate_file_path(file_path: str) -> bool:
    """Validate if a file path exists and is accessible."""
    try:
        path = Path(file_path)
        return path.exists() and path.is_file()
    except Exception:
        return False


def validate_document_type(file_path_or_url: str) -> DocumentType:
    """Determine and validate document type from file path or URL."""
    # Extract file extension
    if validate_url(file_path_or_url):
        # For URLs, extract from the path
        parsed = urlparse(file_path_or_url)
        path = parsed.path
    else:
        path = file_path_or_url
    
    extension = Path(path).suffix.lower()
    
    # Map extensions to document types
    extension_mapping = {
        '.pdf': DocumentType.PDF,
        '.docx': DocumentType.DOCX,
        '.doc': DocumentType.DOCX,
        '.eml': DocumentType.EMAIL,
        '.msg': DocumentType.EMAIL,
    }
    
    if extension not in extension_mapping:
        # Try to guess from MIME type
        mime_type, _ = mimetypes.guess_type(path)
        mime_mapping = {
            'application/pdf': DocumentType.PDF,
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document': DocumentType.DOCX,
            'application/msword': DocumentType.DOCX,
            'message/rfc822': DocumentType.EMAIL,
        }
        
        if mime_type in mime_mapping:
            return mime_mapping[mime_type]
        
        raise ValidationError(
            f"Unsupported document type: {extension}",
            field="document_type",
            value=extension
        )
    
    return extension_mapping[extension]


def validate_question(question: str) -> str:
    """Validate and clean a question string."""
    if not question or not question.strip():
        raise ValidationError(
            "Question cannot be empty",
            field="question",
            value=question
        )
    
    cleaned = question.strip()
    
    # Check minimum length
    if len(cleaned) < 5:
        raise ValidationError(
            "Question must be at least 5 characters long",
            field="question",
            value=cleaned
        )
    
    # Check maximum length
    if len(cleaned) > 1000:
        raise ValidationError(
            "Question must be less than 1000 characters",
            field="question",
            value=cleaned
        )
    
    return cleaned


def validate_token_count(token_count: int) -> int:
    """Validate token count value."""
    if token_count < 0:
        raise ValidationError(
            "Token count cannot be negative",
            field="token_count",
            value=token_count
        )
    
    if token_count > 100000:  # Reasonable upper limit
        raise ValidationError(
            "Token count seems unreasonably high",
            field="token_count",
            value=token_count
        )
    
    return token_count


def validate_similarity_score(score: float) -> float:
    """Validate similarity score is between 0 and 1."""
    if not 0.0 <= score <= 1.0:
        raise ValidationError(
            "Similarity score must be between 0.0 and 1.0",
            field="similarity_score",
            value=score
        )
    
    return score


def validate_page_number(page_number: int) -> int:
    """Validate page number is positive."""
    if page_number < 1:
        raise ValidationError(
            "Page number must be positive",
            field="page_number",
            value=page_number
        )
    
    return page_number


def validate_chunk_text(text: str) -> str:
    """Validate chunk text content."""
    if not text or not text.strip():
        raise ValidationError(
            "Chunk text cannot be empty",
            field="text",
            value=text
        )
    
    cleaned = text.strip()
    
    # Check for reasonable length limits
    if len(cleaned) > 10000:  # 10k characters should be enough for a chunk
        raise ValidationError(
            "Chunk text is too long",
            field="text",
            value=f"Length: {len(cleaned)}"
        )
    
    return cleaned


def validate_embedding_vector(embedding: List[float], expected_dimension: int = 3072) -> List[float]:
    """Validate embedding vector dimensions and values."""
    if not embedding:
        raise ValidationError(
            "Embedding vector cannot be empty",
            field="embedding",
            value=embedding
        )
    
    if len(embedding) != expected_dimension:
        raise ValidationError(
            f"Embedding dimension mismatch. Expected {expected_dimension}, got {len(embedding)}",
            field="embedding",
            value=f"Dimension: {len(embedding)}"
        )
    
    # Check for valid float values
    for i, value in enumerate(embedding):
        if not isinstance(value, (int, float)):
            raise ValidationError(
                f"Embedding value at index {i} is not a number",
                field="embedding",
                value=f"Value: {value}, Type: {type(value)}"
            )
        
        # Check for reasonable range (embeddings are usually normalized)
        if abs(value) > 10.0:
            raise ValidationError(
                f"Embedding value at index {i} seems unreasonable",
                field="embedding",
                value=f"Value: {value}"
            )
    
    return embedding


def validate_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Validate metadata dictionary."""
    if not isinstance(metadata, dict):
        raise ValidationError(
            "Metadata must be a dictionary",
            field="metadata",
            value=type(metadata).__name__
        )
    
    # Check for required fields in chunk metadata
    required_fields = ["document_id", "page_number", "heading", "section", "chunk_index"]
    
    for field in required_fields:
        if field not in metadata:
            raise ValidationError(
                f"Missing required metadata field: {field}",
                field="metadata",
                value=f"Missing: {field}"
            )
    
    return metadata


def validate_bearer_token(authorization_header: str) -> str:
    """Validate and extract bearer token from authorization header."""
    if not authorization_header:
        raise ValidationError(
            "Authorization header is required",
            field="authorization",
            value=authorization_header
        )
    
    if not authorization_header.startswith("Bearer "):
        raise ValidationError(
            "Authorization header must start with 'Bearer '",
            field="authorization",
            value=authorization_header
        )
    
    token = authorization_header[7:]  # Remove "Bearer " prefix
    
    if not token:
        raise ValidationError(
            "Bearer token cannot be empty",
            field="token",
            value=token
        )
    
    # Basic token format validation (hex string)
    if not re.match(r'^[a-fA-F0-9]{64}$', token):
        raise ValidationError(
            "Invalid token format",
            field="token",
            value="Invalid format"
        )
    
    return token


def validate_request_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the main request payload structure."""
    if not isinstance(payload, dict):
        raise ValidationError(
            "Request payload must be a JSON object",
            field="payload",
            value=type(payload).__name__
        )
    
    # Check required fields
    if "documents" not in payload:
        raise ValidationError(
            "Missing required field: documents",
            field="documents",
            value="Missing"
        )
    
    if "questions" not in payload:
        raise ValidationError(
            "Missing required field: questions",
            field="questions",
            value="Missing"
        )
    
    # Validate documents field
    documents = payload["documents"]
    if isinstance(documents, str):
        # Single document as string
        if not validate_url(documents) and not validate_file_path(documents):
            raise ValidationError(
                "Invalid document URL or file path",
                field="documents",
                value=documents
            )
    elif isinstance(documents, list):
        # Multiple documents as list
        if not documents:
            raise ValidationError(
                "Documents list cannot be empty",
                field="documents",
                value=documents
            )
        
        for i, doc in enumerate(documents):
            if not isinstance(doc, str):
                raise ValidationError(
                    f"Document at index {i} must be a string",
                    field="documents",
                    value=f"Index {i}: {type(doc).__name__}"
                )
            
            if not validate_url(doc) and not validate_file_path(doc):
                raise ValidationError(
                    f"Invalid document URL or file path at index {i}",
                    field="documents",
                    value=doc
                )
    else:
        raise ValidationError(
            "Documents must be a string or list of strings",
            field="documents",
            value=type(documents).__name__
        )
    
    # Validate questions field
    questions = payload["questions"]
    if not isinstance(questions, list):
        raise ValidationError(
            "Questions must be a list",
            field="questions",
            value=type(questions).__name__
        )
    
    if not questions:
        raise ValidationError(
            "Questions list cannot be empty",
            field="questions",
            value=questions
        )
    
    if len(questions) > 50:  # Reasonable limit
        raise ValidationError(
            "Too many questions. Maximum 50 allowed",
            field="questions",
            value=f"Count: {len(questions)}"
        )
    
    for i, question in enumerate(questions):
        if not isinstance(question, str):
            raise ValidationError(
                f"Question at index {i} must be a string",
                field="questions",
                value=f"Index {i}: {type(question).__name__}"
            )
        
        validate_question(question)
    
    return payload