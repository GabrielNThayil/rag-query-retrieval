"""
Error handling utilities and custom exceptions.
"""
import traceback
from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum

from app.utils.logging import log_error


class ErrorCode(str, Enum):
    """Standard error codes for the application."""
    
    # General errors
    INTERNAL_SERVER_ERROR = "INTERNAL_SERVER_ERROR"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    
    # Authentication errors
    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    AUTHORIZATION_FAILED = "AUTHORIZATION_FAILED"
    INVALID_TOKEN = "INVALID_TOKEN"
    TOKEN_EXPIRED = "TOKEN_EXPIRED"
    
    # Document processing errors
    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    DOCUMENT_PROCESSING_FAILED = "DOCUMENT_PROCESSING_FAILED"
    UNSUPPORTED_DOCUMENT_TYPE = "UNSUPPORTED_DOCUMENT_TYPE"
    DOCUMENT_TOO_LARGE = "DOCUMENT_TOO_LARGE"
    DOCUMENT_CORRUPTED = "DOCUMENT_CORRUPTED"
    
    # Ingestion errors
    INGESTION_FAILED = "INGESTION_FAILED"
    PDF_EXTRACTION_FAILED = "PDF_EXTRACTION_FAILED"
    DOCX_EXTRACTION_FAILED = "DOCX_EXTRACTION_FAILED"
    EMAIL_EXTRACTION_FAILED = "EMAIL_EXTRACTION_FAILED"
    OCR_FAILED = "OCR_FAILED"
    
    # Chunking errors
    CHUNKING_FAILED = "CHUNKING_FAILED"
    INVALID_CHUNK_SIZE = "INVALID_CHUNK_SIZE"
    METADATA_ENRICHMENT_FAILED = "METADATA_ENRICHMENT_FAILED"
    
    # Embedding errors
    EMBEDDING_GENERATION_FAILED = "EMBEDDING_GENERATION_FAILED"
    EMBEDDING_STORAGE_FAILED = "EMBEDDING_STORAGE_FAILED"
    VECTOR_DB_CONNECTION_FAILED = "VECTOR_DB_CONNECTION_FAILED"
    VECTOR_DB_OPERATION_FAILED = "VECTOR_DB_OPERATION_FAILED"
    
    # Retrieval errors
    RETRIEVAL_FAILED = "RETRIEVAL_FAILED"
    QUERY_PARSING_FAILED = "QUERY_PARSING_FAILED"
    SEARCH_FAILED = "SEARCH_FAILED"
    RERANKING_FAILED = "RERANKING_FAILED"
    
    # LLM errors
    LLM_REQUEST_FAILED = "LLM_REQUEST_FAILED"
    LLM_RATE_LIMIT_EXCEEDED = "LLM_RATE_LIMIT_EXCEEDED"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_INVALID_RESPONSE = "LLM_INVALID_RESPONSE"
    
    # External service errors
    EXTERNAL_SERVICE_UNAVAILABLE = "EXTERNAL_SERVICE_UNAVAILABLE"
    EXTERNAL_SERVICE_TIMEOUT = "EXTERNAL_SERVICE_TIMEOUT"
    API_RATE_LIMIT_EXCEEDED = "API_RATE_LIMIT_EXCEEDED"
    
    # Database errors
    DATABASE_CONNECTION_FAILED = "DATABASE_CONNECTION_FAILED"
    DATABASE_OPERATION_FAILED = "DATABASE_OPERATION_FAILED"
    DATABASE_CONSTRAINT_VIOLATION = "DATABASE_CONSTRAINT_VIOLATION"


class RAGSystemError(Exception):
    """Base exception class for RAG system errors."""
    
    def __init__(
        self,
        message: str,
        error_code: ErrorCode,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.cause = cause
        self.timestamp = datetime.utcnow()
        self.traceback = traceback.format_exc() if cause else None
        
        # Log the error
        log_error(self, context={
            "error_code": error_code.value,
            "details": self.details,
            "cause": str(cause) if cause else None
        })
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary representation."""
        return {
            "error_code": self.error_code.value,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp.isoformat(),
            "cause": str(self.cause) if self.cause else None
        }


class ValidationError(RAGSystemError):
    """Error for validation failures."""
    
    def __init__(self, message: str, field: str, value: Any, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            error_code=ErrorCode.VALIDATION_ERROR,
            details={
                "field": field,
                "value": str(value),
                **(details or {})
            }
        )


class DocumentProcessingError(RAGSystemError):
    """Error for document processing failures."""
    
    def __init__(self, message: str, document_path: str, error_code: ErrorCode, cause: Optional[Exception] = None):
        super().__init__(
            message=message,
            error_code=error_code,
            details={"document_path": document_path},
            cause=cause
        )


class ExternalServiceError(RAGSystemError):
    """Error for external service failures."""
    
    def __init__(self, message: str, service_name: str, error_code: ErrorCode, cause: Optional[Exception] = None):
        super().__init__(
            message=message,
            error_code=error_code,
            details={"service_name": service_name},
            cause=cause
        )


class RetryableError(RAGSystemError):
    """Error that can be retried."""
    
    def __init__(
        self,
        message: str,
        error_code: ErrorCode,
        retry_after_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ):
        super().__init__(message, error_code, details, cause)
        self.retry_after_seconds = retry_after_seconds
        self.max_retries = max_retries


def handle_error(error: Exception, context: Optional[Dict[str, Any]] = None) -> RAGSystemError:
    """Convert generic exceptions to RAGSystemError."""
    if isinstance(error, RAGSystemError):
        return error
    
    # Map common exceptions to appropriate error codes
    error_mapping = {
        ValueError: ErrorCode.VALIDATION_ERROR,
        FileNotFoundError: ErrorCode.DOCUMENT_NOT_FOUND,
        PermissionError: ErrorCode.AUTHORIZATION_FAILED,
        ConnectionError: ErrorCode.EXTERNAL_SERVICE_UNAVAILABLE,
        TimeoutError: ErrorCode.EXTERNAL_SERVICE_TIMEOUT,
    }
    
    error_code = error_mapping.get(type(error), ErrorCode.INTERNAL_SERVER_ERROR)
    
    return RAGSystemError(
        message=str(error),
        error_code=error_code,
        details=context,
        cause=error
    )


def create_error_response(error: RAGSystemError) -> Dict[str, Any]:
    """Create standardized error response."""
    return {
        "error": {
            "code": error.error_code.value,
            "message": error.message,
            "details": error.details,
            "timestamp": error.timestamp.isoformat()
        }
    }


class ErrorCollector:
    """Utility class to collect and manage multiple errors."""
    
    def __init__(self):
        self.errors: List[RAGSystemError] = []
    
    def add_error(self, error: Exception, context: Optional[Dict[str, Any]] = None):
        """Add an error to the collection."""
        if isinstance(error, RAGSystemError):
            self.errors.append(error)
        else:
            self.errors.append(handle_error(error, context))
    
    def has_errors(self) -> bool:
        """Check if there are any errors."""
        return len(self.errors) > 0
    
    def get_errors(self) -> List[RAGSystemError]:
        """Get all collected errors."""
        return self.errors.copy()
    
    def clear(self):
        """Clear all errors."""
        self.errors.clear()
    
    def raise_if_errors(self):
        """Raise the first error if any exist."""
        if self.errors:
            raise self.errors[0]


def safe_execute(func, *args, default=None, error_handler=None, **kwargs):
    """Safely execute a function with error handling."""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        if error_handler:
            return error_handler(e)
        log_error(e, context={"function": func.__name__, "args": args, "kwargs": kwargs})
        return default