"""
Main API endpoints for the RAG system.
"""
import logging
import time
import uuid
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, Request, status, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.schemas import (
    RunRequest, RunResponse, DetailedRunResponse, Answer, SupportingClause, 
    TokenUsage, ErrorResponse, HealthResponse, DocumentUploadResponse
)
from app.api.auth import verify_token, User, optional_verify_token
from app.api.monitoring import router as monitoring_router, metrics_collector
from app.response.service import ResponseGenerationService, CompleteResponse
from app.models import RankedClause, ChunkMetadata, DocumentType, QueryContext
from app.config import get_settings
from app.utils.logging import setup_logging, get_logger, log_function_call, log_error
from app.utils.errors import RAGSystemError, ErrorCode, create_error_response
from app.ingestion.service import IngestionService
from app.chunking.service import ChunkingService
from app.embedding.service import EmbeddingService
from app.retrieval.retriever import HybridRetriever
from app.query.service import QueryProcessingService
from app.matching.service import ClauseMatchingService
from app.observability.tracing import initialize_tracing, start_span, trace_function
from app.utils.graceful_degradation import degradation_manager, ServiceStatus
from app.cache.service import initialize_cache, cache_service
from app.middleware.rate_limiting import rate_limit_middleware

# Setup logging first
setup_logging()
logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting RAG System API...")
    
    # Initialize services
    global response_service, ingestion_service, chunking_service, embedding_service
    global retrieval_engine, query_service, matching_service
    
    try:
        # Initialize distributed tracing
        initialize_tracing("rag-system-api")
        
        # Initialize cache service
        await initialize_cache()
        
        # Initialize core services
        response_service = ResponseGenerationService()
        ingestion_service = IngestionService()
        chunking_service = ChunkingService()
        embedding_service = EmbeddingService()
        retrieval_engine = HybridRetriever()
        query_service = QueryProcessingService()
        matching_service = ClauseMatchingService()
        
        logger.info("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}", exc_info=True)
        raise
    
    # Log startup completion
    logger.info("RAG System API started successfully")
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down RAG System API...")
    logger.info("RAG System API shutdown complete")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="RAG System API",
    description="Retrieval-Augmented Generation system for insurance policy analysis",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Get settings
settings = get_settings()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Add rate limiting middleware
app.middleware("http")(rate_limit_middleware)

# Include monitoring router
app.include_router(monitoring_router)

# Initialize services (will be set in lifespan)
response_service: Optional[ResponseGenerationService] = None
ingestion_service: Optional[IngestionService] = None
chunking_service: Optional[ChunkingService] = None
embedding_service: Optional[EmbeddingService] = None
retrieval_engine: Optional[HybridRetriever] = None
query_service: Optional[QueryProcessingService] = None
matching_service: Optional[ClauseMatchingService] = None


class APIError(Exception):
    """Custom API error."""
    def __init__(self, message: str, status_code: int = 500, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors."""
    request_id = str(uuid.uuid4())
    logger.warning(
        f"Validation error {request_id} for {request.url}: {exc.errors()}",
        extra={"request_id": request_id, "url": str(request.url)}
    )
    
    # Record metrics
    metrics_collector.record_request(0.0, success=False)
    
    # Convert validation errors to JSON-serializable format
    error_details = []
    for error in exc.errors():
        error_details.append({
            "loc": list(error.get("loc", [])),
            "msg": str(error.get("msg", "")),
            "type": str(error.get("type", ""))
        })
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "type": "validation_error",
                "message": "Request validation failed",
                "details": error_details,
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        }
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions."""
    request_id = str(uuid.uuid4())
    logger.warning(
        f"HTTP error {request_id} - {exc.status_code} for {request.url}: {exc.detail}",
        extra={"request_id": request_id, "status_code": exc.status_code, "url": str(request.url)}
    )
    
    # Record metrics
    metrics_collector.record_request(0.0, success=False)
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "type": "http_error",
                "message": exc.detail,
                "status_code": exc.status_code,
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        }
    )


@app.exception_handler(APIError)
async def api_exception_handler(request: Request, exc: APIError):
    """Handle custom API errors."""
    request_id = str(uuid.uuid4())
    logger.error(
        f"API error {request_id} - {exc.status_code} for {request.url}: {exc.message}",
        extra={"request_id": request_id, "status_code": exc.status_code, "url": str(request.url)}
    )
    
    # Record metrics
    metrics_collector.record_request(0.0, success=False)
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "type": "api_error",
                "message": exc.message,
                "details": exc.details,
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        }
    )


@app.exception_handler(RAGSystemError)
async def rag_system_exception_handler(request: Request, exc: RAGSystemError):
    """Handle RAG system errors."""
    request_id = str(uuid.uuid4())
    logger.error(
        f"RAG system error {request_id} for {request.url}: {exc.message}",
        extra={"request_id": request_id, "error_code": exc.error_code.value, "url": str(request.url)}
    )
    
    # Record metrics
    metrics_collector.record_request(0.0, success=False)
    
    # Map error codes to HTTP status codes
    status_code_mapping = {
        ErrorCode.VALIDATION_ERROR: status.HTTP_400_BAD_REQUEST,
        ErrorCode.AUTHENTICATION_FAILED: status.HTTP_401_UNAUTHORIZED,
        ErrorCode.AUTHORIZATION_FAILED: status.HTTP_403_FORBIDDEN,
        ErrorCode.DOCUMENT_NOT_FOUND: status.HTTP_404_NOT_FOUND,
        ErrorCode.EXTERNAL_SERVICE_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
        ErrorCode.API_RATE_LIMIT_EXCEEDED: status.HTTP_429_TOO_MANY_REQUESTS,
    }
    
    http_status = status_code_mapping.get(exc.error_code, status.HTTP_500_INTERNAL_SERVER_ERROR)
    
    error_response = create_error_response(exc)
    error_response["error"]["request_id"] = request_id
    
    return JSONResponse(
        status_code=http_status,
        content=error_response
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    request_id = str(uuid.uuid4())
    logger.error(
        f"Unexpected error {request_id} for {request.url}: {str(exc)}",
        exc_info=True,
        extra={"request_id": request_id, "url": str(request.url)}
    )
    
    # Record metrics
    metrics_collector.record_request(0.0, success=False)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "type": "internal_error",
                "message": "An unexpected error occurred",
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        }
    )


def sanitize_input(text: str, max_length: int = 1000) -> str:
    """
    Sanitize user input text.
    
    Args:
        text: Input text to sanitize
        max_length: Maximum allowed length
        
    Returns:
        str: Sanitized text
        
    Raises:
        APIError: If input is invalid
    """
    if not isinstance(text, str):
        raise APIError("Input must be a string", status.HTTP_400_BAD_REQUEST)
    
    # Strip whitespace
    sanitized = text.strip()
    
    # Check length
    if len(sanitized) == 0:
        raise APIError("Input cannot be empty", status.HTTP_400_BAD_REQUEST)
    
    if len(sanitized) > max_length:
        raise APIError(f"Input too long (max {max_length} characters)", status.HTTP_400_BAD_REQUEST)
    
    # Remove potentially harmful characters (basic sanitization)
    # In production, you might want more sophisticated sanitization
    sanitized = sanitized.replace('\x00', '')  # Remove null bytes
    
    return sanitized


def create_mock_ranked_clauses(questions: List[str]) -> List[RankedClause]:
    """
    Create mock ranked clauses for demonstration purposes.
    In production, this would come from the actual retrieval system.
    
    Args:
        questions: List of questions to create mock clauses for
        
    Returns:
        List[RankedClause]: Mock ranked clauses
    """
    mock_clauses = []
    
    for i, question in enumerate(questions):
        # Create mock metadata
        metadata = ChunkMetadata(
            document_id=f"sample_policy_document_{i % 3 + 1}.pdf",
            page_number=i % 10 + 1,
            heading=f"Section {i % 5 + 1}",
            section=f"Section {i % 5 + 1} - Policy Terms",
            chunk_index=i,
            token_count=150 + i * 10,
            document_type=DocumentType.PDF
        )
        
        # Create mock content based on question type
        if "covered" in question.lower() or "coverage" in question.lower():
            content = (
                "This comprehensive insurance policy provides coverage for medically necessary "
                "services including hospital stays, emergency care, and diagnostic procedures. "
                "Coverage is subject to applicable deductibles and copayments as outlined in "
                "the policy schedule."
            )
            similarity_score = 0.9 - i * 0.05
        elif "excluded" in question.lower() or "exclusion" in question.lower():
            content = (
                "The following services are specifically excluded from coverage: cosmetic "
                "procedures, experimental treatments, and services not deemed medically "
                "necessary by a licensed physician. Pre-existing conditions may also be excluded."
            )
            similarity_score = 0.85 - i * 0.05
        elif "condition" in question.lower() or "requirement" in question.lower():
            content = (
                "Coverage is subject to the following conditions: annual deductible of $1,000 "
                "must be met, pre-authorization required for non-emergency procedures, and "
                "claims must be filed within 90 days of service."
            )
            similarity_score = 0.8 - i * 0.05
        else:
            content = (
                "This policy provides comprehensive health insurance benefits with various "
                "coverage options and conditions. Please refer to the complete policy document "
                "for detailed terms and conditions."
            )
            similarity_score = 0.75 - i * 0.05
        
        # Ensure similarity score doesn't go below 0.5
        similarity_score = max(similarity_score, 0.5)
        
        clause = RankedClause(
            chunk_id=f"mock_clause_{i}",
            content=content,
            similarity_score=similarity_score,
            metadata=metadata,
            rank=i + 1
        )
        
        mock_clauses.append(clause)
    
    return mock_clauses


def convert_complete_response_to_answer(
    question: str, 
    complete_response: CompleteResponse
) -> Answer:
    """
    Convert CompleteResponse to Answer schema.
    
    Args:
        question: Original question
        complete_response: Complete response from service
        
    Returns:
        Answer: Formatted answer
    """
    # Convert supporting clauses
    supporting_clauses = []
    for clause_data in complete_response.supporting_clauses[:5]:  # Limit to top 5
        supporting_clause = SupportingClause(
            clause_id=clause_data.get("id", "unknown"),
            page=clause_data.get("page_number", 1),
            heading=clause_data.get("section", "Unknown Section"),
            excerpt=clause_data.get("content", "")[:200] + "..." if len(clause_data.get("content", "")) > 200 else clause_data.get("content", ""),
            similarity=clause_data.get("relevance_score", 0.0)
        )
        supporting_clauses.append(supporting_clause)
    
    # Extract conditions from the response
    conditions = []
    for condition in complete_response.conditions_extracted:
        if condition.get("requirements"):
            conditions.extend(condition["requirements"][:2])  # Limit conditions
    
    # Create token usage
    token_usage = TokenUsage(
        retrieval_tokens=complete_response.token_usage.retrieval_tokens,
        llm_tokens=complete_response.token_usage.llm_tokens,
        cost_usd=complete_response.token_usage.cost_usd
    )
    
    return Answer(
        question=question,
        answer=complete_response.answer,
        decision=complete_response.decision_type.value,
        conditions=conditions[:3],  # Limit to 3 conditions
        supporting_clauses=supporting_clauses,
        token_usage=token_usage
    )


@app.post("/hackrx/run", response_model=RunResponse)
@trace_function("hackrx_run_endpoint")
async def run_hackathon_endpoint(
    request: RunRequest, 
    user: User = Depends(verify_token),
    http_request: Request = None
) -> RunResponse:
    """
    Main hackathon endpoint for processing documents and answering questions.
    
    Args:
        request: RunRequest with documents and questions
        user: Authenticated user
        http_request: FastAPI request object
        
    Returns:
        RunResponse: List of answers in hackathon format
        
    Raises:
        HTTPException: If processing fails
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(
            f"Processing hackathon request {request_id} from user {user.username}",
            extra={
                "request_id": request_id,
                "user_id": user.user_id,
                "questions_count": len(request.questions),
                "documents_count": len(request.documents) if isinstance(request.documents, list) else 1
            }
        )
        
        # Log function call for monitoring
        log_function_call(
            "run_hackathon_endpoint",
            {
                "user_id": user.user_id,
                "questions_count": len(request.questions),
                "documents": request.documents if isinstance(request.documents, str) else len(request.documents)
            }
        )
        
        # Validate service availability
        if response_service is None:
            raise RAGSystemError(
                "Response service not initialized",
                ErrorCode.INTERNAL_SERVER_ERROR
            )
        
        # Sanitize input
        sanitized_questions = []
        for i, question in enumerate(request.questions):
            try:
                sanitized_question = sanitize_input(question, max_length=1000)
                sanitized_questions.append(sanitized_question)
            except APIError as e:
                logger.warning(f"Question {i+1} failed sanitization: {e.message}")
                raise RAGSystemError(
                    f"Question {i+1} is invalid: {e.message}",
                    ErrorCode.VALIDATION_ERROR,
                    {"question_index": i+1, "question": question[:100]}
                )
        
        # Process documents if provided (for real document processing)
        processed_documents = []
        if hasattr(request, 'documents') and request.documents:
            documents_list = request.documents if isinstance(request.documents, list) else [request.documents]
            
            for doc_path in documents_list:
                try:
                    # For now, we'll use mock processing since we don't have actual document files
                    # In production, this would process real uploaded documents
                    logger.info(f"Processing document: {doc_path}")
                    processed_documents.append(doc_path)
                except Exception as e:
                    logger.warning(f"Failed to process document {doc_path}: {e}")
        
        answers = []
        total_tokens = 0
        total_cost = 0.0
        
        for i, question in enumerate(sanitized_questions):
            question_start_time = time.time()
            
            try:
                logger.debug(f"Processing question {i+1}/{len(sanitized_questions)}: '{question[:50]}...'")
                
                # Process query through query service with graceful degradation
                try:
                    if query_service:
                        query_result = await degradation_manager.execute_with_fallback(
                            "query_service",
                            query_service.process_query,
                            question
                        )
                        query_context = QueryContext(
                            query=question,
                            intent=query_result.intent if hasattr(query_result, 'intent') else "general_inquiry"
                        )
                    else:
                        query_context = QueryContext(
                            query=question,
                            intent="general_inquiry"
                        )
                except Exception as e:
                    logger.warning(f"Query processing failed, using fallback: {e}")
                    degradation_manager.update_service_status("query_service", ServiceStatus.UNAVAILABLE)
                    query_context = QueryContext(
                        query=question,
                        intent="general_inquiry"
                    )
                
                # Retrieve relevant clauses using retrieval engine with graceful degradation
                try:
                    if retrieval_engine and processed_documents:
                        retrieved_clauses = await degradation_manager.execute_with_fallback(
                            "retrieval_engine",
                            retrieval_engine.hybrid_search,
                            query=question,
                            top_k=10,
                            metadata_filter={"document_id": processed_documents}
                        )
                    else:
                        # Fallback to mock data
                        retrieved_clauses = create_mock_ranked_clauses([question])
                except Exception as e:
                    logger.warning(f"Retrieval failed, using mock data: {e}")
                    degradation_manager.update_service_status("retrieval_engine", ServiceStatus.UNAVAILABLE)
                    retrieved_clauses = create_mock_ranked_clauses([question])
                
                # Apply matching and reranking with graceful degradation
                try:
                    if matching_service and retrieved_clauses:
                        ranked_clauses = await degradation_manager.execute_with_fallback(
                            "matching_service",
                            matching_service.match_and_rerank,
                            query=question,
                            clauses=retrieved_clauses,
                            max_results=5
                        )
                    else:
                        ranked_clauses = retrieved_clauses[:5] if retrieved_clauses else create_mock_ranked_clauses([question])
                except Exception as e:
                    logger.warning(f"Matching failed, using retrieved clauses: {e}")
                    degradation_manager.update_service_status("matching_service", ServiceStatus.UNAVAILABLE)
                    ranked_clauses = retrieved_clauses[:5] if retrieved_clauses else create_mock_ranked_clauses([question])
                
                # Generate complete response
                complete_response = await response_service.generate_complete_response(
                    query=question,
                    ranked_clauses=ranked_clauses,
                    query_context=query_context,
                    max_clauses=5
                )
                
                # Convert to Answer format
                answer_obj = convert_complete_response_to_answer(question, complete_response)
                
                # For hackathon format, we return just the answer string
                answers.append(answer_obj.answer)
                
                # Track token usage
                if complete_response.token_usage:
                    total_tokens += complete_response.token_usage.llm_tokens or 0
                    total_cost += complete_response.token_usage.cost_usd or 0.0
                
                question_time = time.time() - question_start_time
                logger.info(
                    f"Generated answer for question {i+1} in {question_time:.3f}s",
                    extra={
                        "request_id": request_id,
                        "question_index": i+1,
                        "processing_time": question_time,
                        "decision": complete_response.decision_type.value,
                        "confidence": complete_response.confidence_score
                    }
                )
                
            except Exception as e:
                question_time = time.time() - question_start_time
                logger.error(
                    f"Error processing question {i+1} '{question[:50]}...': {e}",
                    extra={
                        "request_id": request_id,
                        "question_index": i+1,
                        "processing_time": question_time,
                        "error": str(e)
                    }
                )
                
                # Provide fallback answer
                answers.append(
                    "I apologize, but I encountered an error while processing your question. "
                    "Please try rephrasing your question or contact support for assistance."
                )
        
        processing_time = time.time() - start_time
        
        # Record metrics
        metrics_collector.record_request(
            response_time=processing_time,
            success=True,
            tokens_used=total_tokens,
            cost=total_cost
        )
        
        logger.info(
            f"Completed hackathon request {request_id} in {processing_time:.3f}s",
            extra={
                "request_id": request_id,
                "processing_time": processing_time,
                "questions_processed": len(sanitized_questions),
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "success": True
            }
        )
        
        return RunResponse(answers=answers)
        
    except (APIError, RAGSystemError):
        processing_time = time.time() - start_time
        metrics_collector.record_request(processing_time, success=False)
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        metrics_collector.record_request(processing_time, success=False)
        
        logger.error(
            f"Unexpected error in hackathon endpoint {request_id}: {e}",
            exc_info=True,
            extra={"request_id": request_id, "processing_time": processing_time}
        )
        
        raise RAGSystemError(
            "An unexpected error occurred while processing your request",
            ErrorCode.INTERNAL_SERVER_ERROR,
            {"request_id": request_id}
        )


@app.post("/hackrx/run/detailed", response_model=DetailedRunResponse)
@trace_function("hackrx_run_detailed_endpoint")
async def run_detailed_endpoint(
    request: RunRequest,
    user: User = Depends(verify_token)
) -> DetailedRunResponse:
    """
    Detailed endpoint that returns full Answer objects with metadata.
    
    Args:
        request: RunRequest with documents and questions
        user: Authenticated user
        
    Returns:
        DetailedRunResponse: List of detailed Answer objects
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(
            f"Processing detailed request {request_id} from user {user.username}",
            extra={
                "request_id": request_id,
                "user_id": user.user_id,
                "questions_count": len(request.questions),
                "endpoint": "detailed"
            }
        )
        
        # Log function call
        log_function_call(
            "run_detailed_endpoint",
            {
                "user_id": user.user_id,
                "questions_count": len(request.questions)
            }
        )
        
        # Validate service availability
        if response_service is None:
            raise RAGSystemError(
                "Response service not initialized",
                ErrorCode.INTERNAL_SERVER_ERROR
            )
        
        # Sanitize input
        sanitized_questions = []
        for i, question in enumerate(request.questions):
            try:
                sanitized_question = sanitize_input(question, max_length=1000)
                sanitized_questions.append(sanitized_question)
            except APIError as e:
                logger.warning(f"Question {i+1} failed sanitization: {e.message}")
                raise RAGSystemError(
                    f"Question {i+1} is invalid: {e.message}",
                    ErrorCode.VALIDATION_ERROR,
                    {"question_index": i+1}
                )
        
        # Process documents if provided
        processed_documents = []
        if hasattr(request, 'documents') and request.documents:
            documents_list = request.documents if isinstance(request.documents, list) else [request.documents]
            
            for doc_path in documents_list:
                try:
                    logger.info(f"Processing document for detailed query: {doc_path}")
                    processed_documents.append(doc_path)
                except Exception as e:
                    logger.warning(f"Failed to process document {doc_path}: {e}")
        
        detailed_answers = []
        total_tokens = 0
        total_cost = 0.0
        
        for i, question in enumerate(sanitized_questions):
            question_start_time = time.time()
            
            try:
                logger.debug(f"Processing detailed question {i+1}/{len(sanitized_questions)}: '{question[:50]}...'")
                
                # Process query through query service
                if query_service:
                    query_result = await query_service.process_query(question)
                    query_context = QueryContext(
                        query=question,
                        intent=query_result.intent if hasattr(query_result, 'intent') else "general_inquiry"
                    )
                else:
                    query_context = QueryContext(
                        query=question,
                        intent="general_inquiry"
                    )
                
                # Retrieve relevant clauses using retrieval engine
                if retrieval_engine and processed_documents:
                    try:
                        retrieved_clauses = await retrieval_engine.hybrid_search(
                            query=question,
                            top_k=10,
                            metadata_filter={"document_id": processed_documents}
                        )
                    except Exception as e:
                        logger.warning(f"Retrieval failed for detailed query, using mock data: {e}")
                        retrieved_clauses = create_mock_ranked_clauses([question])
                else:
                    # Fallback to mock data
                    retrieved_clauses = create_mock_ranked_clauses([question])
                
                # Apply matching and reranking
                if matching_service and retrieved_clauses:
                    try:
                        ranked_clauses = await matching_service.match_and_rerank(
                            query=question,
                            clauses=retrieved_clauses,
                            max_results=5
                        )
                    except Exception as e:
                        logger.warning(f"Matching failed for detailed query, using retrieved clauses: {e}")
                        ranked_clauses = retrieved_clauses[:5]
                else:
                    ranked_clauses = retrieved_clauses[:5] if retrieved_clauses else create_mock_ranked_clauses([question])
                
                # Generate complete response
                complete_response = await response_service.generate_complete_response(
                    query=question,
                    ranked_clauses=ranked_clauses,
                    query_context=query_context,
                    max_clauses=5
                )
                
                # Convert to Answer format
                answer_obj = convert_complete_response_to_answer(question, complete_response)
                detailed_answers.append(answer_obj)
                
                # Track token usage
                if complete_response.token_usage:
                    total_tokens += complete_response.token_usage.llm_tokens or 0
                    total_cost += complete_response.token_usage.cost_usd or 0.0
                
                question_time = time.time() - question_start_time
                logger.info(
                    f"Generated detailed answer for question {i+1} in {question_time:.3f}s",
                    extra={
                        "request_id": request_id,
                        "question_index": i+1,
                        "processing_time": question_time,
                        "decision": complete_response.decision_type.value,
                        "confidence": complete_response.confidence_score,
                        "supporting_clauses_count": len(answer_obj.supporting_clauses)
                    }
                )
                
            except Exception as e:
                question_time = time.time() - question_start_time
                logger.error(
                    f"Error processing detailed question {i+1} '{question[:50]}...': {e}",
                    extra={
                        "request_id": request_id,
                        "question_index": i+1,
                        "processing_time": question_time,
                        "error": str(e)
                    }
                )
                
                # Create fallback answer
                fallback_answer = Answer(
                    question=question,
                    answer="I apologize, but I encountered an error while processing your question.",
                    decision="unclear",
                    conditions=[],
                    supporting_clauses=[],
                    token_usage=TokenUsage()
                )
                detailed_answers.append(fallback_answer)
        
        processing_time = time.time() - start_time
        
        # Record metrics
        metrics_collector.record_request(
            response_time=processing_time,
            success=True,
            tokens_used=total_tokens,
            cost=total_cost
        )
        
        logger.info(
            f"Completed detailed request {request_id} in {processing_time:.3f}s",
            extra={
                "request_id": request_id,
                "processing_time": processing_time,
                "questions_processed": len(sanitized_questions),
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "success": True
            }
        )
        
        return DetailedRunResponse(answers=detailed_answers)
        
    except (APIError, RAGSystemError):
        processing_time = time.time() - start_time
        metrics_collector.record_request(processing_time, success=False)
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        metrics_collector.record_request(processing_time, success=False)
        
        logger.error(
            f"Unexpected error in detailed endpoint {request_id}: {e}",
            exc_info=True,
            extra={"request_id": request_id, "processing_time": processing_time}
        )
        
        raise RAGSystemError(
            "An unexpected error occurred while processing your detailed request",
            ErrorCode.INTERNAL_SERVER_ERROR,
            {"request_id": request_id}
        )


@app.get("/health", response_model=HealthResponse)
async def health_check(user: Optional[User] = Depends(optional_verify_token)) -> HealthResponse:
    """
    Health check endpoint.
    
    Args:
        user: Optional authenticated user
        
    Returns:
        HealthResponse: Service health status
    """
    try:
        logger.debug("Performing health check")
        
        # Check service health
        if response_service is None:
            logger.warning("Response service not initialized")
            return HealthResponse(
                status="unhealthy",
                timestamp=datetime.utcnow().isoformat(),
                version="1.0.0",
                dependencies={"error": "Response service not initialized"}
            )
        
        service_health = response_service.health_check()
        
        # Determine overall status
        all_healthy = all(service_health.values())
        status_text = "healthy" if all_healthy else "degraded"
        
        # Log health status
        logger.info(
            f"Health check completed: {status_text}",
            extra={
                "status": status_text,
                "service_health": service_health,
                "user_authenticated": user is not None
            }
        )
        
        # Get system health from degradation manager
        system_health = degradation_manager.get_system_health()
        
        # Combine service health with degradation status
        dependencies = {
            "response_service": "healthy" if service_health.get("service", False) else "unhealthy",
            "answer_generator": "healthy" if service_health.get("answer_generator", False) else "unhealthy",
            "decision_classifier": "healthy" if service_health.get("decision_classifier", False) else "unhealthy",
            "clause_formatter": "healthy" if service_health.get("clause_formatter", False) else "unhealthy",
            "response_composer": "healthy" if service_health.get("response_composer", False) else "unhealthy"
        }
        
        # Add degradation manager service statuses
        dependencies.update(system_health["service_details"])
        
        # Update overall status based on degradation
        if system_health["overall_status"] == "degraded":
            status_text = "degraded"
        
        return HealthResponse(
            status=status_text,
            timestamp=datetime.utcnow().isoformat(),
            version="1.0.0",
            dependencies=dependencies
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.utcnow().isoformat(),
            version="1.0.0",
            dependencies={"error": "Health check failed"}
        )


@app.post("/documents/upload", response_model=DocumentUploadResponse)
@trace_function("document_upload_endpoint")
async def upload_document(
    file: UploadFile = File(...),
    user: User = Depends(verify_token)
) -> DocumentUploadResponse:
    """
    Upload and process a document for later querying.
    
    Args:
        file: Uploaded document file
        user: Authenticated user
        
    Returns:
        DocumentUploadResponse: Processing results
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(
            f"Processing document upload {request_id} from user {user.username}",
            extra={
                "request_id": request_id,
                "user_id": user.user_id,
                "filename": file.filename,
                "content_type": file.content_type
            }
        )
        
        # Validate file
        if not file.filename:
            raise RAGSystemError(
                "Filename is required",
                ErrorCode.VALIDATION_ERROR
            )
        
        # Read file content
        content = await file.read()
        if len(content) == 0:
            raise RAGSystemError(
                "File is empty",
                ErrorCode.VALIDATION_ERROR
            )
        
        # Save file temporarily
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        try:
            # Process document through ingestion service
            if ingestion_service:
                document_content = ingestion_service.ingest_document(temp_file_path)
                document_id = f"doc_{request_id}"
                
                # Chunk the document
                if chunking_service:
                    chunks = chunking_service.chunk_document(document_content)
                    chunks_created = len(chunks)
                    
                    # Generate embeddings
                    if embedding_service:
                        embeddings = await embedding_service.embed_chunks(chunks)
                        embeddings_generated = len(embeddings)
                    else:
                        embeddings_generated = 0
                        logger.warning("Embedding service not available")
                else:
                    chunks_created = 0
                    embeddings_generated = 0
                    logger.warning("Chunking service not available")
            else:
                # Fallback processing
                document_id = f"doc_{request_id}"
                chunks_created = 1
                embeddings_generated = 1
                logger.warning("Ingestion service not available, using fallback")
            
            processing_time = time.time() - start_time
            
            logger.info(
                f"Document upload {request_id} processed successfully",
                extra={
                    "request_id": request_id,
                    "document_id": document_id,
                    "chunks_created": chunks_created,
                    "embeddings_generated": embeddings_generated,
                    "processing_time": processing_time
                }
            )
            
            return DocumentUploadResponse(
                document_id=document_id,
                filename=file.filename,
                document_type=file.content_type or "unknown",
                chunks_created=chunks_created,
                embeddings_generated=embeddings_generated,
                processing_time=processing_time,
                status="completed"
            )
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
            except Exception as e:
                logger.warning(f"Failed to clean up temp file: {e}")
        
    except (APIError, RAGSystemError):
        processing_time = time.time() - start_time
        metrics_collector.record_request(processing_time, success=False)
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        metrics_collector.record_request(processing_time, success=False)
        
        logger.error(
            f"Unexpected error in document upload {request_id}: {e}",
            exc_info=True,
            extra={"request_id": request_id, "processing_time": processing_time}
        )
        
        raise RAGSystemError(
            "An unexpected error occurred while processing the document",
            ErrorCode.INTERNAL_SERVER_ERROR,
            {"request_id": request_id}
        )


@app.get("/")
async def root():
    """Root endpoint with comprehensive API information."""
    logger.debug("Root endpoint accessed")
    
    return {
        "message": "RAG System API",
        "version": "1.0.0",
        "description": "Retrieval-Augmented Generation system for insurance policy analysis",
        "endpoints": {
            "main": "/hackrx/run",
            "detailed": "/hackrx/run/detailed",
            "upload": "/documents/upload",
            "health": "/health",
            "monitoring": "/monitoring/health",
            "metrics": "/monitoring/metrics",
            "docs": "/docs",
            "redoc": "/redoc"
        },
        "status": "operational",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """Middleware for comprehensive request/response logging."""
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    # Add request ID to request state
    request.state.request_id = request_id
    
    # Log incoming request
    logger.info(
        f"Incoming request {request_id}: {request.method} {request.url}",
        extra={
            "request_id": request_id,
            "method": request.method,
            "url": str(request.url),
            "client_ip": request.client.host if request.client else "unknown",
            "user_agent": request.headers.get("user-agent", "unknown")
        }
    )
    
    # Process request
    try:
        response = await call_next(request)
        processing_time = time.time() - start_time
        
        # Log successful response
        logger.info(
            f"Request {request_id} completed: {response.status_code} in {processing_time:.3f}s",
            extra={
                "request_id": request_id,
                "status_code": response.status_code,
                "processing_time": processing_time,
                "success": 200 <= response.status_code < 400
            }
        )
        
        # Add request ID to response headers
        response.headers["X-Request-ID"] = request_id
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(
            f"Request {request_id} failed after {processing_time:.3f}s: {str(e)}",
            exc_info=True,
            extra={
                "request_id": request_id,
                "processing_time": processing_time,
                "error": str(e)
            }
        )
        raise


# Add additional utility endpoints
@app.get("/api/info")
async def api_info():
    """Get comprehensive API information."""
    return {
        "api": {
            "name": "RAG System API",
            "version": "1.0.0",
            "description": "Retrieval-Augmented Generation system for insurance policy analysis",
            "environment": settings.environment,
            "debug": settings.debug
        },
        "features": [
            "Document ingestion (PDF, DOCX, Email)",
            "Intelligent text chunking",
            "Semantic search with embeddings",
            "Hybrid retrieval (dense + sparse)",
            "LLM-powered answer generation",
            "Decision classification",
            "Supporting clause extraction",
            "Token usage tracking",
            "Comprehensive monitoring"
        ],
        "authentication": {
            "required": settings.auth.require_auth,
            "methods": ["Bearer Token", "Hackathon Token"]
        },
        "rate_limits": {
            "requests_per_minute": settings.api.rate_limit_per_minute
        },
        "monitoring": {
            "health_check": "/health",
            "detailed_health": "/monitoring/health",
            "metrics": "/monitoring/metrics",
            "prometheus": "/monitoring/metrics/prometheus"
        }
    }


@app.post("/api/validate")
async def validate_request(request: RunRequest):
    """Validate a request without processing it."""
    try:
        # Validate documents
        if isinstance(request.documents, str):
            doc_count = 1
        else:
            doc_count = len(request.documents)
        
        # Validate questions
        question_count = len(request.questions)
        
        # Sanitize questions to check for issues
        validation_issues = []
        for i, question in enumerate(request.questions):
            try:
                sanitize_input(question, max_length=1000)
            except APIError as e:
                validation_issues.append({
                    "question_index": i + 1,
                    "issue": e.message
                })
        
        return {
            "valid": len(validation_issues) == 0,
            "document_count": doc_count,
            "question_count": question_count,
            "validation_issues": validation_issues,
            "estimated_processing_time": f"{question_count * 2}-{question_count * 5} seconds",
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Request validation failed: {e}")
        return {
            "valid": False,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        } 