"""
Response composition service integrating answer generation with decision logic.
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import time

from app.models import RankedClause, DecisionType, TokenUsageStats
from app.response.generator import GPT4AnswerGenerator, AnswerGenerationResult

logger = logging.getLogger(__name__)


@dataclass
class ComposedResponse:
    """Final composed response with all components."""
    answer: str
    decision_type: DecisionType
    confidence_score: float
    supporting_clauses: List[Dict[str, Any]]
    rationale: str
    metadata: Dict[str, Any]
    token_usage: TokenUsageStats
    processing_time: float


class ResponseComposer:
    """Service for composing final responses from generated answers and supporting data."""
    
    def __init__(self):
        """Initialize the response composer."""
        self.answer_generator = GPT4AnswerGenerator()
        logger.info("Initialized response composer")
    
    async def compose(
        self,
        question: str,
        best_clauses: List[RankedClause],
        logic_result: Optional[Dict[str, Any]] = None,
        query_intent: Optional[str] = None
    ) -> ComposedResponse:
        """
        Compose a complete response from question, clauses, and logic results.
        
        Args:
            question: The user's question
            best_clauses: List of ranked and validated clauses
            logic_result: Optional decision logic results
            query_intent: Optional query intent for context
            
        Returns:
            ComposedResponse with complete answer and metadata
        """
        start_time = time.time()
        
        try:
            logger.info(f"Composing response for question: '{question[:50]}...'")
            
            # Generate answer using GPT-4
            answer_result = await self.answer_generator.generate_answer(
                query=question,
                ranked_clauses=best_clauses,
                query_intent=query_intent
            )
            
            # Format supporting clauses with metadata
            supporting_clauses = self._format_supporting_clauses(
                best_clauses, answer_result.supporting_clauses
            )
            
            # Create metadata
            metadata = self._create_response_metadata(
                question, best_clauses, logic_result, answer_result
            )
            
            # Enhance answer with additional context if needed
            enhanced_answer = self._enhance_answer(
                answer_result.answer, best_clauses, logic_result
            )
            
            processing_time = time.time() - start_time
            
            composed_response = ComposedResponse(
                answer=enhanced_answer,
                decision_type=answer_result.decision_type,
                confidence_score=answer_result.confidence_score,
                supporting_clauses=supporting_clauses,
                rationale=answer_result.rationale,
                metadata=metadata,
                token_usage=answer_result.token_usage,
                processing_time=processing_time
            )
            
            logger.info(
                f"Response composed successfully: "
                f"Decision: {composed_response.decision_type.value}, "
                f"Confidence: {composed_response.confidence_score:.3f}, "
                f"Processing time: {processing_time:.3f}s"
            )
            
            return composed_response
            
        except Exception as e:
            logger.error(f"Error composing response: {e}")
            return self._create_error_response(question, best_clauses, time.time() - start_time)
    
    def _format_supporting_clauses(
        self,
        all_clauses: List[RankedClause],
        supporting_clause_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Format supporting clauses with metadata for response."""
        supporting_clauses = []
        
        # Create a mapping of clause IDs to clauses
        clause_map = {clause.chunk_id: clause for clause in all_clauses}
        
        for clause_id in supporting_clause_ids:
            if clause_id in clause_map:
                clause = clause_map[clause_id]
                supporting_clauses.append({
                    "id": clause.chunk_id,
                    "content": clause.content,
                    "source_document": clause.metadata.document_id,
                    "page_number": clause.metadata.page_number,
                    "section": clause.metadata.section,
                    "relevance_score": clause.similarity_score,
                    "rank": clause.rank
                })
        
        # If no specific supporting clauses were identified, include top clauses
        if not supporting_clauses and all_clauses:
            for clause in all_clauses[:3]:  # Top 3 clauses
                supporting_clauses.append({
                    "id": clause.chunk_id,
                    "content": clause.content,
                    "source_document": clause.metadata.document_id,
                    "page_number": clause.metadata.page_number,
                    "section": clause.metadata.section,
                    "relevance_score": clause.similarity_score,
                    "rank": clause.rank
                })
        
        return supporting_clauses
    
    def _create_response_metadata(
        self,
        question: str,
        clauses: List[RankedClause],
        logic_result: Optional[Dict[str, Any]],
        answer_result: AnswerGenerationResult
    ) -> Dict[str, Any]:
        """Create metadata for the response."""
        metadata = {
            "question": question,
            "total_clauses_analyzed": len(clauses),
            "answer_generation": {
                "model": self.answer_generator.model,
                "processing_time": answer_result.processing_time,
                "token_usage": {
                    "total_tokens": answer_result.token_usage.total_tokens,
                    "cost_usd": answer_result.token_usage.cost_usd
                }
            },
            "sources": []
        }
        
        # Add source document information
        source_docs = set()
        for clause in clauses:
            source_docs.add((
                clause.metadata.document_id,
                clause.metadata.document_type.value
            ))
        
        metadata["sources"] = [
            {"document_id": doc_id, "document_type": doc_type}
            for doc_id, doc_type in source_docs
        ]
        
        # Add logic result if available
        if logic_result:
            metadata["decision_logic"] = logic_result
        
        return metadata
    
    def _enhance_answer(
        self,
        base_answer: str,
        clauses: List[RankedClause],
        logic_result: Optional[Dict[str, Any]]
    ) -> str:
        """Enhance the base answer with additional context if needed."""
        enhanced_answer = base_answer
        
        # Add source references if not already included
        if clauses and "see clause" not in base_answer.lower():
            source_info = self._generate_source_references(clauses[:3])
            if source_info:
                enhanced_answer += f"\n\nSource references: {source_info}"
        
        # Add important disclaimers for unclear decisions
        if logic_result and logic_result.get("decision") == "UNCLEAR":
            disclaimer = ("\n\nPlease note: This analysis is based on the available policy "
                         "clauses. For definitive coverage determination, please consult "
                         "your complete policy document or contact your insurance provider.")
            enhanced_answer += disclaimer
        
        return enhanced_answer
    
    def _generate_source_references(self, clauses: List[RankedClause]) -> str:
        """Generate source references from clauses."""
        references = []
        
        for clause in clauses:
            ref = f"{clause.metadata.document_id} (Page {clause.metadata.page_number})"
            if ref not in references:
                references.append(ref)
        
        return ", ".join(references)
    
    def _create_error_response(
        self,
        question: str,
        clauses: List[RankedClause],
        processing_time: float
    ) -> ComposedResponse:
        """Create error response when composition fails."""
        return ComposedResponse(
            answer="I apologize, but I encountered an error while processing your question. "
                   "Please try again or contact support for assistance.",
            decision_type=DecisionType.UNCLEAR,
            confidence_score=0.0,
            supporting_clauses=[],
            rationale="Response composition failed due to technical issues.",
            metadata={
                "question": question,
                "error": True,
                "total_clauses_analyzed": len(clauses)
            },
            token_usage=TokenUsageStats(),
            processing_time=processing_time
        )
    
    def health_check(self) -> Dict[str, bool]:
        """Check health of all components."""
        try:
            return {
                "composer": True,
                "answer_generator": self.answer_generator.health_check()
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "composer": False,
                "answer_generator": False
            } 