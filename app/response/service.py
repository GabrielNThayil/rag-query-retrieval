"""
Complete response composition service integrating all response generation components.
"""
import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from app.models import RankedClause, DecisionType, TokenUsageStats, QueryContext
from app.response.generator import GPT4AnswerGenerator, AnswerGenerationResult
from app.response.classifier import DecisionClassifier, ClassificationResult
from app.response.formatter import SupportingClauseFormatter, FormatStyle
from app.response.composer import ResponseComposer, ComposedResponse

logger = logging.getLogger(__name__)


@dataclass
class CompleteResponse:
    """Complete response with all components integrated."""
    # Core response
    answer: str
    decision_type: DecisionType
    confidence_score: float
    rationale: str
    
    # Supporting information
    supporting_clauses: List[Dict[str, Any]]
    formatted_clauses: str
    key_phrases: List[str]
    citations: List[str]
    
    # Classification details
    classification_result: ClassificationResult
    conditions_extracted: List[Dict[str, Any]]
    uncertainty_factors: List[str]
    
    # Processing metadata
    token_usage: TokenUsageStats
    processing_time: float
    metadata: Dict[str, Any]


class ResponseGenerationService:
    """Complete response generation service integrating all components."""
    
    def __init__(self):
        """Initialize the response generation service."""
        self.answer_generator = GPT4AnswerGenerator()
        self.decision_classifier = DecisionClassifier()
        self.clause_formatter = SupportingClauseFormatter()
        self.response_composer = ResponseComposer()
        
        logger.info("Initialized complete response generation service")
    
    async def generate_complete_response(
        self,
        query: str,
        ranked_clauses: List[RankedClause],
        query_context: Optional[QueryContext] = None,
        format_style: FormatStyle = FormatStyle.DETAILED,
        max_clauses: int = 10
    ) -> CompleteResponse:
        """
        Generate a complete response with all components integrated.
        
        Args:
            query: The user's question
            ranked_clauses: List of ranked and validated clauses
            query_context: Optional query context for additional information
            format_style: Formatting style for supporting clauses
            max_clauses: Maximum number of clauses to include
            
        Returns:
            CompleteResponse with all components integrated
        """
        start_time = time.time()
        
        try:
            logger.info(f"Generating complete response for query: '{query[:50]}...'")
            
            # Limit clauses for processing
            processing_clauses = ranked_clauses[:max_clauses]
            
            # Step 1: Classify the decision
            classification_result = self.decision_classifier.classify_decision(
                query, processing_clauses, query_context
            )
            
            # Step 2: Generate answer using GPT-4
            answer_result = await self.answer_generator.generate_answer(
                query=query,
                ranked_clauses=processing_clauses,
                query_intent=query_context.intent if query_context else None
            )
            
            # Step 3: Format supporting clauses
            formatted_clauses = self.clause_formatter.format_clause_list(
                processing_clauses,
                style=format_style,
                title="Supporting Policy Clauses",
                include_summary=True
            )
            
            # Step 4: Extract key phrases
            key_phrases = self.clause_formatter.extract_key_phrases(processing_clauses)
            
            # Step 5: Generate citations
            citations = self.clause_formatter.create_citation_list(
                processing_clauses, style="legal"
            )
            
            # Step 6: Compose final response using existing composer
            composed_response = await self.response_composer.compose(
                question=query,
                best_clauses=processing_clauses,
                logic_result={
                    "decision": classification_result.decision_type.value,
                    "confidence": classification_result.confidence_score,
                    "reasoning": "; ".join(classification_result.primary_reasons)
                },
                query_intent=query_context.intent if query_context else None
            )
            
            # Step 7: Integrate all components
            complete_response = self._integrate_response_components(
                query=query,
                answer_result=answer_result,
                classification_result=classification_result,
                composed_response=composed_response,
                formatted_clauses=formatted_clauses,
                key_phrases=key_phrases,
                citations=citations,
                processing_clauses=processing_clauses,
                processing_time=time.time() - start_time
            )
            
            logger.info(
                f"Complete response generated: "
                f"Decision: {complete_response.decision_type.value}, "
                f"Confidence: {complete_response.confidence_score:.3f}, "
                f"Processing time: {complete_response.processing_time:.3f}s"
            )
            
            return complete_response
            
        except Exception as e:
            logger.error(f"Error generating complete response: {e}")
            return self._create_error_response(query, ranked_clauses, time.time() - start_time)
    
    def _integrate_response_components(
        self,
        query: str,
        answer_result: AnswerGenerationResult,
        classification_result: ClassificationResult,
        composed_response: ComposedResponse,
        formatted_clauses: str,
        key_phrases: List[str],
        citations: List[str],
        processing_clauses: List[RankedClause],
        processing_time: float
    ) -> CompleteResponse:
        """Integrate all response components into a complete response."""
        
        # Use the best decision from classification or answer generation
        final_decision = self._reconcile_decisions(
            classification_result.decision_type,
            answer_result.decision_type
        )
        
        # Use the higher confidence score
        final_confidence = max(
            classification_result.confidence_score,
            answer_result.confidence_score
        )
        
        # Combine rationales
        combined_rationale = self._combine_rationales(
            answer_result.rationale,
            classification_result.primary_reasons
        )
        
        # Format conditions extracted
        formatted_conditions = [
            {
                "type": condition.condition_type,
                "text": condition.condition_text,
                "requirements": condition.requirements,
                "numeric_values": condition.numeric_values,
                "time_periods": condition.time_periods
            }
            for condition in classification_result.conditions_extracted
        ]
        
        # Create comprehensive metadata
        metadata = self._create_comprehensive_metadata(
            query=query,
            answer_result=answer_result,
            classification_result=classification_result,
            composed_response=composed_response,
            processing_clauses=processing_clauses
        )
        
        return CompleteResponse(
            # Core response
            answer=composed_response.answer,
            decision_type=final_decision,
            confidence_score=final_confidence,
            rationale=combined_rationale,
            
            # Supporting information
            supporting_clauses=composed_response.supporting_clauses,
            formatted_clauses=formatted_clauses,
            key_phrases=key_phrases,
            citations=citations,
            
            # Classification details
            classification_result=classification_result,
            conditions_extracted=formatted_conditions,
            uncertainty_factors=classification_result.uncertainty_factors,
            
            # Processing metadata
            token_usage=self._combine_token_usage(
                answer_result.token_usage,
                composed_response.token_usage
            ),
            processing_time=processing_time,
            metadata=metadata
        )
    
    def _reconcile_decisions(
        self,
        classification_decision: DecisionType,
        generation_decision: DecisionType
    ) -> DecisionType:
        """Reconcile decisions from classification and generation."""
        # If both agree, use that decision
        if classification_decision == generation_decision:
            return classification_decision
        
        # Priority order: EXCLUDED > COVERED > CONDITIONAL > UNCLEAR
        decision_priority = {
            DecisionType.EXCLUDED: 4,
            DecisionType.COVERED: 3,
            DecisionType.CONDITIONAL: 2,
            DecisionType.UNCLEAR: 1
        }
        
        # Use the decision with higher priority
        if decision_priority[classification_decision] > decision_priority[generation_decision]:
            return classification_decision
        else:
            return generation_decision
    
    def _combine_rationales(
        self,
        generation_rationale: str,
        classification_reasons: List[str]
    ) -> str:
        """Combine rationales from different components."""
        combined_parts = []
        
        # Add generation rationale
        if generation_rationale and generation_rationale.strip():
            combined_parts.append(generation_rationale.strip())
        
        # Add classification reasons
        if classification_reasons:
            classification_text = "Classification analysis: " + "; ".join(classification_reasons)
            combined_parts.append(classification_text)
        
        return " ".join(combined_parts) if combined_parts else "No detailed rationale available."
    
    def _combine_token_usage(
        self,
        answer_usage: TokenUsageStats,
        composer_usage: TokenUsageStats
    ) -> TokenUsageStats:
        """Combine token usage from different components."""
        return TokenUsageStats(
            retrieval_tokens=answer_usage.retrieval_tokens + composer_usage.retrieval_tokens,
            llm_tokens=answer_usage.llm_tokens + composer_usage.llm_tokens,
            embedding_tokens=answer_usage.embedding_tokens + composer_usage.embedding_tokens,
            cost_usd=answer_usage.cost_usd + composer_usage.cost_usd
        )
    
    def _create_comprehensive_metadata(
        self,
        query: str,
        answer_result: AnswerGenerationResult,
        classification_result: ClassificationResult,
        composed_response: ComposedResponse,
        processing_clauses: List[RankedClause]
    ) -> Dict[str, Any]:
        """Create comprehensive metadata for the response."""
        return {
            "query": query,
            "total_clauses_processed": len(processing_clauses),
            "components_used": {
                "answer_generator": True,
                "decision_classifier": True,
                "clause_formatter": True,
                "response_composer": True
            },
            "processing_details": {
                "answer_generation_time": answer_result.processing_time,
                "classification_confidence": classification_result.confidence_score,
                "composition_time": composed_response.processing_time
            },
            "source_documents": list(set(
                clause.metadata.document_id for clause in processing_clauses
            )),
            "document_types": list(set(
                clause.metadata.document_type.value for clause in processing_clauses
            )),
            "classification_metadata": classification_result.metadata,
            "composition_metadata": composed_response.metadata
        }
    
    def _create_error_response(
        self,
        query: str,
        clauses: List[RankedClause],
        processing_time: float
    ) -> CompleteResponse:
        """Create error response when generation fails."""
        return CompleteResponse(
            # Core response
            answer="I apologize, but I encountered an error while processing your question. "
                   "Please try again or contact support for assistance.",
            decision_type=DecisionType.UNCLEAR,
            confidence_score=0.0,
            rationale="Response generation failed due to technical issues.",
            
            # Supporting information
            supporting_clauses=[],
            formatted_clauses="No supporting clauses available due to error.",
            key_phrases=[],
            citations=[],
            
            # Classification details
            classification_result=ClassificationResult(
                decision_type=DecisionType.UNCLEAR,
                confidence_score=0.0,
                primary_reasons=["Error in processing"],
                conditions_extracted=[],
                supporting_evidence=[],
                uncertainty_factors=["Technical error occurred"],
                metadata={"error": True}
            ),
            conditions_extracted=[],
            uncertainty_factors=["Technical error in response generation"],
            
            # Processing metadata
            token_usage=TokenUsageStats(),
            processing_time=processing_time,
            metadata={
                "query": query,
                "error": True,
                "total_clauses_processed": len(clauses)
            }
        )
    
    async def generate_summary_response(
        self,
        query: str,
        ranked_clauses: List[RankedClause],
        query_context: Optional[QueryContext] = None
    ) -> Dict[str, Any]:
        """
        Generate a summary response for quick answers.
        
        Args:
            query: The user's question
            ranked_clauses: List of ranked clauses
            query_context: Optional query context
            
        Returns:
            Dictionary with summary response
        """
        try:
            # Generate classification only for quick response
            classification_result = self.decision_classifier.classify_decision(
                query, ranked_clauses[:5], query_context  # Limit to top 5 for speed
            )
            
            # Create quick summary
            summary = {
                "decision": classification_result.decision_type.value,
                "confidence": classification_result.confidence_score,
                "primary_reason": classification_result.primary_reasons[0] if classification_result.primary_reasons else "Analysis completed",
                "conditions_found": len(classification_result.conditions_extracted),
                "uncertainty_factors": len(classification_result.uncertainty_factors),
                "supporting_clauses_count": len(ranked_clauses)
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary response: {e}")
            return {
                "decision": "unclear",
                "confidence": 0.0,
                "primary_reason": "Error in processing",
                "error": True
            }
    
    def get_service_info(self) -> Dict[str, Any]:
        """Get information about the service and its components."""
        return {
            "service_name": "ResponseGenerationService",
            "components": {
                "answer_generator": self.answer_generator.get_model_info(),
                "decision_classifier": self.decision_classifier.get_classifier_info(),
                "clause_formatter": self.clause_formatter.get_formatter_info(),
                "response_composer": "integrated"
            },
            "capabilities": [
                "complete_response_generation",
                "decision_classification",
                "clause_formatting",
                "citation_generation",
                "key_phrase_extraction",
                "token_usage_tracking"
            ]
        }
    
    def health_check(self) -> Dict[str, bool]:
        """Check health of all service components."""
        try:
            return {
                "service": True,
                "answer_generator": self.answer_generator.health_check(),
                "decision_classifier": self.decision_classifier.health_check(),
                "clause_formatter": self.clause_formatter.health_check(),
                "response_composer": self.response_composer.health_check()["composer"]
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "service": False,
                "answer_generator": False,
                "decision_classifier": False,
                "clause_formatter": False,
                "response_composer": False
            }