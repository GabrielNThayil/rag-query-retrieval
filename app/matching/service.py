"""
Clause matching service integrating reranking and rule-based validation.
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import time

from app.models import RetrievalResult, RankedClause
from app.matching.reranker import CrossEncoderReranker, RerankingResult
from app.matching.rules import RuleBasedValidator, RuleValidationResult
from app.config import get_settings

logger = logging.getLogger(__name__)

@dataclass
class ClauseMatchingResult:
    """Result of complete clause matching process."""
    ranked_clauses: List[RankedClause]
    validation_results: Dict[str, List[RuleValidationResult]]
    consistency_check: Dict[str, Any]
    processing_time: float
    total_candidates: int
    final_count: int

class ClauseMatchingService:
    """Service for clause matching with reranking and validation."""
    
    def __init__(self):
        """Initialize the clause matching service."""
        try:
            self.settings = get_settings()
            self.diversity_threshold = self.settings.matching.diversity_threshold
        except Exception:
            # Fallback for testing or when config is not available
            self.settings = None
            self.diversity_threshold = 0.8
        
        self.reranker = CrossEncoderReranker()
        self.validator = RuleBasedValidator()
        
        logger.info("Initialized clause matching service")
    
    async def match_clauses(
        self,
        query: str,
        retrieval_results: List[RetrievalResult],
        query_intent: Optional[str] = None,
        top_k: Optional[int] = None
    ) -> ClauseMatchingResult:
        """
        Complete clause matching pipeline with reranking and validation.
        
        Args:
            query: The search query
            retrieval_results: List of retrieval results
            query_intent: Optional query intent for rule filtering
            top_k: Number of top results to return
            
        Returns:
            ClauseMatchingResult with ranked and validated clauses
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting clause matching for query: '{query[:50]}...'")
            
            # Step 1: Rerank results using cross-encoder
            reranking_result = await self.reranker.rerank_results(
                query=query,
                retrieval_results=retrieval_results,
                top_k=top_k
            )
            
            if not reranking_result.ranked_clauses:
                return ClauseMatchingResult(
                    ranked_clauses=[],
                    validation_results={},
                    consistency_check={"consistent": True, "issues": []},
                    processing_time=time.time() - start_time,
                    total_candidates=len(retrieval_results),
                    final_count=0
                )
            
            # Step 2: Apply diversity enforcement
            diverse_clauses = await self._enforce_diversity(reranking_result.ranked_clauses)
            
            # Step 3: Validate clauses using rule-based system
            validation_results = await self.validator.validate_clauses(
                clauses=diverse_clauses,
                query_intent=query_intent
            )
            
            # Step 4: Check consistency across clauses
            consistency_check = await self.validator.check_consistency(diverse_clauses)
            
            # Step 5: Final optimization and ranking
            final_clauses = await self._optimize_results(
                clauses=diverse_clauses,
                validation_results=validation_results,
                query_intent=query_intent
            )
            
            processing_time = time.time() - start_time
            
            result = ClauseMatchingResult(
                ranked_clauses=final_clauses,
                validation_results=validation_results,
                consistency_check=consistency_check,
                processing_time=processing_time,
                total_candidates=len(retrieval_results),
                final_count=len(final_clauses)
            )
            
            logger.info(
                f"Clause matching completed: {len(retrieval_results)} → {len(final_clauses)} "
                f"clauses in {processing_time:.3f}s"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in clause matching: {e}")
            raise
    
    async def _enforce_diversity(
        self,
        clauses: List[RankedClause]
    ) -> List[RankedClause]:
        """Enforce diversity to avoid redundant results."""
        try:
            if not clauses:
                return clauses
            
            diverse_clauses = []
            seen_content = set()
            
            for clause in clauses:
                # Create a simplified version for comparison
                simplified = self._simplify_content(clause.content)
                
                # Check if this content is too similar to existing ones
                is_diverse = True
                for seen in seen_content:
                    similarity = self._calculate_content_similarity(simplified, seen)
                    if similarity > self.diversity_threshold:
                        is_diverse = False
                        break
                
                if is_diverse:
                    diverse_clauses.append(clause)
                    seen_content.add(simplified)
                    
                    # Limit total results
                    max_results = 10  # Default fallback
                    if self.settings and hasattr(self.settings, 'matching'):
                        max_results = self.settings.matching.max_diverse_results
                    
                    if len(diverse_clauses) >= max_results:
                        break
            
            # Update ranks after diversity filtering
            for i, clause in enumerate(diverse_clauses, 1):
                clause.rank = i
            
            logger.info(f"Diversity enforcement: {len(clauses)} → {len(diverse_clauses)} clauses")
            return diverse_clauses
            
        except Exception as e:
            logger.error(f"Error enforcing diversity: {e}")
            return clauses
    
    def _simplify_content(self, content: str) -> str:
        """Simplify content for diversity comparison."""
        # Remove extra whitespace and normalize
        simplified = ' '.join(content.split())
        # Take first 200 characters for comparison
        return simplified[:200].lower()
    
    def _calculate_content_similarity(self, content1: str, content2: str) -> float:
        """Calculate similarity between two content strings."""
        words1 = set(content1.split())
        words2 = set(content2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    async def _optimize_results(
        self,
        clauses: List[RankedClause],
        validation_results: Dict[str, List[RuleValidationResult]],
        query_intent: Optional[str] = None
    ) -> List[RankedClause]:
        """Optimize final results based on validation and intent."""
        try:
            if not clauses:
                return clauses
            
            # Calculate composite scores
            scored_clauses = []
            
            for clause in clauses:
                # Base score from similarity
                base_score = clause.similarity_score
                
                # Validation boost
                validation_boost = 0.0
                clause_validations = validation_results.get(clause.content, [])
                
                if clause_validations:
                    # Get the overall score from the validation result
                    validation_result = clause_validations[0]  # Should be one result per clause
                    validation_boost = validation_result.overall_score * 0.2  # Weight validation boost
                
                # Intent alignment boost
                intent_boost = 0.0
                if query_intent:
                    intent_boost = self._calculate_intent_alignment(clause, query_intent)
                    intent_boost *= 0.1  # Weight intent boost
                
                # Composite score
                composite_score = base_score + validation_boost + intent_boost
                
                # Update clause with composite score
                clause.similarity_score = min(composite_score, 1.0)
                scored_clauses.append(clause)
            
            # Re-sort by composite score
            scored_clauses.sort(key=lambda x: x.similarity_score, reverse=True)
            
            # Update final ranks
            for i, clause in enumerate(scored_clauses, 1):
                clause.rank = i
            
            return scored_clauses
            
        except Exception as e:
            logger.error(f"Error optimizing results: {e}")
            return clauses
    
    def _calculate_intent_alignment(self, clause: RankedClause, query_intent: str) -> float:
        """Calculate how well a clause aligns with query intent."""
        # Intent-specific keywords
        intent_keywords = {
            "coverage_inquiry": ["covered", "coverage", "benefits", "includes", "policy covers"],
            "exclusion_check": ["excluded", "not covered", "does not cover", "limitations"],
            "premium_information": ["premium", "cost", "fee", "price", "payment"],
            "claim_procedure": ["claim", "file", "submit", "process", "procedure"],
            "waiting_period": ["waiting", "period", "months", "years", "effective"]
        }
        
        keywords = intent_keywords.get(query_intent, [])
        if not keywords:
            return 0.0
        
        content_lower = clause.content.lower()
        matched_keywords = sum(1 for keyword in keywords if keyword in content_lower)
        
        return matched_keywords / len(keywords)
    
    def health_check(self) -> Dict[str, bool]:
        """Check health of all components."""
        try:
            return {
                "reranker": self.reranker.health_check(),
                "validator": self.validator.health_check(),
                "service": True
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "reranker": False,
                "validator": False,
                "service": False
            }