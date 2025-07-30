"""
GPT-4 integration for answer composition and response generation.
"""
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json

from app.models import RankedClause, DecisionType, TokenUsageStats
from app.config import get_settings
from app.utils.retry import openai_resilient_service

logger = logging.getLogger(__name__)


@dataclass
class AnswerGenerationResult:
    """Result of answer generation process."""
    answer: str
    decision_type: DecisionType
    confidence_score: float
    supporting_clauses: List[str]
    rationale: str
    token_usage: TokenUsageStats
    processing_time: float


@dataclass
class PromptTemplate:
    """Template for GPT-4 prompts."""
    system_prompt: str
    user_prompt_template: str
    response_format: Dict[str, Any]


class GPT4AnswerGenerator:
    """GPT-4 based answer generator for insurance policy queries."""
    
    def __init__(self):
        """Initialize the GPT-4 answer generator."""
        try:
            self.settings = get_settings()
            self.api_key = self.settings.openai.api_key
            self.model = self.settings.openai.chat_model
            self.temperature = self.settings.openai.temperature
            self.max_retries = self.settings.openai.max_retries
            self.timeout = self.settings.openai.timeout_seconds
        except Exception:
            # Fallback for testing
            self.settings = None
            self.api_key = "test-key"
            self.model = "gpt-4"
            self.temperature = 0.1
            self.max_retries = 3
            self.timeout = 30
        
        self._client = None
        self._initialize_client()
        self.prompt_templates = self._initialize_prompt_templates()
        
        logger.info(f"Initialized GPT-4 answer generator with model: {self.model}")
    
    def _initialize_client(self):
        """Initialize OpenAI client."""
        try:
            import openai
            self._client = openai.OpenAI(api_key=self.api_key)
            logger.info("OpenAI client initialized successfully")
        except ImportError:
            logger.warning("OpenAI library not available, using mock client")
            self._client = "mock_client"
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            self._client = "mock_client"
    
    def _initialize_prompt_templates(self) -> Dict[str, PromptTemplate]:
        """Initialize prompt templates for different query types."""
        templates = {}
        
        # Coverage inquiry template
        templates["coverage_inquiry"] = PromptTemplate(
            system_prompt="""You are an expert insurance policy analyst. Your task is to analyze insurance policy clauses and provide accurate, comprehensive answers about coverage.

Instructions:
1. Analyze the provided policy clauses carefully
2. Determine if the queried item/situation is COVERED, EXCLUDED, CONDITIONAL, or UNCLEAR
3. Provide a clear, concise answer with specific details
4. Include relevant conditions, limitations, or requirements
5. Cite specific clause references when possible
6. Be precise about coverage amounts, time limits, and conditions

Response Format:
- Answer: Direct answer to the question
- Decision: One of [COVERED, EXCLUDED, CONDITIONAL, UNCLEAR]
- Confidence: Score from 0.0 to 1.0
- Supporting_Clauses: List of relevant clause IDs
- Rationale: Detailed explanation of the decision""",
            
            user_prompt_template="""Question: {query}

Policy Clauses:
{clauses}

Please analyze these clauses and provide a comprehensive answer about coverage for the queried item/situation.""",
            
            response_format={
                "type": "json_object",
                "schema": {
                    "answer": "string",
                    "decision": "string",
                    "confidence": "number",
                    "supporting_clauses": "array",
                    "rationale": "string"
                }
            }
        )
        
        # Exclusion check template
        templates["exclusion_check"] = PromptTemplate(
            system_prompt="""You are an expert insurance policy analyst specializing in exclusions and limitations. Your task is to determine what is specifically excluded from coverage.

Instructions:
1. Focus on exclusion clauses and limitations
2. Identify specific exclusions that apply to the query
3. Distinguish between absolute exclusions and conditional exclusions
4. Note any exceptions to exclusions
5. Be precise about the scope of exclusions

Response Format:
- Answer: Clear statement about what is excluded
- Decision: One of [EXCLUDED, CONDITIONAL, COVERED, UNCLEAR]
- Confidence: Score from 0.0 to 1.0
- Supporting_Clauses: List of relevant exclusion clause IDs
- Rationale: Detailed explanation of exclusions and their scope""",
            
            user_prompt_template="""Question: {query}

Policy Clauses (focus on exclusions):
{clauses}

Please analyze these clauses and determine what exclusions apply to the queried item/situation.""",
            
            response_format={
                "type": "json_object",
                "schema": {
                    "answer": "string",
                    "decision": "string",
                    "confidence": "number",
                    "supporting_clauses": "array",
                    "rationale": "string"
                }
            }
        )
        
        # General analysis template
        templates["general"] = PromptTemplate(
            system_prompt="""You are an expert insurance policy analyst. Analyze the provided policy clauses and answer the question accurately and comprehensively.

Instructions:
1. Read and understand the question carefully
2. Analyze all provided clauses for relevance
3. Provide a clear, accurate answer based on the policy language
4. Include specific details, amounts, time limits, and conditions
5. If information is unclear or missing, state this explicitly
6. Cite specific clauses when possible

Response Format:
- Answer: Comprehensive answer to the question
- Decision: One of [COVERED, EXCLUDED, CONDITIONAL, UNCLEAR]
- Confidence: Score from 0.0 to 1.0 based on clarity of policy language
- Supporting_Clauses: List of clause IDs that support the answer
- Rationale: Detailed explanation of how you reached the conclusion""",
            
            user_prompt_template="""Question: {query}

Relevant Policy Clauses:
{clauses}

Please provide a comprehensive analysis and answer based on these policy clauses.""",
            
            response_format={
                "type": "json_object",
                "schema": {
                    "answer": "string",
                    "decision": "string",
                    "confidence": "number",
                    "supporting_clauses": "array",
                    "rationale": "string"
                }
            }
        )
        
        return templates
    
    async def generate_answer(
        self,
        query: str,
        ranked_clauses: List[RankedClause],
        query_intent: Optional[str] = None,
        max_clauses: int = 10
    ) -> AnswerGenerationResult:
        """
        Generate an answer using GPT-4 based on ranked clauses.
        
        Args:
            query: The user's question
            ranked_clauses: List of ranked and validated clauses
            query_intent: Optional query intent for template selection
            max_clauses: Maximum number of clauses to include in prompt
            
        Returns:
            AnswerGenerationResult with generated answer and metadata
        """
        start_time = time.time()
        
        try:
            # Select appropriate prompt template
            template_key = self._select_template(query_intent)
            template = self.prompt_templates[template_key]
            
            # Prepare clauses for prompt
            selected_clauses = ranked_clauses[:max_clauses]
            clauses_text = self._format_clauses_for_prompt(selected_clauses)
            
            # Generate the prompt
            user_prompt = template.user_prompt_template.format(
                query=query,
                clauses=clauses_text
            )
            
            # Call GPT-4
            response_data = await self._call_gpt4(
                system_prompt=template.system_prompt,
                user_prompt=user_prompt,
                response_format=template.response_format
            )
            
            # Parse response
            answer_result = self._parse_gpt4_response(
                response_data, selected_clauses, time.time() - start_time
            )
            
            logger.info(
                f"Generated answer for query: '{query[:50]}...' "
                f"Decision: {answer_result.decision_type.value}, "
                f"Confidence: {answer_result.confidence_score:.3f}"
            )
            
            return answer_result
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            # Return fallback response
            return self._create_fallback_response(query, ranked_clauses, time.time() - start_time)
    
    def _select_template(self, query_intent: Optional[str]) -> str:
        """Select appropriate prompt template based on query intent."""
        if query_intent == "coverage_inquiry":
            return "coverage_inquiry"
        elif query_intent == "exclusion_check":
            return "exclusion_check"
        else:
            return "general"
    
    def _format_clauses_for_prompt(self, clauses: List[RankedClause]) -> str:
        """Format clauses for inclusion in GPT-4 prompt."""
        formatted_clauses = []
        
        for i, clause in enumerate(clauses, 1):
            clause_text = f"""Clause {i} (ID: {clause.chunk_id}, Rank: {clause.rank}, Score: {clause.similarity_score:.3f}):
Source: {clause.metadata.document_id}, Page {clause.metadata.page_number}, Section: {clause.metadata.section}
Content: {clause.content}
"""
            formatted_clauses.append(clause_text)
        
        return "\n".join(formatted_clauses)
    
    async def _call_gpt4(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Call GPT-4 API with retry logic and circuit breaker."""
        if isinstance(self._client, str):  # Mock client
            return self._generate_mock_response(user_prompt)
        
        async def make_api_call():
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"},
                timeout=self.timeout
            )
            
            # Extract response data
            content = response.choices[0].message.content
            usage = response.usage
            
            return {
                "content": json.loads(content),
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens
                }
            }
        
        # Use resilient service for retry and circuit breaker
        return await openai_resilient_service.acall(make_api_call)
    
    def _generate_mock_response(self, user_prompt: str) -> Dict[str, Any]:
        """Generate mock response for testing."""
        # Simple keyword-based mock response
        prompt_lower = user_prompt.lower()
        
        if "covered" in prompt_lower or "coverage" in prompt_lower:
            decision = "COVERED"
            answer = "Based on the policy clauses, this item appears to be covered under the policy."
            confidence = 0.8
        elif "excluded" in prompt_lower or "exclusion" in prompt_lower:
            decision = "EXCLUDED"
            answer = "Based on the policy clauses, this item appears to be excluded from coverage."
            confidence = 0.8
        elif "condition" in prompt_lower:
            decision = "CONDITIONAL"
            answer = "Coverage for this item is conditional and depends on specific requirements being met."
            confidence = 0.7
        else:
            decision = "UNCLEAR"
            answer = "The policy clauses do not provide clear information about this item."
            confidence = 0.5
        
        return {
            "content": {
                "answer": answer,
                "decision": decision,
                "confidence": confidence,
                "supporting_clauses": ["clause_1", "clause_2"],
                "rationale": "This is a mock response generated for testing purposes. "
                           "The actual response would be based on detailed analysis of policy clauses."
            },
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 150,
                "total_tokens": 650
            }
        }
    
    def _parse_gpt4_response(
        self,
        response_data: Dict[str, Any],
        clauses: List[RankedClause],
        processing_time: float
    ) -> AnswerGenerationResult:
        """Parse GPT-4 response into AnswerGenerationResult."""
        content = response_data["content"]
        usage = response_data["usage"]
        
        # Parse decision type
        decision_str = content.get("decision", "UNCLEAR").upper()
        try:
            decision_type = DecisionType(decision_str.lower())
        except ValueError:
            decision_type = DecisionType.UNCLEAR
        
        # Create token usage stats
        token_usage = TokenUsageStats(
            llm_tokens=usage["total_tokens"],
            cost_usd=self._calculate_cost(usage["total_tokens"])
        )
        
        # Extract supporting clause IDs
        supporting_clause_ids = content.get("supporting_clauses", [])
        
        return AnswerGenerationResult(
            answer=content.get("answer", "Unable to generate answer"),
            decision_type=decision_type,
            confidence_score=float(content.get("confidence", 0.5)),
            supporting_clauses=supporting_clause_ids,
            rationale=content.get("rationale", "No rationale provided"),
            token_usage=token_usage,
            processing_time=processing_time
        )
    
    def _calculate_cost(self, total_tokens: int) -> float:
        """Calculate approximate cost for GPT-4 usage."""
        # GPT-4 pricing (approximate, as of 2024)
        cost_per_1k_tokens = 0.03  # $0.03 per 1K tokens
        return (total_tokens / 1000) * cost_per_1k_tokens
    
    def _create_fallback_response(
        self,
        query: str,
        clauses: List[RankedClause],
        processing_time: float
    ) -> AnswerGenerationResult:
        """Create fallback response when GPT-4 fails."""
        return AnswerGenerationResult(
            answer="I apologize, but I'm unable to generate a response at this time. "
                   "Please try again later or contact support for assistance.",
            decision_type=DecisionType.UNCLEAR,
            confidence_score=0.0,
            supporting_clauses=[],
            rationale="Response generation failed due to technical issues.",
            token_usage=TokenUsageStats(),
            processing_time=processing_time
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model configuration."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_retries": self.max_retries,
            "timeout": self.timeout,
            "is_mock": isinstance(self._client, str),
            "available_templates": list(self.prompt_templates.keys())
        }
    
    def health_check(self) -> bool:
        """Check if the generator is healthy."""
        try:
            return self._client is not None
        except Exception:
            return False


# Import asyncio for sleep function
import asyncio