"""
Query parsing and intent classification using GPT-4.
"""
import json
import re
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, asdict
from datetime import datetime

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, validator

from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, ExternalServiceError, handle_error
from app.utils.logging import LoggerMixin, log_performance_metric, log_token_usage
from app.utils.validators import validate_question


class QueryIntent(str, Enum):
    """Possible query intents for insurance/legal documents."""
    COVERAGE_INQUIRY = "coverage_inquiry"
    EXCLUSION_CHECK = "exclusion_check"
    WAITING_PERIOD = "waiting_period"
    CLAIM_PROCEDURE = "claim_procedure"
    PREMIUM_INFORMATION = "premium_information"
    POLICY_TERMS = "policy_terms"
    BENEFIT_DETAILS = "benefit_details"
    ELIGIBILITY_CHECK = "eligibility_check"
    LIMIT_INQUIRY = "limit_inquiry"
    DEFINITION_REQUEST = "definition_request"
    GENERAL_QUESTION = "general_question"


class QueryComplexity(str, Enum):
    """Query complexity levels."""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class EntityType(str, Enum):
    """Types of entities that can be extracted from queries."""
    MEDICAL_CONDITION = "medical_condition"
    TREATMENT_TYPE = "treatment_type"
    TIME_PERIOD = "time_period"
    MONETARY_AMOUNT = "monetary_amount"
    AGE = "age"
    LOCATION = "location"
    POLICY_TYPE = "policy_type"
    COVERAGE_TYPE = "coverage_type"
    PERSON = "person"
    DATE = "date"


@dataclass
class Entity:
    """Represents an extracted entity from a query."""
    text: str
    entity_type: EntityType
    confidence: float
    start_pos: int
    end_pos: int
    normalized_value: Optional[str] = None


@dataclass
class QueryContext:
    """Context information for query processing."""
    query: str
    intent: QueryIntent
    entities: List[Entity]
    complexity: QueryComplexity
    confidence: float
    keywords: List[str]
    filters: Dict[str, Any]
    embedding: Optional[List[float]] = None
    processing_time: Optional[float] = None


class QueryParsingRequest(BaseModel):
    """Request model for query parsing."""
    query: str = Field(..., description="The user's question")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional context")
    
    @validator("query")
    def validate_query_text(cls, v):
        return validate_question(v)


class QueryParsingResponse(BaseModel):
    """Response model for query parsing."""
    intent: str = Field(..., description="Classified intent")
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Extracted entities")
    complexity: str = Field(..., description="Query complexity level")
    confidence: float = Field(..., description="Classification confidence")
    keywords: List[str] = Field(default_factory=list, description="Extracted keywords")
    filters: Dict[str, Any] = Field(default_factory=dict, description="Search filters")
    reasoning: str = Field(..., description="Explanation of classification")


class GPTQueryParser(LoggerMixin):
    """
    GPT-4 powered query parser for intent classification and entity extraction.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.config = self.settings.openai
        self.client = AsyncOpenAI(api_key=self.config.api_key)
        
        # Define the system prompt for query parsing
        self.system_prompt = self._create_system_prompt()
    
    def _create_system_prompt(self) -> str:
        """Create the system prompt for GPT-4 query parsing."""
        return """You are an expert AI assistant specialized in analyzing queries about insurance, legal, HR, and compliance documents. Your task is to parse user questions and extract structured information.

For each query, you must:
1. Classify the intent from these categories:
   - coverage_inquiry: Questions about what is covered
   - exclusion_check: Questions about what is excluded
   - waiting_period: Questions about waiting periods
   - claim_procedure: Questions about how to make claims
   - premium_information: Questions about costs and premiums
   - policy_terms: Questions about policy terms and conditions
   - benefit_details: Questions about specific benefits
   - eligibility_check: Questions about eligibility criteria
   - limit_inquiry: Questions about coverage limits
   - definition_request: Questions asking for definitions
   - general_question: General questions not fitting other categories

2. Extract entities with these types:
   - medical_condition: Diseases, conditions, symptoms
   - treatment_type: Medical procedures, treatments
   - time_period: Durations, waiting periods
   - monetary_amount: Money amounts, limits
   - age: Age references
   - location: Geographic locations
   - policy_type: Types of insurance policies
   - coverage_type: Types of coverage
   - person: People references (insured, beneficiary)
   - date: Specific dates

3. Assess complexity:
   - simple: Single concept, straightforward
   - moderate: Multiple concepts, some complexity
   - complex: Multiple interrelated concepts, complex logic

4. Provide confidence score (0.0-1.0)
5. Extract relevant keywords
6. Generate search filters for document retrieval
7. Explain your reasoning

Respond in JSON format matching this schema:
{
  "intent": "string",
  "entities": [{"text": "string", "entity_type": "string", "confidence": 0.0, "start_pos": 0, "end_pos": 0, "normalized_value": "string"}],
  "complexity": "string",
  "confidence": 0.0,
  "keywords": ["string"],
  "filters": {"key": "value"},
  "reasoning": "string"
}

Focus on insurance, legal, HR, and compliance contexts. Be precise and thorough."""
    
    async def parse_query(self, query: str, context: Optional[Dict[str, Any]] = None) -> QueryContext:
        """
        Parse a query to extract intent, entities, and other structured information.
        
        Args:
            query: The user's question
            context: Optional additional context
            
        Returns:
            QueryContext with parsed information
        """
        try:
            self.logger.info(f"Parsing query: '{query[:100]}...'")
            
            # Validate query
            validated_query = validate_question(query)
            
            # Prepare messages
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Parse this query: {validated_query}"}
            ]
            
            # Add context if provided
            if context:
                context_str = f"Additional context: {json.dumps(context, indent=2)}"
                messages.append({"role": "user", "content": context_str})
            
            # Call GPT-4
            start_time = datetime.utcnow()
            response = await self.client.chat.completions.create(
                model=self.config.chat_model,
                messages=messages,
                temperature=0.1,  # Low temperature for consistent parsing
                max_tokens=1000,
                timeout=self.config.timeout_seconds
            )
            
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            
            # Extract and parse response
            response_text = response.choices[0].message.content
            
            # Log token usage
            if response.usage:
                log_token_usage(
                    "query_parsing",
                    response.usage.total_tokens,
                    self._calculate_cost(response.usage.total_tokens),
                    self.config.chat_model
                )
            
            # Parse JSON response
            try:
                parsed_response = json.loads(response_text)
            except json.JSONDecodeError as e:
                # Try to extract JSON from response if it's wrapped in text
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    parsed_response = json.loads(json_match.group())
                else:
                    raise RAGSystemError(
                        f"Failed to parse GPT response as JSON: {str(e)}",
                        ErrorCode.LLM_INVALID_RESPONSE,
                        details={"response": response_text[:500]}
                    )
            
            # Convert to QueryContext
            query_context = self._convert_to_query_context(
                validated_query, parsed_response, processing_time
            )
            
            self.logger.info(f"Query parsed successfully: intent={query_context.intent}, "
                           f"entities={len(query_context.entities)}, "
                           f"complexity={query_context.complexity}")
            
            log_performance_metric("query_parsing_duration", processing_time, "seconds")
            
            return query_context
            
        except Exception as e:
            error = handle_error(e, {"query": query[:100]})
            self.logger.error(f"Query parsing failed: {error}")
            
            if isinstance(e, (json.JSONDecodeError, KeyError)):
                raise RAGSystemError(
                    f"Failed to parse GPT response: {str(e)}",
                    ErrorCode.LLM_INVALID_RESPONSE,
                    cause=e
                )
            else:
                raise ExternalServiceError(
                    f"Query parsing failed: {str(e)}",
                    "openai",
                    ErrorCode.QUERY_PARSING_FAILED,
                    cause=e
                )
    
    def _convert_to_query_context(
        self, 
        query: str, 
        parsed_response: Dict[str, Any], 
        processing_time: float
    ) -> QueryContext:
        """Convert parsed response to QueryContext object."""
        # Extract entities
        entities = []
        for entity_data in parsed_response.get("entities", []):
            entity = Entity(
                text=entity_data["text"],
                entity_type=EntityType(entity_data["entity_type"]),
                confidence=entity_data.get("confidence", 0.0),
                start_pos=entity_data.get("start_pos", 0),
                end_pos=entity_data.get("end_pos", 0),
                normalized_value=entity_data.get("normalized_value")
            )
            entities.append(entity)
        
        # Create QueryContext
        return QueryContext(
            query=query,
            intent=QueryIntent(parsed_response["intent"]),
            entities=entities,
            complexity=QueryComplexity(parsed_response["complexity"]),
            confidence=parsed_response["confidence"],
            keywords=parsed_response.get("keywords", []),
            filters=parsed_response.get("filters", {}),
            processing_time=processing_time
        )
    
    def _calculate_cost(self, tokens: int) -> float:
        """Calculate cost for GPT-4 usage."""
        # GPT-4 pricing (approximate)
        cost_per_1k_tokens = 0.03  # $0.03 per 1K tokens
        return (tokens / 1000) * cost_per_1k_tokens
    
    async def batch_parse_queries(self, queries: List[str]) -> List[QueryContext]:
        """Parse multiple queries in batch."""
        self.logger.info(f"Batch parsing {len(queries)} queries")
        
        results = []
        for query in queries:
            try:
                result = await self.parse_query(query)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to parse query '{query[:50]}...': {e}")
                # Create fallback QueryContext
                fallback = QueryContext(
                    query=query,
                    intent=QueryIntent.GENERAL_QUESTION,
                    entities=[],
                    complexity=QueryComplexity.SIMPLE,
                    confidence=0.0,
                    keywords=[],
                    filters={}
                )
                results.append(fallback)
        
        return results


class RuleBasedQueryParser(LoggerMixin):
    """
    Rule-based query parser as fallback for GPT-4.
    """
    
    def __init__(self):
        self.intent_patterns = {
            QueryIntent.COVERAGE_INQUIRY: [
                r'\b(cover|coverage|covered|include|included)\b',
                r'\b(what.*cover|does.*cover|is.*covered)\b',
                r'\b(benefit|benefits)\b'
            ],
            QueryIntent.EXCLUSION_CHECK: [
                r'\b(exclude|excluded|exclusion|not covered)\b',
                r'\b(what.*not.*cover|does.*not.*cover)\b',
                r'\b(exception|exceptions)\b'
            ],
            QueryIntent.WAITING_PERIOD: [
                r'\b(waiting period|wait|waiting time)\b',
                r'\b(how long.*wait|when.*cover)\b',
                r'\b(effective.*date|start.*cover)\b'
            ],
            QueryIntent.CLAIM_PROCEDURE: [
                r'\b(claim|claims|file.*claim|submit.*claim)\b',
                r'\b(how.*claim|procedure|process)\b',
                r'\b(reimburs|reimburse)\b'
            ],
            QueryIntent.PREMIUM_INFORMATION: [
                r'\b(premium|cost|price|fee|payment)\b',
                r'\b(how much|what.*cost|expensive)\b',
                r'\b(monthly|annual|yearly)\b'
            ],
            QueryIntent.LIMIT_INQUIRY: [
                r'\b(limit|limits|maximum|max|cap)\b',
                r'\b(how much.*cover|coverage.*amount)\b',
                r'\b(sub-limit|sublimit)\b'
            ],
            QueryIntent.DEFINITION_REQUEST: [
                r'\b(what is|what does.*mean|define|definition)\b',
                r'\b(meaning|means)\b'
            ]
        }
        
        self.entity_patterns = {
            EntityType.MEDICAL_CONDITION: [
                r'\b(cancer|diabetes|heart|surgery|disease|condition|illness)\b',
                r'\b(medical|health|treatment)\b'
            ],
            EntityType.TIME_PERIOD: [
                r'\b(\d+\s*(day|week|month|year)s?)\b',
                r'\b(immediately|instant|annual|monthly)\b'
            ],
            EntityType.MONETARY_AMOUNT: [
                r'\$[\d,]+(?:\.\d{2})?',
                r'₹[\d,]+(?:\.\d{2})?',
                r'\b\d+\s*(lakh|crore|thousand|million)\b'
            ]
        }
    
    def parse_query(self, query: str) -> QueryContext:
        """Parse query using rule-based approach."""
        self.logger.info(f"Rule-based parsing: '{query[:50]}...'")
        
        query_lower = query.lower()
        
        # Classify intent
        intent = self._classify_intent(query_lower)
        
        # Extract entities
        entities = self._extract_entities(query)
        
        # Determine complexity
        complexity = self._assess_complexity(query, entities)
        
        # Extract keywords
        keywords = self._extract_keywords(query)
        
        # Generate filters
        filters = self._generate_filters(entities, keywords)
        
        return QueryContext(
            query=query,
            intent=intent,
            entities=entities,
            complexity=complexity,
            confidence=0.7,  # Lower confidence for rule-based
            keywords=keywords,
            filters=filters
        )
    
    def _classify_intent(self, query_lower: str) -> QueryIntent:
        """Classify intent using pattern matching."""
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    return intent
        
        return QueryIntent.GENERAL_QUESTION
    
    def _extract_entities(self, query: str) -> List[Entity]:
        """Extract entities using pattern matching."""
        entities = []
        
        for entity_type, patterns in self.entity_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, query, re.IGNORECASE)
                for match in matches:
                    entity = Entity(
                        text=match.group(),
                        entity_type=entity_type,
                        confidence=0.8,
                        start_pos=match.start(),
                        end_pos=match.end()
                    )
                    entities.append(entity)
        
        return entities
    
    def _assess_complexity(self, query: str, entities: List[Entity]) -> QueryComplexity:
        """Assess query complexity."""
        word_count = len(query.split())
        entity_count = len(entities)
        
        if word_count > 20 or entity_count > 3:
            return QueryComplexity.COMPLEX
        elif word_count > 10 or entity_count > 1:
            return QueryComplexity.MODERATE
        else:
            return QueryComplexity.SIMPLE
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract keywords from query."""
        # Simple keyword extraction
        words = re.findall(r'\b\w+\b', query.lower())
        
        # Filter out common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'what', 'when', 'where', 'why', 'how', 'this', 'that', 'these', 'those'
        }
        
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        return keywords[:10]  # Limit to top 10 keywords
    
    def _generate_filters(self, entities: List[Entity], keywords: List[str]) -> Dict[str, Any]:
        """Generate search filters based on entities and keywords."""
        filters = {}
        
        # Add entity-based filters
        for entity in entities:
            if entity.entity_type == EntityType.MEDICAL_CONDITION:
                filters['medical_keywords'] = filters.get('medical_keywords', [])
                filters['medical_keywords'].append(entity.text.lower())
            elif entity.entity_type == EntityType.TIME_PERIOD:
                filters['time_related'] = True
        
        # Add keyword-based filters
        if any(kw in ['premium', 'cost', 'price'] for kw in keywords):
            filters['financial_content'] = True
        
        if any(kw in ['claim', 'procedure', 'process'] for kw in keywords):
            filters['procedural_content'] = True
        
        return filters


class HybridQueryParser(LoggerMixin):
    """
    Hybrid parser that combines GPT-4 and rule-based approaches.
    """
    
    def __init__(self):
        self.gpt_parser = GPTQueryParser()
        self.rule_parser = RuleBasedQueryParser()
    
    async def parse_query(
        self, 
        query: str, 
        context: Optional[Dict[str, Any]] = None,
        use_fallback: bool = True
    ) -> QueryContext:
        """
        Parse query using hybrid approach.
        
        Args:
            query: The user's question
            context: Optional additional context
            use_fallback: Whether to use rule-based fallback on GPT failure
            
        Returns:
            QueryContext with parsed information
        """
        try:
            # Try GPT-4 first
            return await self.gpt_parser.parse_query(query, context)
            
        except Exception as e:
            self.logger.warning(f"GPT parsing failed: {e}")
            
            if use_fallback:
                self.logger.info("Falling back to rule-based parsing")
                return self.rule_parser.parse_query(query)
            else:
                raise e