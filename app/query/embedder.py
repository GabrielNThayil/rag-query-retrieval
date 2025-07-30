"""
Query embedding generation and preprocessing.
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from app.query.parser import QueryContext, Entity, EntityType
from app.embedding.pipeline import OpenAIEmbeddingClient
from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, handle_error
from app.utils.logging import LoggerMixin, log_performance_metric
from app.utils.validators import validate_embedding_vector


class QueryPreprocessor(LoggerMixin):
    """
    Preprocesses queries for optimal embedding generation.
    """
    
    def __init__(self):
        self.settings = get_settings()
        
        # Define query expansion templates
        self.expansion_templates = {
            "coverage_inquiry": [
                "What is covered by this policy regarding {entities}?",
                "Does this insurance cover {entities}?",
                "Is {entities} included in the coverage?"
            ],
            "exclusion_check": [
                "What exclusions apply to {entities}?",
                "Is {entities} excluded from coverage?",
                "What is not covered for {entities}?"
            ],
            "waiting_period": [
                "What is the waiting period for {entities}?",
                "When does coverage begin for {entities}?",
                "How long is the wait time for {entities}?"
            ],
            "claim_procedure": [
                "How to file a claim for {entities}?",
                "What is the claim process for {entities}?",
                "How to get reimbursement for {entities}?"
            ],
            "limit_inquiry": [
                "What are the coverage limits for {entities}?",
                "What is the maximum amount covered for {entities}?",
                "Are there sub-limits for {entities}?"
            ]
        }
        
        # Medical terminology normalization
        self.medical_synonyms = {
            "surgery": ["operation", "procedure", "surgical treatment"],
            "treatment": ["therapy", "medical care", "healthcare"],
            "condition": ["disease", "illness", "disorder", "ailment"],
            "medication": ["medicine", "drug", "pharmaceutical", "prescription"],
            "diagnosis": ["medical diagnosis", "clinical diagnosis", "assessment"],
            "hospital": ["medical facility", "healthcare facility", "medical center"],
            "doctor": ["physician", "medical doctor", "healthcare provider"],
            "emergency": ["urgent care", "emergency care", "critical care"]
        }
    
    def preprocess_query(self, query_context: QueryContext) -> Dict[str, Any]:
        """
        Preprocess query for optimal embedding generation.
        
        Args:
            query_context: Parsed query context
            
        Returns:
            Dict containing preprocessed query variants
        """
        try:
            self.logger.info(f"Preprocessing query: '{query_context.query[:50]}...'")
            
            # Original query
            original_query = query_context.query
            
            # Normalize query
            normalized_query = self._normalize_query(original_query)
            
            # Expand query with synonyms
            expanded_query = self._expand_with_synonyms(normalized_query, query_context.entities)
            
            # Generate intent-specific variants
            intent_variants = self._generate_intent_variants(query_context)
            
            # Create entity-focused queries
            entity_queries = self._create_entity_focused_queries(query_context)
            
            # Generate keyword-based query
            keyword_query = self._create_keyword_query(query_context.keywords)
            
            result = {
                "original": original_query,
                "normalized": normalized_query,
                "expanded": expanded_query,
                "intent_variants": intent_variants,
                "entity_queries": entity_queries,
                "keyword_query": keyword_query,
                "primary_query": self._select_primary_query(
                    normalized_query, expanded_query, intent_variants
                )
            }
            
            self.logger.info(f"Generated {len(intent_variants)} intent variants and "
                           f"{len(entity_queries)} entity queries")
            
            return result
            
        except Exception as e:
            error = handle_error(e, {"query": query_context.query[:100]})
            self.logger.error(f"Query preprocessing failed: {error}")
            raise error
    
    def _normalize_query(self, query: str) -> str:
        """Normalize query text."""
        # Convert to lowercase
        normalized = query.lower()
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        # Expand contractions
        contractions = {
            "don't": "do not",
            "doesn't": "does not",
            "won't": "will not",
            "can't": "cannot",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not",
            "haven't": "have not",
            "hasn't": "has not",
            "hadn't": "had not",
            "wouldn't": "would not",
            "couldn't": "could not",
            "shouldn't": "should not"
        }
        
        for contraction, expansion in contractions.items():
            normalized = normalized.replace(contraction, expansion)
        
        # Normalize medical terms
        medical_normalizations = {
            "pre-existing": "preexisting",
            "co-pay": "copay",
            "co-payment": "copayment",
            "out-of-pocket": "out of pocket",
            "in-patient": "inpatient",
            "out-patient": "outpatient"
        }
        
        for term, normalized_term in medical_normalizations.items():
            normalized = normalized.replace(term, normalized_term)
        
        return normalized
    
    def _expand_with_synonyms(self, query: str, entities: List[Entity]) -> str:
        """Expand query with medical synonyms."""
        expanded = query
        
        # Add synonyms for medical entities
        for entity in entities:
            if entity.entity_type in [EntityType.MEDICAL_CONDITION, EntityType.TREATMENT_TYPE]:
                entity_text = entity.text.lower()
                
                # Find synonyms
                for base_term, synonyms in self.medical_synonyms.items():
                    if base_term in entity_text:
                        # Add synonyms to the query
                        synonym_text = " ".join(synonyms[:2])  # Limit to 2 synonyms
                        expanded += f" {synonym_text}"
        
        return expanded
    
    def _generate_intent_variants(self, query_context: QueryContext) -> List[str]:
        """Generate intent-specific query variants."""
        intent = query_context.intent.value
        entities = query_context.entities
        
        if intent not in self.expansion_templates:
            return []
        
        variants = []
        templates = self.expansion_templates[intent]
        
        # Extract entity text for templates
        entity_texts = []
        for entity in entities:
            if entity.entity_type in [
                EntityType.MEDICAL_CONDITION, 
                EntityType.TREATMENT_TYPE,
                EntityType.COVERAGE_TYPE
            ]:
                entity_texts.append(entity.text)
        
        if not entity_texts:
            entity_texts = ["this treatment"]  # Default placeholder
        
        # Generate variants
        for template in templates:
            for entity_text in entity_texts[:2]:  # Limit to 2 entities
                variant = template.format(entities=entity_text)
                variants.append(variant)
        
        return variants[:3]  # Limit to 3 variants
    
    def _create_entity_focused_queries(self, query_context: QueryContext) -> List[str]:
        """Create queries focused on specific entities."""
        entity_queries = []
        
        for entity in query_context.entities:
            if entity.entity_type in [
                EntityType.MEDICAL_CONDITION,
                EntityType.TREATMENT_TYPE,
                EntityType.COVERAGE_TYPE
            ]:
                # Create focused query
                focused_query = f"insurance coverage for {entity.text}"
                entity_queries.append(focused_query)
                
                # Add context-specific query
                if query_context.intent.value == "coverage_inquiry":
                    context_query = f"does policy cover {entity.text}"
                    entity_queries.append(context_query)
                elif query_context.intent.value == "exclusion_check":
                    context_query = f"is {entity.text} excluded from coverage"
                    entity_queries.append(context_query)
        
        return entity_queries[:5]  # Limit to 5 entity queries
    
    def _create_keyword_query(self, keywords: List[str]) -> str:
        """Create a query from extracted keywords."""
        if not keywords:
            return ""
        
        # Filter and prioritize keywords
        important_keywords = []
        for keyword in keywords:
            if len(keyword) > 2 and keyword not in ["policy", "insurance", "coverage"]:
                important_keywords.append(keyword)
        
        if not important_keywords:
            important_keywords = keywords[:5]
        
        return " ".join(important_keywords[:8])  # Limit to 8 keywords
    
    def _select_primary_query(
        self, 
        normalized: str, 
        expanded: str, 
        intent_variants: List[str]
    ) -> str:
        """Select the primary query for embedding."""
        # Prefer expanded query if it's not too long
        if len(expanded.split()) <= 20:
            return expanded
        
        # Use best intent variant if available
        if intent_variants:
            return intent_variants[0]
        
        # Fall back to normalized query
        return normalized


class QueryEmbedder(LoggerMixin):
    """
    Generates embeddings for queries with preprocessing and optimization.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.embedding_client = OpenAIEmbeddingClient()
        self.preprocessor = QueryPreprocessor()
        self.embedding_cache = {}  # Simple cache for query embeddings
    
    async def embed_query(
        self, 
        query_context: QueryContext,
        use_preprocessing: bool = True,
        cache_embeddings: bool = True
    ) -> QueryContext:
        """
        Generate embedding for a query with preprocessing.
        
        Args:
            query_context: Parsed query context
            use_preprocessing: Whether to preprocess the query
            cache_embeddings: Whether to cache embeddings
            
        Returns:
            QueryContext with embedding added
        """
        try:
            self.logger.info(f"Generating embedding for query: '{query_context.query[:50]}...'")
            
            # Check cache first
            cache_key = query_context.query
            if cache_embeddings and cache_key in self.embedding_cache:
                self.logger.info("Using cached query embedding")
                query_context.embedding = self.embedding_cache[cache_key]
                return query_context
            
            # Preprocess query if requested
            if use_preprocessing:
                preprocessed = self.preprocessor.preprocess_query(query_context)
                query_to_embed = preprocessed["primary_query"]
            else:
                query_to_embed = query_context.query
            
            # Generate embedding
            start_time = datetime.utcnow()
            embedding = await self.embedding_client.generate_single_embedding(query_to_embed)
            duration = (datetime.utcnow() - start_time).total_seconds()
            
            # Validate embedding
            expected_dim = self.embedding_client.get_embedding_dimension()
            validate_embedding_vector(embedding, expected_dim)
            
            # Add to context
            query_context.embedding = embedding
            
            # Cache embedding
            if cache_embeddings:
                self.embedding_cache[cache_key] = embedding
            
            self.logger.info(f"Query embedding generated in {duration:.2f}s")
            log_performance_metric("query_embedding_duration", duration, "seconds")
            
            return query_context
            
        except Exception as e:
            error = handle_error(e, {"query": query_context.query[:100]})
            self.logger.error(f"Query embedding failed: {error}")
            raise error
    
    async def embed_multiple_queries(
        self, 
        query_contexts: List[QueryContext],
        use_preprocessing: bool = True
    ) -> List[QueryContext]:
        """
        Generate embeddings for multiple queries efficiently.
        
        Args:
            query_contexts: List of query contexts
            use_preprocessing: Whether to preprocess queries
            
        Returns:
            List of query contexts with embeddings
        """
        try:
            self.logger.info(f"Generating embeddings for {len(query_contexts)} queries")
            
            # Prepare queries for batch embedding
            queries_to_embed = []
            for context in query_contexts:
                if use_preprocessing:
                    preprocessed = self.preprocessor.preprocess_query(context)
                    query_to_embed = preprocessed["primary_query"]
                else:
                    query_to_embed = context.query
                queries_to_embed.append(query_to_embed)
            
            # Generate embeddings in batch
            embeddings, usage_stats = await self.embedding_client.generate_embeddings(
                queries_to_embed
            )
            
            # Add embeddings to contexts
            for context, embedding in zip(query_contexts, embeddings):
                context.embedding = embedding
                # Cache the embedding
                self.embedding_cache[context.query] = embedding
            
            self.logger.info(f"Generated {len(embeddings)} query embeddings")
            log_performance_metric("batch_query_embeddings", len(embeddings), "embeddings")
            
            return query_contexts
            
        except Exception as e:
            error = handle_error(e, {"query_count": len(query_contexts)})
            self.logger.error(f"Batch query embedding failed: {error}")
            raise error
    
    async def embed_query_variants(self, query_context: QueryContext) -> Dict[str, List[float]]:
        """
        Generate embeddings for all query variants.
        
        Args:
            query_context: Parsed query context
            
        Returns:
            Dict mapping variant names to embeddings
        """
        try:
            self.logger.info("Generating embeddings for query variants")
            
            # Preprocess to get variants
            preprocessed = self.preprocessor.preprocess_query(query_context)
            
            # Collect all variants
            variants = {
                "original": preprocessed["original"],
                "normalized": preprocessed["normalized"],
                "expanded": preprocessed["expanded"],
                "keyword_query": preprocessed["keyword_query"]
            }
            
            # Add intent variants
            for i, variant in enumerate(preprocessed["intent_variants"]):
                variants[f"intent_variant_{i}"] = variant
            
            # Add entity queries
            for i, entity_query in enumerate(preprocessed["entity_queries"]):
                variants[f"entity_query_{i}"] = entity_query
            
            # Filter out empty variants
            variants = {k: v for k, v in variants.items() if v and v.strip()}
            
            # Generate embeddings for all variants
            variant_texts = list(variants.values())
            embeddings, _ = await self.embedding_client.generate_embeddings(variant_texts)
            
            # Map embeddings back to variant names
            variant_embeddings = {}
            for (variant_name, variant_text), embedding in zip(variants.items(), embeddings):
                variant_embeddings[variant_name] = embedding
            
            self.logger.info(f"Generated embeddings for {len(variant_embeddings)} query variants")
            
            return variant_embeddings
            
        except Exception as e:
            error = handle_error(e, {"query": query_context.query[:100]})
            self.logger.error(f"Query variant embedding failed: {error}")
            raise error
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """Get embedding statistics."""
        return {
            "cached_embeddings": len(self.embedding_cache),
            "embedding_dimension": self.embedding_client.get_embedding_dimension(),
            "embedding_model": self.embedding_client.config.embedding_model
        }
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self.embedding_cache.clear()
        self.logger.info("Query embedding cache cleared")
    
    async def optimize_query_for_retrieval(self, query_context: QueryContext) -> str:
        """
        Optimize query text specifically for retrieval.
        
        Args:
            query_context: Parsed query context
            
        Returns:
            Optimized query string
        """
        try:
            # Start with preprocessed query
            preprocessed = self.preprocessor.preprocess_query(query_context)
            base_query = preprocessed["normalized"]
            
            # Add entity-specific terms
            entity_terms = []
            for entity in query_context.entities:
                if entity.entity_type in [
                    EntityType.MEDICAL_CONDITION,
                    EntityType.TREATMENT_TYPE,
                    EntityType.COVERAGE_TYPE
                ]:
                    entity_terms.append(entity.text)
            
            # Add intent-specific terms
            intent_terms = {
                "coverage_inquiry": ["coverage", "covered", "benefits"],
                "exclusion_check": ["exclusion", "excluded", "not covered"],
                "waiting_period": ["waiting period", "effective date", "when"],
                "claim_procedure": ["claim", "procedure", "process", "how to"],
                "limit_inquiry": ["limit", "maximum", "cap", "amount"]
            }
            
            intent_keywords = intent_terms.get(query_context.intent.value, [])
            
            # Combine terms
            all_terms = [base_query] + entity_terms + intent_keywords
            optimized_query = " ".join(all_terms)
            
            # Limit length
            words = optimized_query.split()
            if len(words) > 15:
                optimized_query = " ".join(words[:15])
            
            return optimized_query
            
        except Exception as e:
            self.logger.error(f"Query optimization failed: {e}")
            return query_context.query  # Fallback to original query