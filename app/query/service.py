"""
Complete query processing service that integrates parsing, embedding, and optimization.
"""
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from app.query.parser import HybridQueryParser, QueryContext, QueryIntent
from app.query.embedder import QueryEmbedder
from app.models import ProcessingMetrics
from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, handle_error, ErrorCollector
from app.utils.logging import LoggerMixin, log_performance_metric, log_function_call
from app.utils.validators import validate_question


class QueryProcessingService(LoggerMixin):
    """
    Complete query processing service that orchestrates parsing and embedding.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.parser = HybridQueryParser()
        self.embedder = QueryEmbedder()
        self.error_collector = ErrorCollector()
        
        # Query processing statistics
        self.processing_stats = {
            "total_queries": 0,
            "successful_parses": 0,
            "successful_embeddings": 0,
            "cache_hits": 0,
            "average_processing_time": 0.0
        }
    
    async def process_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        generate_embedding: bool = True,
        use_preprocessing: bool = True,
        use_fallback: bool = True
    ) -> QueryContext:
        """
        Process a single query through the complete pipeline.
        
        Args:
            query: The user's question
            context: Optional additional context
            generate_embedding: Whether to generate embedding
            use_preprocessing: Whether to preprocess for embedding
            use_fallback: Whether to use rule-based fallback
            
        Returns:
            QueryContext with parsed information and embedding
        """
        start_time = datetime.utcnow()
        
        try:
            self.logger.info(f"Processing query: '{query[:100]}...'")
            
            # Log function call
            log_function_call("process_query", {
                "query_length": len(query),
                "has_context": context is not None,
                "generate_embedding": generate_embedding,
                "use_preprocessing": use_preprocessing
            })
            
            # Validate query
            validated_query = validate_question(query)
            
            # Step 1: Parse query
            self.logger.info("Parsing query for intent and entities")
            query_context = await self.parser.parse_query(
                validated_query, 
                context=context,
                use_fallback=use_fallback
            )
            
            self.processing_stats["successful_parses"] += 1
            
            # Step 2: Generate embedding if requested
            if generate_embedding:
                self.logger.info("Generating query embedding")
                query_context = await self.embedder.embed_query(
                    query_context,
                    use_preprocessing=use_preprocessing,
                    cache_embeddings=True
                )
                self.processing_stats["successful_embeddings"] += 1
            
            # Step 3: Calculate processing metrics
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            query_context.processing_time = processing_time
            
            # Update statistics
            self.processing_stats["total_queries"] += 1
            self._update_average_processing_time(processing_time)
            
            self.logger.info(f"Query processing completed in {processing_time:.2f}s: "
                           f"intent={query_context.intent}, "
                           f"entities={len(query_context.entities)}, "
                           f"complexity={query_context.complexity}")
            
            log_performance_metric("query_processing_duration", processing_time, "seconds")
            
            return query_context
            
        except Exception as e:
            error = handle_error(e, {"query": query[:100]})
            self.logger.error(f"Query processing failed: {error}")
            self.error_collector.add_error(error)
            raise error
    
    async def process_multiple_queries(
        self,
        queries: List[str],
        context: Optional[Dict[str, Any]] = None,
        generate_embeddings: bool = True,
        max_concurrent: int = 5
    ) -> List[QueryContext]:
        """
        Process multiple queries concurrently.
        
        Args:
            queries: List of user questions
            context: Optional shared context
            generate_embeddings: Whether to generate embeddings
            max_concurrent: Maximum concurrent processing
            
        Returns:
            List of processed query contexts
        """
        try:
            self.logger.info(f"Processing {len(queries)} queries concurrently")
            
            semaphore = asyncio.Semaphore(max_concurrent)
            
            async def process_single(query: str) -> QueryContext:
                async with semaphore:
                    try:
                        return await self.process_query(
                            query,
                            context=context,
                            generate_embedding=generate_embeddings
                        )
                    except Exception as e:
                        self.logger.error(f"Failed to process query '{query[:50]}...': {e}")
                        # Return fallback context
                        return QueryContext(
                            query=query,
                            intent=QueryIntent.GENERAL_QUESTION,
                            entities=[],
                            complexity="simple",
                            confidence=0.0,
                            keywords=[],
                            filters={}
                        )
            
            tasks = [process_single(query) for query in queries]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle any exceptions
            processed_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    self.logger.error(f"Query {i} processing failed: {result}")
                    # Create fallback context
                    fallback = QueryContext(
                        query=queries[i] if i < len(queries) else "unknown",
                        intent=QueryIntent.GENERAL_QUESTION,
                        entities=[],
                        complexity="simple",
                        confidence=0.0,
                        keywords=[],
                        filters={}
                    )
                    processed_results.append(fallback)
                else:
                    processed_results.append(result)
            
            self.logger.info(f"Completed processing {len(processed_results)} queries")
            return processed_results
            
        except Exception as e:
            error = handle_error(e, {"query_count": len(queries)})
            self.logger.error(f"Batch query processing failed: {error}")
            raise error
    
    async def analyze_query_batch(
        self,
        queries: List[str]
    ) -> Dict[str, Any]:
        """
        Analyze a batch of queries for insights and patterns.
        
        Args:
            queries: List of queries to analyze
            
        Returns:
            Analysis results
        """
        try:
            self.logger.info(f"Analyzing batch of {len(queries)} queries")
            
            # Process all queries
            query_contexts = await self.process_multiple_queries(
                queries, 
                generate_embeddings=False  # Skip embeddings for analysis
            )
            
            # Analyze patterns
            analysis = {
                "total_queries": len(queries),
                "intent_distribution": self._analyze_intent_distribution(query_contexts),
                "complexity_distribution": self._analyze_complexity_distribution(query_contexts),
                "entity_analysis": self._analyze_entities(query_contexts),
                "keyword_analysis": self._analyze_keywords(query_contexts),
                "confidence_stats": self._analyze_confidence(query_contexts),
                "processing_stats": self.processing_stats.copy()
            }
            
            self.logger.info("Query batch analysis completed")
            return analysis
            
        except Exception as e:
            error = handle_error(e, {"query_count": len(queries)})
            self.logger.error(f"Query batch analysis failed: {error}")
            raise error
    
    async def optimize_query_for_search(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Optimize a query specifically for search operations.
        
        Args:
            query: Original query
            context: Optional context
            
        Returns:
            Optimization results with multiple query variants
        """
        try:
            self.logger.info(f"Optimizing query for search: '{query[:50]}...'")
            
            # Process query
            query_context = await self.process_query(
                query, 
                context=context,
                generate_embedding=True
            )
            
            # Generate optimized query
            optimized_query = await self.embedder.optimize_query_for_retrieval(query_context)
            
            # Generate query variants with embeddings
            variant_embeddings = await self.embedder.embed_query_variants(query_context)
            
            # Create search filters
            search_filters = self._create_search_filters(query_context)
            
            optimization_result = {
                "original_query": query,
                "optimized_query": optimized_query,
                "query_context": query_context,
                "variant_embeddings": variant_embeddings,
                "search_filters": search_filters,
                "search_strategy": self._recommend_search_strategy(query_context)
            }
            
            self.logger.info("Query optimization completed")
            return optimization_result
            
        except Exception as e:
            error = handle_error(e, {"query": query[:100]})
            self.logger.error(f"Query optimization failed: {error}")
            raise error
    
    def _analyze_intent_distribution(self, query_contexts: List[QueryContext]) -> Dict[str, Any]:
        """Analyze intent distribution in query batch."""
        intent_counts = {}
        for context in query_contexts:
            intent = context.intent.value
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
        
        total = len(query_contexts)
        intent_percentages = {
            intent: (count / total) * 100 
            for intent, count in intent_counts.items()
        }
        
        return {
            "counts": intent_counts,
            "percentages": intent_percentages,
            "most_common": max(intent_counts.items(), key=lambda x: x[1]) if intent_counts else None
        }
    
    def _analyze_complexity_distribution(self, query_contexts: List[QueryContext]) -> Dict[str, Any]:
        """Analyze complexity distribution in query batch."""
        complexity_counts = {}
        for context in query_contexts:
            complexity = context.complexity.value
            complexity_counts[complexity] = complexity_counts.get(complexity, 0) + 1
        
        total = len(query_contexts)
        complexity_percentages = {
            complexity: (count / total) * 100 
            for complexity, count in complexity_counts.items()
        }
        
        return {
            "counts": complexity_counts,
            "percentages": complexity_percentages
        }
    
    def _analyze_entities(self, query_contexts: List[QueryContext]) -> Dict[str, Any]:
        """Analyze entities in query batch."""
        entity_type_counts = {}
        all_entities = []
        
        for context in query_contexts:
            for entity in context.entities:
                entity_type = entity.entity_type.value
                entity_type_counts[entity_type] = entity_type_counts.get(entity_type, 0) + 1
                all_entities.append(entity.text.lower())
        
        # Find most common entities
        entity_counts = {}
        for entity_text in all_entities:
            entity_counts[entity_text] = entity_counts.get(entity_text, 0) + 1
        
        most_common_entities = sorted(
            entity_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        
        return {
            "entity_type_counts": entity_type_counts,
            "total_entities": len(all_entities),
            "unique_entities": len(entity_counts),
            "most_common_entities": most_common_entities
        }
    
    def _analyze_keywords(self, query_contexts: List[QueryContext]) -> Dict[str, Any]:
        """Analyze keywords in query batch."""
        all_keywords = []
        for context in query_contexts:
            all_keywords.extend(context.keywords)
        
        keyword_counts = {}
        for keyword in all_keywords:
            keyword_counts[keyword] = keyword_counts.get(keyword, 0) + 1
        
        most_common_keywords = sorted(
            keyword_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:20]
        
        return {
            "total_keywords": len(all_keywords),
            "unique_keywords": len(keyword_counts),
            "most_common_keywords": most_common_keywords
        }
    
    def _analyze_confidence(self, query_contexts: List[QueryContext]) -> Dict[str, Any]:
        """Analyze confidence scores in query batch."""
        confidences = [context.confidence for context in query_contexts]
        
        if not confidences:
            return {"average": 0.0, "min": 0.0, "max": 0.0}
        
        return {
            "average": sum(confidences) / len(confidences),
            "min": min(confidences),
            "max": max(confidences),
            "low_confidence_count": len([c for c in confidences if c < 0.5])
        }
    
    def _create_search_filters(self, query_context: QueryContext) -> Dict[str, Any]:
        """Create search filters based on query context."""
        filters = query_context.filters.copy()
        
        # Add intent-based filters
        if query_context.intent == QueryIntent.COVERAGE_INQUIRY:
            filters["content_type"] = ["coverage", "benefits"]
        elif query_context.intent == QueryIntent.EXCLUSION_CHECK:
            filters["content_type"] = ["exclusions", "limitations"]
        elif query_context.intent == QueryIntent.WAITING_PERIOD:
            filters["content_type"] = ["waiting_periods", "effective_dates"]
        elif query_context.intent == QueryIntent.CLAIM_PROCEDURE:
            filters["content_type"] = ["procedures", "claims"]
        elif query_context.intent == QueryIntent.PREMIUM_INFORMATION:
            filters["content_type"] = ["premiums", "costs"]
        
        # Add entity-based filters
        medical_entities = [
            entity.text.lower() for entity in query_context.entities
            if entity.entity_type.value in ["medical_condition", "treatment_type"]
        ]
        if medical_entities:
            filters["medical_keywords"] = medical_entities
        
        # Add complexity-based filters
        if query_context.complexity.value == "complex":
            filters["prefer_detailed"] = True
        
        return filters
    
    def _recommend_search_strategy(self, query_context: QueryContext) -> Dict[str, Any]:
        """Recommend search strategy based on query context."""
        strategy = {
            "primary_method": "hybrid",  # Default to hybrid search
            "boost_factors": {},
            "rerank_threshold": 0.7,
            "max_results": 10
        }
        
        # Adjust based on intent
        if query_context.intent == QueryIntent.DEFINITION_REQUEST:
            strategy["boost_factors"]["definitions"] = 1.5
            strategy["max_results"] = 5
        elif query_context.intent == QueryIntent.COVERAGE_INQUIRY:
            strategy["boost_factors"]["coverage_clauses"] = 1.3
        elif query_context.intent == QueryIntent.EXCLUSION_CHECK:
            strategy["boost_factors"]["exclusion_clauses"] = 1.3
        
        # Adjust based on complexity
        if query_context.complexity.value == "complex":
            strategy["max_results"] = 15
            strategy["rerank_threshold"] = 0.6
        elif query_context.complexity.value == "simple":
            strategy["max_results"] = 5
            strategy["rerank_threshold"] = 0.8
        
        # Adjust based on confidence
        if query_context.confidence < 0.7:
            strategy["primary_method"] = "dense"  # Use dense search for ambiguous queries
            strategy["rerank_threshold"] = 0.5
        
        return strategy
    
    def _update_average_processing_time(self, processing_time: float):
        """Update average processing time statistics."""
        current_avg = self.processing_stats["average_processing_time"]
        total_queries = self.processing_stats["total_queries"]
        
        if total_queries == 1:
            self.processing_stats["average_processing_time"] = processing_time
        else:
            # Calculate running average
            new_avg = ((current_avg * (total_queries - 1)) + processing_time) / total_queries
            self.processing_stats["average_processing_time"] = new_avg
    
    async def get_service_health(self) -> Dict[str, Any]:
        """Get query processing service health."""
        try:
            # Test basic functionality
            test_query = "What is covered by this policy?"
            test_context = await self.process_query(test_query, generate_embedding=False)
            
            # Get component health
            embedder_stats = self.embedder.get_embedding_stats()
            
            return {
                "status": "healthy",
                "service": "query_processing",
                "components": {
                    "parser": "operational",
                    "embedder": "operational"
                },
                "test_result": {
                    "test_query": test_query,
                    "parsed_intent": test_context.intent.value,
                    "test_passed": True
                },
                "statistics": self.processing_stats,
                "embedder_stats": embedder_stats
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "service": "query_processing",
                "error": str(e),
                "statistics": self.processing_stats
            }
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """Get detailed processing statistics."""
        return {
            "processing_stats": self.processing_stats.copy(),
            "embedder_stats": self.embedder.get_embedding_stats(),
            "error_count": len(self.error_collector.get_errors()),
            "cache_stats": {
                "embedding_cache_size": len(self.embedder.embedding_cache)
            }
        }
    
    def reset_statistics(self):
        """Reset processing statistics."""
        self.processing_stats = {
            "total_queries": 0,
            "successful_parses": 0,
            "successful_embeddings": 0,
            "cache_hits": 0,
            "average_processing_time": 0.0
        }
        self.error_collector.clear()
        self.logger.info("Processing statistics reset")
    
    async def warm_up_service(self):
        """Warm up the service with test queries."""
        try:
            self.logger.info("Warming up query processing service")
            
            warmup_queries = [
                "What is covered by this policy?",
                "Are there any exclusions?",
                "What is the waiting period?",
                "How do I file a claim?",
                "What are the premium costs?"
            ]
            
            # Process warmup queries without caching
            for query in warmup_queries:
                try:
                    await self.process_query(query, generate_embedding=True)
                except Exception as e:
                    self.logger.warning(f"Warmup query failed: {e}")
            
            self.logger.info("Service warmup completed")
            
        except Exception as e:
            self.logger.error(f"Service warmup failed: {e}")
            raise e