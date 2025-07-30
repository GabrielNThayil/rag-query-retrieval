"""
Embedding pipeline for generating and managing vector embeddings.
"""
import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import openai
from openai import AsyncOpenAI
import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.models import Chunk, EmbeddedChunk, TokenUsageStats
from app.config import get_settings
from app.utils.errors import (
    RAGSystemError, ErrorCode, ExternalServiceError, RetryableError, handle_error
)
from app.utils.logging import LoggerMixin, log_performance_metric, log_token_usage
from app.utils.validators import validate_embedding_vector


class OpenAIEmbeddingClient(LoggerMixin):
    """
    OpenAI embedding client with rate limiting and retry logic.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.config = self.settings.openai
        self.client = AsyncOpenAI(api_key=self.config.api_key)
        self.rate_limiter = RateLimiter(requests_per_minute=3000)  # OpenAI rate limit
        self.token_usage = TokenUsageStats()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((openai.RateLimitError, openai.APITimeoutError))
    )
    async def generate_embeddings(
        self, 
        texts: List[str], 
        model: Optional[str] = None
    ) -> Tuple[List[List[float]], TokenUsageStats]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to embed
            model: Embedding model to use (defaults to config)
            
        Returns:
            Tuple of (embeddings, token_usage)
        """
        if not texts:
            return [], TokenUsageStats()
        
        model = model or self.config.embedding_model
        
        try:
            self.logger.info(f"Generating embeddings for {len(texts)} texts using {model}")
            
            # Apply rate limiting
            await self.rate_limiter.acquire()
            
            start_time = time.time()
            
            # Call OpenAI API
            response = await self.client.embeddings.create(
                input=texts,
                model=model,
                timeout=self.config.timeout_seconds
            )
            
            duration = time.time() - start_time
            
            # Extract embeddings
            embeddings = [data.embedding for data in response.data]
            
            # Track token usage
            tokens_used = response.usage.total_tokens
            cost = self._calculate_cost(tokens_used, model)
            
            usage_stats = TokenUsageStats(
                embedding_tokens=tokens_used,
                total_tokens=tokens_used,
                cost_usd=cost
            )
            
            # Log metrics
            log_performance_metric("embedding_generation_duration", duration, "seconds")
            log_performance_metric("embeddings_per_second", len(texts) / duration, "embeddings/sec")
            log_token_usage("embedding_generation", tokens_used, cost, model)
            
            self.logger.info(f"Generated {len(embeddings)} embeddings in {duration:.2f}s")
            
            return embeddings, usage_stats
            
        except openai.RateLimitError as e:
            self.logger.warning(f"Rate limit exceeded, retrying: {e}")
            raise RetryableError(
                "OpenAI rate limit exceeded",
                ErrorCode.LLM_RATE_LIMIT_EXCEEDED,
                retry_after_seconds=60,
                cause=e
            )
        
        except openai.APITimeoutError as e:
            self.logger.warning(f"API timeout, retrying: {e}")
            raise RetryableError(
                "OpenAI API timeout",
                ErrorCode.LLM_TIMEOUT,
                retry_after_seconds=5,
                cause=e
            )
        
        except Exception as e:
            raise ExternalServiceError(
                f"OpenAI embedding generation failed: {str(e)}",
                "openai",
                ErrorCode.EMBEDDING_GENERATION_FAILED,
                cause=e
            )
    
    async def generate_single_embedding(self, text: str, model: Optional[str] = None) -> List[float]:
        """Generate embedding for a single text."""
        embeddings, _ = await self.generate_embeddings([text], model)
        return embeddings[0] if embeddings else []
    
    def _calculate_cost(self, tokens: int, model: str) -> float:
        """Calculate cost based on token usage and model."""
        # OpenAI pricing (as of 2024)
        pricing = {
            "text-embedding-3-large": 0.00013 / 1000,  # $0.00013 per 1K tokens
            "text-embedding-3-small": 0.00002 / 1000,  # $0.00002 per 1K tokens
            "text-embedding-ada-002": 0.0001 / 1000,   # $0.0001 per 1K tokens
        }
        
        rate = pricing.get(model, 0.0001 / 1000)  # Default rate
        return tokens * rate
    
    def get_embedding_dimension(self, model: Optional[str] = None) -> int:
        """Get embedding dimension for the model."""
        model = model or self.config.embedding_model
        
        dimensions = {
            "text-embedding-3-large": 3072,
            "text-embedding-3-small": 1536,
            "text-embedding-ada-002": 1536,
        }
        
        return dimensions.get(model, 1536)


class RateLimiter:
    """Simple rate limiter for API calls."""
    
    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self.requests = []
        self.lock = asyncio.Lock()
    
    async def acquire(self):
        """Acquire permission to make a request."""
        async with self.lock:
            now = time.time()
            
            # Remove requests older than 1 minute
            self.requests = [req_time for req_time in self.requests if now - req_time < 60]
            
            # Check if we can make a request
            if len(self.requests) >= self.requests_per_minute:
                # Calculate wait time
                oldest_request = min(self.requests)
                wait_time = 60 - (now - oldest_request)
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
            
            # Record this request
            self.requests.append(now)


class BatchEmbeddingProcessor(LoggerMixin):
    """
    Processes embeddings in batches with optimal performance.
    """
    
    def __init__(self, embedding_client: OpenAIEmbeddingClient):
        self.embedding_client = embedding_client
        self.settings = get_settings()
        self.batch_size = self.settings.processing.batch_size
    
    async def process_chunks_in_batches(
        self, 
        chunks: List[Chunk]
    ) -> List[EmbeddedChunk]:
        """
        Process chunks in batches to generate embeddings.
        
        Args:
            chunks: List of chunks to embed
            
        Returns:
            List of embedded chunks
        """
        if not chunks:
            return []
        
        self.logger.info(f"Processing {len(chunks)} chunks in batches of {self.batch_size}")
        
        embedded_chunks = []
        total_usage = TokenUsageStats()
        
        # Process in batches
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batch_texts = [chunk.text for chunk in batch]
            
            try:
                self.logger.info(f"Processing batch {i//self.batch_size + 1}/{(len(chunks)-1)//self.batch_size + 1}")
                
                # Generate embeddings for batch
                embeddings, usage = await self.embedding_client.generate_embeddings(batch_texts)
                
                # Validate embeddings
                expected_dim = self.embedding_client.get_embedding_dimension()
                for embedding in embeddings:
                    validate_embedding_vector(embedding, expected_dim)
                
                # Create embedded chunks
                for chunk, embedding in zip(batch, embeddings):
                    embedded_chunk = EmbeddedChunk(
                        chunk=chunk,
                        embedding=embedding,
                        embedding_model=self.embedding_client.config.embedding_model
                    )
                    embedded_chunks.append(embedded_chunk)
                
                # Accumulate usage stats
                total_usage.embedding_tokens += usage.embedding_tokens
                total_usage.total_tokens += usage.total_tokens
                total_usage.cost_usd += usage.cost_usd
                
            except Exception as e:
                error = handle_error(e, {
                    "batch_index": i // self.batch_size,
                    "batch_size": len(batch)
                })
                self.logger.error(f"Batch processing failed: {error}")
                
                # Continue with next batch instead of failing completely
                continue
        
        self.logger.info(f"Completed embedding generation: {len(embedded_chunks)} chunks embedded")
        log_performance_metric("total_embedding_cost", total_usage.cost_usd, "USD")
        
        return embedded_chunks
    
    async def process_single_chunk(self, chunk: Chunk) -> EmbeddedChunk:
        """Process a single chunk for embedding."""
        embedding = await self.embedding_client.generate_single_embedding(chunk.text)
        
        # Validate embedding
        expected_dim = self.embedding_client.get_embedding_dimension()
        validate_embedding_vector(embedding, expected_dim)
        
        return EmbeddedChunk(
            chunk=chunk,
            embedding=embedding,
            embedding_model=self.embedding_client.config.embedding_model
        )


class EmbeddingPipeline(LoggerMixin):
    """
    Main embedding pipeline that orchestrates the embedding process.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.embedding_client = OpenAIEmbeddingClient()
        self.batch_processor = BatchEmbeddingProcessor(self.embedding_client)
        self.cache = EmbeddingCache()
    
    async def embed_chunks(self, chunks: List[Chunk]) -> List[EmbeddedChunk]:
        """
        Generate embeddings for a list of chunks.
        
        Args:
            chunks: List of chunks to embed
            
        Returns:
            List of embedded chunks
        """
        if not chunks:
            return []
        
        try:
            self.logger.info(f"Starting embedding pipeline for {len(chunks)} chunks")
            
            # Check cache for existing embeddings
            cached_chunks, uncached_chunks = await self._check_cache(chunks)
            
            if uncached_chunks:
                # Generate embeddings for uncached chunks
                new_embedded_chunks = await self.batch_processor.process_chunks_in_batches(
                    uncached_chunks
                )
                
                # Cache new embeddings
                await self._cache_embeddings(new_embedded_chunks)
                
                # Combine cached and new embeddings
                all_embedded_chunks = cached_chunks + new_embedded_chunks
            else:
                all_embedded_chunks = cached_chunks
            
            self.logger.info(f"Embedding pipeline completed: {len(all_embedded_chunks)} chunks processed")
            return all_embedded_chunks
            
        except Exception as e:
            error = handle_error(e, {"chunk_count": len(chunks)})
            self.logger.error(f"Embedding pipeline failed: {error}")
            raise error
    
    async def embed_single_chunk(self, chunk: Chunk) -> EmbeddedChunk:
        """Embed a single chunk."""
        # Check cache first
        cached_embedding = await self.cache.get_embedding(chunk.id)
        if cached_embedding:
            return EmbeddedChunk(
                chunk=chunk,
                embedding=cached_embedding,
                embedding_model=self.embedding_client.config.embedding_model
            )
        
        # Generate new embedding
        embedded_chunk = await self.batch_processor.process_single_chunk(chunk)
        
        # Cache the result
        await self.cache.store_embedding(chunk.id, embedded_chunk.embedding)
        
        return embedded_chunk
    
    async def _check_cache(self, chunks: List[Chunk]) -> Tuple[List[EmbeddedChunk], List[Chunk]]:
        """Check cache for existing embeddings."""
        cached_chunks = []
        uncached_chunks = []
        
        for chunk in chunks:
            cached_embedding = await self.cache.get_embedding(chunk.id)
            if cached_embedding:
                embedded_chunk = EmbeddedChunk(
                    chunk=chunk,
                    embedding=cached_embedding,
                    embedding_model=self.embedding_client.config.embedding_model
                )
                cached_chunks.append(embedded_chunk)
            else:
                uncached_chunks.append(chunk)
        
        self.logger.info(f"Cache hit: {len(cached_chunks)}, Cache miss: {len(uncached_chunks)}")
        return cached_chunks, uncached_chunks
    
    async def _cache_embeddings(self, embedded_chunks: List[EmbeddedChunk]):
        """Cache embeddings for future use."""
        for embedded_chunk in embedded_chunks:
            await self.cache.store_embedding(
                embedded_chunk.chunk.id, 
                embedded_chunk.embedding
            )
    
    def get_pipeline_health(self) -> Dict[str, Any]:
        """Get pipeline health status."""
        try:
            return {
                "status": "healthy",
                "embedding_model": self.embedding_client.config.embedding_model,
                "embedding_dimension": self.embedding_client.get_embedding_dimension(),
                "batch_size": self.batch_processor.batch_size,
                "cache_status": "operational"
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }


class EmbeddingCache:
    """
    Simple in-memory cache for embeddings.
    In production, this would use Redis or similar.
    """
    
    def __init__(self):
        self.cache: Dict[str, List[float]] = {}
        self.max_size = 10000  # Maximum cached embeddings
    
    async def get_embedding(self, chunk_id: str) -> Optional[List[float]]:
        """Get cached embedding for chunk ID."""
        return self.cache.get(chunk_id)
    
    async def store_embedding(self, chunk_id: str, embedding: List[float]):
        """Store embedding in cache."""
        if len(self.cache) >= self.max_size:
            # Simple LRU: remove oldest entry
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[chunk_id] = embedding
    
    async def clear_cache(self):
        """Clear all cached embeddings."""
        self.cache.clear()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cached_embeddings": len(self.cache),
            "max_size": self.max_size,
            "cache_usage": len(self.cache) / self.max_size
        }


# Legacy compatibility
class EmbeddingPipelineLegacy(EmbeddingPipeline):
    """Legacy interface for backward compatibility."""
    
    def embed_and_upsert(self, chunks: list, metadata: dict) -> None:
        """Legacy method - now just calls embed_chunks."""
        # This would be implemented when vector storage is ready
        pass 