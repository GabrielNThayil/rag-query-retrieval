"""
Redis-based caching service for embeddings and query results.
"""
import json
import logging
import hashlib
from typing import Optional, List, Dict, Any, Union
from datetime import datetime, timedelta
import pickle
import asyncio

import redis.asyncio as redis
from redis.exceptions import RedisError

from app.config import get_settings
from app.models import RankedClause, ChunkMetadata

logger = logging.getLogger(__name__)


class CacheService:
    """Redis-based caching service for the RAG system."""
    
    def __init__(self):
        """Initialize the cache service."""
        self.settings = get_settings()
        self._client: Optional[redis.Redis] = None
        self._initialized = False
        
        # Cache configuration
        self.default_ttl = getattr(self.settings.cache, 'ttl_seconds', 3600)  # 1 hour
        self.embedding_ttl = getattr(self.settings.cache, 'embedding_ttl_seconds', 86400)  # 24 hours
        self.query_ttl = getattr(self.settings.cache, 'query_ttl_seconds', 1800)  # 30 minutes
        
        # Key prefixes
        self.embedding_prefix = "embedding:"
        self.query_prefix = "query:"
        self.document_prefix = "document:"
        self.chunk_prefix = "chunk:"
        
    async def initialize(self):
        """Initialize Redis connection."""
        try:
            redis_url = getattr(self.settings.cache, 'redis_url', 'redis://localhost:6379/0')
            password = getattr(self.settings.cache, 'redis_password', None)
            
            self._client = redis.from_url(
                redis_url,
                password=password,
                decode_responses=False,  # We'll handle encoding ourselves
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30
            )
            
            # Test connection
            await self._client.ping()
            self._initialized = True
            
            logger.info("Cache service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize cache service: {e}")
            self._initialized = False
    
    def _generate_key(self, prefix: str, identifier: str) -> str:
        """
        Generate cache key with prefix.
        
        Args:
            prefix: Key prefix
            identifier: Unique identifier
            
        Returns:
            str: Cache key
        """
        # Hash long identifiers to keep keys manageable
        if len(identifier) > 100:
            identifier = hashlib.sha256(identifier.encode()).hexdigest()
        
        return f"{prefix}{identifier}"
    
    def _generate_query_key(self, query: str, filters: Optional[Dict[str, Any]] = None) -> str:
        """
        Generate cache key for query results.
        
        Args:
            query: Search query
            filters: Optional filters applied
            
        Returns:
            str: Cache key
        """
        # Create a unique identifier for the query and filters
        query_data = {
            "query": query.lower().strip(),
            "filters": filters or {}
        }
        
        query_str = json.dumps(query_data, sort_keys=True)
        query_hash = hashlib.sha256(query_str.encode()).hexdigest()
        
        return self._generate_key(self.query_prefix, query_hash)
    
    async def get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Get cached embedding for text.
        
        Args:
            text: Text to get embedding for
            
        Returns:
            Optional[List[float]]: Cached embedding or None
        """
        if not self._initialized:
            return None
        
        try:
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            key = self._generate_key(self.embedding_prefix, text_hash)
            
            cached_data = await self._client.get(key)
            if cached_data:
                embedding = pickle.loads(cached_data)
                logger.debug(f"Cache hit for embedding: {text[:50]}...")
                return embedding
            
            return None
            
        except Exception as e:
            logger.warning(f"Error getting cached embedding: {e}")
            return None
    
    async def set_embedding(self, text: str, embedding: List[float]) -> bool:
        """
        Cache embedding for text.
        
        Args:
            text: Text the embedding represents
            embedding: Embedding vector
            
        Returns:
            bool: True if cached successfully
        """
        if not self._initialized:
            return False
        
        try:
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            key = self._generate_key(self.embedding_prefix, text_hash)
            
            serialized_embedding = pickle.dumps(embedding)
            
            await self._client.setex(
                key,
                self.embedding_ttl,
                serialized_embedding
            )
            
            logger.debug(f"Cached embedding for: {text[:50]}...")
            return True
            
        except Exception as e:
            logger.warning(f"Error caching embedding: {e}")
            return False
    
    async def get_query_results(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get cached query results.
        
        Args:
            query: Search query
            filters: Optional filters applied
            
        Returns:
            Optional[List[Dict[str, Any]]]: Cached results or None
        """
        if not self._initialized:
            return None
        
        try:
            key = self._generate_query_key(query, filters)
            
            cached_data = await self._client.get(key)
            if cached_data:
                results = pickle.loads(cached_data)
                logger.debug(f"Cache hit for query: {query[:50]}...")
                return results
            
            return None
            
        except Exception as e:
            logger.warning(f"Error getting cached query results: {e}")
            return None
    
    async def set_query_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        filters: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Cache query results.
        
        Args:
            query: Search query
            results: Query results to cache
            filters: Optional filters applied
            
        Returns:
            bool: True if cached successfully
        """
        if not self._initialized:
            return False
        
        try:
            key = self._generate_query_key(query, filters)
            
            # Add timestamp to cached results
            cached_data = {
                "results": results,
                "cached_at": datetime.utcnow().isoformat(),
                "query": query,
                "filters": filters
            }
            
            serialized_data = pickle.dumps(cached_data)
            
            await self._client.setex(
                key,
                self.query_ttl,
                serialized_data
            )
            
            logger.debug(f"Cached query results for: {query[:50]}...")
            return True
            
        except Exception as e:
            logger.warning(f"Error caching query results: {e}")
            return False
    
    async def get_document_chunks(self, document_id: str) -> Optional[List[Dict[str, Any]]]:
        """
        Get cached document chunks.
        
        Args:
            document_id: Document identifier
            
        Returns:
            Optional[List[Dict[str, Any]]]: Cached chunks or None
        """
        if not self._initialized:
            return None
        
        try:
            key = self._generate_key(self.document_prefix, document_id)
            
            cached_data = await self._client.get(key)
            if cached_data:
                chunks = pickle.loads(cached_data)
                logger.debug(f"Cache hit for document chunks: {document_id}")
                return chunks
            
            return None
            
        except Exception as e:
            logger.warning(f"Error getting cached document chunks: {e}")
            return None
    
    async def set_document_chunks(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]]
    ) -> bool:
        """
        Cache document chunks.
        
        Args:
            document_id: Document identifier
            chunks: Document chunks to cache
            
        Returns:
            bool: True if cached successfully
        """
        if not self._initialized:
            return False
        
        try:
            key = self._generate_key(self.document_prefix, document_id)
            
            # Add metadata to cached chunks
            cached_data = {
                "chunks": chunks,
                "cached_at": datetime.utcnow().isoformat(),
                "document_id": document_id,
                "chunk_count": len(chunks)
            }
            
            serialized_data = pickle.dumps(cached_data)
            
            await self._client.setex(
                key,
                self.default_ttl,
                serialized_data
            )
            
            logger.debug(f"Cached {len(chunks)} chunks for document: {document_id}")
            return True
            
        except Exception as e:
            logger.warning(f"Error caching document chunks: {e}")
            return False
    
    async def invalidate_document(self, document_id: str) -> bool:
        """
        Invalidate all cached data for a document.
        
        Args:
            document_id: Document identifier
            
        Returns:
            bool: True if invalidated successfully
        """
        if not self._initialized:
            return False
        
        try:
            # Find all keys related to this document
            pattern = f"*{document_id}*"
            keys = []
            
            async for key in self._client.scan_iter(match=pattern):
                keys.append(key)
            
            if keys:
                await self._client.delete(*keys)
                logger.info(f"Invalidated {len(keys)} cache entries for document: {document_id}")
            
            return True
            
        except Exception as e:
            logger.warning(f"Error invalidating document cache: {e}")
            return False
    
    async def clear_expired_entries(self) -> int:
        """
        Clear expired cache entries (Redis handles this automatically, but we can force cleanup).
        
        Returns:
            int: Number of entries cleared
        """
        if not self._initialized:
            return 0
        
        try:
            # Get memory info before cleanup
            info_before = await self._client.info('memory')
            
            # Force garbage collection
            await self._client.memory_purge()
            
            # Get memory info after cleanup
            info_after = await self._client.info('memory')
            
            memory_freed = info_before.get('used_memory', 0) - info_after.get('used_memory', 0)
            
            if memory_freed > 0:
                logger.info(f"Cache cleanup freed {memory_freed} bytes")
            
            return memory_freed
            
        except Exception as e:
            logger.warning(f"Error during cache cleanup: {e}")
            return 0
    
    async def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dict[str, Any]: Cache statistics
        """
        if not self._initialized:
            return {"status": "not_initialized"}
        
        try:
            info = await self._client.info()
            
            # Count keys by prefix
            key_counts = {}
            for prefix in [self.embedding_prefix, self.query_prefix, self.document_prefix, self.chunk_prefix]:
                pattern = f"{prefix}*"
                count = 0
                async for _ in self._client.scan_iter(match=pattern):
                    count += 1
                key_counts[prefix.rstrip(':')] = count
            
            return {
                "status": "healthy",
                "connected_clients": info.get('connected_clients', 0),
                "used_memory": info.get('used_memory', 0),
                "used_memory_human": info.get('used_memory_human', '0B'),
                "keyspace_hits": info.get('keyspace_hits', 0),
                "keyspace_misses": info.get('keyspace_misses', 0),
                "key_counts": key_counts,
                "total_keys": sum(key_counts.values()),
                "hit_rate": self._calculate_hit_rate(
                    info.get('keyspace_hits', 0),
                    info.get('keyspace_misses', 0)
                )
            }
            
        except Exception as e:
            logger.error(f"Error getting cache stats: {e}")
            return {"status": "error", "error": str(e)}
    
    def _calculate_hit_rate(self, hits: int, misses: int) -> float:
        """Calculate cache hit rate."""
        total = hits + misses
        if total == 0:
            return 0.0
        return hits / total
    
    async def health_check(self) -> bool:
        """
        Check if cache service is healthy.
        
        Returns:
            bool: True if healthy
        """
        if not self._initialized:
            return False
        
        try:
            await self._client.ping()
            return True
        except Exception:
            return False
    
    async def close(self):
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            self._initialized = False
            logger.info("Cache service connection closed")


# Global cache service instance
cache_service = CacheService()


async def initialize_cache():
    """Initialize the global cache service."""
    await cache_service.initialize()


async def get_cache_service() -> CacheService:
    """
    Get the cache service instance.
    
    Returns:
        CacheService: Cache service instance
    """
    if not cache_service._initialized:
        await cache_service.initialize()
    return cache_service


# Decorator for caching function results
def cache_result(
    key_prefix: str,
    ttl: Optional[int] = None,
    key_generator: Optional[callable] = None
):
    """
    Decorator for caching function results.
    
    Args:
        key_prefix: Prefix for cache keys
        ttl: Time to live in seconds
        key_generator: Optional function to generate cache key from args
        
    Returns:
        Decorated function
    """
    def decorator(func):
        async def async_wrapper(*args, **kwargs):
            service = await get_cache_service()
            
            # Generate cache key
            if key_generator:
                cache_key = key_generator(*args, **kwargs)
            else:
                # Default key generation
                key_parts = [str(arg) for arg in args] + [f"{k}={v}" for k, v in kwargs.items()]
                key_str = "|".join(key_parts)
                cache_key = service._generate_key(key_prefix, key_str)
            
            # Try to get from cache
            try:
                cached_data = await service._client.get(cache_key)
                if cached_data:
                    result = pickle.loads(cached_data)
                    logger.debug(f"Cache hit for function {func.__name__}")
                    return result
            except Exception as e:
                logger.warning(f"Error getting cached result: {e}")
            
            # Execute function
            result = await func(*args, **kwargs)
            
            # Cache result
            try:
                serialized_result = pickle.dumps(result)
                await service._client.setex(
                    cache_key,
                    ttl or service.default_ttl,
                    serialized_result
                )
                logger.debug(f"Cached result for function {func.__name__}")
            except Exception as e:
                logger.warning(f"Error caching result: {e}")
            
            return result
        
        def sync_wrapper(*args, **kwargs):
            # For sync functions, we need to handle async cache operations
            return asyncio.run(async_wrapper(*args, **kwargs))
        
        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator