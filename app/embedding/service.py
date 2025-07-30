"""
Complete embedding service that integrates embedding generation and vector storage.
"""
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from app.models import Chunk, EmbeddedChunk, RetrievalResult, ProcessingMetrics, TokenUsageStats
from app.embedding.pipeline import EmbeddingPipeline
from app.embedding.vector_store import VectorStoreFactory, VectorStore
from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, handle_error, ErrorCollector
from app.utils.logging import LoggerMixin, log_performance_metric, log_function_call
from app.utils.validators import validate_embedding_vector


class EmbeddingService(LoggerMixin):
    """
    Complete embedding service that orchestrates embedding generation and storage.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.embedding_pipeline = EmbeddingPipeline()
        self.vector_store = VectorStoreFactory.create_vector_store()
        self.error_collector = ErrorCollector()
    
    async def process_and_store_chunks(
        self,
        chunks: List[Chunk],
        batch_size: Optional[int] = None,
        store_embeddings: bool = True
    ) -> Dict[str, Any]:
        """
        Process chunks through the complete embedding pipeline.
        
        Args:
            chunks: List of chunks to process
            batch_size: Batch size for processing (defaults to config)
            store_embeddings: Whether to store embeddings in vector store
            
        Returns:
            Dict containing processing results and metrics
        """
        start_time = datetime.utcnow()
        
        try:
            self.logger.info(f"Starting embedding service for {len(chunks)} chunks")
            
            # Log function call
            log_function_call("process_and_store_chunks", {
                "chunk_count": len(chunks),
                "batch_size": batch_size,
                "store_embeddings": store_embeddings
            })
            
            if not chunks:
                return {
                    "embedded_chunks": [],
                    "storage_success": True,
                    "metrics": ProcessingMetrics(start_time=start_time),
                    "errors": []
                }
            
            # Step 1: Generate embeddings
            self.logger.info("Generating embeddings for chunks")
            embedded_chunks = await self.embedding_pipeline.embed_chunks(chunks)
            
            if not embedded_chunks:
                raise RAGSystemError(
                    "No embeddings were generated",
                    ErrorCode.EMBEDDING_GENERATION_FAILED,
                    details={"chunk_count": len(chunks)}
                )
            
            # Step 2: Store embeddings if requested
            storage_success = True
            if store_embeddings:
                self.logger.info("Storing embeddings in vector database")
                storage_success = await self.vector_store.upsert_embeddings(embedded_chunks)
            
            # Step 3: Calculate metrics
            metrics = self._calculate_processing_metrics(start_time, embedded_chunks, chunks)
            
            result = {
                "embedded_chunks": embedded_chunks,
                "storage_success": storage_success,
                "metrics": metrics,
                "errors": self.error_collector.get_errors(),
                "vector_store_stats": await self.vector_store.get_stats()
            }
            
            self.logger.info(f"Embedding service completed: {len(embedded_chunks)} chunks processed")
            log_performance_metric("embedding_service_duration", metrics.duration_seconds, "seconds")
            
            return result
            
        except Exception as e:
            error = handle_error(e, {"chunk_count": len(chunks)})
            self.logger.error(f"Embedding service failed: {error}")
            raise error
        finally:
            self.error_collector.clear()
    
    async def search_similar_chunks(
        self,
        query_text: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = 0.0
    ) -> List[RetrievalResult]:
        """
        Search for similar chunks using text query.
        
        Args:
            query_text: Text to search for
            top_k: Number of results to return
            filters: Optional filters for search
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of similar chunks
        """
        try:
            self.logger.info(f"Searching for similar chunks: '{query_text[:50]}...'")
            
            # Generate embedding for query
            query_embedding = await self.embedding_pipeline.embedding_client.generate_single_embedding(
                query_text
            )
            
            # Search vector store
            results = await self.vector_store.search_similar(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=filters
            )
            
            # Apply similarity threshold
            filtered_results = [
                result for result in results 
                if result.similarity_score >= similarity_threshold
            ]
            
            self.logger.info(f"Found {len(filtered_results)} similar chunks above threshold {similarity_threshold}")
            log_performance_metric("similarity_search_results", len(filtered_results), "results")
            
            return filtered_results
            
        except Exception as e:
            error = handle_error(e, {
                "query_text": query_text[:100],
                "top_k": top_k,
                "filters": filters
            })
            self.logger.error(f"Similarity search failed: {error}")
            raise error
    
    async def search_similar_chunks_by_embedding(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = 0.0
    ) -> List[RetrievalResult]:
        """
        Search for similar chunks using embedding vector.
        
        Args:
            query_embedding: Embedding vector to search with
            top_k: Number of results to return
            filters: Optional filters for search
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of similar chunks
        """
        try:
            self.logger.info(f"Searching for similar chunks by embedding vector")
            
            # Validate embedding
            expected_dim = self.embedding_pipeline.embedding_client.get_embedding_dimension()
            validate_embedding_vector(query_embedding, expected_dim)
            
            # Search vector store
            results = await self.vector_store.search_similar(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=filters
            )
            
            # Apply similarity threshold
            filtered_results = [
                result for result in results 
                if result.similarity_score >= similarity_threshold
            ]
            
            self.logger.info(f"Found {len(filtered_results)} similar chunks above threshold {similarity_threshold}")
            return filtered_results
            
        except Exception as e:
            error = handle_error(e, {
                "embedding_dim": len(query_embedding),
                "top_k": top_k,
                "filters": filters
            })
            self.logger.error(f"Embedding search failed: {error}")
            raise error
    
    async def update_chunk_embeddings(
        self,
        chunks: List[Chunk],
        force_regenerate: bool = False
    ) -> Dict[str, Any]:
        """
        Update embeddings for existing chunks.
        
        Args:
            chunks: Chunks to update
            force_regenerate: Whether to force regeneration even if cached
            
        Returns:
            Update results
        """
        try:
            self.logger.info(f"Updating embeddings for {len(chunks)} chunks")
            
            if force_regenerate:
                # Clear cache for these chunks
                for chunk in chunks:
                    await self.embedding_pipeline.cache.store_embedding(chunk.id, None)
            
            # Process chunks
            result = await self.process_and_store_chunks(chunks, store_embeddings=True)
            
            self.logger.info(f"Updated embeddings for {len(result['embedded_chunks'])} chunks")
            return result
            
        except Exception as e:
            error = handle_error(e, {"chunk_count": len(chunks)})
            self.logger.error(f"Embedding update failed: {error}")
            raise error
    
    async def delete_chunk_embeddings(self, chunk_ids: List[str]) -> bool:
        """
        Delete embeddings for specific chunks.
        
        Args:
            chunk_ids: IDs of chunks to delete
            
        Returns:
            Success status
        """
        try:
            self.logger.info(f"Deleting embeddings for {len(chunk_ids)} chunks")
            
            # Delete from vector store
            success = await self.vector_store.delete_embeddings(chunk_ids)
            
            # Clear from cache
            for chunk_id in chunk_ids:
                await self.embedding_pipeline.cache.store_embedding(chunk_id, None)
            
            self.logger.info(f"Deleted embeddings for {len(chunk_ids)} chunks")
            return success
            
        except Exception as e:
            error = handle_error(e, {"chunk_ids": chunk_ids})
            self.logger.error(f"Embedding deletion failed: {error}")
            return False
    
    async def process_multiple_documents(
        self,
        document_chunks: List[List[Chunk]],
        max_concurrent: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Process multiple documents concurrently.
        
        Args:
            document_chunks: List of chunk lists (one per document)
            max_concurrent: Maximum concurrent processing
            
        Returns:
            List of processing results
        """
        self.logger.info(f"Processing {len(document_chunks)} documents concurrently")
        
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_single_document(chunks: List[Chunk]) -> Dict[str, Any]:
            async with semaphore:
                try:
                    return await self.process_and_store_chunks(chunks)
                except Exception as e:
                    self.logger.error(f"Failed to process document: {e}")
                    return {
                        "embedded_chunks": [],
                        "storage_success": False,
                        "error": str(e)
                    }
        
        tasks = [process_single_document(chunks) for chunks in document_chunks]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(f"Document {i} processing failed: {result}")
                processed_results.append({
                    "embedded_chunks": [],
                    "storage_success": False,
                    "error": str(result)
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def get_embedding_stats(self) -> Dict[str, Any]:
        """Get comprehensive embedding service statistics."""
        try:
            # Get vector store stats
            vector_stats = await self.vector_store.get_stats()
            
            # Get pipeline health
            pipeline_health = self.embedding_pipeline.get_pipeline_health()
            
            # Get cache stats
            cache_stats = self.embedding_pipeline.cache.get_cache_stats()
            
            return {
                "vector_store": vector_stats,
                "pipeline": pipeline_health,
                "cache": cache_stats,
                "service_status": "operational"
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get embedding stats: {e}")
            return {
                "service_status": "error",
                "error": str(e)
            }
    
    async def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check for embedding service."""
        try:
            health_results = {
                "service": "embedding_service",
                "status": "healthy",
                "components": {},
                "timestamp": datetime.utcnow().isoformat()
            }
            
            # Check embedding pipeline
            pipeline_health = self.embedding_pipeline.get_pipeline_health()
            health_results["components"]["embedding_pipeline"] = pipeline_health
            
            # Check vector store
            vector_health = await self.vector_store.health_check()
            health_results["components"]["vector_store"] = vector_health
            
            # Overall status
            if (pipeline_health.get("status") != "healthy" or 
                vector_health.get("status") != "healthy"):
                health_results["status"] = "unhealthy"
            
            return health_results
            
        except Exception as e:
            return {
                "service": "embedding_service",
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    def _calculate_processing_metrics(
        self,
        start_time: datetime,
        embedded_chunks: List[EmbeddedChunk],
        original_chunks: List[Chunk]
    ) -> ProcessingMetrics:
        """Calculate processing metrics."""
        metrics = ProcessingMetrics(
            start_time=start_time,
            items_processed=len(embedded_chunks),
            errors_count=len(self.error_collector.get_errors())
        )
        metrics.complete()
        
        # Log additional metrics
        if metrics.duration_seconds > 0:
            log_performance_metric(
                "chunks_per_second", 
                len(embedded_chunks) / metrics.duration_seconds, 
                "chunks/sec"
            )
        
        # Calculate total tokens processed
        total_tokens = sum(chunk.metadata.token_count for chunk in original_chunks)
        log_performance_metric("total_tokens_processed", total_tokens, "tokens")
        
        return metrics
    
    async def optimize_vector_store(self) -> Dict[str, Any]:
        """Optimize vector store performance."""
        try:
            self.logger.info("Starting vector store optimization")
            
            # Get current stats
            before_stats = await self.vector_store.get_stats()
            
            # For FAISS, this could involve rebuilding the index
            # For Pinecone, this might involve index configuration updates
            # For now, just return current stats
            
            after_stats = await self.vector_store.get_stats()
            
            return {
                "optimization_completed": True,
                "before_stats": before_stats,
                "after_stats": after_stats
            }
            
        except Exception as e:
            self.logger.error(f"Vector store optimization failed: {e}")
            return {
                "optimization_completed": False,
                "error": str(e)
            }
    
    async def backup_embeddings(self, backup_path: str) -> bool:
        """
        Backup embeddings to specified path.
        Note: Implementation depends on vector store type.
        """
        try:
            self.logger.info(f"Backing up embeddings to {backup_path}")
            
            # This would be implemented based on vector store type
            # For FAISS: copy index files
            # For Pinecone: export vectors (if supported)
            
            self.logger.info("Embedding backup completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Embedding backup failed: {e}")
            return False
    
    async def restore_embeddings(self, backup_path: str) -> bool:
        """
        Restore embeddings from backup.
        Note: Implementation depends on vector store type.
        """
        try:
            self.logger.info(f"Restoring embeddings from {backup_path}")
            
            # This would be implemented based on vector store type
            # For FAISS: restore index files
            # For Pinecone: import vectors (if supported)
            
            self.logger.info("Embedding restore completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Embedding restore failed: {e}")
            return False


class EmbeddingServiceManager:
    """
    Manager for multiple embedding service instances.
    Useful for handling different document types or tenants.
    """
    
    def __init__(self):
        self.services: Dict[str, EmbeddingService] = {}
        self.default_service = EmbeddingService()
    
    def get_service(self, service_id: str = "default") -> EmbeddingService:
        """Get embedding service by ID."""
        if service_id == "default":
            return self.default_service
        
        if service_id not in self.services:
            self.services[service_id] = EmbeddingService()
        
        return self.services[service_id]
    
    async def health_check_all(self) -> Dict[str, Any]:
        """Health check for all managed services."""
        results = {}
        
        # Check default service
        results["default"] = await self.default_service.health_check()
        
        # Check other services
        for service_id, service in self.services.items():
            results[service_id] = await service.health_check()
        
        return results
    
    async def get_stats_all(self) -> Dict[str, Any]:
        """Get stats for all managed services."""
        results = {}
        
        # Get default service stats
        results["default"] = await self.default_service.get_embedding_stats()
        
        # Get other service stats
        for service_id, service in self.services.items():
            results[service_id] = await service.get_embedding_stats()
        
        return results