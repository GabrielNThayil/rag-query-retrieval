"""
Hybrid retrieval system combining dense vector search and sparse keyword search.
"""
import asyncio
import math
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import defaultdict
from dataclasses import dataclass
import numpy as np

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

from app.models import RetrievalResult, ChunkMetadata, RetrievalMethod
from app.embedding.vector_store import VectorStoreFactory
from app.query.service import QueryProcessingService
from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, handle_error
from app.utils.logging import LoggerMixin, log_performance_metric
from app.utils.validators import validate_embedding_vector


@dataclass
class SearchResult:
    """Internal search result representation."""
    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata
    method: RetrievalMethod
    rank: int = 0


class DenseVectorSearcher(LoggerMixin):
    """
    Dense vector search using embeddings and vector similarity.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.vector_store = VectorStoreFactory.create_vector_store()
        self.query_processor = QueryProcessingService()
    
    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = 0.0
    ) -> List[SearchResult]:
        """
        Perform dense vector search.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filters: Optional search filters
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of search results
        """
        try:
            self.logger.info(f"Performing dense vector search, top_k={top_k}")
            
            # Validate embedding
            expected_dim = 3072  # OpenAI text-embedding-3-large dimension
            validate_embedding_vector(query_embedding, expected_dim)
            
            # Search vector store
            retrieval_results = await self.vector_store.search_similar(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=filters
            )
            
            # Convert to SearchResult objects
            search_results = []
            for i, result in enumerate(retrieval_results):
                if result.similarity_score >= similarity_threshold:
                    search_result = SearchResult(
                        chunk_id=result.chunk_id,
                        text=result.text,
                        score=result.similarity_score,
                        metadata=result.metadata,
                        method=RetrievalMethod.DENSE,
                        rank=i + 1
                    )
                    search_results.append(search_result)
            
            self.logger.info(f"Dense search found {len(search_results)} results above threshold {similarity_threshold}")
            log_performance_metric("dense_search_results", len(search_results), "results")
            
            return search_results
            
        except Exception as e:
            error = handle_error(e, {
                "embedding_dim": len(query_embedding),
                "top_k": top_k,
                "filters": filters
            })
            self.logger.error(f"Dense vector search failed: {error}")
            raise error
    
    async def search_by_text(
        self,
        query_text: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = 0.0,
        use_query_optimization: bool = True
    ) -> List[SearchResult]:
        """
        Perform dense vector search using text query.
        
        Args:
            query_text: Text query
            top_k: Number of results to return
            filters: Optional search filters
            similarity_threshold: Minimum similarity score
            use_query_optimization: Whether to optimize query for search
            
        Returns:
            List of search results
        """
        try:
            self.logger.info(f"Dense search by text: '{query_text[:50]}...'")
            
            # Process query to get embedding
            if use_query_optimization:
                optimization_result = await self.query_processor.optimize_query_for_search(query_text)
                query_embedding = optimization_result["query_context"].embedding
                
                # Use optimized filters if available
                if not filters:
                    filters = optimization_result["search_filters"]
            else:
                query_context = await self.query_processor.process_query(query_text)
                query_embedding = query_context.embedding
            
            # Perform search
            return await self.search(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=filters,
                similarity_threshold=similarity_threshold
            )
            
        except Exception as e:
            error = handle_error(e, {"query": query_text[:100]})
            self.logger.error(f"Dense search by text failed: {error}")
            raise error


class SparseKeywordSearcher(LoggerMixin):
    """
    Sparse keyword search using BM25 algorithm.
    """
    
    def __init__(self):
        if not BM25_AVAILABLE:
            raise RAGSystemError(
                "BM25 is not available. Install with: pip install rank-bm25",
                ErrorCode.CONFIGURATION_ERROR
            )
        
        self.settings = get_settings()
        self.bm25_index = None
        self.documents = []  # Store document texts
        self.document_metadata = {}  # Store metadata by chunk_id
        self.is_indexed = False
    
    def build_index(self, documents: List[Dict[str, Any]]):
        """
        Build BM25 index from documents.
        
        Args:
            documents: List of documents with 'id', 'text', and 'metadata'
        """
        try:
            self.logger.info(f"Building BM25 index for {len(documents)} documents")
            
            # Prepare documents for BM25
            tokenized_docs = []
            self.documents = []
            self.document_metadata = {}
            
            for doc in documents:
                chunk_id = doc['id']
                text = doc['text']
                metadata = doc['metadata']
                
                # Tokenize document
                tokens = self._tokenize_text(text)
                tokenized_docs.append(tokens)
                
                # Store document info
                self.documents.append({
                    'id': chunk_id,
                    'text': text,
                    'tokens': tokens
                })
                self.document_metadata[chunk_id] = metadata
            
            # Build BM25 index
            self.bm25_index = BM25Okapi(tokenized_docs)
            self.is_indexed = True
            
            self.logger.info(f"BM25 index built successfully for {len(documents)} documents")
            log_performance_metric("bm25_index_size", len(documents), "documents")
            
        except Exception as e:
            error = handle_error(e, {"document_count": len(documents)})
            self.logger.error(f"BM25 index building failed: {error}")
            raise error
    
    def search(
        self,
        query_text: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform BM25 keyword search.
        
        Args:
            query_text: Query text
            top_k: Number of results to return
            filters: Optional search filters
            
        Returns:
            List of search results
        """
        try:
            if not self.is_indexed:
                self.logger.warning("BM25 index not built, returning empty results")
                return []
            
            self.logger.info(f"Performing BM25 search: '{query_text[:50]}...'")
            
            # Tokenize query
            query_tokens = self._tokenize_text(query_text)
            
            # Get BM25 scores
            scores = self.bm25_index.get_scores(query_tokens)
            
            # Get top-k results
            top_indices = np.argsort(scores)[::-1][:top_k * 2]  # Get more for filtering
            
            # Convert to SearchResult objects
            search_results = []
            for rank, idx in enumerate(top_indices):
                if scores[idx] <= 0:  # Skip zero scores
                    continue
                
                doc = self.documents[idx]
                chunk_id = doc['id']
                
                # Apply filters if provided
                if filters and not self._matches_filters(chunk_id, filters):
                    continue
                
                # Create search result
                search_result = SearchResult(
                    chunk_id=chunk_id,
                    text=doc['text'],
                    score=float(scores[idx]),
                    metadata=self.document_metadata[chunk_id],
                    method=RetrievalMethod.SPARSE,
                    rank=rank + 1
                )
                search_results.append(search_result)
                
                if len(search_results) >= top_k:
                    break
            
            self.logger.info(f"BM25 search found {len(search_results)} results")
            log_performance_metric("bm25_search_results", len(search_results), "results")
            
            return search_results
            
        except Exception as e:
            error = handle_error(e, {"query": query_text[:100]})
            self.logger.error(f"BM25 search failed: {error}")
            raise error
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text for BM25."""
        import re
        
        # Convert to lowercase and split on non-alphanumeric characters
        tokens = re.findall(r'\b\w+\b', text.lower())
        
        # Filter out very short tokens and common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'
        }
        
        filtered_tokens = [
            token for token in tokens 
            if len(token) > 2 and token not in stop_words
        ]
        
        return filtered_tokens
    
    def _matches_filters(self, chunk_id: str, filters: Dict[str, Any]) -> bool:
        """Check if document matches filters."""
        if chunk_id not in self.document_metadata:
            return False
        
        metadata = self.document_metadata[chunk_id]
        
        for key, value in filters.items():
            if key not in metadata:
                return False
            
            metadata_value = metadata[key]
            
            if isinstance(value, list):
                if metadata_value not in value:
                    return False
            else:
                if metadata_value != value:
                    return False
        
        return True
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get BM25 index statistics."""
        return {
            "is_indexed": self.is_indexed,
            "document_count": len(self.documents),
            "average_doc_length": np.mean([len(doc['tokens']) for doc in self.documents]) if self.documents else 0
        }


class ResultFuser(LoggerMixin):
    """
    Fuses results from multiple retrieval methods using various strategies.
    """
    
    def __init__(self):
        self.settings = get_settings()
    
    def reciprocal_rank_fusion(
        self,
        dense_results: List[SearchResult],
        sparse_results: List[SearchResult],
        k: int = 60,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3
    ) -> List[SearchResult]:
        """
        Fuse results using Reciprocal Rank Fusion (RRF).
        
        Args:
            dense_results: Results from dense search
            sparse_results: Results from sparse search
            k: RRF parameter (typically 60)
            dense_weight: Weight for dense results
            sparse_weight: Weight for sparse results
            
        Returns:
            Fused and ranked results
        """
        try:
            self.logger.info(f"Fusing {len(dense_results)} dense + {len(sparse_results)} sparse results")
            
            # Create score maps
            dense_scores = {result.chunk_id: 1.0 / (k + result.rank) for result in dense_results}
            sparse_scores = {result.chunk_id: 1.0 / (k + result.rank) for result in sparse_results}
            
            # Get all unique chunk IDs
            all_chunk_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
            
            # Calculate fused scores
            fused_results = []
            for chunk_id in all_chunk_ids:
                dense_score = dense_scores.get(chunk_id, 0.0)
                sparse_score = sparse_scores.get(chunk_id, 0.0)
                
                # Weighted RRF score
                fused_score = (dense_weight * dense_score) + (sparse_weight * sparse_score)
                
                # Get result object (prefer dense, fallback to sparse)
                result_obj = None
                for result in dense_results:
                    if result.chunk_id == chunk_id:
                        result_obj = result
                        break
                
                if not result_obj:
                    for result in sparse_results:
                        if result.chunk_id == chunk_id:
                            result_obj = result
                            break
                
                if result_obj:
                    # Create fused result
                    fused_result = SearchResult(
                        chunk_id=chunk_id,
                        text=result_obj.text,
                        score=fused_score,
                        metadata=result_obj.metadata,
                        method=RetrievalMethod.HYBRID,
                        rank=0  # Will be set after sorting
                    )
                    fused_results.append(fused_result)
            
            # Sort by fused score
            fused_results.sort(key=lambda x: x.score, reverse=True)
            
            # Update ranks
            for i, result in enumerate(fused_results):
                result.rank = i + 1
            
            self.logger.info(f"RRF fusion produced {len(fused_results)} results")
            log_performance_metric("rrf_fusion_results", len(fused_results), "results")
            
            return fused_results
            
        except Exception as e:
            error = handle_error(e, {
                "dense_count": len(dense_results),
                "sparse_count": len(sparse_results)
            })
            self.logger.error(f"RRF fusion failed: {error}")
            raise error
    
    def score_fusion(
        self,
        dense_results: List[SearchResult],
        sparse_results: List[SearchResult],
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        normalize_scores: bool = True
    ) -> List[SearchResult]:
        """
        Fuse results using weighted score combination.
        
        Args:
            dense_results: Results from dense search
            sparse_results: Results from sparse search
            dense_weight: Weight for dense scores
            sparse_weight: Weight for sparse scores
            normalize_scores: Whether to normalize scores before fusion
            
        Returns:
            Fused and ranked results
        """
        try:
            self.logger.info("Performing score-based fusion")
            
            # Normalize scores if requested
            if normalize_scores:
                dense_results = self._normalize_scores(dense_results)
                sparse_results = self._normalize_scores(sparse_results)
            
            # Create score maps
            dense_scores = {result.chunk_id: result.score for result in dense_results}
            sparse_scores = {result.chunk_id: result.score for result in sparse_results}
            
            # Get all unique chunk IDs
            all_chunk_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
            
            # Calculate fused scores
            fused_results = []
            for chunk_id in all_chunk_ids:
                dense_score = dense_scores.get(chunk_id, 0.0)
                sparse_score = sparse_scores.get(chunk_id, 0.0)
                
                # Weighted score fusion
                fused_score = (dense_weight * dense_score) + (sparse_weight * sparse_score)
                
                # Get result object
                result_obj = None
                for result in dense_results + sparse_results:
                    if result.chunk_id == chunk_id:
                        result_obj = result
                        break
                
                if result_obj:
                    fused_result = SearchResult(
                        chunk_id=chunk_id,
                        text=result_obj.text,
                        score=fused_score,
                        metadata=result_obj.metadata,
                        method=RetrievalMethod.HYBRID,
                        rank=0
                    )
                    fused_results.append(fused_result)
            
            # Sort and rank
            fused_results.sort(key=lambda x: x.score, reverse=True)
            for i, result in enumerate(fused_results):
                result.rank = i + 1
            
            self.logger.info(f"Score fusion produced {len(fused_results)} results")
            return fused_results
            
        except Exception as e:
            error = handle_error(e)
            self.logger.error(f"Score fusion failed: {error}")
            raise error
    
    def _normalize_scores(self, results: List[SearchResult]) -> List[SearchResult]:
        """Normalize scores to 0-1 range."""
        if not results:
            return results
        
        scores = [result.score for result in results]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            # All scores are the same
            for result in results:
                result.score = 1.0
        else:
            # Min-max normalization
            for result in results:
                result.score = (result.score - min_score) / (max_score - min_score)
        
        return results
    
    def diversity_rerank(
        self,
        results: List[SearchResult],
        diversity_threshold: float = 0.8,
        max_results: int = 10
    ) -> List[SearchResult]:
        """
        Rerank results to promote diversity and avoid redundancy.
        
        Args:
            results: Input results
            diversity_threshold: Similarity threshold for diversity
            max_results: Maximum results to return
            
        Returns:
            Diversified results
        """
        try:
            if len(results) <= max_results:
                return results
            
            self.logger.info(f"Applying diversity reranking to {len(results)} results")
            
            diversified = []
            remaining = results.copy()
            
            # Always include the top result
            if remaining:
                diversified.append(remaining.pop(0))
            
            # Add diverse results
            while len(diversified) < max_results and remaining:
                best_candidate = None
                best_score = -1
                
                for candidate in remaining:
                    # Calculate diversity score (simple text similarity)
                    diversity_score = self._calculate_diversity_score(candidate, diversified)
                    
                    # Combined score: original score + diversity bonus
                    combined_score = candidate.score + (diversity_score * 0.1)
                    
                    if combined_score > best_score:
                        best_score = combined_score
                        best_candidate = candidate
                
                if best_candidate:
                    diversified.append(best_candidate)
                    remaining.remove(best_candidate)
                else:
                    break
            
            self.logger.info(f"Diversity reranking produced {len(diversified)} results")
            return diversified
            
        except Exception as e:
            self.logger.error(f"Diversity reranking failed: {e}")
            return results[:max_results]  # Fallback to simple truncation
    
    def _calculate_diversity_score(
        self, 
        candidate: SearchResult, 
        selected: List[SearchResult]
    ) -> float:
        """Calculate diversity score for a candidate result."""
        if not selected:
            return 1.0
        
        # Simple text-based diversity (could be improved with embeddings)
        candidate_words = set(candidate.text.lower().split())
        
        max_similarity = 0.0
        for selected_result in selected:
            selected_words = set(selected_result.text.lower().split())
            
            # Jaccard similarity
            intersection = len(candidate_words & selected_words)
            union = len(candidate_words | selected_words)
            
            if union > 0:
                similarity = intersection / union
                max_similarity = max(max_similarity, similarity)
        
        # Return diversity score (1 - max_similarity)
        return 1.0 - max_similarity


class HybridRetriever(LoggerMixin):
    """
    Main hybrid retrieval system combining dense and sparse search.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.config = self.settings.retrieval
        
        self.dense_searcher = DenseVectorSearcher()
        self.sparse_searcher = SparseKeywordSearcher()
        self.result_fuser = ResultFuser()
        
        # Statistics
        self.search_stats = {
            "total_searches": 0,
            "dense_searches": 0,
            "sparse_searches": 0,
            "hybrid_searches": 0,
            "average_results": 0.0
        }
    
    async def hybrid_search(
        self,
        query: str,
        top_k: int = None,
        filters: Optional[Dict[str, Any]] = None,
        use_dense: bool = True,
        use_sparse: bool = True,
        fusion_method: str = "rrf",
        apply_diversity: bool = True
    ) -> List[RetrievalResult]:
        """
        Perform hybrid search combining dense and sparse methods.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filters: Optional search filters
            use_dense: Whether to use dense search
            use_sparse: Whether to use sparse search
            fusion_method: Fusion method ("rrf" or "score")
            apply_diversity: Whether to apply diversity reranking
            
        Returns:
            List of retrieval results
        """
        try:
            top_k = top_k or self.config.top_k
            self.logger.info(f"Performing hybrid search: '{query[:50]}...', top_k={top_k}")
            
            # Track search type
            if use_dense and use_sparse:
                self.search_stats["hybrid_searches"] += 1
            elif use_dense:
                self.search_stats["dense_searches"] += 1
            elif use_sparse:
                self.search_stats["sparse_searches"] += 1
            
            self.search_stats["total_searches"] += 1
            
            # Perform searches
            dense_results = []
            sparse_results = []
            
            if use_dense:
                self.logger.info("Performing dense vector search")
                dense_results = await self.dense_searcher.search_by_text(
                    query_text=query,
                    top_k=top_k * 2,  # Get more for fusion
                    filters=filters,
                    similarity_threshold=self.config.similarity_threshold
                )
            
            if use_sparse and self.sparse_searcher.is_indexed:
                self.logger.info("Performing sparse keyword search")
                sparse_results = self.sparse_searcher.search(
                    query_text=query,
                    top_k=top_k * 2,  # Get more for fusion
                    filters=filters
                )
            
            # Fuse results if both methods were used
            if dense_results and sparse_results:
                self.logger.info(f"Fusing results using {fusion_method} method")
                
                if fusion_method == "rrf":
                    fused_results = self.result_fuser.reciprocal_rank_fusion(
                        dense_results=dense_results,
                        sparse_results=sparse_results,
                        dense_weight=self.config.dense_weight,
                        sparse_weight=self.config.bm25_weight
                    )
                else:  # score fusion
                    fused_results = self.result_fuser.score_fusion(
                        dense_results=dense_results,
                        sparse_results=sparse_results,
                        dense_weight=self.config.dense_weight,
                        sparse_weight=self.config.bm25_weight
                    )
                
                search_results = fused_results
            elif dense_results:
                search_results = dense_results
            elif sparse_results:
                search_results = sparse_results
            else:
                search_results = []
            
            # Apply diversity reranking if requested
            if apply_diversity and len(search_results) > top_k:
                search_results = self.result_fuser.diversity_rerank(
                    search_results, max_results=top_k
                )
            else:
                search_results = search_results[:top_k]
            
            # Convert to RetrievalResult objects
            retrieval_results = []
            for result in search_results:
                retrieval_result = RetrievalResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    similarity_score=result.score,
                    metadata=result.metadata,
                    retrieval_method=result.method
                )
                retrieval_results.append(retrieval_result)
            
            # Update statistics
            self._update_search_stats(len(retrieval_results))
            
            self.logger.info(f"Hybrid search completed: {len(retrieval_results)} results")
            log_performance_metric("hybrid_search_results", len(retrieval_results), "results")
            
            return retrieval_results
            
        except Exception as e:
            error = handle_error(e, {"query": query[:100]})
            self.logger.error(f"Hybrid search failed: {error}")
            raise error
    
    async def build_search_index(self, documents: List[Dict[str, Any]]):
        """
        Build search indexes for both dense and sparse search.
        
        Args:
            documents: List of documents with 'id', 'text', and 'metadata'
        """
        try:
            self.logger.info(f"Building search indexes for {len(documents)} documents")
            
            # Build BM25 index for sparse search
            if BM25_AVAILABLE:
                self.sparse_searcher.build_index(documents)
            else:
                self.logger.warning("BM25 not available, sparse search will be disabled")
            
            self.logger.info("Search indexes built successfully")
            
        except Exception as e:
            error = handle_error(e, {"document_count": len(documents)})
            self.logger.error(f"Index building failed: {error}")
            raise error
    
    def _update_search_stats(self, result_count: int):
        """Update search statistics."""
        total = self.search_stats["total_searches"]
        current_avg = self.search_stats["average_results"]
        
        if total == 1:
            self.search_stats["average_results"] = result_count
        else:
            new_avg = ((current_avg * (total - 1)) + result_count) / total
            self.search_stats["average_results"] = new_avg
    
    def get_search_stats(self) -> Dict[str, Any]:
        """Get search statistics."""
        stats = self.search_stats.copy()
        
        # Add component stats
        if self.sparse_searcher.is_indexed:
            stats["bm25_stats"] = self.sparse_searcher.get_index_stats()
        
        return stats
    
    async def health_check(self) -> Dict[str, Any]:
        """Check retrieval system health."""
        try:
            # Test dense search
            test_embedding = [0.1] * 3072
            dense_results = await self.dense_searcher.search(test_embedding, top_k=1)
            
            # Test sparse search
            sparse_healthy = self.sparse_searcher.is_indexed
            
            return {
                "status": "healthy",
                "service": "hybrid_retrieval",
                "components": {
                    "dense_search": "operational" if len(dense_results) >= 0 else "error",
                    "sparse_search": "operational" if sparse_healthy else "not_indexed",
                    "result_fusion": "operational"
                },
                "statistics": self.get_search_stats()
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "service": "hybrid_retrieval",
                "error": str(e)
            }


# Backward compatibility
class Retriever(HybridRetriever):
    """Backward compatibility alias."""
    
    def hybrid_search(self, query: str, filters: dict = None, top_k: int = 8) -> list:
        """Legacy method for backward compatibility."""
        import asyncio
        
        # Convert to async call
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If already in async context, create a task
            task = asyncio.create_task(
                super().hybrid_search(query, top_k=top_k, filters=filters)
            )
            return task
        else:
            # Run in new event loop
            return asyncio.run(
                super().hybrid_search(query, top_k=top_k, filters=filters)
            ) 