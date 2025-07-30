"""
Vector database operations for storing and retrieving embeddings.
"""
import asyncio
import json
import pickle
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np

try:
    import pinecone
    from pinecone import Pinecone, ServerlessSpec
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from app.models import EmbeddedChunk, RetrievalResult, ChunkMetadata
from app.config import get_settings
from app.utils.errors import (
    RAGSystemError, ErrorCode, ExternalServiceError, handle_error
)
from app.utils.logging import LoggerMixin, log_performance_metric


class VectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    async def upsert_embeddings(self, embedded_chunks: List[EmbeddedChunk]) -> bool:
        """Store embeddings in the vector database."""
        pass
    
    @abstractmethod
    async def search_similar(
        self, 
        query_embedding: List[float], 
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Search for similar embeddings."""
        pass
    
    @abstractmethod
    async def delete_embeddings(self, chunk_ids: List[str]) -> bool:
        """Delete embeddings by chunk IDs."""
        pass
    
    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        pass
    
    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """Check vector store health."""
        pass


class PineconeVectorStore(VectorStore, LoggerMixin):
    """
    Pinecone vector store implementation.
    """
    
    def __init__(self):
        if not PINECONE_AVAILABLE:
            raise RAGSystemError(
                "Pinecone is not available. Install with: pip install pinecone-client",
                ErrorCode.VECTOR_DB_CONNECTION_FAILED
            )
        
        self.settings = get_settings()
        self.config = self.settings.pinecone
        self.pc = Pinecone(api_key=self.config.api_key)
        self.index = None
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize Pinecone index."""
        try:
            # Check if index exists
            existing_indexes = self.pc.list_indexes()
            index_names = [idx.name for idx in existing_indexes]
            
            if self.config.index_name not in index_names:
                self.logger.info(f"Creating Pinecone index: {self.config.index_name}")
                
                # Create index
                self.pc.create_index(
                    name=self.config.index_name,
                    dimension=self.config.dimension,
                    metric=self.config.metric,
                    spec=ServerlessSpec(
                        cloud='aws',
                        region='us-east-1'
                    )
                )
                
                # Wait for index to be ready
                import time
                time.sleep(10)
            
            # Connect to index
            self.index = self.pc.Index(self.config.index_name)
            self.logger.info(f"Connected to Pinecone index: {self.config.index_name}")
            
        except Exception as e:
            raise ExternalServiceError(
                f"Failed to initialize Pinecone index: {str(e)}",
                "pinecone",
                ErrorCode.VECTOR_DB_CONNECTION_FAILED,
                cause=e
            )
    
    async def upsert_embeddings(self, embedded_chunks: List[EmbeddedChunk]) -> bool:
        """Store embeddings in Pinecone."""
        if not embedded_chunks:
            return True
        
        try:
            self.logger.info(f"Upserting {len(embedded_chunks)} embeddings to Pinecone")
            
            # Prepare vectors for upsert
            vectors = []
            for embedded_chunk in embedded_chunks:
                chunk = embedded_chunk.chunk
                metadata = {
                    "document_id": chunk.metadata.document_id,
                    "page_number": chunk.metadata.page_number,
                    "heading": chunk.metadata.heading,
                    "section": chunk.metadata.section,
                    "chunk_index": chunk.metadata.chunk_index,
                    "token_count": chunk.metadata.token_count,
                    "document_type": chunk.metadata.document_type.value,
                    "text": chunk.text[:1000],  # Truncate text for metadata
                    "created_at": chunk.metadata.created_at.isoformat()
                }
                
                vectors.append({
                    "id": chunk.id,
                    "values": embedded_chunk.embedding,
                    "metadata": metadata
                })
            
            # Upsert in batches
            batch_size = 100  # Pinecone batch limit
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                
                # Run upsert in thread pool to avoid blocking
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    None, 
                    lambda: self.index.upsert(
                        vectors=batch,
                        namespace=self.config.namespace
                    )
                )
            
            self.logger.info(f"Successfully upserted {len(embedded_chunks)} embeddings")
            log_performance_metric("pinecone_upsert_count", len(embedded_chunks), "embeddings")
            
            return True
            
        except Exception as e:
            error = handle_error(e, {"chunk_count": len(embedded_chunks)})
            self.logger.error(f"Pinecone upsert failed: {error}")
            raise ExternalServiceError(
                f"Failed to upsert embeddings to Pinecone: {str(e)}",
                "pinecone",
                ErrorCode.VECTOR_DB_OPERATION_FAILED,
                cause=e
            )
    
    async def search_similar(
        self, 
        query_embedding: List[float], 
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Search for similar embeddings in Pinecone."""
        try:
            self.logger.info(f"Searching Pinecone for top {top_k} similar embeddings")
            
            # Prepare filter
            pinecone_filter = {}
            if filters:
                for key, value in filters.items():
                    if key in ["document_id", "document_type"]:
                        pinecone_filter[key] = {"$eq": value}
                    elif key == "page_number" and isinstance(value, (list, tuple)):
                        pinecone_filter[key] = {"$in": value}
            
            # Run search in thread pool
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.index.query(
                    vector=query_embedding,
                    top_k=top_k,
                    include_metadata=True,
                    namespace=self.config.namespace,
                    filter=pinecone_filter if pinecone_filter else None
                )
            )
            
            # Convert to RetrievalResult objects
            results = []
            for match in response.matches:
                metadata_dict = match.metadata
                
                # Reconstruct ChunkMetadata
                chunk_metadata = ChunkMetadata(
                    document_id=metadata_dict.get("document_id", ""),
                    page_number=metadata_dict.get("page_number", 1),
                    heading=metadata_dict.get("heading", ""),
                    section=metadata_dict.get("section", ""),
                    chunk_index=metadata_dict.get("chunk_index", 0),
                    token_count=metadata_dict.get("token_count", 0),
                    document_type=metadata_dict.get("document_type", "pdf")
                )
                
                result = RetrievalResult(
                    chunk_id=match.id,
                    text=metadata_dict.get("text", ""),
                    similarity_score=float(match.score),
                    metadata=chunk_metadata,
                    retrieval_method="dense"
                )
                results.append(result)
            
            self.logger.info(f"Found {len(results)} similar embeddings")
            log_performance_metric("pinecone_search_results", len(results), "results")
            
            return results
            
        except Exception as e:
            error = handle_error(e, {"top_k": top_k, "filters": filters})
            self.logger.error(f"Pinecone search failed: {error}")
            raise ExternalServiceError(
                f"Failed to search Pinecone: {str(e)}",
                "pinecone",
                ErrorCode.VECTOR_DB_OPERATION_FAILED,
                cause=e
            )
    
    async def delete_embeddings(self, chunk_ids: List[str]) -> bool:
        """Delete embeddings from Pinecone."""
        if not chunk_ids:
            return True
        
        try:
            self.logger.info(f"Deleting {len(chunk_ids)} embeddings from Pinecone")
            
            # Run delete in thread pool
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self.index.delete(
                    ids=chunk_ids,
                    namespace=self.config.namespace
                )
            )
            
            self.logger.info(f"Successfully deleted {len(chunk_ids)} embeddings")
            return True
            
        except Exception as e:
            error = handle_error(e, {"chunk_ids": chunk_ids})
            self.logger.error(f"Pinecone delete failed: {error}")
            raise ExternalServiceError(
                f"Failed to delete embeddings from Pinecone: {str(e)}",
                "pinecone",
                ErrorCode.VECTOR_DB_OPERATION_FAILED,
                cause=e
            )
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get Pinecone index statistics."""
        try:
            loop = asyncio.get_event_loop()
            stats = await loop.run_in_executor(
                None,
                lambda: self.index.describe_index_stats()
            )
            
            return {
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness,
                "namespaces": dict(stats.namespaces) if stats.namespaces else {}
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get Pinecone stats: {e}")
            return {"error": str(e)}
    
    async def health_check(self) -> Dict[str, Any]:
        """Check Pinecone health."""
        try:
            stats = await self.get_stats()
            return {
                "status": "healthy",
                "service": "pinecone",
                "index_name": self.config.index_name,
                "stats": stats
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "service": "pinecone",
                "error": str(e)
            }


class FAISSVectorStore(VectorStore, LoggerMixin):
    """
    FAISS vector store implementation for local development.
    """
    
    def __init__(self):
        if not FAISS_AVAILABLE:
            raise RAGSystemError(
                "FAISS is not available. Install with: pip install faiss-cpu",
                ErrorCode.VECTOR_DB_CONNECTION_FAILED
            )
        
        self.settings = get_settings()
        self.config = self.settings.faiss
        self.index = None
        self.metadata_store = {}  # Store metadata separately
        self.id_to_index = {}  # Map chunk IDs to FAISS indices
        self.index_to_id = {}  # Map FAISS indices to chunk IDs
        self.next_index = 0
        
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize FAISS index."""
        try:
            index_path = Path(self.config.index_path)
            index_path.parent.mkdir(parents=True, exist_ok=True)
            
            index_file = index_path / "faiss.index"
            metadata_file = index_path / "metadata.pkl"
            mapping_file = index_path / "mappings.pkl"
            
            if index_file.exists():
                # Load existing index
                self.logger.info(f"Loading existing FAISS index from {index_file}")
                self.index = faiss.read_index(str(index_file))
                
                # Load metadata
                if metadata_file.exists():
                    with open(metadata_file, 'rb') as f:
                        self.metadata_store = pickle.load(f)
                
                # Load mappings
                if mapping_file.exists():
                    with open(mapping_file, 'rb') as f:
                        mappings = pickle.load(f)
                        self.id_to_index = mappings.get('id_to_index', {})
                        self.index_to_id = mappings.get('index_to_id', {})
                        self.next_index = mappings.get('next_index', 0)
            else:
                # Create new index
                self.logger.info(f"Creating new FAISS index with dimension {self.config.dimension}")
                
                if self.config.index_type == "IndexFlatIP":
                    self.index = faiss.IndexFlatIP(self.config.dimension)
                elif self.config.index_type == "IndexFlatL2":
                    self.index = faiss.IndexFlatL2(self.config.dimension)
                else:
                    # Default to inner product
                    self.index = faiss.IndexFlatIP(self.config.dimension)
            
            self.logger.info(f"FAISS index initialized with {self.index.ntotal} vectors")
            
        except Exception as e:
            raise RAGSystemError(
                f"Failed to initialize FAISS index: {str(e)}",
                ErrorCode.VECTOR_DB_CONNECTION_FAILED,
                cause=e
            )
    
    async def upsert_embeddings(self, embedded_chunks: List[EmbeddedChunk]) -> bool:
        """Store embeddings in FAISS."""
        if not embedded_chunks:
            return True
        
        try:
            self.logger.info(f"Adding {len(embedded_chunks)} embeddings to FAISS")
            
            # Prepare vectors and metadata
            vectors = []
            for embedded_chunk in embedded_chunks:
                chunk = embedded_chunk.chunk
                
                # Store metadata
                self.metadata_store[chunk.id] = {
                    "document_id": chunk.metadata.document_id,
                    "page_number": chunk.metadata.page_number,
                    "heading": chunk.metadata.heading,
                    "section": chunk.metadata.section,
                    "chunk_index": chunk.metadata.chunk_index,
                    "token_count": chunk.metadata.token_count,
                    "document_type": chunk.metadata.document_type.value,
                    "text": chunk.text,
                    "created_at": chunk.metadata.created_at.isoformat()
                }
                
                # Map chunk ID to FAISS index
                faiss_index = self.next_index
                self.id_to_index[chunk.id] = faiss_index
                self.index_to_id[faiss_index] = chunk.id
                self.next_index += 1
                
                vectors.append(embedded_chunk.embedding)
            
            # Convert to numpy array
            vectors_array = np.array(vectors, dtype=np.float32)
            
            # Add to FAISS index
            self.index.add(vectors_array)
            
            # Save index and metadata
            await self._save_index()
            
            self.logger.info(f"Successfully added {len(embedded_chunks)} embeddings to FAISS")
            log_performance_metric("faiss_upsert_count", len(embedded_chunks), "embeddings")
            
            return True
            
        except Exception as e:
            error = handle_error(e, {"chunk_count": len(embedded_chunks)})
            self.logger.error(f"FAISS upsert failed: {error}")
            raise RAGSystemError(
                f"Failed to upsert embeddings to FAISS: {str(e)}",
                ErrorCode.VECTOR_DB_OPERATION_FAILED,
                cause=e
            )
    
    async def search_similar(
        self, 
        query_embedding: List[float], 
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Search for similar embeddings in FAISS."""
        try:
            self.logger.info(f"Searching FAISS for top {top_k} similar embeddings")
            
            if self.index.ntotal == 0:
                return []
            
            # Convert query to numpy array
            query_vector = np.array([query_embedding], dtype=np.float32)
            
            # Search
            scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
            
            # Convert results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for invalid indices
                    continue
                
                chunk_id = self.index_to_id.get(idx)
                if not chunk_id:
                    continue
                
                metadata_dict = self.metadata_store.get(chunk_id, {})
                
                # Apply filters
                if filters and not self._matches_filters(metadata_dict, filters):
                    continue
                
                # Reconstruct ChunkMetadata
                from app.models import DocumentType
                chunk_metadata = ChunkMetadata(
                    document_id=metadata_dict.get("document_id", ""),
                    page_number=metadata_dict.get("page_number", 1),
                    heading=metadata_dict.get("heading", ""),
                    section=metadata_dict.get("section", ""),
                    chunk_index=metadata_dict.get("chunk_index", 0),
                    token_count=metadata_dict.get("token_count", 0),
                    document_type=DocumentType(metadata_dict.get("document_type", "pdf"))
                )
                
                result = RetrievalResult(
                    chunk_id=chunk_id,
                    text=metadata_dict.get("text", ""),
                    similarity_score=float(score),
                    metadata=chunk_metadata,
                    retrieval_method="dense"
                )
                results.append(result)
            
            # Sort by similarity score (descending)
            results.sort(key=lambda x: x.similarity_score, reverse=True)
            
            self.logger.info(f"Found {len(results)} similar embeddings")
            log_performance_metric("faiss_search_results", len(results), "results")
            
            return results[:top_k]
            
        except Exception as e:
            error = handle_error(e, {"top_k": top_k, "filters": filters})
            self.logger.error(f"FAISS search failed: {error}")
            raise RAGSystemError(
                f"Failed to search FAISS: {str(e)}",
                ErrorCode.VECTOR_DB_OPERATION_FAILED,
                cause=e
            )
    
    def _matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches filters."""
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
    
    async def delete_embeddings(self, chunk_ids: List[str]) -> bool:
        """Delete embeddings from FAISS."""
        # FAISS doesn't support deletion directly
        # For now, just remove from metadata and mappings
        # In production, you'd rebuild the index
        
        if not chunk_ids:
            return True
        
        try:
            self.logger.info(f"Marking {len(chunk_ids)} embeddings as deleted in FAISS")
            
            for chunk_id in chunk_ids:
                if chunk_id in self.metadata_store:
                    del self.metadata_store[chunk_id]
                
                if chunk_id in self.id_to_index:
                    faiss_idx = self.id_to_index[chunk_id]
                    del self.id_to_index[chunk_id]
                    if faiss_idx in self.index_to_id:
                        del self.index_to_id[faiss_idx]
            
            # Save updated metadata
            await self._save_index()
            
            self.logger.info(f"Marked {len(chunk_ids)} embeddings as deleted")
            return True
            
        except Exception as e:
            error = handle_error(e, {"chunk_ids": chunk_ids})
            self.logger.error(f"FAISS delete failed: {error}")
            return False
    
    async def _save_index(self):
        """Save FAISS index and metadata to disk."""
        try:
            index_path = Path(self.config.index_path)
            index_path.mkdir(parents=True, exist_ok=True)
            
            # Save FAISS index
            index_file = index_path / "faiss.index"
            faiss.write_index(self.index, str(index_file))
            
            # Save metadata
            metadata_file = index_path / "metadata.pkl"
            with open(metadata_file, 'wb') as f:
                pickle.dump(self.metadata_store, f)
            
            # Save mappings
            mapping_file = index_path / "mappings.pkl"
            mappings = {
                'id_to_index': self.id_to_index,
                'index_to_id': self.index_to_id,
                'next_index': self.next_index
            }
            with open(mapping_file, 'wb') as f:
                pickle.dump(mappings, f)
            
        except Exception as e:
            self.logger.error(f"Failed to save FAISS index: {e}")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get FAISS index statistics."""
        return {
            "total_vector_count": self.index.ntotal,
            "dimension": self.index.d,
            "index_type": self.config.index_type,
            "metadata_count": len(self.metadata_store)
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Check FAISS health."""
        try:
            stats = await self.get_stats()
            return {
                "status": "healthy",
                "service": "faiss",
                "index_path": self.config.index_path,
                "stats": stats
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "service": "faiss",
                "error": str(e)
            }


class VectorStoreFactory:
    """Factory for creating vector store instances."""
    
    @staticmethod
    def create_vector_store() -> VectorStore:
        """Create appropriate vector store based on configuration."""
        settings = get_settings()
        
        if settings.use_pinecone:
            if not PINECONE_AVAILABLE:
                raise RAGSystemError(
                    "Pinecone requested but not available. Install with: pip install pinecone-client",
                    ErrorCode.CONFIGURATION_ERROR
                )
            return PineconeVectorStore()
        else:
            if not FAISS_AVAILABLE:
                raise RAGSystemError(
                    "FAISS requested but not available. Install with: pip install faiss-cpu",
                    ErrorCode.CONFIGURATION_ERROR
                )
            return FAISSVectorStore()
    
    @staticmethod
    def get_available_stores() -> List[str]:
        """Get list of available vector stores."""
        stores = []
        if PINECONE_AVAILABLE:
            stores.append("pinecone")
        if FAISS_AVAILABLE:
            stores.append("faiss")
        return stores