"""
Comprehensive chunking service that integrates all chunking components.
"""
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime

from app.models import DocumentContent, Chunk, ProcessingMetrics
from app.chunking.chunker import SemanticChunker, HierarchyDetector, MetadataEnricher
from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, handle_error, ErrorCollector
from app.utils.logging import LoggerMixin, log_performance_metric, log_function_call
from app.utils.validators import validate_chunk_text


class ChunkingService(LoggerMixin):
    """
    Main chunking service that orchestrates the complete chunking pipeline.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.chunker = SemanticChunker()
        self.hierarchy_detector = HierarchyDetector()
        self.metadata_enricher = MetadataEnricher()
        self.error_collector = ErrorCollector()
    
    async def process_document(
        self, 
        content: DocumentContent,
        enrich_metadata: bool = True,
        validate_chunks: bool = True
    ) -> Dict[str, Any]:
        """
        Process a document through the complete chunking pipeline.
        
        Args:
            content: Document content to process
            enrich_metadata: Whether to enrich chunk metadata
            validate_chunks: Whether to validate chunks
            
        Returns:
            Dict containing chunks and processing metrics
        """
        start_time = datetime.utcnow()
        
        try:
            self.logger.info(f"Starting document chunking pipeline for: {content.source_path}")
            
            # Log function call
            log_function_call("process_document", {
                "document_id": content.document_id,
                "document_type": content.document_type.value,
                "text_length": len(content.text),
                "enrich_metadata": enrich_metadata,
                "validate_chunks": validate_chunks
            })
            
            # Step 1: Detect hierarchy if not already present
            if not hasattr(content, 'hierarchy') or not content.hierarchy:
                self.logger.info("Detecting document hierarchy")
                content.hierarchy = self.hierarchy_detector.detect_hierarchy(content.text)
            
            # Step 2: Perform chunking
            self.logger.info("Performing semantic chunking")
            chunks = self.chunker.chunk_document(content)
            
            if not chunks:
                raise RAGSystemError(
                    "No chunks were generated from document",
                    ErrorCode.CHUNKING_FAILED,
                    details={"document_id": content.document_id}
                )
            
            # Step 3: Validate chunks if requested
            if validate_chunks:
                self.logger.info("Validating chunks")
                chunks = await self._validate_chunks(chunks)
            
            # Step 4: Enrich metadata if requested
            if enrich_metadata:
                self.logger.info("Enriching chunk metadata")
                chunks = await self._enrich_chunks_metadata(chunks, content)
            
            # Step 5: Calculate metrics
            metrics = self._calculate_processing_metrics(start_time, chunks, content)
            
            # Step 6: Generate statistics
            chunk_stats = self.chunker.get_chunk_statistics(chunks)
            
            result = {
                "chunks": chunks,
                "metrics": metrics,
                "statistics": chunk_stats,
                "hierarchy": content.hierarchy,
                "processing_errors": self.error_collector.get_errors()
            }
            
            self.logger.info(f"Chunking pipeline completed: {len(chunks)} chunks generated")
            log_performance_metric("chunking_pipeline_duration", metrics.duration_seconds, "seconds")
            
            return result
            
        except Exception as e:
            error = handle_error(e, {
                "document_id": content.document_id,
                "document_type": content.document_type.value
            })
            self.logger.error(f"Chunking pipeline failed: {error}")
            raise error
        finally:
            self.error_collector.clear()
    
    async def process_multiple_documents(
        self,
        documents: List[DocumentContent],
        max_concurrent: int = 3,
        enrich_metadata: bool = True,
        validate_chunks: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Process multiple documents concurrently.
        
        Args:
            documents: List of documents to process
            max_concurrent: Maximum concurrent processing
            enrich_metadata: Whether to enrich metadata
            validate_chunks: Whether to validate chunks
            
        Returns:
            List of processing results
        """
        self.logger.info(f"Processing {len(documents)} documents concurrently")
        
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_single(doc: DocumentContent) -> Dict[str, Any]:
            async with semaphore:
                try:
                    return await self.process_document(
                        doc, 
                        enrich_metadata=enrich_metadata,
                        validate_chunks=validate_chunks
                    )
                except Exception as e:
                    self.logger.error(f"Failed to process document {doc.document_id}: {e}")
                    return {
                        "chunks": [],
                        "error": str(e),
                        "document_id": doc.document_id
                    }
        
        tasks = [process_single(doc) for doc in documents]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(f"Document {i} processing failed: {result}")
                processed_results.append({
                    "chunks": [],
                    "error": str(result),
                    "document_id": documents[i].document_id if i < len(documents) else f"unknown_{i}"
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def _validate_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Validate chunks and filter out invalid ones."""
        valid_chunks = []
        
        for chunk in chunks:
            try:
                # Validate chunk text
                validate_chunk_text(chunk.text)
                
                # Check minimum size
                if chunk.metadata.token_count < self.settings.chunking.min_chunk_size:
                    self.logger.warning(
                        f"Chunk {chunk.id} below minimum size: {chunk.metadata.token_count} tokens"
                    )
                    # Still include but log warning
                
                # Check maximum size
                if chunk.metadata.token_count > self.settings.chunking.max_chunk_size:
                    self.logger.warning(
                        f"Chunk {chunk.id} exceeds maximum size: {chunk.metadata.token_count} tokens"
                    )
                    # Could split further, but for now just log
                
                valid_chunks.append(chunk)
                
            except Exception as e:
                self.error_collector.add_error(e, {"chunk_id": chunk.id})
                self.logger.error(f"Chunk validation failed for {chunk.id}: {e}")
        
        self.logger.info(f"Validated {len(valid_chunks)}/{len(chunks)} chunks")
        return valid_chunks
    
    async def _enrich_chunks_metadata(
        self, 
        chunks: List[Chunk], 
        content: DocumentContent
    ) -> List[Chunk]:
        """Enrich metadata for all chunks."""
        enriched_chunks = []
        
        from app.models import DocumentContext
        context = DocumentContext(
            document_id=content.document_id,
            document_type=content.document_type,
            source_path=content.source_path,
            metadata=content.metadata
        )
        
        for chunk in chunks:
            try:
                enriched_chunk = self.metadata_enricher.enrich_chunk_metadata(
                    chunk, context, content.text
                )
                enriched_chunks.append(enriched_chunk)
            except Exception as e:
                self.error_collector.add_error(e, {"chunk_id": chunk.id})
                self.logger.error(f"Metadata enrichment failed for {chunk.id}: {e}")
                # Use original chunk if enrichment fails
                enriched_chunks.append(chunk)
        
        self.logger.info(f"Enriched metadata for {len(enriched_chunks)} chunks")
        return enriched_chunks
    
    def _calculate_processing_metrics(
        self, 
        start_time: datetime, 
        chunks: List[Chunk], 
        content: DocumentContent
    ) -> ProcessingMetrics:
        """Calculate processing metrics."""
        metrics = ProcessingMetrics(
            start_time=start_time,
            items_processed=len(chunks),
            errors_count=len(self.error_collector.get_errors())
        )
        metrics.complete()
        
        # Log additional metrics
        log_performance_metric("chunks_per_second", 
                             len(chunks) / max(metrics.duration_seconds, 0.001), "chunks/sec")
        log_performance_metric("characters_per_chunk", 
                             len(content.text) / max(len(chunks), 1), "chars/chunk")
        
        return metrics
    
    def get_service_health(self) -> Dict[str, Any]:
        """Get service health information."""
        try:
            # Test chunker initialization
            test_content = DocumentContent(
                text="Test sentence for health check.",
                metadata={},
                document_type=DocumentType.PDF,
                source_path="health_check"
            )
            
            test_chunks = self.chunker.chunk_document(test_content)
            
            return {
                "status": "healthy",
                "components": {
                    "chunker": "operational",
                    "hierarchy_detector": "operational",
                    "metadata_enricher": "operational"
                },
                "test_result": {
                    "chunks_generated": len(test_chunks),
                    "test_passed": len(test_chunks) > 0
                },
                "configuration": {
                    "max_chunk_size": self.settings.chunking.max_chunk_size,
                    "overlap_size": self.settings.chunking.overlap_size,
                    "min_chunk_size": self.settings.chunking.min_chunk_size
                }
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "components": {
                    "chunker": "error",
                    "hierarchy_detector": "unknown",
                    "metadata_enricher": "unknown"
                }
            }
    
    async def optimize_chunks_for_embedding(
        self, 
        chunks: List[Chunk],
        target_token_count: int = 512
    ) -> List[Chunk]:
        """
        Optimize chunks for embedding by adjusting sizes.
        
        Args:
            chunks: Chunks to optimize
            target_token_count: Target token count per chunk
            
        Returns:
            Optimized chunks
        """
        optimized_chunks = []
        
        for chunk in chunks:
            if chunk.metadata.token_count > target_token_count * 1.5:
                # Split large chunks
                sub_chunks = await self._split_large_chunk(chunk, target_token_count)
                optimized_chunks.extend(sub_chunks)
            elif chunk.metadata.token_count < target_token_count * 0.5:
                # Could merge small chunks, but for now keep as is
                optimized_chunks.append(chunk)
            else:
                # Chunk is already optimal size
                optimized_chunks.append(chunk)
        
        self.logger.info(f"Optimized {len(chunks)} chunks to {len(optimized_chunks)} chunks")
        return optimized_chunks
    
    async def _split_large_chunk(self, chunk: Chunk, target_size: int) -> List[Chunk]:
        """Split a large chunk into smaller ones."""
        sentences = chunk.text.split('. ')
        if len(sentences) <= 1:
            # Can't split further
            return [chunk]
        
        sub_chunks = []
        current_sentences = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence_tokens = self.chunker._count_tokens(sentence)
            
            if current_tokens + sentence_tokens > target_size and current_sentences:
                # Create sub-chunk
                sub_chunk_text = '. '.join(current_sentences) + '.'
                sub_chunk = self._create_sub_chunk(chunk, sub_chunk_text, len(sub_chunks))
                sub_chunks.append(sub_chunk)
                
                current_sentences = [sentence]
                current_tokens = sentence_tokens
            else:
                current_sentences.append(sentence)
                current_tokens += sentence_tokens
        
        # Add final sub-chunk
        if current_sentences:
            sub_chunk_text = '. '.join(current_sentences) + '.'
            sub_chunk = self._create_sub_chunk(chunk, sub_chunk_text, len(sub_chunks))
            sub_chunks.append(sub_chunk)
        
        return sub_chunks if sub_chunks else [chunk]
    
    def _create_sub_chunk(self, parent_chunk: Chunk, text: str, sub_index: int) -> Chunk:
        """Create a sub-chunk from a parent chunk."""
        from app.models import ChunkMetadata
        
        sub_metadata = ChunkMetadata(
            document_id=parent_chunk.metadata.document_id,
            page_number=parent_chunk.metadata.page_number,
            heading=parent_chunk.metadata.heading,
            section=parent_chunk.metadata.section,
            chunk_index=parent_chunk.metadata.chunk_index,
            token_count=self.chunker._count_tokens(text),
            document_type=parent_chunk.metadata.document_type
        )
        
        return Chunk(
            id=f"{parent_chunk.id}_sub_{sub_index}",
            text=text,
            metadata=sub_metadata
        )