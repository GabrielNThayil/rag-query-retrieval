"""
Text chunking service with semantic awareness and metadata preservation.
"""
import re
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import asdict
import spacy
from spacy.lang.en import English

from app.models import (
    Chunk, ChunkMetadata, DocumentContent, DocumentContext, 
    HierarchyInfo, DocumentType
)
from app.config import get_settings
from app.utils.errors import RAGSystemError, ErrorCode, handle_error
from app.utils.logging import LoggerMixin, log_performance_metric
from app.utils.validators import validate_chunk_text, validate_token_count


class SemanticChunker(LoggerMixin):
    """
    Semantic text chunker that preserves document structure and creates
    optimal chunks for embedding and retrieval.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.config = self.settings.chunking
        self._nlp = None
        self._sentence_splitter = None
        
    @property
    def nlp(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            try:
                # Try to load the full model first
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                # Fallback to basic English model
                self.logger.warning("en_core_web_sm not found, using basic English model")
                self._nlp = English()
                # Add sentence segmenter
                self._nlp.add_pipe("sentencizer")
        return self._nlp
    
    @property
    def sentence_splitter(self):
        """Get sentence splitter based on configuration."""
        if self._sentence_splitter is None:
            if self.config.sentence_splitter == "spacy":
                self._sentence_splitter = self.nlp
            else:
                # Simple sentence splitter fallback
                self._sentence_splitter = self._simple_sentence_split
        return self._sentence_splitter
    
    def chunk_document(self, content: DocumentContent) -> List[Chunk]:
        """
        Main entry point for document chunking.
        
        Args:
            content: Document content with metadata
            
        Returns:
            List[Chunk]: List of text chunks with metadata
        """
        try:
            self.logger.info(f"Starting document chunking: {len(content.text)} characters")
            
            # Create document context
            doc_context = DocumentContext(
                document_id=content.document_id or str(uuid.uuid4()),
                document_type=content.document_type,
                source_path=content.source_path,
                metadata=content.metadata
            )
            
            # Perform chunking
            chunks = self._chunk_text_with_overlap(
                text=content.text,
                context=doc_context,
                hierarchy=getattr(content, 'hierarchy', None)
            )
            
            self.logger.info(f"Document chunking completed: {len(chunks)} chunks created")
            log_performance_metric("chunks_created", len(chunks), "count")
            
            return chunks
            
        except Exception as e:
            error = handle_error(e, {"document_id": content.document_id})
            self.logger.error(f"Document chunking failed: {error}")
            raise RAGSystemError(
                f"Chunking failed: {str(e)}",
                ErrorCode.CHUNKING_FAILED,
                cause=e
            )
    
    def _chunk_text_with_overlap(
        self, 
        text: str, 
        context: DocumentContext,
        hierarchy: Optional[HierarchyInfo] = None
    ) -> List[Chunk]:
        """
        Chunk text with semantic awareness and overlap.
        
        Args:
            text: Text to chunk
            context: Document context
            hierarchy: Document hierarchy information
            
        Returns:
            List[Chunk]: Generated chunks
        """
        # Split text into sentences
        sentences = self._split_into_sentences(text)
        
        # Calculate token counts for sentences
        sentence_tokens = [self._count_tokens(sent) for sent in sentences]
        
        chunks = []
        current_chunk_sentences = []
        current_chunk_tokens = 0
        chunk_index = 0
        
        # Track current page and section for metadata
        current_page = 1
        current_heading = ""
        current_section = ""
        
        for i, (sentence, token_count) in enumerate(zip(sentences, sentence_tokens)):
            # Update page and section tracking
            page_info = self._extract_page_info(sentence)
            if page_info:
                current_page = page_info
            
            heading_info = self._extract_heading_info(sentence, hierarchy)
            if heading_info:
                current_heading = heading_info["text"]
                current_section = heading_info.get("section", current_section)
            
            # Check if adding this sentence would exceed max chunk size
            if (current_chunk_tokens + token_count > self.config.max_chunk_size and 
                current_chunk_sentences):
                
                # Create chunk from current sentences
                chunk = self._create_chunk(
                    sentences=current_chunk_sentences,
                    chunk_index=chunk_index,
                    context=context,
                    page_number=current_page,
                    heading=current_heading,
                    section=current_section
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_sentences, overlap_tokens = self._calculate_overlap(
                    current_chunk_sentences, sentence_tokens[max(0, i-len(current_chunk_sentences)):i]
                )
                
                current_chunk_sentences = overlap_sentences + [sentence]
                current_chunk_tokens = overlap_tokens + token_count
                chunk_index += 1
            else:
                # Add sentence to current chunk
                current_chunk_sentences.append(sentence)
                current_chunk_tokens += token_count
        
        # Create final chunk if there are remaining sentences
        if current_chunk_sentences:
            chunk = self._create_chunk(
                sentences=current_chunk_sentences,
                chunk_index=chunk_index,
                context=context,
                page_number=current_page,
                heading=current_heading,
                section=current_section
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using configured splitter."""
        if callable(self.sentence_splitter):
            return self.sentence_splitter(text)
        else:
            # Use spaCy
            doc = self.sentence_splitter(text)
            sentences = []
            for sent in doc.sents:
                sentence_text = sent.text.strip()
                if sentence_text and len(sentence_text) > 10:  # Filter very short sentences
                    sentences.append(sentence_text)
            return sentences
    
    def _simple_sentence_split(self, text: str) -> List[str]:
        """Simple sentence splitting fallback."""
        # Basic sentence splitting using regex
        sentences = re.split(r'[.!?]+\s+', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
    
    def _count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Using simple approximation: ~4 characters per token for English.
        """
        # Simple approximation - can be replaced with actual tokenizer
        return max(1, len(text) // 4)
    
    def _extract_page_info(self, sentence: str) -> Optional[int]:
        """Extract page number from sentence if present."""
        # Look for page markers like [Page 5]
        page_match = re.search(r'\[Page (\d+)\]', sentence)
        if page_match:
            return int(page_match.group(1))
        return None
    
    def _extract_heading_info(
        self, 
        sentence: str, 
        hierarchy: Optional[HierarchyInfo]
    ) -> Optional[Dict[str, Any]]:
        """Extract heading information from sentence."""
        if not hierarchy or not hierarchy.headings:
            return None
        
        # Check if sentence matches any known headings
        sentence_clean = sentence.strip()
        for heading in hierarchy.headings:
            if heading["text"] in sentence_clean:
                return heading
        
        return None
    
    def _calculate_overlap(
        self, 
        sentences: List[str], 
        token_counts: List[int]
    ) -> Tuple[List[str], int]:
        """Calculate overlap sentences for next chunk."""
        if not sentences or self.config.overlap_size <= 0:
            return [], 0
        
        overlap_sentences = []
        overlap_tokens = 0
        
        # Take sentences from the end until we reach overlap size
        for i in range(len(sentences) - 1, -1, -1):
            if overlap_tokens + token_counts[i] <= self.config.overlap_size:
                overlap_sentences.insert(0, sentences[i])
                overlap_tokens += token_counts[i]
            else:
                break
        
        return overlap_sentences, overlap_tokens
    
    def _create_chunk(
        self,
        sentences: List[str],
        chunk_index: int,
        context: DocumentContext,
        page_number: int,
        heading: str,
        section: str
    ) -> Chunk:
        """Create a chunk from sentences with metadata."""
        # Combine sentences into chunk text
        chunk_text = " ".join(sentences)
        
        # Validate chunk text
        chunk_text = validate_chunk_text(chunk_text)
        
        # Count tokens
        token_count = validate_token_count(self._count_tokens(chunk_text))
        
        # Ensure minimum chunk size
        if token_count < self.config.min_chunk_size:
            self.logger.warning(f"Chunk {chunk_index} below minimum size: {token_count} tokens")
        
        # Create chunk metadata
        metadata = ChunkMetadata(
            document_id=context.document_id,
            page_number=page_number,
            heading=heading,
            section=section,
            chunk_index=chunk_index,
            token_count=token_count,
            document_type=context.document_type
        )
        
        # Generate chunk ID
        chunk_id = f"{context.document_id}_{chunk_index}"
        
        return Chunk(
            id=chunk_id,
            text=chunk_text,
            metadata=metadata
        )
    
    def get_chunk_statistics(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """Get statistics about the chunks."""
        if not chunks:
            return {"total_chunks": 0}
        
        token_counts = [chunk.metadata.token_count for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "total_tokens": sum(token_counts),
            "avg_tokens_per_chunk": sum(token_counts) / len(chunks),
            "min_tokens": min(token_counts),
            "max_tokens": max(token_counts),
            "pages_covered": len(set(chunk.metadata.page_number for chunk in chunks)),
            "unique_headings": len(set(chunk.metadata.heading for chunk in chunks if chunk.metadata.heading))
        }


# Backward compatibility alias
class Chunker(SemanticChunker):
    """Backward compatibility alias for SemanticChunker."""
    
    def chunk(self, text: str, metadata: dict) -> List[Chunk]:
        """Legacy method for backward compatibility."""
        # Convert to DocumentContent format
        content = DocumentContent(
            text=text,
            metadata=metadata,
            document_type=DocumentType.PDF,  # Default
            source_path="unknown"
        )
        
        return self.chunk_document(content)


class HierarchyDetector(LoggerMixin):
    """
    Advanced hierarchy detection for documents with legal/compliance structure.
    """
    
    def __init__(self):
        self.heading_patterns = [
            # Legal document patterns
            (r'^ARTICLE\s+[IVX\d]+[:\.]?\s*(.+)', 1, 'article'),
            (r'^SECTION\s+[\d\.]+[:\.]?\s*(.+)', 2, 'section'),
            (r'^CHAPTER\s+[\d\.]+[:\.]?\s*(.+)', 1, 'chapter'),
            (r'^PART\s+[IVX\d]+[:\.]?\s*(.+)', 1, 'part'),
            
            # Numbered headings
            (r'^(\d+\.)\s*([A-Z][^.]*)', 2, 'numbered'),
            (r'^(\d+\.\d+\.?)\s*([A-Z][^.]*)', 3, 'sub_numbered'),
            (r'^(\d+\.\d+\.\d+\.?)\s*([A-Z][^.]*)', 4, 'sub_sub_numbered'),
            
            # Lettered sections
            (r'^([A-Z]\.)\s*([A-Z][^.]*)', 3, 'lettered'),
            (r'^(\([a-z]\))\s*([A-Z][^.]*)', 4, 'sub_lettered'),
            
            # All caps headings
            (r'^([A-Z\s]{3,50})$', 2, 'caps_heading'),
            
            # Insurance/Policy specific
            (r'^(COVERAGE\s+[A-Z])[:\.]?\s*(.+)', 2, 'coverage'),
            (r'^(EXCLUSION\s+\d+)[:\.]?\s*(.+)', 3, 'exclusion'),
            (r'^(CONDITION\s+\d+)[:\.]?\s*(.+)', 3, 'condition'),
            (r'^(DEFINITION\s+\d*)[:\.]?\s*(.+)', 3, 'definition'),
        ]
        
        self.clause_patterns = [
            # Legal clause indicators
            r'provided that',
            r'subject to',
            r'except that',
            r'notwithstanding',
            r'in the event that',
            r'shall be deemed',
            r'shall not apply',
            r'is excluded',
            r'is covered',
            r'waiting period',
            r'sub-limit',
            r'deductible',
        ]
    
    def detect_hierarchy(self, text: str) -> HierarchyInfo:
        """
        Detect document hierarchy from text.
        
        Args:
            text: Document text
            
        Returns:
            HierarchyInfo: Detected hierarchy information
        """
        lines = text.split('\n')
        headings = []
        sections = []
        current_section = None
        page_breaks = []
        
        for line_num, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Check for page breaks
            page_match = re.search(r'\[Page (\d+)\]', line)
            if page_match:
                page_breaks.append(int(page_match.group(1)))
                continue
            
            # Check for headings
            heading_info = self._detect_heading(line, line_num)
            if heading_info:
                headings.append(heading_info)
                
                # Update current section
                if heading_info['level'] <= 2:
                    if current_section:
                        current_section['end_line'] = line_num
                        sections.append(current_section)
                    
                    current_section = {
                        'name': heading_info['text'],
                        'start_line': line_num,
                        'level': heading_info['level'],
                        'type': heading_info['type']
                    }
        
        # Close last section
        if current_section:
            current_section['end_line'] = len(lines)
            sections.append(current_section)
        
        return HierarchyInfo(
            headings=headings,
            sections=sections,
            page_breaks=page_breaks
        )
    
    def _detect_heading(self, line: str, line_num: int) -> Optional[Dict[str, Any]]:
        """Detect if a line is a heading."""
        # Try each pattern
        for pattern, level, heading_type in self.heading_patterns:
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                return {
                    'text': line,
                    'level': level,
                    'type': heading_type,
                    'line': line_num,
                    'pattern_match': match.groups() if match.groups() else None
                }
        
        # Additional heuristics
        if self._is_likely_heading(line):
            return {
                'text': line,
                'level': 4,
                'type': 'heuristic',
                'line': line_num
            }
        
        return None
    
    def _is_likely_heading(self, line: str) -> bool:
        """Use heuristics to detect headings."""
        # Short lines that are mostly uppercase
        if (len(line) < 80 and 
            len(line) > 5 and 
            sum(1 for c in line if c.isupper()) / len(line.replace(' ', '')) > 0.7):
            return True
        
        # Lines ending with colon
        if line.endswith(':') and len(line) < 100:
            return True
        
        # Lines with specific formatting
        if re.match(r'^[A-Z][a-z]+(\s+[A-Z][a-z]+)*:?$', line):
            return True
        
        return False
    
    def identify_clause_boundaries(self, text: str) -> List[Dict[str, Any]]:
        """
        Identify legal clause boundaries in text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of clause boundary information
        """
        clauses = []
        sentences = re.split(r'[.!?]+\s+', text)
        
        current_clause = {
            'start_sentence': 0,
            'sentences': [],
            'type': 'general',
            'indicators': []
        }
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check for clause indicators
            indicators = self._find_clause_indicators(sentence)
            
            if indicators:
                # Start new clause if we found strong indicators
                if current_clause['sentences']:
                    current_clause['end_sentence'] = i - 1
                    current_clause['text'] = ' '.join(current_clause['sentences'])
                    clauses.append(current_clause.copy())
                
                current_clause = {
                    'start_sentence': i,
                    'sentences': [sentence],
                    'type': self._classify_clause_type(sentence, indicators),
                    'indicators': indicators
                }
            else:
                current_clause['sentences'].append(sentence)
        
        # Add final clause
        if current_clause['sentences']:
            current_clause['end_sentence'] = len(sentences) - 1
            current_clause['text'] = ' '.join(current_clause['sentences'])
            clauses.append(current_clause)
        
        return clauses
    
    def _find_clause_indicators(self, sentence: str) -> List[str]:
        """Find clause indicators in a sentence."""
        indicators = []
        sentence_lower = sentence.lower()
        
        for pattern in self.clause_patterns:
            if re.search(pattern, sentence_lower):
                indicators.append(pattern)
        
        return indicators
    
    def _classify_clause_type(self, sentence: str, indicators: List[str]) -> str:
        """Classify the type of clause based on indicators."""
        sentence_lower = sentence.lower()
        
        if any(word in sentence_lower for word in ['exclude', 'exclusion', 'not covered']):
            return 'exclusion'
        elif any(word in sentence_lower for word in ['cover', 'coverage', 'indemnify']):
            return 'coverage'
        elif any(word in sentence_lower for word in ['condition', 'provided', 'subject to']):
            return 'condition'
        elif any(word in sentence_lower for word in ['waiting period', 'wait']):
            return 'waiting_period'
        elif any(word in sentence_lower for word in ['limit', 'maximum', 'sub-limit']):
            return 'limit'
        elif any(word in sentence_lower for word in ['definition', 'means', 'defined as']):
            return 'definition'
        else:
            return 'general'


class MetadataEnricher(LoggerMixin):
    """
    Enriches chunk metadata with additional contextual information.
    """
    
    def __init__(self):
        self.hierarchy_detector = HierarchyDetector()
    
    def enrich_chunk_metadata(
        self, 
        chunk: Chunk, 
        document_context: DocumentContext,
        full_text: str
    ) -> Chunk:
        """
        Enrich chunk metadata with additional context.
        
        Args:
            chunk: Chunk to enrich
            document_context: Document context
            full_text: Full document text for context
            
        Returns:
            Chunk with enriched metadata
        """
        # Detect clause information
        clause_info = self._analyze_chunk_clauses(chunk.text)
        
        # Detect semantic features
        semantic_features = self._extract_semantic_features(chunk.text)
        
        # Calculate chunk importance
        importance_score = self._calculate_importance_score(
            chunk.text, 
            chunk.metadata.heading,
            clause_info
        )
        
        # Create enriched metadata
        enriched_metadata = ChunkMetadata(
            document_id=chunk.metadata.document_id,
            page_number=chunk.metadata.page_number,
            heading=chunk.metadata.heading,
            section=chunk.metadata.section,
            chunk_index=chunk.metadata.chunk_index,
            token_count=chunk.metadata.token_count,
            document_type=chunk.metadata.document_type,
            created_at=chunk.metadata.created_at
        )
        
        # Add enriched fields (would extend ChunkMetadata in real implementation)
        enriched_data = asdict(enriched_metadata)
        enriched_data.update({
            'clause_types': clause_info.get('types', []),
            'clause_indicators': clause_info.get('indicators', []),
            'semantic_features': semantic_features,
            'importance_score': importance_score,
            'contains_numbers': self._contains_numbers(chunk.text),
            'contains_dates': self._contains_dates(chunk.text),
            'contains_amounts': self._contains_amounts(chunk.text),
            'language_complexity': self._assess_language_complexity(chunk.text)
        })
        
        return Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=chunk.metadata,  # Keep original metadata structure
            embedding=chunk.embedding
        )
    
    def _analyze_chunk_clauses(self, text: str) -> Dict[str, Any]:
        """Analyze clause information in chunk text."""
        clauses = self.hierarchy_detector.identify_clause_boundaries(text)
        
        clause_types = []
        indicators = []
        
        for clause in clauses:
            clause_types.append(clause['type'])
            indicators.extend(clause['indicators'])
        
        return {
            'types': list(set(clause_types)),
            'indicators': list(set(indicators)),
            'count': len(clauses)
        }
    
    def _extract_semantic_features(self, text: str) -> List[str]:
        """Extract semantic features from text."""
        features = []
        text_lower = text.lower()
        
        # Financial terms
        if any(term in text_lower for term in ['premium', 'deductible', 'limit', 'amount', 'cost']):
            features.append('financial')
        
        # Time-related terms
        if any(term in text_lower for term in ['period', 'duration', 'days', 'months', 'years']):
            features.append('temporal')
        
        # Legal terms
        if any(term in text_lower for term in ['shall', 'liability', 'obligation', 'rights']):
            features.append('legal')
        
        # Medical terms
        if any(term in text_lower for term in ['medical', 'treatment', 'diagnosis', 'surgery']):
            features.append('medical')
        
        # Coverage terms
        if any(term in text_lower for term in ['coverage', 'benefit', 'protection', 'insurance']):
            features.append('coverage')
        
        return features
    
    def _calculate_importance_score(
        self, 
        text: str, 
        heading: str, 
        clause_info: Dict[str, Any]
    ) -> float:
        """Calculate importance score for chunk."""
        score = 0.5  # Base score
        
        # Boost for headings
        if heading:
            score += 0.2
            if any(word in heading.lower() for word in ['coverage', 'exclusion', 'condition']):
                score += 0.1
        
        # Boost for important clause types
        important_types = ['coverage', 'exclusion', 'condition', 'definition']
        if any(ctype in clause_info.get('types', []) for ctype in important_types):
            score += 0.2
        
        # Boost for financial information
        if any(term in text.lower() for term in ['amount', 'limit', 'premium', 'deductible']):
            score += 0.1
        
        return min(1.0, score)  # Cap at 1.0
    
    def _contains_numbers(self, text: str) -> bool:
        """Check if text contains numerical information."""
        return bool(re.search(r'\d+', text))
    
    def _contains_dates(self, text: str) -> bool:
        """Check if text contains date information."""
        date_patterns = [
            r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
            r'\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{2,4}',
            r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{2,4}'
        ]
        
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in date_patterns)
    
    def _contains_amounts(self, text: str) -> bool:
        """Check if text contains monetary amounts."""
        amount_patterns = [
            r'[\$₹€£¥]\s*\d+(?:,\d{3})*(?:\.\d{2})?',
            r'\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:dollars?|rupees?|euros?|pounds?)',
            r'\d+\s*(?:lakh|crore|million|billion|thousand)'
        ]
        
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in amount_patterns)
    
    def _assess_language_complexity(self, text: str) -> str:
        """Assess the language complexity of the text."""
        words = text.split()
        if not words:
            return 'simple'
        
        # Calculate average word length
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        # Count complex words (more than 6 characters)
        complex_words = sum(1 for word in words if len(word) > 6)
        complexity_ratio = complex_words / len(words)
        
        # Count sentences
        sentences = re.split(r'[.!?]+', text)
        avg_sentence_length = len(words) / max(1, len([s for s in sentences if s.strip()]))
        
        # Determine complexity
        if avg_word_length > 6 and complexity_ratio > 0.3 and avg_sentence_length > 20:
            return 'complex'
        elif avg_word_length > 5 and complexity_ratio > 0.2:
            return 'moderate'
        else:
            return 'simple' 