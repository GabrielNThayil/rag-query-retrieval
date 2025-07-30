"""
Supporting clause formatting and presentation system.
"""
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from app.models import RankedClause, ChunkMetadata, DocumentType

logger = logging.getLogger(__name__)


class FormatStyle(str, Enum):
    """Formatting styles for clause presentation."""
    DETAILED = "detailed"
    COMPACT = "compact"
    CITATION = "citation"
    LEGAL = "legal"


@dataclass
class FormattedClause:
    """Formatted clause with presentation metadata."""
    clause_id: str
    formatted_content: str
    page_reference: str
    document_reference: str
    section_reference: str
    relevance_indicator: str
    metadata: Dict[str, Any]
    citation: str


@dataclass
class ClauseGroup:
    """Group of related clauses."""
    group_id: str
    group_title: str
    clauses: List[FormattedClause]
    summary: str
    total_relevance: float


class SupportingClauseFormatter:
    """Formatter for supporting clauses with various presentation styles."""
    
    def __init__(self):
        """Initialize the clause formatter."""
        self.format_templates = self._initialize_format_templates()
        self.citation_styles = self._initialize_citation_styles()
        
        logger.info("Initialized supporting clause formatter")
    
    def _initialize_format_templates(self) -> Dict[FormatStyle, Dict[str, str]]:
        """Initialize formatting templates for different styles."""
        return {
            FormatStyle.DETAILED: {
                "header": "**{document_reference}** - Page {page_number}, {section_reference}",
                "content": "{content}",
                "footer": "*Relevance: {relevance_score:.1%} | Rank: #{rank}*",
                "separator": "\n\n---\n\n"
            },
            FormatStyle.COMPACT: {
                "header": "**{document_reference}** (p. {page_number})",
                "content": "{content}",
                "footer": "",
                "separator": "\n\n"
            },
            FormatStyle.CITATION: {
                "header": "[{citation_number}] {document_reference}, p. {page_number}",
                "content": "{content}",
                "footer": "",
                "separator": "\n\n"
            },
            FormatStyle.LEGAL: {
                "header": "**{document_reference}**, Section {section_reference}, Page {page_number}",
                "content": "{content}",
                "footer": "*(Relevance Score: {relevance_score:.3f})*",
                "separator": "\n\n---\n\n"
            }
        }
    
    def _initialize_citation_styles(self) -> Dict[str, str]:
        """Initialize citation style templates."""
        return {
            "apa": "{document_id} (p. {page_number}). {section_reference}.",
            "mla": "{document_id}. Page {page_number}, {section_reference}.",
            "chicago": "{document_id}, {page_number}, {section_reference}.",
            "legal": "{document_id} § {section_reference}, p. {page_number}."
        }    

    def format_supporting_clauses(
        self,
        clauses: List[RankedClause],
        style: FormatStyle = FormatStyle.DETAILED,
        max_clauses: Optional[int] = None,
        group_by_document: bool = False,
        include_citations: bool = True
    ) -> List[FormattedClause]:
        """
        Format supporting clauses for presentation.
        
        Args:
            clauses: List of ranked clauses to format
            style: Formatting style to use
            max_clauses: Maximum number of clauses to format
            group_by_document: Whether to group clauses by document
            include_citations: Whether to include citation information
            
        Returns:
            List of formatted clauses
        """
        try:
            logger.info(f"Formatting {len(clauses)} clauses with style: {style.value}")
            
            # Limit clauses if specified
            if max_clauses:
                clauses = clauses[:max_clauses]
            
            formatted_clauses = []
            
            for i, clause in enumerate(clauses, 1):
                formatted_clause = self._format_single_clause(
                    clause, style, i, include_citations
                )
                formatted_clauses.append(formatted_clause)
            
            # Group by document if requested
            if group_by_document:
                return self._group_clauses_by_document(formatted_clauses)
            
            return formatted_clauses
            
        except Exception as e:
            logger.error(f"Error formatting clauses: {e}")
            return []
    
    def _format_single_clause(
        self,
        clause: RankedClause,
        style: FormatStyle,
        citation_number: int,
        include_citations: bool
    ) -> FormattedClause:
        """Format a single clause according to the specified style."""
        template = self.format_templates[style]
        
        # Extract metadata
        metadata = clause.metadata
        
        # Create document reference
        document_reference = self._create_document_reference(metadata)
        
        # Create page reference
        page_reference = self._create_page_reference(metadata)
        
        # Create section reference
        section_reference = self._create_section_reference(metadata)
        
        # Create relevance indicator
        relevance_indicator = self._create_relevance_indicator(clause.similarity_score)
        
        # Format content
        formatted_content = self._format_content(clause.content, style)
        
        # Create citation
        citation = ""
        if include_citations:
            citation = self._create_citation(metadata, "legal")
        
        # Build the formatted clause
        header = template["header"].format(
            document_reference=document_reference,
            page_number=metadata.page_number,
            section_reference=section_reference,
            citation_number=citation_number
        )
        
        content = template["content"].format(content=formatted_content)
        
        footer = template["footer"].format(
            relevance_score=clause.similarity_score,
            rank=clause.rank
        ) if template["footer"] else ""
        
        # Combine parts
        full_formatted = header + "\n" + content
        if footer:
            full_formatted += "\n" + footer
        
        return FormattedClause(
            clause_id=clause.chunk_id,
            formatted_content=full_formatted,
            page_reference=page_reference,
            document_reference=document_reference,
            section_reference=section_reference,
            relevance_indicator=relevance_indicator,
            metadata={
                "original_rank": clause.rank,
                "similarity_score": clause.similarity_score,
                "document_type": metadata.document_type.value,
                "token_count": metadata.token_count
            },
            citation=citation
        )
    
    def _create_document_reference(self, metadata: ChunkMetadata) -> str:
        """Create a formatted document reference."""
        doc_id = metadata.document_id
        
        # Clean up document ID for presentation
        if doc_id.endswith('.pdf'):
            doc_id = doc_id[:-4]
        elif doc_id.endswith('.docx'):
            doc_id = doc_id[:-5]
        
        # Replace underscores and hyphens with spaces
        doc_id = doc_id.replace('_', ' ').replace('-', ' ')
        
        # Title case
        doc_id = doc_id.title()
        
        return doc_id
    
    def _create_page_reference(self, metadata: ChunkMetadata) -> str:
        """Create a formatted page reference."""
        if metadata.page_number > 0:
            return f"Page {metadata.page_number}"
        else:
            return "Page Unknown"
    
    def _create_section_reference(self, metadata: ChunkMetadata) -> str:
        """Create a formatted section reference."""
        if metadata.section and metadata.section.strip():
            return metadata.section
        elif metadata.heading and metadata.heading.strip():
            return metadata.heading
        else:
            return "General Section"
    
    def _create_relevance_indicator(self, similarity_score: float) -> str:
        """Create a relevance indicator based on similarity score."""
        if similarity_score >= 0.9:
            return "🟢 Highly Relevant"
        elif similarity_score >= 0.7:
            return "🟡 Moderately Relevant"
        elif similarity_score >= 0.5:
            return "🟠 Somewhat Relevant"
        else:
            return "🔴 Low Relevance"
    
    def _format_content(self, content: str, style: FormatStyle) -> str:
        """Format clause content according to style."""
        # Clean up content
        formatted_content = content.strip()
        
        # Remove excessive whitespace
        formatted_content = re.sub(r'\s+', ' ', formatted_content)
        
        # Style-specific formatting
        if style == FormatStyle.COMPACT:
            # Truncate if too long
            if len(formatted_content) > 200:
                formatted_content = formatted_content[:197] + "..."
        
        elif style == FormatStyle.LEGAL:
            # Add proper legal formatting
            formatted_content = self._add_legal_formatting(formatted_content)
        
        return formatted_content
    
    def _add_legal_formatting(self, content: str) -> str:
        """Add legal-style formatting to content."""
        # Capitalize legal terms
        legal_terms = [
            "shall", "must", "may", "provided that", "subject to",
            "notwithstanding", "whereas", "therefore", "herein",
            "thereof", "hereof", "hereunder"
        ]
        
        for term in legal_terms:
            pattern = r'\b' + re.escape(term) + r'\b'
            content = re.sub(pattern, term.upper(), content, flags=re.IGNORECASE)
        
        return content
    
    def _create_citation(self, metadata: ChunkMetadata, style: str = "legal") -> str:
        """Create a citation for the clause."""
        template = self.citation_styles.get(style, self.citation_styles["legal"])
        
        return template.format(
            document_id=self._create_document_reference(metadata),
            page_number=metadata.page_number,
            section_reference=self._create_section_reference(metadata)
        )
    
    def _group_clauses_by_document(
        self, 
        formatted_clauses: List[FormattedClause]
    ) -> List[ClauseGroup]:
        """Group formatted clauses by document."""
        document_groups = {}
        
        for clause in formatted_clauses:
            doc_ref = clause.document_reference
            
            if doc_ref not in document_groups:
                document_groups[doc_ref] = []
            
            document_groups[doc_ref].append(clause)
        
        # Create clause groups
        groups = []
        for doc_ref, clauses in document_groups.items():
            total_relevance = sum(
                clause.metadata["similarity_score"] for clause in clauses
            ) / len(clauses)
            
            summary = self._create_group_summary(clauses)
            
            group = ClauseGroup(
                group_id=f"group_{len(groups) + 1}",
                group_title=doc_ref,
                clauses=clauses,
                summary=summary,
                total_relevance=total_relevance
            )
            groups.append(group)
        
        # Sort groups by total relevance
        groups.sort(key=lambda g: g.total_relevance, reverse=True)
        
        return groups
    
    def _create_group_summary(self, clauses: List[FormattedClause]) -> str:
        """Create a summary for a group of clauses."""
        if len(clauses) == 1:
            return "Single relevant clause found"
        else:
            avg_relevance = sum(
                clause.metadata["similarity_score"] for clause in clauses
            ) / len(clauses)
            return f"{len(clauses)} clauses with average relevance of {avg_relevance:.1%}"
    
    def format_clause_list(
        self,
        clauses: List[RankedClause],
        style: FormatStyle = FormatStyle.DETAILED,
        title: str = "Supporting Policy Clauses",
        include_summary: bool = True
    ) -> str:
        """
        Format a complete list of clauses as a single formatted string.
        
        Args:
            clauses: List of ranked clauses
            style: Formatting style
            title: Title for the clause list
            include_summary: Whether to include a summary
            
        Returns:
            Formatted string containing all clauses
        """
        try:
            formatted_clauses = self.format_supporting_clauses(clauses, style)
            
            if not formatted_clauses:
                return "No supporting clauses available."
            
            # Build the formatted output
            output_parts = []
            
            # Add title
            if title:
                output_parts.append(f"# {title}\n")
            
            # Add summary if requested
            if include_summary:
                summary = self._create_list_summary(clauses)
                output_parts.append(f"{summary}\n")
            
            # Add formatted clauses
            template = self.format_templates[style]
            separator = template["separator"]
            
            clause_texts = [clause.formatted_content for clause in formatted_clauses]
            output_parts.append(separator.join(clause_texts))
            
            return "\n".join(output_parts)
            
        except Exception as e:
            logger.error(f"Error formatting clause list: {e}")
            return "Error formatting supporting clauses."
    
    def _create_list_summary(self, clauses: List[RankedClause]) -> str:
        """Create a summary for the entire clause list."""
        if not clauses:
            return "No clauses to summarize."
        
        total_clauses = len(clauses)
        avg_relevance = sum(clause.similarity_score for clause in clauses) / total_clauses
        
        # Count documents
        unique_docs = len(set(clause.metadata.document_id for clause in clauses))
        
        # Count document types
        doc_types = set(clause.metadata.document_type.value for clause in clauses)
        
        summary_parts = [
            f"Found {total_clauses} relevant clause{'s' if total_clauses != 1 else ''}",
            f"from {unique_docs} document{'s' if unique_docs != 1 else ''}",
            f"with average relevance of {avg_relevance:.1%}"
        ]
        
        if len(doc_types) > 1:
            summary_parts.append(f"across {len(doc_types)} document types")
        
        return " ".join(summary_parts) + "."
    
    def extract_key_phrases(self, clauses: List[RankedClause]) -> List[str]:
        """Extract key phrases from supporting clauses."""
        key_phrases = set()
        
        # Common insurance/legal key phrases patterns
        phrase_patterns = [
            r'\b(?:covered|coverage|includes?|benefits?)\b[^.]*',
            r'\b(?:excluded?|exclusions?|not covered|limitations?)\b[^.]*',
            r'\b(?:deductible|copay|coinsurance|premium)\b[^.]*',
            r'\b(?:subject to|provided that|if|when|upon)\b[^.]*',
            r'\b(?:shall|must|may|required?)\b[^.]*'
        ]
        
        for clause in clauses:
            content = clause.content.lower()
            
            for pattern in phrase_patterns:
                matches = re.findall(pattern, content, re.IGNORECASE)
                for match in matches:
                    # Clean and add phrase
                    phrase = match.strip()
                    if len(phrase) > 10 and len(phrase) < 100:  # Reasonable length
                        key_phrases.add(phrase)
        
        return sorted(list(key_phrases))[:10]  # Return top 10
    
    def create_citation_list(
        self,
        clauses: List[RankedClause],
        style: str = "legal"
    ) -> List[str]:
        """Create a list of citations for the clauses."""
        citations = []
        
        for i, clause in enumerate(clauses, 1):
            citation = self._create_citation(clause.metadata, style)
            citations.append(f"[{i}] {citation}")
        
        return citations
    
    def get_formatter_info(self) -> Dict[str, Any]:
        """Get information about the formatter configuration."""
        return {
            "available_styles": [style.value for style in FormatStyle],
            "citation_styles": list(self.citation_styles.keys()),
            "template_count": len(self.format_templates)
        }
    
    def health_check(self) -> bool:
        """Check if the formatter is healthy."""
        try:
            return (len(self.format_templates) > 0 and 
                   len(self.citation_styles) > 0)
        except Exception:
            return False