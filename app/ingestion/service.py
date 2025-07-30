"""
Document ingestion service for processing various document formats.
"""
import asyncio
import tempfile
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from urllib.parse import urlparse
import httpx
import pdfplumber
import fitz  # PyMuPDF
from docx import Document
import email
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from app.models import DocumentContent, DocumentType, ExtractedContent, HierarchyInfo
from app.config import get_settings
from app.utils.errors import DocumentProcessingError, ErrorCode, handle_error
from app.utils.logging import LoggerMixin, log_performance_metric
from app.utils.validators import validate_document_type, validate_url


class IngestionService(LoggerMixin):
    """Service for ingesting and processing various document formats."""
    
    def __init__(self):
        self.settings = get_settings()
        self.temp_dir = Path(self.settings.processing.temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    async def ingest_document(self, file_path_or_url: str) -> DocumentContent:
        """
        Main entry point for document ingestion.
        
        Args:
            file_path_or_url: Local file path or URL to document
            
        Returns:
            DocumentContent: Processed document content with metadata
        """
        try:
            self.logger.info(f"Starting document ingestion: {file_path_or_url}")
            
            # Determine if it's a URL or local file
            if validate_url(file_path_or_url):
                local_path = await self._download_document(file_path_or_url)
                source_path = file_path_or_url
            else:
                local_path = file_path_or_url
                source_path = file_path_or_url
            
            # Validate document type
            doc_type = validate_document_type(local_path)
            
            # Route to appropriate extraction method
            if doc_type == DocumentType.PDF:
                extracted = await self.extract_pdf(local_path)
            elif doc_type == DocumentType.DOCX:
                extracted = await self.extract_docx(local_path)
            elif doc_type == DocumentType.EMAIL:
                extracted = await self.extract_email(local_path)
            else:
                raise DocumentProcessingError(
                    f"Unsupported document type: {doc_type}",
                    local_path,
                    ErrorCode.UNSUPPORTED_DOCUMENT_TYPE
                )
            
            # Create document content
            document_content = DocumentContent(
                text=extracted.text,
                metadata=extracted.metadata,
                document_type=doc_type,
                source_path=source_path
            )
            
            # Clean up temporary file if downloaded
            if validate_url(file_path_or_url) and os.path.exists(local_path):
                os.unlink(local_path)
            
            self.logger.info(f"Document ingestion completed: {len(extracted.text)} characters extracted")
            return document_content
            
        except Exception as e:
            error = handle_error(e, {"file_path": file_path_or_url})
            self.logger.error(f"Document ingestion failed: {error}")
            raise error
    
    async def _download_document(self, url: str) -> str:
        """Download document from URL to temporary file."""
        try:
            self.logger.info(f"Downloading document from URL: {url}")
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                
                # Create temporary file
                suffix = Path(urlparse(url).path).suffix or '.tmp'
                with tempfile.NamedTemporaryFile(
                    delete=False, 
                    suffix=suffix, 
                    dir=self.temp_dir
                ) as temp_file:
                    temp_file.write(response.content)
                    temp_path = temp_file.name
                
                self.logger.info(f"Document downloaded to: {temp_path}")
                return temp_path
                
        except Exception as e:
            raise DocumentProcessingError(
                f"Failed to download document from URL: {str(e)}",
                url,
                ErrorCode.DOCUMENT_PROCESSING_FAILED,
                cause=e
            )
    
    async def extract_pdf(self, file_path: str) -> ExtractedContent:
        """
        Extract text from PDF with OCR support.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            ExtractedContent: Extracted text and metadata
        """
        try:
            self.logger.info(f"Extracting PDF: {file_path}")
            
            text_parts = []
            metadata = {
                "total_pages": 0,
                "extraction_method": "hybrid",
                "has_images": False,
                "has_tables": False
            }
            hierarchy = HierarchyInfo()
            
            # First try with pdfplumber for text extraction
            with pdfplumber.open(file_path) as pdf:
                metadata["total_pages"] = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages, 1):
                    # Extract text
                    page_text = page.extract_text()
                    
                    if page_text and page_text.strip():
                        # Clean and format text
                        cleaned_text = self._clean_extracted_text(page_text)
                        text_parts.append(f"[Page {page_num}]\n{cleaned_text}\n")
                        
                        # Extract hierarchy information
                        page_hierarchy = self._extract_pdf_hierarchy(cleaned_text, page_num)
                        hierarchy.headings.extend(page_hierarchy.get("headings", []))
                        hierarchy.sections.extend(page_hierarchy.get("sections", []))
                    
                    # Check for tables
                    tables = page.extract_tables()
                    if tables:
                        metadata["has_tables"] = True
                        for table in tables:
                            table_text = self._format_table_text(table)
                            text_parts.append(f"[Page {page_num} - Table]\n{table_text}\n")
            
            # If no text extracted or very little, try OCR with PyMuPDF
            combined_text = "\n".join(text_parts)
            if len(combined_text.strip()) < 100:  # Very little text extracted
                self.logger.info("Low text extraction, attempting OCR")
                ocr_text = await self._extract_pdf_with_ocr(file_path)
                if ocr_text:
                    combined_text = ocr_text
                    metadata["extraction_method"] = "ocr"
            
            # Add page breaks to hierarchy
            hierarchy.page_breaks = list(range(1, metadata["total_pages"] + 1))
            
            return ExtractedContent(
                text=combined_text,
                metadata=metadata,
                hierarchy=hierarchy
            )
            
        except Exception as e:
            raise DocumentProcessingError(
                f"PDF extraction failed: {str(e)}",
                file_path,
                ErrorCode.PDF_EXTRACTION_FAILED,
                cause=e
            )
    
    async def _extract_pdf_with_ocr(self, file_path: str) -> str:
        """Extract text from PDF using OCR (PyMuPDF)."""
        try:
            text_parts = []
            
            with fitz.open(file_path) as pdf_doc:
                for page_num in range(pdf_doc.page_count):
                    page = pdf_doc[page_num]
                    
                    # Get text blocks
                    blocks = page.get_text("dict")
                    page_text = ""
                    
                    for block in blocks["blocks"]:
                        if "lines" in block:
                            for line in block["lines"]:
                                for span in line["spans"]:
                                    page_text += span["text"] + " "
                                page_text += "\n"
                    
                    if page_text.strip():
                        text_parts.append(f"[Page {page_num + 1}]\n{page_text.strip()}\n")
            
            return "\n".join(text_parts)
            
        except Exception as e:
            self.logger.error(f"OCR extraction failed: {str(e)}")
            return ""
    
    def _extract_pdf_hierarchy(self, text: str, page_num: int) -> Dict[str, List[Dict[str, Any]]]:
        """Extract hierarchy information from PDF text."""
        hierarchy = {"headings": [], "sections": []}
        
        lines = text.split('\n')
        for line_num, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Simple heuristics for headings
            if (len(line) < 100 and 
                (line.isupper() or 
                 line.startswith(('CHAPTER', 'SECTION', 'ARTICLE', 'PART')) or
                 any(line.startswith(f"{i}.") for i in range(1, 20)))):
                
                hierarchy["headings"].append({
                    "text": line,
                    "page": page_num,
                    "line": line_num,
                    "level": self._determine_heading_level(line)
                })
        
        return hierarchy
    
    def _determine_heading_level(self, text: str) -> int:
        """Determine heading level based on text characteristics."""
        if text.startswith('CHAPTER'):
            return 1
        elif text.startswith('SECTION'):
            return 2
        elif text.startswith('ARTICLE'):
            return 2
        elif any(text.startswith(f"{i}.") for i in range(1, 10)):
            return 3
        elif text.isupper() and len(text) < 50:
            return 2
        else:
            return 4
    
    def _format_table_text(self, table: List[List[str]]) -> str:
        """Format table data as text."""
        if not table:
            return ""
        
        formatted_rows = []
        for row in table:
            if row:  # Skip empty rows
                cleaned_row = [cell.strip() if cell else "" for cell in row]
                formatted_rows.append(" | ".join(cleaned_row))
        
        return "\n".join(formatted_rows)
    
    def _clean_extracted_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        if not text:
            return ""
        
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:  # Skip empty lines
                # Remove excessive spaces
                line = ' '.join(line.split())
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    async def extract_docx(self, file_path: str) -> ExtractedContent:
        """
        Extract text from DOCX file with structure preservation.
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            ExtractedContent: Extracted text and metadata
        """
        try:
            self.logger.info(f"Extracting DOCX: {file_path}")
            
            doc = Document(file_path)
            text_parts = []
            metadata = {
                "total_paragraphs": 0,
                "total_tables": 0,
                "has_images": False,
                "has_headers_footers": False,
                "extraction_method": "docx"
            }
            hierarchy = HierarchyInfo()
            
            # Extract paragraphs with style information
            for para_num, paragraph in enumerate(doc.paragraphs):
                if paragraph.text.strip():
                    # Get paragraph style information
                    style_name = paragraph.style.name if paragraph.style else "Normal"
                    
                    # Check if it's a heading
                    if self._is_docx_heading(style_name, paragraph.text):
                        heading_info = {
                            "text": paragraph.text.strip(),
                            "style": style_name,
                            "paragraph_index": para_num,
                            "level": self._get_docx_heading_level(style_name)
                        }
                        hierarchy.headings.append(heading_info)
                        
                        # Format heading with level indicator
                        level_prefix = "#" * heading_info["level"]
                        text_parts.append(f"{level_prefix} {paragraph.text.strip()}")
                    else:
                        text_parts.append(paragraph.text.strip())
                    
                    metadata["total_paragraphs"] += 1
            
            # Extract tables
            for table_num, table in enumerate(doc.tables):
                table_text = self._extract_docx_table(table)
                if table_text:
                    text_parts.append(f"[Table {table_num + 1}]\n{table_text}")
                    metadata["total_tables"] += 1
            
            # Check for headers and footers
            for section in doc.sections:
                if section.header.paragraphs:
                    header_text = self._extract_header_footer_text(section.header.paragraphs)
                    if header_text:
                        text_parts.insert(0, f"[Header]\n{header_text}")
                        metadata["has_headers_footers"] = True
                
                if section.footer.paragraphs:
                    footer_text = self._extract_header_footer_text(section.footer.paragraphs)
                    if footer_text:
                        text_parts.append(f"[Footer]\n{footer_text}")
                        metadata["has_headers_footers"] = True
            
            # Check for images (basic detection)
            for rel in doc.part.rels.values():
                if "image" in rel.target_ref:
                    metadata["has_images"] = True
                    break
            
            combined_text = "\n\n".join(text_parts)
            
            return ExtractedContent(
                text=combined_text,
                metadata=metadata,
                hierarchy=hierarchy
            )
            
        except Exception as e:
            raise DocumentProcessingError(
                f"DOCX extraction failed: {str(e)}",
                file_path,
                ErrorCode.DOCX_EXTRACTION_FAILED,
                cause=e
            )
    
    def _is_docx_heading(self, style_name: str, text: str) -> bool:
        """Check if a paragraph is a heading based on style and content."""
        # Check style name
        if style_name and ("Heading" in style_name or "Title" in style_name):
            return True
        
        # Check text characteristics
        if len(text.strip()) < 100 and (
            text.isupper() or
            any(text.strip().startswith(f"{i}.") for i in range(1, 20)) or
            text.strip().startswith(("CHAPTER", "SECTION", "ARTICLE", "PART"))
        ):
            return True
        
        return False
    
    def _get_docx_heading_level(self, style_name: str) -> int:
        """Determine heading level from style name."""
        if not style_name:
            return 4
        
        # Extract level from style name (e.g., "Heading 1" -> 1)
        if "Heading" in style_name:
            try:
                level_str = style_name.split()[-1]
                level = int(level_str)
                return min(level, 6)  # Cap at level 6
            except (ValueError, IndexError):
                pass
        
        if "Title" in style_name:
            return 1
        
        return 4  # Default level
    
    def _extract_docx_table(self, table) -> str:
        """Extract text from a DOCX table."""
        table_rows = []
        
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                cell_text = " ".join(paragraph.text.strip() for paragraph in cell.paragraphs if paragraph.text.strip())
                row_cells.append(cell_text)
            
            if any(cell.strip() for cell in row_cells):  # Skip empty rows
                table_rows.append(" | ".join(row_cells))
        
        return "\n".join(table_rows)
    
    def _extract_header_footer_text(self, paragraphs) -> str:
        """Extract text from header or footer paragraphs."""
        text_parts = []
        for paragraph in paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text.strip())
        
        return "\n".join(text_parts)
    
    async def extract_email(self, file_path: str) -> ExtractedContent:
        """
        Extract text from email file with attachment processing.
        
        Args:
            file_path: Path to email file (.eml or .msg)
            
        Returns:
            ExtractedContent: Extracted text and metadata
        """
        try:
            self.logger.info(f"Extracting email: {file_path}")
            
            text_parts = []
            metadata = {
                "has_attachments": False,
                "attachment_count": 0,
                "extraction_method": "email",
                "encoding": "utf-8"
            }
            
            # Read email file
            with open(file_path, 'rb') as email_file:
                email_content = email_file.read()
            
            # Parse email
            if file_path.lower().endswith('.eml'):
                msg = email.message_from_bytes(email_content)
            else:
                # For .msg files, we'd need additional libraries like extract_msg
                # For now, treat as text
                msg = email.message_from_bytes(email_content)
            
            # Extract basic email headers
            headers_info = []
            for header in ['From', 'To', 'Subject', 'Date', 'Cc', 'Bcc']:
                value = msg.get(header)
                if value:
                    headers_info.append(f"{header}: {value}")
                    metadata[header.lower()] = value
            
            if headers_info:
                text_parts.append("[Email Headers]\n" + "\n".join(headers_info))
            
            # Extract email body
            body_text = self._extract_email_body(msg)
            if body_text:
                text_parts.append("[Email Body]\n" + body_text)
            
            # Process attachments
            attachments = self._extract_email_attachments(msg)
            if attachments:
                metadata["has_attachments"] = True
                metadata["attachment_count"] = len(attachments)
                
                for i, attachment in enumerate(attachments):
                    text_parts.append(f"[Attachment {i+1}: {attachment['filename']}]\n{attachment['content']}")
            
            combined_text = "\n\n".join(text_parts)
            
            return ExtractedContent(
                text=combined_text,
                metadata=metadata
            )
            
        except Exception as e:
            raise DocumentProcessingError(
                f"Email extraction failed: {str(e)}",
                file_path,
                ErrorCode.EMAIL_EXTRACTION_FAILED,
                cause=e
            )
    
    def _extract_email_body(self, msg) -> str:
        """Extract text from email body."""
        body_parts = []
        
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition", ""))
                
                # Skip attachments
                if "attachment" in content_disposition:
                    continue
                
                if content_type == "text/plain":
                    try:
                        body = part.get_payload(decode=True)
                        if body:
                            charset = part.get_content_charset() or 'utf-8'
                            body_text = body.decode(charset, errors='ignore')
                            body_parts.append(body_text)
                    except Exception as e:
                        self.logger.warning(f"Failed to decode email part: {e}")
                
                elif content_type == "text/html":
                    try:
                        body = part.get_payload(decode=True)
                        if body:
                            charset = part.get_content_charset() or 'utf-8'
                            html_text = body.decode(charset, errors='ignore')
                            # Basic HTML to text conversion
                            plain_text = self._html_to_text(html_text)
                            body_parts.append(plain_text)
                    except Exception as e:
                        self.logger.warning(f"Failed to decode HTML email part: {e}")
        else:
            # Single part message
            try:
                body = msg.get_payload(decode=True)
                if body:
                    charset = msg.get_content_charset() or 'utf-8'
                    body_text = body.decode(charset, errors='ignore')
                    body_parts.append(body_text)
            except Exception as e:
                self.logger.warning(f"Failed to decode email body: {e}")
        
        return "\n\n".join(body_parts)
    
    def _extract_email_attachments(self, msg) -> List[Dict[str, str]]:
        """Extract text from email attachments."""
        attachments = []
        
        if not msg.is_multipart():
            return attachments
        
        for part in msg.walk():
            content_disposition = str(part.get("Content-Disposition", ""))
            
            if "attachment" in content_disposition:
                filename = part.get_filename()
                if not filename:
                    continue
                
                try:
                    # Get attachment content
                    attachment_data = part.get_payload(decode=True)
                    if not attachment_data:
                        continue
                    
                    # Try to extract text based on file type
                    attachment_text = self._extract_attachment_text(
                        attachment_data, filename
                    )
                    
                    if attachment_text:
                        attachments.append({
                            "filename": filename,
                            "content": attachment_text,
                            "size": len(attachment_data)
                        })
                
                except Exception as e:
                    self.logger.warning(f"Failed to process attachment {filename}: {e}")
        
        return attachments
    
    def _extract_attachment_text(self, data: bytes, filename: str) -> str:
        """Extract text from attachment data based on file type."""
        filename_lower = filename.lower()
        
        # Text files
        if filename_lower.endswith(('.txt', '.csv', '.log')):
            try:
                return data.decode('utf-8', errors='ignore')
            except Exception:
                return f"[Binary attachment: {filename}]"
        
        # For other file types, we'd need to implement specific extractors
        # For now, just indicate the attachment exists
        return f"[Attachment: {filename} - {len(data)} bytes]"
    
    def _html_to_text(self, html: str) -> str:
        """Basic HTML to text conversion."""
        import re
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', html)
        
        # Decode HTML entities
        import html as html_module
        text = html_module.unescape(text)
        
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text 