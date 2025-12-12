"""
Document Processing Module for RAG System
This module handles document loading, parsing, and chunking strategies.

Teaching Focus: Demonstrates different chunking approaches and their tradeoffs
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import re
from pathlib import Path
import logging

# PDF processing
from pypdf import PdfReader
# Alternative: pdfplumber for better table handling
import pdfplumber

# Text splitting
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """
    Represents a processed document chunk with metadata.
    
    Attributes:
        content: The actual text content
        metadata: Document metadata (source, page, section, etc.)
        chunk_id: Unique identifier for this chunk
        embedding: Optional pre-computed embedding vector
    """
    content: str
    metadata: Dict[str, any]
    chunk_id: str
    embedding: Optional[List[float]] = None
    
    def __post_init__(self):
        """Validate chunk content"""
        if not self.content or not self.content.strip():
            raise ValueError("Chunk content cannot be empty")


class DocumentProcessor:
    """
    Handles document loading and chunking with multiple strategies.
    
    Teaching Note: This class demonstrates the importance of choosing
    appropriate chunking strategies based on document type and use case.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        chunking_strategy: str = "recursive"
    ):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Target size for each chunk (in characters/tokens)
            chunk_overlap: Overlap between consecutive chunks
            chunking_strategy: Strategy to use ('recursive', 'semantic', 'fixed')
        
        Teaching Note: Chunk overlap helps maintain context across boundaries.
        Typical overlap is 10-20% of chunk_size.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = chunking_strategy
        
        # Initialize text splitter based on strategy
        self.splitter = self._init_splitter()
        
        logger.info(
            f"DocumentProcessor initialized with {chunking_strategy} strategy, "
            f"chunk_size={chunk_size}, overlap={chunk_overlap}"
        )
    
    def _init_splitter(self):
        """
        Initialize the appropriate text splitter.
        
        Teaching Note: Different splitters work better for different content types:
        - Recursive: Best for general text (tries to split on paragraphs, then sentences)
        - Token-based: Better for controlling LLM context window usage
        - Semantic: Ideal when you need meaning-preserving chunks
        """
        if self.strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],  # Try these in order
                length_function=len,
            )
        elif self.strategy == "token":
            return TokenTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")
    
    def load_pdf(self, file_path: str) -> Tuple[str, Dict]:
        """
        Load and extract text from PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Tuple of (extracted_text, metadata)
        
        Teaching Note: PDF extraction is non-trivial. Different libraries handle
        tables, images, and formatting differently. Always validate extraction quality.
        """
        try:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"PDF file not found: {file_path}")
            
            # Method 1: PyPDF (faster, less accurate for complex layouts)
            with open(file_path, 'rb') as file:
                reader = PdfReader(file)
                text = ""
                for page_num, page in enumerate(reader.pages):
                    text += f"\n--- Page {page_num + 1} ---\n"
                    text += page.extract_text()
                
                metadata = {
                    'source': str(path.name),
                    'num_pages': len(reader.pages),
                    'source_type': 'pdf'
                }
            
            logger.info(f"Successfully loaded PDF: {file_path} ({len(text)} chars)")
            return text, metadata
            
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {str(e)}")
            raise
    
    def load_pdf_with_tables(self, file_path: str) -> Tuple[str, Dict]:
        """
        Load PDF with better table handling using pdfplumber.
        
        Teaching Note: Use this when your documents contain important tables.
        Tables require special handling to maintain structure.
        """
        try:
            text = ""
            metadata = {'tables': [], 'source': Path(file_path).name}
            
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    text += f"\n--- Page {page_num + 1} ---\n"
                    text += page.extract_text()
                    
                    # Extract tables separately
                    tables = page.extract_tables()
                    if tables:
                        for table_idx, table in enumerate(tables):
                            # Convert table to markdown format
                            table_md = self._table_to_markdown(table)
                            text += f"\n\nTable {table_idx + 1}:\n{table_md}\n"
                            metadata['tables'].append({
                                'page': page_num + 1,
                                'data': table
                            })
                
                metadata['num_pages'] = len(pdf.pages)
            
            return text, metadata
            
        except Exception as e:
            logger.error(f"Error loading PDF with tables: {str(e)}")
            raise
    
    @staticmethod
    def _table_to_markdown(table: List[List[str]]) -> str:
        """Convert table array to markdown format."""
        if not table or not table[0]:
            return ""
        
        # Header row
        md = "| " + " | ".join(str(cell or "") for cell in table[0]) + " |\n"
        md += "| " + " | ".join(["---"] * len(table[0])) + " |\n"
        
        # Data rows
        for row in table[1:]:
            md += "| " + " | ".join(str(cell or "") for cell in row) + " |\n"
        
        return md
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> List[DocumentChunk]:
        """
        Split text into chunks using configured strategy.
        
        Args:
            text: Text to chunk
            metadata: Base metadata to include in all chunks
            
        Returns:
            List of DocumentChunk objects
        
        Teaching Note: Good chunking preserves semantic meaning while staying
        within size limits. Monitor chunk quality by reviewing samples.
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for chunking")
            return []
        
        # Clean text
        text = self._clean_text(text)
        
        # Split using configured strategy
        chunks = self.splitter.split_text(text)
        
        # Create DocumentChunk objects with metadata
        doc_chunks = []
        base_metadata = metadata or {}
        
        for idx, chunk in enumerate(chunks):
            chunk_metadata = {
                **base_metadata,
                'chunk_index': idx,
                'total_chunks': len(chunks),
                'chunk_length': len(chunk)
            }
            
            doc_chunk = DocumentChunk(
                content=chunk,
                metadata=chunk_metadata,
                chunk_id=f"{base_metadata.get('source', 'unknown')}_{idx}"
            )
            doc_chunks.append(doc_chunk)
        
        logger.info(f"Created {len(doc_chunks)} chunks from text")
        return doc_chunks
    
    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Clean text by removing excessive whitespace and special characters.
        
        Teaching Note: Text cleaning is crucial but should preserve meaning.
        Be careful not to remove important punctuation or formatting.
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page headers/footers (common patterns)
        text = re.sub(r'Page \d+ of \d+', '', text)
        
        # Fix hyphenation at line breaks
        text = re.sub(r'(\w+)-\s+(\w+)', r'\1\2', text)
        
        return text.strip()
    
    def process_document(
        self,
        file_path: str,
        extract_tables: bool = False
    ) -> List[DocumentChunk]:
        """
        Complete document processing pipeline: load → extract → chunk.
        
        Args:
            file_path: Path to document
            extract_tables: Whether to use table-aware extraction
            
        Returns:
            List of processed DocumentChunk objects
        
        Teaching Note: This is your main entry point. It orchestrates
        the entire document processing workflow.
        """
        logger.info(f"Processing document: {file_path}")
        
        # Load document
        if extract_tables:
            text, metadata = self.load_pdf_with_tables(file_path)
        else:
            text, metadata = self.load_pdf(file_path)
        
        # Chunk text
        chunks = self.chunk_text(text, metadata)
        
        logger.info(
            f"Document processing complete: {len(chunks)} chunks created "
            f"from {metadata.get('num_pages', 0)} pages"
        )
        
        return chunks


# Example usage and testing
if __name__ == "__main__":
    # Initialize processor
    processor = DocumentProcessor(
        chunk_size=1000,
        chunk_overlap=200,
        chunking_strategy="recursive"
    )
    
    # Example: Process a sample document
    # chunks = processor.process_document("sample.pdf", extract_tables=True)
    
    # Print first chunk for inspection
    # if chunks:
    #     print(f"Sample chunk:\n{chunks[0].content[:500]}...")
    #     print(f"\nMetadata: {chunks[0].metadata}")