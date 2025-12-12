"""
Unit tests for document processor module.
"""

import pytest
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from document_processor import DocumentProcessor, DocumentChunk


class TestDocumentChunk:
    """Test DocumentChunk dataclass."""
    
    def test_valid_chunk_creation(self):
        """Test creating a valid chunk."""
        chunk = DocumentChunk(
            content="This is test content",
            metadata={'source': 'test.pdf'},
            chunk_id='test_1'
        )
        assert chunk.content == "This is test content"
        assert chunk.metadata['source'] == 'test.pdf'
        assert chunk.chunk_id == 'test_1'
    
    def test_empty_content_raises_error(self):
        """Test that empty content raises ValueError."""
        with pytest.raises(ValueError):
            DocumentChunk(
                content="",
                metadata={},
                chunk_id='test_1'
            )


class TestDocumentProcessor:
    """Test DocumentProcessor class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.processor = DocumentProcessor(
            chunk_size=100,
            chunk_overlap=20,
            chunking_strategy="recursive"
        )
    
    def test_processor_initialization(self):
        """Test processor initializes correctly."""
        assert self.processor.chunk_size == 100
        assert self.processor.chunk_overlap == 20
        assert self.processor.strategy == "recursive"
    
    def test_text_cleaning(self):
        """Test text cleaning functionality."""
        dirty_text = "This  has   excessive    whitespace\n\n\nand newlines"
        clean_text = self.processor._clean_text(dirty_text)
        assert "  " not in clean_text  # No double spaces
        assert clean_text.strip() == clean_text  # No leading/trailing space
    
    def test_chunk_text_basic(self):
        """Test basic text chunking."""
        text = "This is a test document. " * 10  # Create longer text
        chunks = self.processor.chunk_text(text, metadata={'source': 'test'})
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        assert all(chunk.metadata['source'] == 'test' for chunk in chunks)
    
    def test_chunk_text_empty_returns_empty_list(self):
        """Test that empty text returns empty list."""
        chunks = self.processor.chunk_text("", metadata={})
        assert chunks == []
    
    def test_chunk_metadata_includes_indices(self):
        """Test that chunks include proper indexing."""
        text = "This is a test. " * 20
        chunks = self.processor.chunk_text(text)
        
        for i, chunk in enumerate(chunks):
            assert chunk.metadata['chunk_index'] == i
            assert chunk.metadata['total_chunks'] == len(chunks)
    
    def test_table_to_markdown(self):
        """Test table conversion to markdown."""
        table = [
            ['Header1', 'Header2'],
            ['Row1Col1', 'Row1Col2'],
            ['Row2Col1', 'Row2Col2']
        ]
        markdown = self.processor._table_to_markdown(table)
        
        assert '| Header1 | Header2 |' in markdown
        assert '| --- | --- |' in markdown
        assert '| Row1Col1 | Row1Col2 |' in markdown


class TestIntegration:
    """Integration tests requiring actual files."""
    
    @pytest.fixture
    def sample_pdf_path(self, tmp_path):
        """Create a sample PDF for testing."""
        # Note: This would require pypdf or reportlab to create actual PDF
        # For now, we'll skip if file doesn't exist
        return tmp_path / "sample.pdf"
    
    @pytest.mark.skipif(
        not Path("tests/fixtures/sample.pdf").exists(),
        reason="Sample PDF not available"
    )
    def test_process_document_full_pipeline(self):
        """Test complete document processing pipeline."""
        processor = DocumentProcessor(chunk_size=500)
        chunks = processor.process_document("tests/fixtures/sample.pdf")
        
        assert len(chunks) > 0
        assert all(chunk.metadata.get('source') for chunk in chunks)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])