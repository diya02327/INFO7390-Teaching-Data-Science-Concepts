# scripts/create_sample_pdfs.py
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

def create_sample_pdf(filename, content):
    """Create a simple PDF for testing."""
    c = canvas.Canvas(f"data/sample_documents/{filename}", pagesize=letter)
    c.setFont("Helvetica", 12)
    
    # Split content into lines
    y = 750
    for line in content.split('\n'):
        c.drawString(50, y, line)
        y -= 20
        if y < 50:  # New page
            c.showPage()
            y = 750
    
    c.save()

# Create sample documents
create_sample_pdf("rag_intro.pdf", """
What is RAG?
RAG stands for Retrieval-Augmented Generation.
It combines information retrieval with text generation.
RAG systems retrieve relevant documents and use them as context.
This allows LLMs to answer questions about specific information.
""")

create_sample_pdf("vector_search.pdf", """
Vector Similarity Search
Documents are converted to embedding vectors.
Similar documents have similar vectors.
We use cosine similarity to find relevant documents.
This enables semantic search beyond keyword matching.
""")