"""
Exercise 1: Build a Basic RAG System
=====================================

OBJECTIVE:
Create a simple RAG system that can answer questions about climate change
using 3 provided documents.

TASKS:
1. Process the provided documents into chunks
2. Create a vector store and index the chunks
3. Implement a query function that retrieves and generates answers
4. Test with sample questions

EXPECTED OUTCOME:
A working RAG system that can answer basic questions with source citations.

TIME: 45 minutes
DIFFICULTY: Beginner
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from document_processor import DocumentProcessor
from vector_store import ChromaVectorStore, EmbeddingGenerator
from complete_rag_system import RAGSystem
from anthropic import Anthropic
import os


def main():
    """
    Main exercise workflow.
    
    TODO: Complete the implementation by filling in the marked sections.
    """
    
    # === TASK 1: Initialize Components ===
    print("Task 1: Initializing RAG components...")
    
    # TODO: Initialize DocumentProcessor
    # HINT: Use chunk_size=500, chunk_overlap=100
    processor = None  # Replace with DocumentProcessor(...)
    
    # TODO: Initialize VectorStore
    # HINT: Use collection_name="climate_docs"
    vector_store = None  # Replace with ChromaVectorStore(...)
    
    # TODO: Initialize Anthropic client
    # HINT: Ensure ANTHROPIC_API_KEY is set in environment
    llm_client = None  # Replace with Anthropic()
    
    # TODO: Initialize RAGSystem
    # HINT: Pass vector_store and llm_client
    rag_system = None  # Replace with RAGSystem(...)
    
    print("✓ Components initialized\n")
    
    
    # === TASK 2: Index Documents ===
    print("Task 2: Processing and indexing documents...")
    
    # Document paths (these should exist in data/sample_documents/)
    documents = [
        "data/sample_documents/climate_basics.pdf",
        "data/sample_documents/climate_impacts.pdf",
        "data/sample_documents/climate_solutions.pdf"
    ]
    
    # TODO: Process each document and get chunks
    all_chunks = []
    for doc_path in documents:
        if not Path(doc_path).exists():
            print(f"Warning: {doc_path} not found. Creating placeholder...")
            continue
        
        # TODO: Process the document
        # HINT: chunks = processor.process_document(doc_path)
        chunks = []  # Replace with actual processing
        all_chunks.extend(chunks)
        print(f"  Processed {doc_path}: {len(chunks)} chunks")
    
    # TODO: Convert chunks to vector store format
    # HINT: Create list of dicts with 'id', 'content', 'metadata'
    documents_to_index = []  # Replace with chunk conversion
    
    # TODO: Add documents to vector store
    # HINT: vector_store.add_documents(documents_to_index)
    
    print(f"✓ Indexed {len(all_chunks)} chunks\n")
    
    
    # === TASK 3: Query the System ===
    print("Task 3: Testing RAG system with queries...")
    
    # Sample questions
    test_questions = [
        "What are the main causes of climate change?",
        "How does climate change affect sea levels?",
        "What are the most effective climate solutions?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\nQuestion {i}: {question}")
        
        # TODO: Query the RAG system
        # HINT: response = rag_system.query(question, top_k=3)
        response = None  # Replace with actual query
        
        # TODO: Print the answer and sources
        # HINT: Access response.answer and response.sources
        print(f"Answer: [TODO: Print answer]")
        print(f"Sources: [TODO: Print sources]")
        print(f"Confidence: [TODO: Print confidence]")
    
    print("\n✓ Query testing complete\n")
    
    
    # === TASK 4: Evaluation ===
    print("Task 4: Evaluate retrieval quality...")
    
    # TODO: For one question, manually check if retrieved documents are relevant
    # HINT: Use vector_store.search() to see what documents are retrieved
    test_query = "What is global warming?"
    
    # TODO: Retrieve documents
    # HINT: results = vector_store.search(test_query, top_k=5)
    results = []  # Replace with actual retrieval
    
    print(f"\nRetrieved documents for: '{test_query}'")
    for i, result in enumerate(results, 1):
        # TODO: Print document content and score
        print(f"  {i}. Score: [TODO] - Content: [TODO]")
    
    print("\n✓ Exercise complete!")
    print("\nNEXT STEPS:")
    print("1. Review your answers - are they accurate?")
    print("2. Check sources - are the right documents being retrieved?")
    print("3. Try different chunk sizes and see how it affects results")
    print("4. Experiment with retrieval_k parameter")


# === BONUS CHALLENGES ===
# 
# If you finish early, try these extensions:
#
# 1. Add metadata filtering:
#    - Retrieve only from specific documents
#    - Example: Filter by document type or date
#
# 2. Implement answer streaming:
#    - Show answer as it's being generated
#    - Hint: Use streaming in Anthropic API
#
# 3. Add confidence thresholding:
#    - Only return answers if confidence > 0.7
#    - Otherwise, return "Not enough information"
#
# 4. Create a simple UI:
#    - Use Streamlit or Gradio
#    - Allow users to ask questions interactively


if __name__ == "__main__":
    # Check prerequisites
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set in environment")
        print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)
    
    main()


# === SOLUTION CHECKLIST ===
# 
# Before submitting, verify:
# □ All TODOs are completed
# □ Code runs without errors
# □ Answers make sense for the questions
# □ Sources are being cited
# □ Retrieval quality looks reasonable
# □ You understand what each component does