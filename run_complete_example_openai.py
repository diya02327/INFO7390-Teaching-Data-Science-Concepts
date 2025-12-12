"""
Complete RAG System Demo - OpenAI Version
==========================================

This demonstrates the full RAG pipeline using OpenAI GPT models.
"""

import sys
from pathlib import Path
import os

sys.path.insert(0, str(Path(__file__).parent / "src"))

from document_processor import DocumentProcessor
from vector_store import ChromaVectorStore
from src.complete_rag_system_openai import RAGSystem  # Updated version
from evaluation import RAGEvaluator
from openai import OpenAI


def main():
    print("=" * 60)
    print("RAG SYSTEM DEMO - OPENAI GPT-4o")
    print("=" * 60)
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ ERROR: OPENAI_API_KEY not set")
        print("Get your key: https://platform.openai.com/api-keys")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        return
    
    # === Initialize ===
    print("\n📦 Initializing components...")
    
    vector_store = ChromaVectorStore(
        collection_name="demo_openai",
        persist_directory="./demo_db_openai"
    )
    
    openai_client = OpenAI()
    
    rag_system = RAGSystem(
        vector_store=vector_store,
        llm_client=openai_client,
        model_name="gpt-4o-mini",  # Cost-effective choice!
        llm_provider="openai",
        retrieval_k=3
    )
    
    print("   ✓ Using OpenAI GPT-4o-mini")
    print("   ✓ Vector store ready")
    print("   ✓ RAG system configured")
    
    # === Sample Documents ===
    print("\n📄 Creating sample knowledge base...")
    
    sample_docs = [
        {
            'id': 'rag_def',
            'content': 'RAG (Retrieval-Augmented Generation) enhances LLMs by retrieving relevant information from a knowledge base before generating responses. This combines retrieval systems with generative models.',
            'metadata': {'source': 'rag_intro.txt', 'category': 'definition'}
        },
        {
            'id': 'rag_components',
            'content': 'A RAG system has three main components: a document store holding the knowledge base, an embedding model converting text to vectors, and an LLM generating answers. Vector similarity finds relevant documents.',
            'metadata': {'source': 'rag_architecture.txt', 'category': 'architecture'}
        },
        {
            'id': 'vector_search',
            'content': 'Vector similarity search represents text as high-dimensional embeddings. Similar documents have close vectors in embedding space. Cosine similarity measures distance between vectors.',
            'metadata': {'source': 'vector_databases.txt', 'category': 'technical'}
        },
    ]
    
    vector_store.add_documents(sample_docs)
    print(f"   ✓ Indexed {len(sample_docs)} documents")
    
    # === Test Queries ===
    print("\n🔍 Testing RAG system with GPT-4o-mini...\n")
    
    test_queries = [
        "What is RAG and how does it work?",
        "What are the main components of a RAG system?",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"Query {i}: {query}")
        print('='*60)
        
        response = rag_system.query(query, top_k=2)
        
        print(f"\n📝 Answer:")
        print(f"{response.answer}\n")
        
        print(f"📚 Sources Used:")
        for j, source in enumerate(response.sources, 1):
            print(f"   {j}. {source.metadata['source']} "
                  f"(similarity: {source.score:.3f})")
        
        print(f"\n📊 Metadata:")
        print(f"   Provider: {response.metadata['provider']}")
        print(f"   Model: {response.metadata['model']}")
        print(f"   Tokens: {response.metadata['input_tokens']} in, "
              f"{response.metadata['output_tokens']} out")
        print(f"   Latency: {response.metadata['latency_seconds']:.2f}s")
    
    print("\n✅ Demo complete!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()