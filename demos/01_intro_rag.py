#!/usr/bin/env python3
"""
Demo 1: Introduction to RAG Systems
====================================

Learn RAG basics through a simple, working example.

Topics Covered:
- Creating a vector store
- Indexing documents
- Querying the system
- Understanding results

Run: python demos/01_intro_rag.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from openai import OpenAI
import os


def print_section(title):
    """Pretty print section headers"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def main():
    print_section("DEMO 1: Introduction to RAG Systems")
    
    # Check prerequisites
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ Error: OPENAI_API_KEY not set")
        print("\nSet it with: export OPENAI_API_KEY='sk-your-key-here'")
        return
    
    print("🎯 Learning Objectives:")
    print("   1. Understand what RAG is")
    print("   2. See vector similarity search in action")
    print("   3. Query a complete RAG system")
    print("   4. Interpret confidence scores")
    
    # Step 1: Create Vector Store
    print_section("Step 1: Creating Vector Store")
    print("Vector stores enable semantic search over documents...")
    
    vector_store = ChromaVectorStore(
        collection_name="demo1_intro",
        persist_directory="./demo_dbs/demo1"
    )
    print("✅ Vector store created with embedding model: all-MiniLM-L6-v2")
    print("   (Converts text to 384-dimensional vectors)")
    
    # Step 2: Add Documents
    print_section("Step 2: Adding Knowledge Base")
    print("Let's add some documents about AI and programming...\n")
    
    sample_docs = [
        {
            'id': 'rag_def',
            'content': '''Retrieval-Augmented Generation (RAG) is an AI technique that 
            combines information retrieval with text generation. Instead of relying solely 
            on a language model's training data, RAG systems retrieve relevant documents 
            from a knowledge base and use them as context for generating answers. This 
            approach reduces hallucinations and enables AI systems to access up-to-date 
            or specialized information.''',
            'metadata': {'source': 'rag_intro.txt', 'topic': 'AI'}
        },
        {
            'id': 'python_def',
            'content': '''Python is a high-level, interpreted programming language known 
            for its simplicity and readability. Created by Guido van Rossum in 1991, 
            Python emphasizes code readability with significant whitespace. It supports 
            multiple programming paradigms including procedural, object-oriented, and 
            functional programming. Python is widely used in data science, machine learning, 
            web development, and automation.''',
            'metadata': {'source': 'python_intro.txt', 'topic': 'programming'}
        },
        {
            'id': 'vector_search',
            'content': '''Vector similarity search is a technique for finding similar items 
            based on their vector representations. Documents are converted to dense vectors 
            (embeddings) where semantically similar content has similar vectors. Search is 
            performed by calculating distances between vectors, typically using cosine 
            similarity. This enables semantic search that understands meaning rather than 
            just matching keywords.''',
            'metadata': {'source': 'vectors.txt', 'topic': 'AI'}
        }
    ]
    
    vector_store.add_documents(sample_docs)
    print(f"✅ Indexed {len(sample_docs)} documents")
    print("   Each document has been converted to vectors and stored")
    
    # Step 3: Test Vector Search (without LLM)
    print_section("Step 3: Vector Similarity Search (No LLM Yet!)")
    print("Let's search for documents about 'artificial intelligence'...\n")
    
    search_query = "artificial intelligence and machine learning"
    results = vector_store.search(search_query, top_k=2)
    
    print(f"Query: '{search_query}'\n")
    print("Top matching documents:")
    for i, result in enumerate(results, 1):
        print(f"\n  {i}. Similarity: {result.score:.3f}")
        print(f"     Source: {result.metadata['source']}")
        print(f"     Preview: {result.content[:100]}...")
    
    print("\n💡 Notice: Documents about RAG and vectors ranked highest!")
    print("   This is semantic search - it understands meaning, not just keywords.")
    
    # Step 4: Initialize RAG System
    print_section("Step 4: Adding Language Model (Complete RAG)")
    print("Now we add GPT-4o-mini to generate human-readable answers...\n")
    
    openai_client = OpenAI()
    rag_system = RAGSystem(
        vector_store=vector_store,
        llm_client=openai_client,
        model_name="gpt-4o-mini",
        llm_provider="openai",
        retrieval_k=2
    )
    print("✅ RAG system initialized")
    print("   Pipeline: Query → Retrieve Docs → Generate Answer")
    
    # Step 5: Ask Questions
    print_section("Step 5: Asking Questions")
    
    questions = [
        "What is RAG and why is it useful?",
        "Tell me about Python programming language",
        "How does vector similarity search work?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'─'*70}")
        print(f"Question {i}: {question}")
        print('─'*70)
        
        response = rag_system.query(question, top_k=2)
        
        print(f"\n📝 Answer:")
        print(f"{response.answer}\n")
        
        print(f"📊 Metadata:")
        print(f"   Confidence: {response.confidence:.3f} (higher = more reliable)")
        print(f"   Latency: {response.metadata['latency_seconds']:.2f}s")
        print(f"   Tokens: {response.metadata['input_tokens']} in, {response.metadata['output_tokens']} out")
        
        print(f"\n📚 Sources Used:")
        for j, source in enumerate(response.sources, 1):
            print(f"   {j}. {source.metadata['source']} (similarity: {source.score:.3f})")
    
    # Summary
    print_section("✅ Demo Complete!")
    
    print("🎓 What You Learned:\n")
    print("   1. ✅ Vector stores enable semantic search")
    print("   2. ✅ RAG retrieves relevant documents as context")
    print("   3. ✅ LLM generates answers using that context")
    print("   4. ✅ System cites sources and provides confidence scores")
    print("   5. ✅ Complete pipeline runs in ~2 seconds")
    
    print("\n💡 Key Insights:\n")
    print("   • RAG is better than fine-tuning for frequently updated information")
    print("   • Similarity scores show retrieval quality (>0.7 is good)")
    print("   • Confidence combines retrieval quality with LLM certainty")
    print("   • Source citations enable verification and build trust")
    
    print("\n🎯 Next Steps:\n")
    print("   → Try: python demos/02_document_processing.py")
    print("   → Learn about: Chunking strategies for different document types")
    print("   → Experiment: Change retrieval_k and see how it affects answers")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()