#!/usr/bin/env python3
"""
Complete RAG Demo - Loads API key from .env
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def main():
    print("="*70)
    print("RAG SYSTEM DEMO")
    print("="*70)
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("\n❌ OPENAI_API_KEY not found")
        print("\n📝 To fix this:")
        print("   1. Create a .env file in project root")
        print("   2. Add this line:")
        print("      OPENAI_API_KEY=sk-your-key-here")
        print("   3. Run this script again")
        print("\nOr set in terminal:")
        print("   export OPENAI_API_KEY='sk-your-key-here'")
        return
    
    print(f"✅ API key loaded from .env")
    print(f"   Key: {api_key[:10]}...{api_key[-4:]}\n")
    
    # Initialize
    print("📦 Initializing components...")
    
    vector_store = ChromaVectorStore("demo_collection", "./demo_db")
    rag_system = RAGSystem(
        vector_store=vector_store,
        llm_client=OpenAI(),
        model_name="gpt-4o-mini",
        llm_provider="openai",
        retrieval_k=3
    )
    
    print("✅ RAG system ready!\n")
    
    # Add sample doc
    print("📄 Adding sample document...")
    
    vector_store.add_documents([{
        'id': 'doc1',
        'content': 'RAG (Retrieval-Augmented Generation) combines information retrieval with text generation, enabling LLMs to access external knowledge bases and cite sources.',
        'metadata': {'source': 'rag_intro.txt'}
    }])
    
    print("✅ Document indexed\n")
    
    # Query
    print("🔍 Testing query...\n")
    response = rag_system.query("What is RAG?", top_k=1)
    
    print("📝 Answer:")
    print(f"{response.answer}\n")
    
    print("📚 Source:")
    for source in response.sources:
        print(f"  - {source.metadata['source']} (score: {source.score:.3f})")
    
    print(f"\n⏱️  Latency: {response.metadata['latency_seconds']:.2f}s")
    print(f"🎯 Confidence: {response.confidence:.3f}")
    
    print("\n" + "="*70)
    print("✅ Demo complete!")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Check .env file exists")
        print("  2. Verify OPENAI_API_KEY is set in .env")
        print("  3. Install: pip install python-dotenv")
        import traceback
        traceback.print_exc()