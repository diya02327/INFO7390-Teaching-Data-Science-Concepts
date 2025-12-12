"""
Complete RAG System Demo
========================

This script demonstrates the full RAG pipeline:
1. Process documents
2. Build vector store
3. Query system
4. Evaluate results

Run this to verify your implementation works!
"""

import sys
from pathlib import Path
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from document_processor import DocumentProcessor
from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from evaluation import RAGEvaluator

# Support both OpenAI and Anthropic
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


def main():
    print("=" * 60)
    print("COMPLETE RAG SYSTEM DEMONSTRATION")
    print("=" * 60)
    
    # Check API key
    if not OPENAI_AVAILABLE and not ANTHROPIC_AVAILABLE:
        print("\n❌ ERROR: No LLM provider available")
        print("Install one: pip install openai  OR  pip install anthropic")
        return
    
    # Determine which provider to use
    if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        llm_provider = "openai"
        llm_client = OpenAI()
        model_name = "gpt-4o-mini"
        print("   ✓ Using OpenAI GPT-4o-mini")
    elif ANTHROPIC_AVAILABLE and os.getenv("ANTHROPIC_API_KEY"):
        llm_provider = "anthropic"
        llm_client = Anthropic()
        model_name = "claude-sonnet-4-20250514"
        print("   ✓ Using Anthropic Claude Sonnet")
    else:
        print("\n❌ ERROR: No API key found")
        print("Set one of:")
        print("  export OPENAI_API_KEY='your-key-here'")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        return
    
    # === STEP 1: Initialize Components ===
    print("\n📦 Step 1: Initializing components...")
    
    vector_store = ChromaVectorStore(
        collection_name="demo_complete",
        persist_directory="./demo_db"
    )
    
    rag_system = RAGSystem(
        vector_store=vector_store,
        llm_client=llm_client,
        model_name=model_name,
        llm_provider=llm_provider,
        retrieval_k=3
    )
    
    print("   ✓ LLM client ready")
    print("   ✓ RAG system configured")
    
    # === STEP 2: Create Sample Documents ===
    print("\n📄 Step 2: Creating sample knowledge base...")
    
    sample_docs = [
        {
            'id': 'rag_def',
            'content': 'RAG (Retrieval-Augmented Generation) is a technique that enhances large language models by retrieving relevant information from a knowledge base before generating responses. This approach combines the strengths of retrieval systems with generative models.',
            'metadata': {'source': 'rag_introduction.txt', 'category': 'definition'}
        },
        {
            'id': 'rag_components',
            'content': 'A RAG system consists of three main components: a document store that holds the knowledge base, an embedding model that converts text to vectors, and a language model that generates answers. The retrieval mechanism finds relevant documents using vector similarity.',
            'metadata': {'source': 'rag_architecture.txt', 'category': 'architecture'}
        },
        {
            'id': 'vector_search',
            'content': 'Vector similarity search works by representing text as high-dimensional embeddings. Documents with similar meaning have vectors that are close together in this embedding space. Cosine similarity is commonly used to measure the distance between vectors.',
            'metadata': {'source': 'vector_databases.txt', 'category': 'technical'}
        },
        {
            'id': 'use_cases',
            'content': 'RAG systems are ideal for question answering over documents, customer support chatbots, research assistants, and any application requiring up-to-date or domain-specific information. They excel when you need to cite sources and reduce hallucinations.',
            'metadata': {'source': 'rag_applications.txt', 'category': 'application'}
        },
        {
            'id': 'vs_finetuning',
            'content': 'RAG differs from fine-tuning in several ways. RAG is better for frequently updated information and requires no model retraining. Fine-tuning is better for learning domain-specific language patterns. Many production systems use both approaches together.',
            'metadata': {'source': 'rag_vs_finetuning.txt', 'category': 'comparison'}
        }
    ]
    
    vector_store.add_documents(sample_docs)
    print(f"   ✓ Indexed {len(sample_docs)} documents")
    
    # === STEP 3: Test Queries ===
    print("\n🔍 Step 3: Testing RAG system with queries...\n")
    
    test_queries = [
        "What is RAG and how does it work?",
        "What are the main components of a RAG system?",
        "When should I use RAG instead of fine-tuning?"
    ]
    
    all_results = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"Query {i}: {query}")
        print('='*60)
        
        # Query the system
        response = rag_system.query(query, top_k=2)
        
        # Display answer
        print(f"\n📝 Answer:")
        print(f"{response.answer}\n")
        
        # Display sources
        print(f"📚 Sources Used:")
        for j, source in enumerate(response.sources, 1):
            print(f"   {j}. {source.metadata['source']} "
                  f"(similarity: {source.score:.3f})")
        
        # Display metadata
        print(f"\n📊 Metadata:")
        print(f"   Confidence: {response.confidence:.3f}")
        print(f"   Latency: {response.metadata['latency_seconds']:.2f}s")
        print(f"   Tokens: {response.metadata['input_tokens']} in, "
              f"{response.metadata['output_tokens']} out")
        
        # Store for evaluation
        all_results.append({
            'query': query,
            'response': response
        })
    
    # === STEP 4: System Metrics ===
    print(f"\n\n{'='*60}")
    print("📈 SYSTEM METRICS")
    print('='*60)
    
    metrics = rag_system.get_metrics()
    
    print(f"\nPerformance:")
    print(f"   Total Queries: {metrics['total_queries']}")
    print(f"   Avg Latency: {metrics['avg_latency']:.2f}s")
    
    print(f"\nVector Store:")
    print(f"   Collection: {metrics['vector_store_stats']['collection_name']}")
    print(f"   Documents: {metrics['vector_store_stats']['total_documents']}")
    print(f"   Embedding Dim: {metrics['vector_store_stats']['embedding_dimension']}")
    
    print(f"\nConfiguration:")
    print(f"   Provider: {metrics['provider']}")
    print(f"   Model: {metrics['model']}")
    print(f"   Retrieval K: {metrics['retrieval_k']}")
    
    # === STEP 5: Demo Evaluation ===
    print(f"\n\n{'='*60}")
    print("🎯 EVALUATION DEMO")
    print('='*60)
    
    # Create mock evaluation data
    eval_data = [
        {
            'query': test_queries[0],
            'retrieved_ids': ['rag_def', 'rag_components'],
            'relevant_ids': ['rag_def', 'rag_components'],
            'relevant_scores': {'rag_def': 1.0, 'rag_components': 0.9},
            'generated': all_results[0]['response'].answer,
            'reference': 'RAG combines retrieval with generation...'
        }
    ]
    
    evaluator = RAGEvaluator()
    eval_results = evaluator.evaluate_system(eval_data, k_values=[1, 2])
    evaluator.print_report(eval_results)
    
    # === COMPLETION ===
    print(f"\n\n{'='*60}")
    print("✅ DEMO COMPLETE!")
    print('='*60)
    print("\nWhat you just saw:")
    print("   ✓ Document processing and indexing")
    print("   ✓ Vector similarity search")
    print("   ✓ Context-aware answer generation")
    print("   ✓ Source attribution")
    print("   ✓ Performance metrics")
    print("   ✓ Quality evaluation")
    
    print("\n📚 Next Steps:")
    print("   1. Run the Jupyter notebooks for detailed tutorials")
    print("   2. Try the exercises in starter_templates/")
    print("   3. Test with your own documents")
    print("   4. Experiment with different parameters")
    print("   5. Build your own RAG application!")
    
    print("\n🎓 Teaching Materials:")
    print("   - notebooks/: Interactive tutorials")
    print("   - docs/tutorial.pdf: Complete written guide")
    print("   - Video: [Add your YouTube link]")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()