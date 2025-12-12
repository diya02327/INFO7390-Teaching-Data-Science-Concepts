#!/usr/bin/env python3
"""
Demo 3: Evaluating RAG System Quality
======================================

Learn how to measure and improve RAG performance.

Topics Covered:
- Retrieval metrics (Precision, Recall, MRR, NDCG)
- Generation quality
- Confidence calibration
- A/B testing different parameters

Run: python demos/03_evaluation.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from evaluation import RAGEvaluator, RetrievalEvaluator
from openai import OpenAI
import os
import json


def print_section(title):
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def main():
    print_section("DEMO 3: RAG System Evaluation")
    
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ Set OPENAI_API_KEY first")
        return
    
    print("🎯 Learning Objectives:")
    print("   1. Understand key RAG metrics")
    print("   2. Measure retrieval quality")
    print("   3. Evaluate answer accuracy")
    print("   4. Compare different configurations")
    
    # Setup
    print_section("Setup: Creating Test System")
    
    vector_store = ChromaVectorStore("demo3_eval", "./demo_dbs/demo3")
    
    # Add test documents
    test_docs = [
        {
            'id': 'doc1_rag',
            'content': 'RAG (Retrieval-Augmented Generation) improves LLM accuracy by retrieving relevant documents before generation. It reduces hallucinations and enables access to current information.',
            'metadata': {'source': 'rag_basics.txt', 'topic': 'rag', 'relevance_to_rag_query': 'high'}
        },
        {
            'id': 'doc2_embeddings',
            'content': 'Embeddings are vector representations of text. Similar texts have similar vectors, enabling semantic search. Common models include BERT, Sentence-Transformers, and OpenAI embeddings.',
            'metadata': {'source': 'embeddings.txt', 'topic': 'embeddings', 'relevance_to_rag_query': 'medium'}
        },
        {
            'id': 'doc3_finetuning',
            'content': 'Fine-tuning adapts pre-trained models to specific tasks by training on domain-specific data. It changes model weights and is useful for learning specialized terminology or styles.',
            'metadata': {'source': 'finetuning.txt', 'topic': 'finetuning', 'relevance_to_rag_query': 'low'}
        },
        {
            'id': 'doc4_vectors',
            'content': 'Vector databases store and query high-dimensional embeddings efficiently. They use approximate nearest neighbor algorithms like HNSW for fast similarity search at scale.',
            'metadata': {'source': 'vector_db.txt', 'topic': 'vectors', 'relevance_to_rag_query': 'medium'}
        }
    ]
    
    vector_store.add_documents(test_docs)
    print(f"✅ Indexed {len(test_docs)} test documents")
    
    rag_system = RAGSystem(
        vector_store,
        OpenAI(),
        "gpt-4o-mini",
        "openai",
        retrieval_k=3
    )
    print("✅ RAG system ready")
    
    # Experiment 1: Retrieval Quality
    print_section("Experiment 1: Measuring Retrieval Quality")
    
    print("Testing query: 'What is RAG and how does it work?'\n")
    
    query = "What is RAG and how does it work?"
    retrieved = vector_store.search(query, top_k=3)
    
    print("Retrieved documents (ranked by relevance):")
    for i, result in enumerate(retrieved, 1):
        print(f"\n  {i}. {result.metadata['source']}")
        print(f"     Similarity score: {result.score:.3f}")
        print(f"     Topic: {result.metadata['topic']}")
        print(f"     Expected relevance: {result.metadata['relevance_to_rag_query']}")
        print(f"     Preview: {result.content[:80]}...")
    
    # Evaluate retrieval
    print("\n📊 Retrieval Metrics:")
    
    # Ground truth: doc1 is highly relevant, doc2 and doc4 are somewhat relevant
    relevant_docs = ['doc1_rag', 'doc2_embeddings', 'doc4_vectors']
    retrieved_ids = [r.chunk_id for r in retrieved]
    
    evaluator = RetrievalEvaluator()
    
    precision_3 = evaluator.precision_at_k(retrieved_ids, relevant_docs, k=3)
    recall_3 = evaluator.recall_at_k(retrieved_ids, relevant_docs, k=3)
    f1_3 = evaluator.f1_at_k(retrieved_ids, relevant_docs, k=3)
    mrr = evaluator.mean_reciprocal_rank(retrieved_ids, relevant_docs)
    
    print(f"  Precision@3: {precision_3:.3f} (what fraction of retrieved are relevant)")
    print(f"  Recall@3: {recall_3:.3f} (what fraction of relevant are retrieved)")
    print(f"  F1@3: {f1_3:.3f} (harmonic mean of precision & recall)")
    print(f"  MRR: {mrr:.3f} (emphasizes ranking quality)")
    
    print("\n💡 Interpretation:")
    if precision_3 >= 0.67:
        print("   ✅ Good precision - most retrieved docs are relevant")
    else:
        print("   ⚠️  Low precision - many irrelevant docs retrieved")
    
    if recall_3 >= 0.67:
        print("   ✅ Good recall - found most relevant docs")
    else:
        print("   ⚠️  Low recall - missing relevant docs")
    
    # Experiment 2: Answer Quality
    print_section("Experiment 2: Evaluating Answer Quality")
    
    print("Asking the same question with RAG...\n")
    
    response = rag_system.query(query, top_k=3)
    
    print(f"Question: {query}")
    print(f"\nAnswer:\n{response.answer}")
    
    print(f"\n📊 Answer Metrics:")
    print(f"  Confidence: {response.confidence:.3f}")
    print(f"  Avg retrieval score: {response.metadata['avg_retrieval_score']:.3f}")
    print(f"  Latency: {response.metadata['latency_seconds']:.2f}s")
    print(f"  Input tokens: {response.metadata['input_tokens']}")
    print(f"  Output tokens: {response.metadata['output_tokens']}")
    
    # Check if answer cites sources
    has_citations = '[Document' in response.answer
    print(f"  Contains citations: {'✅ Yes' if has_citations else '❌ No'}")
    
    # Experiment 3: A/B Testing Different Configurations
    print_section("Experiment 3: Comparing Configurations")
    
    print("Testing impact of retrieval_k (number of docs retrieved)...\n")
    
    k_values = [1, 3, 5]
    
    for k in k_values:
        response = rag_system.query(query, top_k=k)
        
        print(f"retrieval_k={k}:")
        print(f"  Answer length: {len(response.answer)} chars")
        print(f"  Confidence: {response.confidence:.3f}")
        print(f"  Latency: {response.metadata['latency_seconds']:.2f}s")
        print(f"  Has citations: {'Yes' if '[Document' in response.answer else 'No'}")
        print()
    
    print("💡 Observations:")
    print("   • k=1: Fastest but may miss context")
    print("   • k=3: Good balance for most queries")
    print("   • k=5: More context but higher latency & cost")
    
    # Experiment 4: Confidence Calibration
    print_section("Experiment 4: Understanding Confidence Scores")
    
    test_questions = [
        ("What is RAG?", "High confidence expected - exact match"),
        ("How do vector databases work?", "Medium confidence - partial match"),
        ("What is quantum computing?", "Low confidence - no relevant docs")
    ]
    
    print("Testing different queries to see confidence variation:\n")
    
    for question, expectation in test_questions:
        response = rag_system.query(question, top_k=2)
        
        print(f"Q: {question}")
        print(f"   Expected: {expectation}")
        print(f"   Confidence: {response.confidence:.3f}")
        print(f"   Avg retrieval: {response.metadata['avg_retrieval_score']:.3f}")
        
        if response.confidence < 0.5:
            print(f"   ⚠️  LOW CONFIDENCE - answer may be unreliable")
        elif response.confidence < 0.7:
            print(f"   ✓ MEDIUM CONFIDENCE - answer likely correct")
        else:
            print(f"   ✅ HIGH CONFIDENCE - strong evidence for answer")
        print()
    
    # Summary
    print_section("✅ Demo Complete!")
    
    print("🎓 Key Metrics for RAG Systems:\n")
    print("   Retrieval Metrics:")
    print("   • Precision@K: Accuracy of retrieved docs")
    print("   • Recall@K: Completeness of retrieval")
    print("   • MRR: Quality of ranking")
    print("   • NDCG: Handles graded relevance")
    
    print("\n   Generation Metrics:")
    print("   • Answer accuracy: Compare to ground truth")
    print("   • Citation rate: Does it cite sources?")
    print("   • Confidence: System's self-assessment")
    print("   • Latency: Response time")
    
    print("\n💡 Best Practices:\n")
    print("   1. Always create test sets with ground truth")
    print("   2. Monitor both retrieval AND generation quality")
    print("   3. Set confidence thresholds for production")
    print("   4. A/B test different configurations")
    print("   5. Track metrics over time as data changes")
    
    print("\n🎯 Production Recommendations:\n")
    print("   • Confidence > 0.7: Auto-respond")
    print("   • Confidence 0.5-0.7: Flag for human review")
    print("   • Confidence < 0.5: Return 'insufficient information'")
    print("   • Monitor Precision@5 > 0.8 for good user experience")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()