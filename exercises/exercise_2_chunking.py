"""
Exercise 2: Optimize Document Chunking
=======================================

DIFFICULTY: Intermediate
TIME: 45-60 minutes

OBJECTIVE:
Experiment with different chunking strategies to optimize retrieval quality.
Learn how chunk size and overlap affect RAG performance.

LEARNING GOALS:
- Understand the impact of chunk size on retrieval
- Learn to measure chunking quality
- Optimize parameters for specific document types
- Use evaluation metrics to guide decisions

WHAT YOU'LL BUILD:
A chunking optimizer that tests different parameters and recommends the best configuration.

SUCCESS CRITERIA:
Achieve Precision@3 > 0.75 on the test queries
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from document_processor import DocumentProcessor
from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from evaluation import RetrievalEvaluator
from openai import OpenAI
import os
import numpy as np


# Test document - a longer technical article
TECHNICAL_DOC = """
Machine Learning Model Deployment: Best Practices

Introduction to ML Deployment
Deploying machine learning models to production requires careful consideration of multiple factors
beyond just model accuracy. Production environments demand reliability, scalability, and maintainability
that go far beyond what's needed for experimental notebooks. This guide covers essential best practices
for successful ML deployment.

Architecture Considerations
The deployment architecture should be chosen based on your specific requirements. Batch prediction
systems process large volumes of data periodically and are suitable for use cases where real-time
predictions aren't necessary. Real-time prediction APIs serve individual requests immediately and
require low latency infrastructure. Edge deployment runs models directly on devices for applications
requiring offline functionality or minimal latency.

Model Serving Patterns
REST APIs are the most common serving pattern, providing language-agnostic interfaces that integrate
easily with existing systems. gRPC offers better performance for high-throughput scenarios. Model
serving frameworks like TensorFlow Serving, TorchServe, and MLflow provide production-ready
infrastructure with features like model versioning, A/B testing, and monitoring.

Monitoring and Observability
Production ML systems require comprehensive monitoring beyond traditional application metrics.
Track prediction latency, throughput, and error rates as basic operational metrics. Monitor data
drift by comparing input feature distributions between training and production data. Model performance
metrics should be continuously evaluated using ground truth labels when available. Resource utilization
including CPU, memory, and GPU usage helps optimize infrastructure costs.

CI/CD for Machine Learning
Continuous integration for ML extends traditional software CI/CD with model-specific concerns.
Automated testing should validate model performance, check for data quality issues, and ensure
prediction consistency. Model versioning tracks not just code but also training data, hyperparameters,
and dependencies. Deployment pipelines should support gradual rollouts, allowing safe testing of new
models with small traffic percentages before full deployment.

Security Considerations
ML models face unique security challenges. Model inversion attacks can extract training data from
models. Adversarial examples can fool models with carefully crafted inputs. Protect models by
implementing input validation, rate limiting, and authentication. Regular security audits should
assess both traditional vulnerabilities and ML-specific threats.

Performance Optimization
Model optimization techniques reduce inference latency and resource requirements. Quantization
converts model weights to lower precision formats like INT8. Pruning removes unnecessary model
parameters. Knowledge distillation trains smaller student models to mimic larger teacher models.
Hardware acceleration using GPUs or specialized chips like TPUs dramatically improves throughput
for deep learning models.

Cost Management
Production ML can become expensive quickly. Monitor costs by tracking compute resources, API calls,
and data storage. Optimize batch sizes to maximize GPU utilization. Use auto-scaling to handle
variable load without over-provisioning. Consider spot instances or preemptible VMs for non-critical
batch workloads. Cache predictions for frequently requested inputs.

Conclusion
Successful ML deployment requires expertise spanning machine learning, software engineering, and
operations. Start simple with batch predictions or basic APIs, then iterate based on requirements.
Invest in monitoring and testing infrastructure early. Document decisions and maintain clear
communication between data science and engineering teams. Production ML is a marathon, not a sprint.
"""


def main():
    """Main exercise workflow."""
    
    print("="*70)
    print("EXERCISE 2: Optimize Document Chunking")
    print("="*70)
    
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ Set OPENAI_API_KEY first!")
        return
    
    # ========================================================================
    # STEP 1: Baseline Chunking
    # ========================================================================
    print("\n📊 STEP 1: Establish Baseline")
    print("-" * 70)
    
    # TODO 2.1: Create a DocumentProcessor with default settings
    # HINT: chunk_size=500, chunk_overlap=100
    
    baseline_processor = None  # TODO: Create DocumentProcessor
    
    if baseline_processor is None:
        print("❌ TODO 2.1: Create baseline processor")
        return
    
    # TODO 2.2: Chunk the TECHNICAL_DOC
    # HINT: baseline_chunks = baseline_processor.chunk_text(TECHNICAL_DOC, metadata={'source': 'ml_deploy.txt'})
    
    baseline_chunks = None  # TODO: Chunk the document
    
    if baseline_chunks is None:
        print("❌ TODO 2.2: Chunk the document")
        return
    
    print(f"✅ Baseline: {len(baseline_chunks)} chunks created")
    print(f"   Avg length: {np.mean([len(c.content) for c in baseline_chunks]):.0f} chars")
    
    
    # ========================================================================
    # STEP 2: Test Different Chunk Sizes
    # ========================================================================
    print("\n🧪 STEP 2: Experiment with Chunk Sizes")
    print("-" * 70)
    
    chunk_sizes_to_test = [300, 500, 800, 1200]
    results = {}
    
    for size in chunk_sizes_to_test:
        # TODO 2.3: Create processor for this chunk size
        # HINT: Use 20% overlap (size * 0.2)
        
        processor = None  # TODO: Create DocumentProcessor with this chunk_size
        
        if processor is None:
            print(f"❌ TODO 2.3: Create processor for size {size}")
            continue
        
        # TODO 2.4: Chunk the document
        chunks = None  # TODO: Chunk with this processor
        
        if chunks is None:
            print(f"❌ TODO 2.4: Chunk document for size {size}")
            continue
        
        # Calculate quality metrics
        lengths = [len(c.content) for c in chunks]
        broken_endings = sum(1 for c in chunks if c.content.strip()[-1] not in '.!?')
        
        results[size] = {
            'num_chunks': len(chunks),
            'avg_length': np.mean(lengths),
            'std_length': np.std(lengths),
            'broken_endings': broken_endings,
            'broken_pct': broken_endings / len(chunks) * 100
        }
        
        print(f"\nChunk size {size}:")
        print(f"  Chunks: {results[size]['num_chunks']}")
        print(f"  Avg length: {results[size]['avg_length']:.0f} chars")
        print(f"  Broken endings: {results[size]['broken_pct']:.1f}%")
    
    
    # ========================================================================
    # STEP 3: Test Retrieval Quality
    # ========================================================================
    print("\n🎯 STEP 3: Measure Retrieval Quality")
    print("-" * 70)
    
    # Test queries with known relevant sections
    test_queries = [
        {
            'query': 'How do you monitor ML models in production?',
            'relevant_keywords': ['monitoring', 'metrics', 'drift', 'performance']
        },
        {
            'query': 'What are the security risks for deployed models?',
            'relevant_keywords': ['security', 'adversarial', 'inversion', 'attack']
        },
        {
            'query': 'How can I optimize model inference performance?',
            'relevant_keywords': ['optimization', 'quantization', 'pruning', 'GPU']
        }
    ]
    
    print("\nTesting retrieval quality for chunk_size=800...")
    
    # TODO 2.5: Create processor and chunk with size=800
    test_processor = None  # TODO: DocumentProcessor with chunk_size=800
    test_chunks = None  # TODO: Chunk the document
    
    if test_processor is None or test_chunks is None:
        print("❌ TODO 2.5: Create processor and chunks")
        return
    
    # TODO 2.6: Create vector store and index chunks
    vector_store = None  # TODO: ChromaVectorStore
    
    if vector_store is None:
        print("❌ TODO 2.6: Create vector store")
        return
    
    # TODO 2.7: Convert chunks to document format and add to vector store
    # HINT: docs = [{'id': c.chunk_id, 'content': c.content, 'metadata': c.metadata} for c in test_chunks]
    # HINT: vector_store.add_documents(docs)
    
    # YOUR CODE HERE
    
    # Test retrieval
    print("\nRetrieving for each test query...")
    precision_scores = []
    
    for i, test_case in enumerate(test_queries, 1):
        query = test_case['query']
        keywords = test_case['relevant_keywords']
        
        # TODO 2.8: Search vector store
        # HINT: results = vector_store.search(query, top_k=3)
        
        results = None  # TODO: Search for query
        
        if results is None:
            print(f"❌ TODO 2.8: Search for query {i}")
            continue
        
        # Check if retrieved chunks contain relevant keywords
        relevant_count = 0
        for result in results:
            if any(kw in result.content.lower() for kw in keywords):
                relevant_count += 1
        
        precision = relevant_count / len(results) if results else 0
        precision_scores.append(precision)
        
        print(f"\nQuery {i}: {query[:50]}...")
        print(f"  Precision@3: {precision:.2%}")
        print(f"  Top score: {results[0].score:.3f}")
    
    avg_precision = np.mean(precision_scores) if precision_scores else 0
    print(f"\n📊 Average Precision@3: {avg_precision:.2%}")
    
    if avg_precision >= 0.75:
        print("✅ SUCCESS! Achieved target precision > 0.75")
    else:
        print(f"⚠️ Below target. Try adjusting chunk_size or overlap.")
    
    
    # ========================================================================
    # STEP 4: Recommendations
    # ========================================================================
    print("\n\n💡 STEP 4: Optimization Recommendations")
    print("-" * 70)
    
    # TODO 2.9: Find best chunk size based on results
    # HINT: Look at results dictionary, find size with best balance of:
    #       - Reasonable number of chunks (not too many or too few)
    #       - Low broken_pct
    #       - Good retrieval quality
    
    print("\nBased on your experiments:")
    print("\nChunk Size Analysis:")
    for size, metrics in results.items():
        print(f"  {size} chars: {metrics['num_chunks']} chunks, {metrics['broken_pct']:.1f}% broken")
    
    print(f"\nRetrieval Quality:")
    print(f"  Precision@3: {avg_precision:.2%}")
    
    # YOUR ANALYSIS HERE
    print("\n📝 Your Recommendation:")
    print("  Optimal chunk_size: _____ chars")  # TODO: Fill in
    print("  Reason: _____")  # TODO: Explain
    
    print("\n" + "="*70)
    print("✅ Exercise 2 Complete!")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()