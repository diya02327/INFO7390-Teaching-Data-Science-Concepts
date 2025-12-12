#!/usr/bin/env python3
"""
Demo 2: Document Processing and Chunking
=========================================

Learn how to process documents effectively for RAG.

Topics Covered:
- Different chunking strategies
- Chunk size vs. retrieval quality
- Handling overlap
- Quality metrics

Run: python demos/02_document_processing.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from document_processor import DocumentProcessor
import numpy as np


def print_section(title):
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def analyze_chunks(chunks, title="Chunk Analysis"):
    """Analyze and display chunk quality metrics"""
    lengths = [len(c.content) for c in chunks]
    word_counts = [len(c.content.split()) for c in chunks]
    
    print(f"\n{title}:")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Avg length: {np.mean(lengths):.0f} characters")
    print(f"  Avg words: {np.mean(word_counts):.0f}")
    print(f"  Min/Max: {min(lengths)}/{max(lengths)} characters")
    print(f"  Std dev: {np.std(lengths):.0f}")


def main():
    print_section("DEMO 2: Document Processing & Chunking")
    
    print("🎯 Learning Objectives:")
    print("   1. Understand why chunking matters")
    print("   2. Compare different chunk sizes")
    print("   3. See the impact of overlap")
    print("   4. Evaluate chunk quality")
    
    # Sample document
    sample_doc = """
Machine Learning: A Comprehensive Overview

Introduction
Machine learning (ML) is a subset of artificial intelligence that enables computers to learn 
from data without being explicitly programmed. The field has revolutionized industries from 
healthcare to finance, making predictions and decisions based on patterns in data.

Supervised Learning
Supervised learning algorithms learn from labeled training data. The algorithm receives input-output 
pairs and learns to map inputs to correct outputs. Common applications include email spam detection, 
image classification, and speech recognition. Popular algorithms include linear regression, decision 
trees, random forests, and neural networks.

Unsupervised Learning
In unsupervised learning, algorithms work with unlabeled data to discover hidden patterns or structures. 
The system must find patterns on its own without being told what to look for. Common techniques include 
clustering (grouping similar items), dimensionality reduction (simplifying data), and anomaly detection 
(finding unusual patterns). K-means clustering and principal component analysis are widely used.

Deep Learning
Deep learning uses neural networks with multiple layers (hence "deep") to progressively extract higher-level 
features from raw input. While traditional ML algorithms require manual feature engineering, deep learning 
automatically learns relevant features. This approach has achieved breakthrough results in computer vision, 
natural language processing, and game playing. However, deep learning requires large amounts of data and 
computational resources.

Reinforcement Learning
Reinforcement learning involves an agent learning to make decisions by interacting with an environment. 
The agent receives rewards or penalties based on its actions and learns to maximize cumulative reward over 
time. This approach has been successful in robotics, game AI (like AlphaGo), and autonomous systems.

Practical Considerations
Successful machine learning projects require careful attention to data quality, model selection, and 
evaluation metrics. Practitioners must balance model complexity with interpretability, consider ethical 
implications, and ensure models generalize well to new data. Cross-validation, proper train-test splits, 
and monitoring for concept drift are essential practices.
"""
    
    print(f"\n📄 Sample Document:")
    print(f"   Length: {len(sample_doc)} characters")
    print(f"   Words: {len(sample_doc.split())}")
    print(f"   Topic: Machine Learning Overview")
    
    # Experiment 1: Different Chunk Sizes
    print_section("Experiment 1: Comparing Chunk Sizes")
    
    print("Testing three chunk sizes: 300, 600, 1000 characters")
    print("(Common production values: 500-1000 for general text)\n")
    
    chunk_sizes = [300, 600, 1000]
    results = {}
    
    for size in chunk_sizes:
        processor = DocumentProcessor(
            chunk_size=size,
            chunk_overlap=int(size * 0.2),  # 20% overlap
            chunking_strategy="recursive"
        )
        
        chunks = processor.chunk_text(
            sample_doc,
            metadata={'source': 'ml_overview.txt'}
        )
        
        results[size] = chunks
        analyze_chunks(chunks, f"Chunk Size: {size}")
        
        # Show first chunk
        print(f"\n  First chunk preview:")
        print(f"  {chunks[0].content[:200]}...")
    
    # Experiment 2: The Impact of Overlap
    print_section("Experiment 2: Overlap Importance")
    
    print("Overlap prevents important information from being split across chunks.\n")
    
    overlap_tests = [
        (0, "No overlap"),
        (100, "Small overlap (17%)"),
        (200, "Medium overlap (33%)"),
        (300, "Large overlap (50%)")
    ]
    
    chunk_size = 600
    
    for overlap, description in overlap_tests:
        processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            chunking_strategy="recursive"
        )
        
        chunks = processor.chunk_text(sample_doc)
        
        print(f"{description}:")
        print(f"  Overlap: {overlap} chars ({overlap/chunk_size*100:.0f}%)")
        print(f"  Chunks created: {len(chunks)}")
        
        if len(chunks) >= 2:
            # Show connection between chunks
            chunk1_end = chunks[0].content[-50:].strip()
            chunk2_start = chunks[1].content[:50].strip()
            
            # Check for shared words
            words1 = set(chunk1_end.split()[-5:])
            words2 = set(chunk2_start.split()[:5])
            shared = words1 & words2
            
            if shared:
                print(f"  Shared words: {shared}")
            else:
                print(f"  No shared context between chunks")
        print()
    
    # Experiment 3: Quality Metrics
    print_section("Experiment 3: Chunk Quality Evaluation")
    
    print("Good chunks should:")
    print("  ✓ Preserve sentence boundaries")
    print("  ✓ Have consistent sizes")
    print("  ✓ Maintain semantic coherence\n")
    
    # Analyze best strategy
    best_size = 600
    best_overlap = 120  # 20%
    
    processor = DocumentProcessor(
        chunk_size=best_size,
        chunk_overlap=best_overlap,
        chunking_strategy="recursive"
    )
    
    chunks = processor.chunk_text(sample_doc, metadata={'source': 'ml_overview.txt'})
    
    # Check quality metrics
    broken_sentences = 0
    for chunk in chunks:
        last_char = chunk.content.strip()[-1] if chunk.content.strip() else ''
        if last_char not in '.!?':
            broken_sentences += 1
    
    print(f"Quality Metrics for {best_size} chars, {best_overlap} overlap:")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Broken sentences: {broken_sentences}/{len(chunks)} ({broken_sentences/len(chunks)*100:.1f}%)")
    print(f"  Complete sentences: {len(chunks)-broken_sentences}/{len(chunks)}")
    
    # Show chunk boundaries
    print(f"\n  Sample chunk boundaries:")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n  Chunk {i}:")
        print(f"    Starts: {chunk.content[:60]}...")
        print(f"    Ends: ...{chunk.content[-60:]}")
    
    # Summary
    print_section("✅ Demo Complete!")
    
    print("🎓 Key Takeaways:\n")
    print("   1. ✅ Chunk size affects retrieval precision vs. context")
    print("   2. ✅ Smaller chunks (300-500) = precise but may lose context")
    print("   3. ✅ Larger chunks (800-1200) = more context but less precise")
    print("   4. ✅ 20% overlap is a good starting point")
    print("   5. ✅ Recursive strategy preserves sentence boundaries")
    
    print("\n💡 Best Practices:\n")
    print("   • General text: 500-1000 characters")
    print("   • Technical docs: 600-1200 characters (more context needed)")
    print("   • News articles: 400-800 characters (paragraphs are independent)")
    print("   • Legal docs: 800-1200 characters (context is critical)")
    print("   • Always use 10-20% overlap")
    
    print("\n🎯 Next Steps:\n")
    print("   → Try: python demos/03_evaluation.py")
    print("   → Learn about: Measuring RAG system quality")
    print("   → Experiment: Process your own documents")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()