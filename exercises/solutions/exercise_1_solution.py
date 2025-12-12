"""
Exercise 1 Solution: Build Your First RAG System
================================================

Complete working solution with .env support.
Try the exercise yourself first before looking here!
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()


def check_prerequisites():
    """Check if API key is set."""
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ ERROR: OPENAI_API_KEY not set!")
        print("\nAdd to .env file in project root:")
        print("  OPENAI_API_KEY=sk-your-key-here")
        return False
    print("✅ API key loaded from .env file")
    return True


def main():
    """Complete solution."""
    
    print("="*70)
    print("EXERCISE 1 SOLUTION")
    print("="*70)
    
    if not check_prerequisites():
        return
    
    # SOLUTION 1.1: Create vector store
    vector_store = ChromaVectorStore(
        collection_name="exercise1_climate",
        persist_directory="./exercise_dbs/ex1"
    )
    print("✅ Vector store created!")
    
    # Documents
    climate_docs = [
        {
            'id': 'climate_causes',
            'content': '''Climate change is primarily caused by greenhouse gas emissions 
            from human activities. The main sources include burning fossil fuels (coal, 
            oil, and natural gas) for energy, deforestation which reduces CO2 absorption, 
            industrial processes, and agricultural practices like livestock farming which 
            produces methane. Carbon dioxide levels have increased 50% since pre-industrial 
            times, leading to global temperature rise of approximately 1.1°C.''',
            'metadata': {'source': 'climate_causes.txt', 'topic': 'causes'}
        },
        {
            'id': 'climate_impacts',
            'content': '''The impacts of climate change are widespread and severe. Rising 
            global temperatures cause polar ice to melt, leading to sea level rise that 
            threatens coastal communities. Extreme weather events are becoming more frequent. 
            Ocean acidification damages marine ecosystems. Agricultural yields decline in 
            many regions due to heat stress.''',
            'metadata': {'source': 'climate_impacts.txt', 'topic': 'impacts'}
        },
        {
            'id': 'climate_solutions',
            'content': '''Addressing climate change requires urgent action. Transitioning 
            to renewable energy sources like solar and wind can eliminate fossil fuel emissions. 
            Improving energy efficiency reduces consumption. Protecting forests creates carbon 
            sinks. The Paris Agreement aims to limit warming to 1.5°C, requiring net-zero 
            emissions by 2050.''',
            'metadata': {'source': 'climate_solutions.txt', 'topic': 'solutions'}
        }
    ]
    
    # SOLUTION 1.2: Add documents
    vector_store.add_documents(climate_docs)
    stats = vector_store.get_stats()
    print(f"✅ Added {stats['total_documents']} documents!")
    
    # SOLUTION 1.3: Create OpenAI client
    openai_client = OpenAI()  # Automatically uses OPENAI_API_KEY from environment
    print("✅ OpenAI client created!")
    
    # SOLUTION 1.4: Create RAG system
    rag_system = RAGSystem(
        vector_store=vector_store,
        llm_client=openai_client,
        model_name="gpt-4o-mini",
        llm_provider="openai",
        retrieval_k=2
    )
    print("✅ RAG system initialized!")
    
    # Test questions
    test_questions = [
        "What are the main causes of climate change?",
        "How does climate change affect sea levels?",
        "What can we do to address climate change?"
    ]
    
    all_confidences = []
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*70}")
        print(f"Question {i}: {question}")
        print('='*70)
        
        # SOLUTION 1.5: Query the system
        response = rag_system.query(question, top_k=2)
        
        # SOLUTION 1.6: Print answer
        print(f"\n📝 Answer:")
        print(response.answer)
        
        # SOLUTION 1.7: Print metrics and sources
        print(f"\n📊 Metrics:")
        print(f"  Confidence: {response.confidence:.2%}")
        print(f"  Latency: {response.metadata['latency_seconds']:.2f}s")
        print(f"  Tokens: {response.metadata['input_tokens']} in, {response.metadata['output_tokens']} out")
        
        all_confidences.append(response.confidence)
        
        print(f"\n📚 Sources:")
        for j, source in enumerate(response.sources, 1):
            print(f"  {j}. {source.metadata['source']} (similarity: {source.score:.3f})")
    
    # Evaluation
    print("\n\n✨ STEP 5: Final Evaluation")
    print("-" * 70)
    
    avg_conf = sum(all_confidences) / len(all_confidences)
    print(f"\nOverall Performance:")
    print(f"  Average Confidence: {avg_conf:.2%}")
    print(f"  Queries Completed: {len(all_confidences)}/3")
    
    if avg_conf > 0.7:
        print("\n🎉 Excellent! High confidence across queries.")
    elif avg_conf > 0.5:
        print("\n✅ Good! Moderate confidence is acceptable for learning.")
    else:
        print("\n⚠️ Low confidence. Try adjusting chunk_size or reviewing docs.")
    
    print("\n✅ Exercise 1 Complete!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nCheck:")
        print("  1. .env file exists in project root")
        print("  2. .env contains: OPENAI_API_KEY=sk-...")
        print("  3. python-dotenv is installed")
        import traceback
        traceback.print_exc()