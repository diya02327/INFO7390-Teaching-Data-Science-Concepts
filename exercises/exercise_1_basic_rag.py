"""
Exercise 1: Build Your First RAG System
========================================

DIFFICULTY: Beginner
TIME: 30-45 minutes
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def check_prerequisites():
    """Check if API key is set."""
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ ERROR: OPENAI_API_KEY not set!")
        print("\nPlease add it to your .env file:")
        print("  OPENAI_API_KEY=sk-your-key-here")
        print("\nOr set in terminal:")
        print("  export OPENAI_API_KEY='sk-your-key-here'")
        return False
    print("✅ API key loaded from .env file")
    return True


def main():
    """Main exercise workflow."""
    
    print("="*70)
    print("EXERCISE 1: Build Your First RAG System")
    print("="*70)
    
    if not check_prerequisites():
        return
    
    # ========================================================================
    # STEP 1: Initialize Vector Store
    # ========================================================================
    print("\n📚 STEP 1: Initialize Vector Store")
    print("-" * 70)
    
    # TODO 1.1: Create a ChromaVectorStore
    # HINT: collection_name should be "exercise1_climate"
    # HINT: persist_directory should be "./exercise_dbs/ex1"
    
    vector_store = None  # TODO: Replace with ChromaVectorStore(...)
    
    # TEST 1.1
    if vector_store is None:
        print("❌ TODO 1.1: Create vector_store")
        print("   HINT: vector_store = ChromaVectorStore(collection_name=..., persist_directory=...)")
        return
    else:
        print("✅ Vector store created!")
    
    
    # ========================================================================
    # STEP 2: Add Climate Documents
    # ========================================================================
    print("\n📄 STEP 2: Add Climate Documents")
    print("-" * 70)
    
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
    
    # TODO 1.2: Add documents to vector store
    # HINT: vector_store.add_documents(climate_docs)
    
    # YOUR CODE HERE
    
    # TEST 1.2
    stats = vector_store.get_stats()
    if stats['total_documents'] == 0:
        print("❌ TODO 1.2: Add documents to vector_store")
        print("   HINT: vector_store.add_documents(climate_docs)")
        return
    else:
        print(f"✅ Added {stats['total_documents']} documents!")
    
    
    # ========================================================================
    # STEP 3: Initialize RAG System
    # ========================================================================
    print("\n🤖 STEP 3: Initialize RAG System")
    print("-" * 70)
    
    # TODO 1.3: Create OpenAI client
    # HINT: client = OpenAI() - it will automatically use OPENAI_API_KEY from environment
    
    openai_client = None  # TODO: Replace with OpenAI()
    
    # TEST 1.3
    if openai_client is None:
        print("❌ TODO 1.3: Create OpenAI client")
        print("   HINT: openai_client = OpenAI()")
        return
    else:
        print("✅ OpenAI client created!")
    
    # TODO 1.4: Create RAG system
    # HINT: RAGSystem(vector_store, openai_client, "gpt-4o-mini", "openai", retrieval_k=2)
    
    rag_system = None  # TODO: Replace with RAGSystem(...)
    
    # TEST 1.4
    if rag_system is None:
        print("❌ TODO 1.4: Create RAG system")
        print("   HINT: rag_system = RAGSystem(vector_store, openai_client, 'gpt-4o-mini', 'openai', retrieval_k=2)")
        return
    else:
        print("✅ RAG system initialized!")
    
    
    # ========================================================================
    # STEP 4: Test with Questions
    # ========================================================================
    print("\n🔍 STEP 4: Ask Questions")
    print("-" * 70)
    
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
        
        # TODO 1.5: Query the RAG system
        # HINT: response = rag_system.query(question, top_k=2)
        
        response = None  # TODO: Replace with rag_system.query(...)
        
        # TEST 1.5
        if response is None:
            print("❌ TODO 1.5: Query the system")
            print("   HINT: response = rag_system.query(question, top_k=2)")
            continue
        
        # TODO 1.6: Print the answer
        # HINT: print(f"Answer: {response.answer}")
        
        print("\n📝 Answer:")
        # YOUR CODE HERE - print response.answer
        
        # TODO 1.7: Print confidence and sources
        # HINT: response.confidence, response.sources, response.metadata
        
        print(f"\n📊 Metrics:")
        # YOUR CODE HERE - print confidence
        # YOUR CODE HERE - print latency
        
        print(f"\n📚 Sources:")
        # YOUR CODE HERE - loop through response.sources
        
        if response:
            all_confidences.append(response.confidence)
    
    
    # ========================================================================
    # STEP 5: Evaluation
    # ========================================================================
    print("\n\n✨ STEP 5: Self-Evaluation")
    print("-" * 70)
    
    if all_confidences:
        avg_conf = sum(all_confidences) / len(all_confidences)
        print(f"\nOverall Performance:")
        print(f"  Average Confidence: {avg_conf:.2%}")
        print(f"  Queries Completed: {len(all_confidences)}/3")
        
        if avg_conf > 0.7:
            print("\n🎉 Excellent! High confidence across queries.")
        elif avg_conf > 0.5:
            print("\n✅ Good! Moderate confidence is acceptable.")
        else:
            print("\n⚠️ Low confidence. Check if retrieval is finding relevant docs.")
    
    print("\n✅ Exercise 1 Complete!")
    
    # BONUS
    print("\n" + "="*70)
    print("🏆 BONUS CHALLENGES")
    print("="*70)
    print("\n1. Add your own document about climate and query it")
    print("2. Try retrieval_k=1 vs k=3 - how does it change answers?")
    print("3. Ask an out-of-domain question: 'What is Python?'")
    print("4. Calculate average latency across all queries")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Exercise interrupted")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Check your .env file has OPENAI_API_KEY=sk-...")
        print("  2. Make sure .env is in project root directory")
        print("  3. Verify python-dotenv is installed: pip install python-dotenv")
        print("  4. Review DEBUGGING_GUIDE.md for more help")
        import traceback
        traceback.print_exc()