"""
Interactive RAG System Demo
===========================
Streamlit web interface for exploring RAG capabilities.

Run: streamlit run app.py
"""

import streamlit as st
import sys
from pathlib import Path
import os
import json
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from evaluation import RAGEvaluator
from document_processor import DocumentProcessor
from openai import OpenAI

# Page configuration
st.set_page_config(
    page_title="RAG System Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .source-card {
        background-color: #e8eaf6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #667eea;
        color: white;
    }
    .stButton>button:hover {
        background-color: #764ba2;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'indexed_docs' not in st.session_state:
    st.session_state.indexed_docs = []

# Helper functions
def initialize_rag_system(model_name, provider, retrieval_k):
    """Initialize or update RAG system with new parameters."""
    try:
        if st.session_state.vector_store is None:
            st.session_state.vector_store = ChromaVectorStore(
                collection_name="streamlit_demo",
                persist_directory="./streamlit_db"
            )
        
        if provider == "OpenAI":
            client = OpenAI()
        else:
            from anthropic import Anthropic
            client = Anthropic()
        
        st.session_state.rag_system = RAGSystem(
            vector_store=st.session_state.vector_store,
            llm_client=client,
            model_name=model_name,
            llm_provider=provider.lower(),
            retrieval_k=retrieval_k,
            temperature=0.3
        )
        return True
    except Exception as e:
        st.error(f"Error initializing RAG system: {e}")
        return False

def add_sample_documents():
    """Add pre-defined sample documents."""
    sample_docs = [
        {
            'id': 'rag_intro',
            'content': '''Retrieval-Augmented Generation (RAG) is a powerful technique that enhances 
            large language models by combining them with information retrieval systems. Instead of relying 
            solely on the knowledge encoded in model parameters during training, RAG systems retrieve 
            relevant documents from a knowledge base and use them as context for generation. This approach 
            offers several advantages: reduced hallucinations, access to current information, explicit 
            source citations, and easier knowledge updates without model retraining.''',
            'metadata': {'source': 'rag_basics.pdf', 'topic': 'RAG', 'date': '2024-01'}
        },
        {
            'id': 'vector_search',
            'content': '''Vector similarity search is the backbone of modern retrieval systems. Documents 
            are converted into dense vector embeddings using neural networks trained to capture semantic 
            meaning. When a query arrives, it's also converted to a vector, and the system finds documents 
            with the most similar vectors using metrics like cosine similarity. This enables semantic search 
            that understands meaning rather than just matching keywords. Popular embedding models include 
            sentence-transformers, OpenAI's text-embedding models, and domain-specific models.''',
            'metadata': {'source': 'vector_databases.pdf', 'topic': 'embeddings', 'date': '2024-02'}
        },
        {
            'id': 'llm_comparison',
            'content': '''Modern large language models like GPT-4, Claude, and Llama offer different 
            trade-offs. GPT-4 excels at complex reasoning and has extensive real-world testing. Claude 
            provides longer context windows (200K tokens) and strong instruction following. Open-source 
            models like Llama enable on-premise deployment and cost savings. For RAG applications, the 
            choice of LLM is less critical than retrieval quality, as the model primarily explains 
            information that's explicitly provided in context.''',
            'metadata': {'source': 'llm_guide.pdf', 'topic': 'LLMs', 'date': '2024-03'}
        },
        {
            'id': 'chunking_strategies',
            'content': '''Document chunking is crucial for RAG performance. Fixed-size chunking splits 
            text every N characters but may break sentences. Recursive chunking tries to split on natural 
            boundaries (paragraphs, sentences) while respecting size limits. Semantic chunking uses 
            embeddings to identify topic boundaries. The optimal chunk size depends on content type: 
            500-1000 characters works for general text, 800-1200 for technical documentation, and 
            400-800 for news articles. Always use 10-20% overlap to prevent context loss at boundaries.''',
            'metadata': {'source': 'best_practices.pdf', 'topic': 'chunking', 'date': '2024-01'}
        },
        {
            'id': 'evaluation',
            'content': '''Evaluating RAG systems requires measuring both retrieval and generation quality. 
            Retrieval metrics include Precision@K (accuracy), Recall@K (completeness), MRR (ranking quality), 
            and NDCG (graded relevance). Generation metrics include answer accuracy, citation rate, and 
            semantic similarity to reference answers. Production systems should monitor latency, cost per 
            query, and user satisfaction. Establish baselines and A/B test improvements. A well-performing 
            RAG system typically achieves >0.8 Precision@5 and <2s latency for most queries.''',
            'metadata': {'source': 'evaluation_guide.pdf', 'topic': 'evaluation', 'date': '2024-02'}
        }
    ]
    
    try:
        st.session_state.vector_store.add_documents(sample_docs)
        st.session_state.indexed_docs.extend([doc['metadata']['source'] for doc in sample_docs])
        return True, len(sample_docs)
    except Exception as e:
        return False, str(e)

# Header
st.markdown('<h1 class="main-header">🤖 Interactive RAG System Demo</h1>', unsafe_allow_html=True)
st.markdown("**Explore Retrieval-Augmented Generation in real-time**")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key setup
    st.subheader("1. API Setup")
    api_provider = st.selectbox(
        "LLM Provider",
        ["OpenAI", "Anthropic"],
        help="Choose your language model provider"
    )
    
    api_key = st.text_input(
        f"{api_provider} API Key",
        type="password",
        help=f"Get your key at: {'platform.openai.com' if api_provider == 'OpenAI' else 'console.anthropic.com'}"
    )
    
    if api_key:
        os.environ[f"{api_provider.upper()}_API_KEY"] = api_key
        st.success(f"✅ {api_provider} API key set!")
    
    st.markdown("---")
    
    # Model configuration
    st.subheader("2. Model Settings")
    
    if api_provider == "OpenAI":
        model_options = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
        default_model = "gpt-4o-mini"
    else:
        model_options = ["claude-sonnet-4-20250514", "claude-opus-4-20250514"]
        default_model = "claude-sonnet-4-20250514"
    
    model_name = st.selectbox(
        "Model",
        model_options,
        index=0,
        help="gpt-4o-mini is fastest and cheapest"
    )
    
    retrieval_k = st.slider(
        "Retrieval K",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of documents to retrieve"
    )
    
    chunk_size = st.slider(
        "Chunk Size",
        min_value=200,
        max_value=1500,
        value=800,
        step=100,
        help="Size of text chunks (characters)"
    )
    
    st.markdown("---")
    
    # System info
    st.subheader("📊 System Status")
    if st.session_state.rag_system:
        st.success("✅ RAG System Ready")
        metrics = st.session_state.rag_system.get_metrics()
        st.metric("Total Queries", metrics['total_queries'])
        st.metric("Avg Latency", f"{metrics['avg_latency']:.2f}s")
        st.metric("Documents Indexed", len(st.session_state.indexed_docs))
    else:
        st.warning("⚠️ System Not Initialized")
    
    st.markdown("---")
    
    # About
    with st.expander("ℹ️ About"):
        st.markdown("""
        **RAG System Demo**
        
        This interactive demo showcases:
        - Document processing & indexing
        - Vector similarity search
        - LLM-powered question answering
        - Real-time evaluation metrics
        
        Built for INFO 7390 final project.
        
        [GitHub](https://github.com/yourname/rag-tutorial)
        """)

# Main content area with tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📚 Document Management",
    "🔍 Query System", 
    "📊 Analytics",
    "🧪 Experiments",
    "📖 Tutorial"
])

# Tab 1: Document Management
with tab1:
    st.header("Document Management")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Add Documents to Knowledge Base")
        
        # Sample documents
        if st.button("📥 Load Sample Documents", use_container_width=True):
            if not api_key:
                st.error("⚠️ Please set your API key in the sidebar first!")
            else:
                with st.spinner("Initializing system and loading samples..."):
                    # Initialize system
                    if initialize_rag_system(model_name, api_provider, retrieval_k):
                        # Add samples
                        success, result = add_sample_documents()
                        if success:
                            st.success(f"✅ Successfully loaded {result} sample documents!")
                            st.balloons()
                        else:
                            st.error(f"❌ Error: {result}")
        
        st.markdown("---")
        
        # Text input
        with st.expander("➕ Add Custom Text"):
            doc_title = st.text_input("Document Title", placeholder="e.g., Company Policy")
            doc_text = st.text_area(
                "Document Content",
                height=200,
                placeholder="Paste your document text here..."
            )
            doc_topic = st.text_input("Topic/Category", placeholder="e.g., HR")
            
            if st.button("Add Document", use_container_width=True):
                if doc_text and doc_title:
                    if st.session_state.vector_store:
                        doc_id = f"custom_{len(st.session_state.indexed_docs)}"
                        custom_doc = {
                            'id': doc_id,
                            'content': doc_text,
                            'metadata': {
                                'source': f"{doc_title}.txt",
                                'topic': doc_topic or 'general',
                                'date': datetime.now().strftime("%Y-%m-%d")
                            }
                        }
                        st.session_state.vector_store.add_documents([custom_doc])
                        st.session_state.indexed_docs.append(doc_title)
                        st.success(f"✅ Added: {doc_title}")
                    else:
                        st.error("Initialize system first!")
                else:
                    st.warning("Please provide title and content")
        
        # File upload (placeholder - actual implementation would process files)
        with st.expander("📄 Upload Files (Coming Soon)"):
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=['pdf', 'txt', 'md'],
                help="Support for PDF, TXT, and Markdown files"
            )
            if uploaded_file:
                st.info("File upload processing will be implemented in full version")
    
    with col2:
        st.subheader("Indexed Documents")
        
        if st.session_state.indexed_docs:
            for i, doc in enumerate(st.session_state.indexed_docs, 1):
                st.markdown(f"**{i}.** {doc}")
        else:
            st.info("No documents indexed yet.\n\nLoad sample documents to get started!")
        
        if st.session_state.indexed_docs:
            st.markdown("---")
            if st.button("🗑️ Clear All Documents", use_container_width=True):
                if st.session_state.vector_store:
                    st.session_state.vector_store.delete_collection()
                    st.session_state.vector_store = None
                    st.session_state.rag_system = None
                    st.session_state.indexed_docs = []
                    st.success("✅ All documents cleared!")
                    st.rerun()

# Tab 2: Query System
with tab2:
    st.header("Query the RAG System")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system in Document Management tab first!")
    else:
        # Sample questions
        st.subheader("💡 Try These Questions")
        sample_questions = [
            "What is RAG and why is it useful?",
            "How does vector similarity search work?",
            "What are the best chunking strategies?",
            "How do I evaluate RAG system quality?",
            "Compare different LLM options for RAG"
        ]
        
        cols = st.columns(5)
        for i, question in enumerate(sample_questions):
            if cols[i].button(f"Q{i+1}", use_container_width=True, help=question):
                st.session_state.current_query = question
        
        st.markdown("---")
        
        # Query input
        query = st.text_area(
            "Your Question",
            value=st.session_state.get('current_query', ''),
            height=100,
            placeholder="Ask anything about the indexed documents..."
        )
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            search_button = st.button("🔍 Search & Answer", type="primary", use_container_width=True)
        with col2:
            show_debug = st.checkbox("Show Debug Info", value=False)
        with col3:
            top_k_override = st.number_input("Override K", 1, 10, retrieval_k, label_visibility="collapsed")
        
        if search_button and query:
            with st.spinner("🤔 Thinking..."):
                start_time = datetime.now()
                
                # Query the system
                response = st.session_state.rag_system.query(
                    query,
                    top_k=top_k_override
                )
                
                end_time = datetime.now()
                latency = (end_time - start_time).total_seconds()
                
                # Store in history
                st.session_state.query_history.append({
                    'timestamp': start_time,
                    'query': query,
                    'answer': response.answer,
                    'confidence': response.confidence,
                    'latency': latency,
                    'sources': len(response.sources)
                })
                
                # Display results
                st.markdown("---")
                st.subheader("📝 Answer")
                st.markdown(f'<div style="background-color: #f0f2f6; padding: 1.5rem; border-radius: 0.5rem; border-left: 4px solid #667eea;">{response.answer}</div>', unsafe_allow_html=True)
                
                # Metrics row
                st.markdown("---")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    confidence_color = "green" if response.confidence > 0.7 else "orange" if response.confidence > 0.5 else "red"
                    st.metric("Confidence", f"{response.confidence:.2%}", help="System's confidence in the answer")
                
                with col2:
                    st.metric("Latency", f"{latency:.2f}s", help="Total response time")
                
                with col3:
                    st.metric("Sources Used", len(response.sources), help="Number of documents retrieved")
                
                with col4:
                    st.metric("Tokens", f"{response.metadata.get('input_tokens', 0) + response.metadata.get('output_tokens', 0)}", help="Total tokens used")
                
                # Sources
                st.markdown("---")
                st.subheader("📚 Sources")
                
                for i, source in enumerate(response.sources, 1):
                    with st.expander(f"Source {i}: {source.metadata.get('source', 'Unknown')} (Similarity: {source.score:.3f})"):
                        st.markdown(f"**Topic:** {source.metadata.get('topic', 'N/A')}")
                        st.markdown(f"**Date:** {source.metadata.get('date', 'N/A')}")
                        st.markdown("**Content:**")
                        st.text(source.content[:500] + "..." if len(source.content) > 500 else source.content)
                        
                        # Similarity bar
                        st.progress(source.score, text=f"Relevance: {source.score:.1%}")
                
                # Debug info
                if show_debug:
                    st.markdown("---")
                    st.subheader("🔧 Debug Information")
                    
                    with st.expander("Full Response Metadata"):
                        st.json(response.metadata)
                    
                    with st.expander("Retrieved Document IDs"):
                        st.write([s.chunk_id for s in response.sources])

# Tab 3: Analytics
with tab3:
    st.header("System Analytics")
    
    if not st.session_state.query_history:
        st.info("📊 No queries yet. Try asking some questions in the Query System tab!")
    else:
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        history_df = pd.DataFrame(st.session_state.query_history)
        
        with col1:
            st.metric("Total Queries", len(st.session_state.query_history))
        with col2:
            st.metric("Avg Confidence", f"{history_df['confidence'].mean():.2%}")
        with col3:
            st.metric("Avg Latency", f"{history_df['latency'].mean():.2f}s")
        with col4:
            st.metric("Avg Sources", f"{history_df['sources'].mean():.1f}")
        
        st.markdown("---")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Confidence Distribution")
            fig = px.histogram(
                history_df,
                x='confidence',
                nbins=20,
                labels={'confidence': 'Confidence Score'},
                color_discrete_sequence=['#667eea']
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Latency Over Time")
            fig = px.line(
                history_df,
                x=history_df.index,
                y='latency',
                labels={'x': 'Query Number', 'latency': 'Latency (seconds)'},
                color_discrete_sequence=['#764ba2']
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Query history table
        st.subheader("Query History")
        
        display_df = history_df[['timestamp', 'query', 'confidence', 'latency', 'sources']].copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%H:%M:%S')
        display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.2%}")
        display_df['latency'] = display_df['latency'].apply(lambda x: f"{x:.2f}s")
        
        st.dataframe(
            display_df,
            column_config={
                "timestamp": "Time",
                "query": st.column_config.TextColumn("Query", width="large"),
                "confidence": "Confidence",
                "latency": "Latency",
                "sources": "Sources"
            },
            hide_index=True,
            use_container_width=True
        )
        
        # Download history
        if st.button("📥 Download History as CSV"):
            csv = history_df.to_csv(index=False)
            st.download_button(
                "Download CSV",
                csv,
                "rag_query_history.csv",
                "text/csv",
                use_container_width=True
            )

# Tab 4: Experiments
with tab4:
    st.header("Interactive Experiments")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system first!")
    else:
        st.subheader("🧪 Experiment: Impact of Retrieval K")
        st.markdown("See how the number of retrieved documents affects answer quality and latency.")
        
        exp_query = st.text_input(
            "Test Query",
            value="What is RAG?",
            help="Query to test with different K values"
        )
        
        k_values = st.multiselect(
            "K Values to Test",
            options=[1, 2, 3, 5, 7, 10],
            default=[1, 3, 5],
            help="Number of documents to retrieve"
        )
        
        if st.button("🚀 Run Experiment", use_container_width=True):
            if exp_query and k_values:
                results = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, k in enumerate(k_values):
                    status_text.text(f"Testing K={k}...")
                    
                    start = datetime.now()
                    response = st.session_state.rag_system.query(exp_query, top_k=k)
                    latency = (datetime.now() - start).total_seconds()
                    
                    results.append({
                        'K': k,
                        'Confidence': response.confidence,
                        'Latency (s)': latency,
                        'Answer Length': len(response.answer),
                        'Avg Similarity': response.metadata.get('avg_retrieval_score', 0)
                    })
                    
                    progress_bar.progress((i + 1) / len(k_values))
                
                status_text.text("✅ Experiment complete!")
                
                # Results
                st.markdown("---")
                st.subheader("Results")
                
                results_df = pd.DataFrame(results)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.line(
                        results_df,
                        x='K',
                        y='Confidence',
                        markers=True,
                        title="Confidence vs K",
                        color_discrete_sequence=['#667eea']
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.line(
                        results_df,
                        x='K',
                        y='Latency (s)',
                        markers=True,
                        title="Latency vs K",
                        color_discrete_sequence=['#764ba2']
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(results_df, use_container_width=True)
                
                # Insights
                st.markdown("---")
                st.subheader("💡 Insights")
                
                best_k = results_df.loc[results_df['Confidence'].idxmax(), 'K']
                fastest_k = results_df.loc[results_df['Latency (s)'].idxmin(), 'K']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.success(f"**Highest Confidence:** K={int(best_k)}")
                    st.info(f"**Fastest Response:** K={int(fastest_k)}")
                
                with col2:
                    st.markdown("""
                    **Typical Observations:**
                    - K=1: Fast but may miss context
                    - K=3-5: Good balance
                    - K=10: More context, higher latency
                    """)

# Tab 5: Tutorial
with tab5:
    st.header("📖 How RAG Works")
    
    st.markdown("""
    ## What is Retrieval-Augmented Generation?
    
    RAG combines the best of search and AI:
    
    1. **Retrieval** - Find relevant documents from your knowledge base
    2. **Augmentation** - Add those documents as context to the LLM
    3. **Generation** - LLM generates an answer based on that context
    
    ### Why RAG Matters
    
    ✅ **Access Current Information** - No need to retrain models  
    ✅ **Cite Sources** - Every answer can reference its source  
    ✅ **Reduce Hallucinations** - Grounded in actual documents  
    ✅ **Cost Effective** - Update knowledge by adding documents, not retraining  
    """)
    
    st.markdown("---")
    
    st.subheader("The RAG Pipeline")
    
    st.markdown("""
```
    1. User asks question
       ↓
    2. Convert question to vector (embedding)
       ↓
    3. Search vector database for similar documents
       ↓
    4. Retrieve top-K most similar documents
       ↓
    5. Build prompt with question + retrieved context
       ↓
    6. Send to LLM (GPT-4, Claude, etc.)
       ↓
    7. LLM generates answer citing sources
       ↓
    8. Return answer + confidence + sources
```
    """)
    
    st.markdown("---")
    
    st.subheader("Key Concepts")
    
    with st.expander("🔢 Embeddings"):
        st.markdown("""
        **What are embeddings?**
        
        Text converted to vectors (lists of numbers) where similar meanings have similar numbers.
        
        - "Python programming" → [0.5, 0.3, -0.1, ...]
        - "Coding in Python" → [0.51, 0.29, -0.09, ...] ← Very close!
        - "Banana recipe" → [-0.2, 0.7, 0.4, ...] ← Far away
        
        **This demo uses:** `all-MiniLM-L6-v2` (384 dimensions)
        """)
    
    with st.expander("📏 Similarity Search"):
        st.markdown("""
        **How we find relevant documents:**
        
        1. Calculate similarity between query vector and each document vector
        2. Rank by similarity score (0-1, higher = more similar)
        3. Return top K documents
        
        **Metric:** Cosine similarity  
        `similarity = dot_product(A, B) / (||A|| × ||B||)`
        
        **Good scores:** >0.7 usually means relevant
        """)
    
    with st.expander("✂️ Chunking"):
        st.markdown("""
        **Why chunk documents?**
        
        - Can't fit entire books in LLM context
        - Smaller chunks = more precise retrieval
        - Too small = loses context
        - Too large = less precise
        
        **This demo uses:** 800 characters with 20% overlap
        
        **Best practices:**
        - General text: 500-1000 chars
        - Technical docs: 800-1200 chars
        - Always overlap 10-20%
        """)
    
    with st.expander("🎯 Evaluation"):
        st.markdown("""
        **How to measure quality:**
        
        **Retrieval Metrics:**
        - Precision@K: Are retrieved docs relevant?
        - Recall@K: Did we find all relevant docs?
        - MRR: Is the most relevant doc ranked first?
        
        **Generation Metrics:**
        - Answer accuracy: Is it correct?
        - Citation rate: Does it cite sources?
        - Confidence: System's self-assessment
        
        **Target:** >0.8 Precision@5 for production
        """)
    
    st.markdown("---")
    
    st.subheader("🚀 Getting Started")
    
    st.code("""
# Quick Start Code
from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from openai import OpenAI

# 1. Create vector store
vector_store = ChromaVectorStore("my_docs")

# 2. Add documents
docs = [{
    'id': 'doc1',
    'content': 'Your document text here...',
    'metadata': {'source': 'doc1.pdf'}
}]
vector_store.add_documents(docs)

# 3. Initialize RAG
rag = RAGSystem(
    vector_store=vector_store,
    llm_client=OpenAI(),
    model_name="gpt-4o-mini",
    llm_provider="openai"
)

# 4. Query!
response = rag.query("Your question?")
print(response.answer)
    """, language="python")
    
    st.markdown("---")
    
    st.markdown("""
    ## 📚 Learn More
    
    - **GitHub:** [Full source code and tutorials](https://github.com/yourname/rag-tutorial)
    - **Video:** [10-minute walkthrough](your-youtube-link)
    - **Paper:** [Retrieval-Augmented Generation (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
    
    ---
    
    **Built for INFO 7390 - Advanced Data Science**  
    *Demonstrating production-ready RAG systems*
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>Built with Streamlit • INFO 7390 Final Project • December 2024</p>
    <p>🤖 Teaching RAG Systems Through Interactive Demo</p>
</div>
""", unsafe_allow_html=True)