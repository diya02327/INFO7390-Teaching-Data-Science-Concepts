"""
Vector Store Module for RAG System
Handles embedding generation and vector database operations.

Teaching Focus: Demonstrates vector similarity search and indexing strategies
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import logging
from pathlib import Path
import json

# Embeddings
from sentence_transformers import SentenceTransformer
# Alternative: OpenAI embeddings
# from openai import OpenAI

# Vector databases
import chromadb
from chromadb.config import Settings
# FAISS for local vector similarity
import faiss

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """
    Represents a single search result from vector store.
    
    Attributes:
        content: Retrieved text content
        score: Similarity score (higher = more similar)
        metadata: Associated metadata
        chunk_id: Unique identifier
    """
    content: str
    score: float
    metadata: Dict
    chunk_id: str


class EmbeddingGenerator:
    """
    Generates embeddings for text using various models.
    
    Teaching Note: Choice of embedding model significantly impacts
    retrieval quality. Larger models are more accurate but slower.
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_gpu: bool = False
    ):
        """
        Initialize embedding generator.
        
        Args:
            model_name: HuggingFace model name or 'openai'
            use_gpu: Whether to use GPU acceleration
        
        Popular models:
        - all-MiniLM-L6-v2: Fast, 384 dims (good for most use cases)
        - all-mpnet-base-v2: Slower, 768 dims (higher quality)
        - text-embedding-3-small: OpenAI's efficient model
        """
        self.model_name = model_name
        
        if model_name == "openai":
            # Placeholder for OpenAI embeddings
            logger.info("Using OpenAI embeddings (requires API key)")
            self.model = None  # Would initialize OpenAI client
        else:
            device = "cuda" if use_gpu else "cpu"
            self.model = SentenceTransformer(model_name, device=device)
            logger.info(f"Loaded embedding model: {model_name} on {device}")
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for single text.
        
        Teaching Note: Always normalize embeddings when using cosine similarity.
        Most libraries do this automatically, but worth checking.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
            show_progress: Show progress bar
            
        Teaching Note: Batch processing is MUCH faster than one-by-one.
        Adjust batch_size based on GPU memory (larger = faster but more memory).
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    @property
    def embedding_dimension(self) -> int:
        """Return dimension of embedding vectors."""
        return self.model.get_sentence_embedding_dimension()


class ChromaVectorStore:
    """
    ChromaDB-based vector store with persistence.
    
    Teaching Note: Chroma is excellent for prototyping and small-to-medium
    datasets. For production scale, consider Pinecone, Weaviate, or Qdrant.
    """
    
    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./chroma_db",
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        """
        Initialize ChromaDB vector store.
        
        Args:
            collection_name: Name for document collection
            persist_directory: Where to save the database
            embedding_generator: Custom embedding generator
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Initialize embedding generator
        self.embedder = embedding_generator or EmbeddingGenerator()
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        logger.info(
            f"Initialized ChromaDB collection '{collection_name}' "
            f"with {self.collection.count()} existing documents"
        )
    
    def add_documents(
        self,
        documents: List[Dict],
        batch_size: int = 100
    ) -> None:
        """
        Add documents to vector store.
        
        Args:
            documents: List of dicts with 'content', 'metadata', 'id'
            batch_size: Number of documents to process at once
        
        Teaching Note: Batch insertion is crucial for performance.
        Process large document sets in batches to avoid memory issues.
        """
        if not documents:
            logger.warning("No documents to add")
            return
        
        logger.info(f"Adding {len(documents)} documents in batches of {batch_size}")
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            # Extract components
            ids = [doc['id'] for doc in batch]
            contents = [doc['content'] for doc in batch]
            metadatas = [doc['metadata'] for doc in batch]
            
            # Generate embeddings
            embeddings = self.embedder.embed_batch(
                contents,
                show_progress=(i == 0)  # Show progress for first batch only
            )
            
            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=contents,
                metadatas=metadatas
            )
            
            logger.info(f"Added batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
        
        logger.info(f"Successfully added all documents. Total in collection: {self.collection.count()}")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filters (e.g., {'source': 'doc1.pdf'})
            
        Returns:
            List of SearchResult objects, sorted by relevance
        
        Teaching Note: This is where the "magic" happens. The query is embedded
        and compared to all document embeddings using cosine similarity.
        """
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query)
        
        # Search collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata  # Optional metadata filtering
        )
        
        # Parse results
        search_results = []
        for i in range(len(results['ids'][0])):
            result = SearchResult(
                content=results['documents'][0][i],
                score=1 - results['distances'][0][i],  # Convert distance to similarity
                metadata=results['metadatas'][0][i],
                chunk_id=results['ids'][0][i]
            )
            search_results.append(result)
        
        logger.info(f"Search completed: {len(search_results)} results for query: '{query[:50]}...'")
        return search_results
    
    def delete_collection(self) -> None:
        """Delete the entire collection."""
        self.client.delete_collection(name=self.collection_name)
        logger.info(f"Deleted collection: {self.collection_name}")
    
    def get_stats(self) -> Dict:
        """Get collection statistics."""
        return {
            'collection_name': self.collection_name,
            'total_documents': self.collection.count(),
            'embedding_dimension': self.embedder.embedding_dimension
        }


class FAISSVectorStore:
    """
    FAISS-based vector store for high-performance local search.
    
    Teaching Note: FAISS is extremely fast and efficient for large-scale
    similarity search. Great for production when you don't need distributed setup.
    """
    
    def __init__(
        self,
        embedding_dimension: int = 384,
        index_type: str = "flat",
        embedding_generator: Optional[EmbeddingGenerator] = None
    ):
        """
        Initialize FAISS vector store.
        
        Args:
            embedding_dimension: Dimension of embedding vectors
            index_type: Type of index ('flat', 'ivf', 'hnsw')
            embedding_generator: Custom embedding generator
        
        Teaching Note: Index types trade off accuracy vs. speed:
        - flat: Exact search, slower for large datasets
        - ivf: Approximate search, much faster
        - hnsw: Hierarchical graph, good balance
        """
        self.embedding_dimension = embedding_dimension
        self.embedder = embedding_generator or EmbeddingGenerator()
        
        # Initialize FAISS index
        if index_type == "flat":
            # Exact search using L2 distance
            self.index = faiss.IndexFlatL2(embedding_dimension)
        elif index_type == "ivf":
            # Inverted file index (faster approximate search)
            quantizer = faiss.IndexFlatL2(embedding_dimension)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dimension, 100)
            self.needs_training = True
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        # Store documents and metadata separately
        self.documents = []
        self.metadatas = []
        
        logger.info(f"Initialized FAISS index: {index_type}, dim={embedding_dimension}")
    
    def add_documents(self, documents: List[Dict]) -> None:
        """Add documents to FAISS index."""
        if not documents:
            return
        
        # Extract content and generate embeddings
        contents = [doc['content'] for doc in documents]
        embeddings = self.embedder.embed_batch(contents)
        embeddings_array = np.array(embeddings).astype('float32')
        
        # Train index if needed (for IVF)
        if hasattr(self, 'needs_training') and self.needs_training:
            self.index.train(embeddings_array)
            self.needs_training = False
            logger.info("FAISS index trained")
        
        # Add to index
        self.index.add(embeddings_array)
        
        # Store documents and metadata
        self.documents.extend(contents)
        self.metadatas.extend([doc.get('metadata', {}) for doc in documents])
        
        logger.info(f"Added {len(documents)} documents to FAISS index")
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search FAISS index."""
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query)
        query_array = np.array([query_embedding]).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_array, top_k)
        
        # Create SearchResult objects
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):  # Valid index
                result = SearchResult(
                    content=self.documents[idx],
                    score=1 / (1 + distance),  # Convert distance to similarity score
                    metadata=self.metadatas[idx],
                    chunk_id=str(idx)
                )
                results.append(result)
        
        return results
    
    def save(self, filepath: str) -> None:
        """Save FAISS index to disk."""
        faiss.write_index(self.index, filepath)
        # Save documents and metadata
        metadata_path = filepath + ".metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                'documents': self.documents,
                'metadatas': self.metadatas
            }, f)
        logger.info(f"Saved FAISS index to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load FAISS index from disk."""
        self.index = faiss.read_index(filepath)
        # Load documents and metadata
        metadata_path = filepath + ".metadata.json"
        with open(metadata_path, 'r') as f:
            data = json.load(f)
            self.documents = data['documents']
            self.metadatas = data['metadatas']
        logger.info(f"Loaded FAISS index from {filepath}")


# Example usage
if __name__ == "__main__":
    # Initialize vector store
    vector_store = ChromaVectorStore(
        collection_name="test_collection",
        persist_directory="./test_db"
    )
    
    # Example documents
    sample_docs = [
        {
            'id': 'doc1',
            'content': 'RAG systems combine retrieval with generation for better answers.',
            'metadata': {'source': 'tutorial.pdf', 'page': 1}
        },
        {
            'id': 'doc2',
            'content': 'Vector databases enable efficient similarity search at scale.',
            'metadata': {'source': 'tutorial.pdf', 'page': 2}
        }
    ]
    
    # Add and search
    # vector_store.add_documents(sample_docs)
    # results = vector_store.search("How do RAG systems work?", top_k=2)
    # for r in results:
    #     print(f"Score: {r.score:.3f} - {r.content[:100]}")