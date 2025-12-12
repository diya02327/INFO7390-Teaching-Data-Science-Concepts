"""Complete RAG System - OpenAI & Anthropic Support"""
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging
from datetime import datetime
import json

from document_processor import DocumentProcessor, DocumentChunk
from vector_store import ChromaVectorStore, SearchResult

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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    answer: str
    sources: List[SearchResult]
    confidence: float
    metadata: Dict

    def to_dict(self) -> Dict:
        return {
            'answer': self.answer,
            'sources': [{'content': s.content, 'score': s.score, 'metadata': s.metadata} for s in self.sources],
            'confidence': self.confidence,
            'metadata': self.metadata
        }


class RAGSystem:
    def __init__(self, vector_store: ChromaVectorStore, llm_client, model_name: str = "gpt-4o-mini", 
                 llm_provider: str = "openai", retrieval_k: int = 5, temperature: float = 0.3):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.model_name = model_name
        self.llm_provider = llm_provider.lower()
        self.retrieval_k = retrieval_k
        self.temperature = temperature
        self.query_count = 0
        self.total_latency = 0.0

        if self.llm_provider == "openai" and not OPENAI_AVAILABLE:
            raise ImportError("pip install openai")
        if self.llm_provider == "anthropic" and not ANTHROPIC_AVAILABLE:
            raise ImportError("pip install anthropic")

        logger.info(f"RAG System: {llm_provider}, {model_name}")

    def index_documents(self, file_paths: List[str], chunk_size: int = 1000, 
                       chunk_overlap: int = 200, extract_tables: bool = False) -> int:
        logger.info(f"Indexing {len(file_paths)} files")
        processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap, chunking_strategy="recursive")
        all_chunks = []
        for file_path in file_paths:
            try:
                chunks = processor.process_document(file_path, extract_tables=extract_tables)
                all_chunks.extend(chunks)
                logger.info(f"Processed {file_path}: {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")

        documents = [{'id': c.chunk_id, 'content': c.content, 'metadata': c.metadata} for c in all_chunks]
        self.vector_store.add_documents(documents)
        logger.info(f"Indexed {len(documents)} chunks")
        return len(documents)

    def retrieve(self, query: str, top_k: Optional[int] = None, filter_metadata: Optional[Dict] = None) -> List[SearchResult]:
        k = top_k or self.retrieval_k
        results = self.vector_store.search(query=query, top_k=k, filter_metadata=filter_metadata)
        logger.info(f"Retrieved {len(results)} documents")
        return results

    def _build_prompt(self, query: str, context_docs: List[SearchResult]) -> str:
        context_parts = [f"[Document {i}] (Source: {doc.metadata.get('source', 'Unknown')})\n{doc.content}\n" 
                        for i, doc in enumerate(context_docs, 1)]
        context_text = "\n".join(context_parts)
        return f"""Answer using ONLY the context below.

CONTEXT:
{context_text}

QUESTION: {query}

INSTRUCTIONS:
1. Use only context information
2. Cite sources as [Document N]
3. If insufficient info, say so

ANSWER:"""

    def generate(self, query: str, context_docs: List[SearchResult], max_tokens: int = 1000) -> Tuple[str, Dict]:
        prompt = self._build_prompt(query, context_docs)

        if self.llm_provider == "openai":
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=self.temperature
            )
            answer = response.choices[0].message.content
            metadata = {
                'model': self.model_name,
                'provider': 'openai',
                'input_tokens': response.usage.prompt_tokens,
                'output_tokens': response.usage.completion_tokens,
                'timestamp': datetime.now().isoformat()
            }
        elif self.llm_provider == "anthropic":
            response = self.llm_client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response.content[0].text
            metadata = {
                'model': self.model_name,
                'provider': 'anthropic',
                'input_tokens': response.usage.input_tokens,
                'output_tokens': response.usage.output_tokens,
                'timestamp': datetime.now().isoformat()
            }
        else:
            raise ValueError(f"Unknown provider: {self.llm_provider}")

        return answer, metadata

    def query(self, question: str, top_k: Optional[int] = None, filter_metadata: Optional[Dict] = None, 
              include_sources: bool = True) -> RAGResponse:
        start_time = datetime.now()
        context_docs = self.retrieve(query=question, top_k=top_k, filter_metadata=filter_metadata)

        if not context_docs:
            return RAGResponse(
                answer="I don't have enough information to answer this question.",
                sources=[],
                confidence=0.0,
                metadata={'error': 'no_documents_retrieved'}
            )

        answer, gen_metadata = self.generate(question, context_docs)
        avg_score = sum(doc.score for doc in context_docs) / len(context_docs)
        confidence = min(avg_score * 1.2, 1.0)
        latency = (datetime.now() - start_time).total_seconds()

        self.query_count += 1
        self.total_latency += latency

        return RAGResponse(
            answer=answer,
            sources=context_docs if include_sources else [],
            confidence=confidence,
            metadata={**gen_metadata, 'latency_seconds': latency, 'retrieval_count': len(context_docs), 
                     'avg_retrieval_score': avg_score}
        )

    def batch_query(self, questions: List[str], **kwargs) -> List[RAGResponse]:
        responses = []
        for i, question in enumerate(questions, 1):
            try:
                response = self.query(question, **kwargs)
                responses.append(response)
                logger.info(f"Completed {i}/{len(questions)}")
            except Exception as e:
                logger.error(f"Error on query {i}: {e}")
                responses.append(RAGResponse(answer="Error", sources=[], confidence=0.0, metadata={'error': str(e)}))
        return responses

    def get_metrics(self) -> Dict:
        return {
            'total_queries': self.query_count,
            'avg_latency': self.total_latency / max(self.query_count, 1),
            'vector_store_stats': self.vector_store.get_stats(),
            'model': self.model_name,
            'provider': self.llm_provider,
            'retrieval_k': self.retrieval_k
        }

    def save_state(self, filepath: str) -> None:
        with open(filepath, 'w') as f:
            json.dump({
                'config': {'model_name': self.model_name, 'provider': self.llm_provider, 
                          'retrieval_k': self.retrieval_k, 'temperature': self.temperature},
                'metrics': self.get_metrics(),
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
