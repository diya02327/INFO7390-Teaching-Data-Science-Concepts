"""
Evaluation module for RAG system quality assessment.

Teaching Focus: Demonstrates how to measure and improve RAG performance
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import numpy as np
from collections import defaultdict

# For answer similarity
from sentence_transformers import SentenceTransformer, util

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Results from RAG system evaluation."""
    retrieval_metrics: Dict[str, float]
    generation_metrics: Dict[str, float]
    overall_score: float
    details: List[Dict]


class RetrievalEvaluator:
    """
    Evaluate retrieval quality using standard IR metrics.
    
    Teaching Note: Retrieval quality is CRITICAL for RAG. If you retrieve
    wrong documents, the LLM can't generate correct answers.
    """
    
    @staticmethod
    def precision_at_k(
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: int
    ) -> float:
        """
        Precision@K: What fraction of top-K results are relevant?
        
        Teaching Note: Precision tells you how accurate your retrieval is.
        High precision = few irrelevant results.
        """
        if not retrieved_ids or k == 0:
            return 0.0
        
        top_k = retrieved_ids[:k]
        relevant_count = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_count / k
    
    @staticmethod
    def recall_at_k(
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: int
    ) -> float:
        """
        Recall@K: What fraction of relevant docs are in top-K?
        
        Teaching Note: Recall tells you how complete your retrieval is.
        High recall = you're not missing relevant documents.
        """
        if not relevant_ids:
            return 0.0
        
        top_k = retrieved_ids[:k]
        relevant_count = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_count / len(relevant_ids)
    
    @staticmethod
    def f1_at_k(
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: int
    ) -> float:
        """
        F1@K: Harmonic mean of precision and recall.
        
        Teaching Note: F1 balances precision and recall. Use this when
        both false positives and false negatives matter equally.
        """
        precision = RetrievalEvaluator.precision_at_k(retrieved_ids, relevant_ids, k)
        recall = RetrievalEvaluator.recall_at_k(retrieved_ids, relevant_ids, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def mean_reciprocal_rank(
        retrieved_ids: List[str],
        relevant_ids: List[str]
    ) -> float:
        """
        MRR: Average of reciprocal ranks of first relevant document.
        
        Teaching Note: MRR emphasizes getting at least one relevant
        document ranked high. Good for Q&A where first result matters most.
        
        Example: First relevant doc at position 3 → MRR = 1/3 = 0.333
        """
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_ids:
                return 1.0 / rank
        return 0.0
    
    @staticmethod
    def ndcg_at_k(
        retrieved_ids: List[str],
        relevant_scores: Dict[str, float],
        k: int
    ) -> float:
        """
        NDCG@K: Normalized Discounted Cumulative Gain.
        
        Teaching Note: NDCG handles graded relevance (not just binary).
        Some documents are more relevant than others. NDCG accounts for
        both relevance and ranking position.
        
        Formula: DCG = Σ (relevance / log2(position + 1))
        """
        if not retrieved_ids or not relevant_scores:
            return 0.0
        
        # Calculate DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for rank, doc_id in enumerate(retrieved_ids[:k], 1):
            relevance = relevant_scores.get(doc_id, 0.0)
            dcg += relevance / np.log2(rank + 1)
        
        # Calculate IDCG (Ideal DCG) - best possible ranking
        sorted_relevances = sorted(relevant_scores.values(), reverse=True)[:k]
        idcg = sum(rel / np.log2(rank + 1) for rank, rel in enumerate(sorted_relevances, 1))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate_retrieval(
        self,
        queries: List[Dict],
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, float]:
        """
        Evaluate retrieval across multiple queries.
        
        Args:
            queries: List of dicts with 'retrieved_ids' and 'relevant_ids'
            k_values: K values to evaluate at
            
        Returns:
            Dictionary of averaged metrics
        
        Teaching Note: Always evaluate on a held-out test set with
        ground truth relevance judgments. Single examples can be misleading.
        """
        metrics = defaultdict(list)
        
        for query in queries:
            retrieved = query['retrieved_ids']
            relevant = query.get('relevant_ids', [])
            relevant_scores = query.get('relevant_scores', 
                                       {doc_id: 1.0 for doc_id in relevant})
            
            # Calculate metrics for each k
            for k in k_values:
                metrics[f'precision@{k}'].append(
                    self.precision_at_k(retrieved, relevant, k)
                )
                metrics[f'recall@{k}'].append(
                    self.recall_at_k(retrieved, relevant, k)
                )
                metrics[f'f1@{k}'].append(
                    self.f1_at_k(retrieved, relevant, k)
                )
                metrics[f'ndcg@{k}'].append(
                    self.ndcg_at_k(retrieved, relevant_scores, k)
                )
            
            # MRR doesn't depend on k
            metrics['mrr'].append(
                self.mean_reciprocal_rank(retrieved, relevant)
            )
        
        # Average across all queries
        avg_metrics = {
            metric: np.mean(values) for metric, values in metrics.items()
        }
        
        return avg_metrics


class GenerationEvaluator:
    """
    Evaluate answer generation quality.
    
    Teaching Note: Generation metrics are trickier than retrieval metrics.
    Automatic metrics (ROUGE, BLEU) correlate imperfectly with human judgment.
    Always combine with human evaluation.
    """
    
    def __init__(self):
        """Initialize semantic similarity model for answer comparison."""
        self.similarity_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def semantic_similarity(
        self,
        generated: str,
        reference: str
    ) -> float:
        """
        Calculate semantic similarity between generated and reference answers.
        
        Teaching Note: This is better than exact match but still imperfect.
        Two different phrasings can have similar meaning.
        """
        embeddings = self.similarity_model.encode(
            [generated, reference],
            convert_to_tensor=True
        )
        similarity = util.cos_sim(embeddings[0], embeddings[1]).item()
        return similarity
    
    def contains_citation(self, answer: str) -> bool:
        """
        Check if answer includes source citations.
        
        Teaching Note: Good RAG systems should cite sources. This helps
        users verify information and builds trust.
        """
        citation_patterns = [
            "[Document",  # [Document 1]
            "(Source:",   # (Source: file.pdf)
            "according to",  # according to X
            "based on",   # based on Y
        ]
        return any(pattern.lower() in answer.lower() for pattern in citation_patterns)
    
    def evaluate_generation(
        self,
        test_cases: List[Dict]
    ) -> Dict[str, float]:
        """
        Evaluate generation quality across test cases.
        
        Args:
            test_cases: List of dicts with 'generated', 'reference', 'question'
            
        Returns:
            Dictionary of generation metrics
        
        Teaching Note: Combine multiple metrics for holistic assessment.
        No single metric perfectly captures answer quality.
        """
        similarities = []
        citation_rates = []
        
        for case in test_cases:
            generated = case['generated']
            reference = case.get('reference', '')
            
            # Semantic similarity
            if reference:
                sim = self.semantic_similarity(generated, reference)
                similarities.append(sim)
            
            # Citation checking
            has_citation = self.contains_citation(generated)
            citation_rates.append(1.0 if has_citation else 0.0)
        
        metrics = {
            'semantic_similarity': np.mean(similarities) if similarities else 0.0,
            'citation_rate': np.mean(citation_rates) if citation_rates else 0.0,
            'avg_answer_length': np.mean([len(c['generated']) for c in test_cases])
        }
        
        return metrics


class RAGEvaluator:
    """
    Complete RAG system evaluation combining retrieval and generation metrics.
    """
    
    def __init__(self):
        self.retrieval_evaluator = RetrievalEvaluator()
        self.generation_evaluator = GenerationEvaluator()
    
    def evaluate_system(
        self,
        test_data: List[Dict],
        k_values: List[int] = [1, 3, 5]
    ) -> EvaluationResult:
        """
        Comprehensive RAG system evaluation.
        
        Args:
            test_data: List of test cases with:
                - 'query': The question
                - 'retrieved_ids': Retrieved document IDs
                - 'relevant_ids': Ground truth relevant IDs
                - 'generated': Generated answer
                - 'reference': Reference answer (optional)
        
        Returns:
            EvaluationResult with all metrics
        
        Teaching Note: This is how you assess overall RAG system health.
        Monitor these metrics over time as you improve your system.
        """
        logger.info(f"Evaluating RAG system on {len(test_data)} test cases")
        
        # Evaluate retrieval
        retrieval_metrics = self.retrieval_evaluator.evaluate_retrieval(
            queries=test_data,
            k_values=k_values
        )
        
        # Evaluate generation
        generation_metrics = self.generation_evaluator.evaluate_generation(
            test_cases=test_data
        )
        
        # Calculate overall score (weighted average)
        overall_score = (
            0.6 * retrieval_metrics.get('f1@5', 0.0) +  # Retrieval is crucial
            0.4 * generation_metrics.get('semantic_similarity', 0.0)
        )
        
        result = EvaluationResult(
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            overall_score=overall_score,
            details=test_data
        )
        
        logger.info(f"Evaluation complete. Overall score: {overall_score:.3f}")
        return result
    
    def print_report(self, result: EvaluationResult):
        """Print human-readable evaluation report."""
        print("\n" + "="*60)
        print("RAG SYSTEM EVALUATION REPORT")
        print("="*60)
        
        print("\nRETRIEVAL METRICS:")
        for metric, value in sorted(result.retrieval_metrics.items()):
            print(f"  {metric:20s}: {value:.3f}")
        
        print("\nGENERATION METRICS:")
        for metric, value in sorted(result.generation_metrics.items()):
            print(f"  {metric:20s}: {value:.3f}")
        
        print(f"\nOVERALL SCORE: {result.overall_score:.3f}")
        print("="*60)


def load_evaluation_dataset(filepath: str) -> List[Dict]:
    """
    Load evaluation dataset from JSON file.
    
    Expected format:
    [
        {
            "query": "What is RAG?",
            "relevant_ids": ["doc1", "doc3"],
            "reference_answer": "RAG is..."
        },
        ...
    ]
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    logger.info(f"Loaded {len(data)} evaluation examples from {filepath}")
    return data


# Example usage
if __name__ == "__main__":
    # Example test data
    sample_test_data = [
        {
            'query': 'What is RAG?',
            'retrieved_ids': ['doc1', 'doc2', 'doc3'],
            'relevant_ids': ['doc1', 'doc3'],
            'relevant_scores': {'doc1': 1.0, 'doc3': 0.8},
            'generated': 'RAG stands for Retrieval-Augmented Generation [Document 1].',
            'reference': 'RAG is a technique that combines retrieval with generation.'
        }
    ]
    
    # Evaluate
    evaluator = RAGEvaluator()
    results = evaluator.evaluate_system(sample_test_data)
    evaluator.print_report(results)