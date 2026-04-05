#!/usr/bin/env python3
"""
Baseline Brute-Force k-NN Implementation
Exact nearest neighbor search for benchmarking
"""

import argparse
import time
import numpy as np
from pathlib import Path
from typing import Tuple
import sys

# Import utilities
sys.path.append(str(Path(__file__).parent))
from utils import (
    load_dataset, compute_metrics, print_metrics,
    save_results, Timer, measure_memory, SearchResult
)


class BruteForceKNN:
    """Brute-force exact k-NN search"""
    
    def __init__(self, metric: str = 'euclidean'):
        """
        Args:
            metric: Distance metric ('euclidean' or 'cosine')
        """
        self.metric = metric
        self.database = None
        self.n_vectors = 0
        self.dim = 0
        self.build_time = 0
        
    def fit(self, vectors: np.ndarray):
        """
        Index the database vectors
        
        Args:
            vectors: Database vectors, shape (n, dim)
        """
        with Timer("Building index") as t:
            self.database = vectors.astype(np.float32)
            self.n_vectors, self.dim = vectors.shape
            
            # Normalize for cosine similarity
            if self.metric == 'cosine':
                norms = np.linalg.norm(self.database, axis=1, keepdims=True)
                norms[norms == 0] = 1
                self.database = self.database / norms
        
        self.build_time = t.elapsed
        
        print(f"Indexed {self.n_vectors:,} vectors of dimension {self.dim}")
        print(f"Memory usage: {self.database.nbytes / 1024 / 1024:.2f} MB")
    
    def search(self, queries: np.ndarray, k: int = 10) -> SearchResult:
        """
        Search for k nearest neighbors
        
        Args:
            queries: Query vectors, shape (n_queries, dim)
            k: Number of neighbors to return
        
        Returns:
            SearchResult with indices, distances, and timing
        """
        if self.database is None:
            raise ValueError("Must call fit() before search()")
        
        n_queries = queries.shape[0]
        queries = queries.astype(np.float32)
        
        # Normalize queries for cosine
        if self.metric == 'cosine':
            query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
            query_norms[query_norms == 0] = 1
            queries = queries / query_norms
        
        print(f"Searching for {k} nearest neighbors for {n_queries:,} queries...")
        
        start_time = time.time()
        
        if self.metric == 'euclidean':
            # Compute Euclidean distances
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
            query_sq = np.sum(queries ** 2, axis=1, keepdims=True)
            db_sq = np.sum(self.database ** 2, axis=1, keepdims=True).T
            distances_sq = query_sq + db_sq - 2 * np.dot(queries, self.database.T)
            distances_sq = np.maximum(distances_sq, 0)  # Numerical stability
            distances = np.sqrt(distances_sq)
            
            # Get k smallest distances
            indices = np.argpartition(distances, k-1, axis=1)[:, :k]
            # Sort within the k neighbors
            for i in range(n_queries):
                idx = indices[i]
                sorted_idx = np.argsort(distances[i, idx])
                indices[i] = idx[sorted_idx]
            
            # Get corresponding distances
            result_distances = np.zeros((n_queries, k), dtype=np.float32)
            for i in range(n_queries):
                result_distances[i] = distances[i, indices[i]]
        
        else:  # cosine
            # Compute cosine similarity (dot product for normalized vectors)
            similarities = np.dot(queries, self.database.T)
            
            # Get k largest similarities
            indices = np.argpartition(-similarities, k-1, axis=1)[:, :k]
            # Sort within the k neighbors (descending similarity)
            for i in range(n_queries):
                idx = indices[i]
                sorted_idx = np.argsort(-similarities[i, idx])
                indices[i] = idx[sorted_idx]
            
            # Convert to distances (1 - similarity)
            result_distances = np.zeros((n_queries, k), dtype=np.float32)
            for i in range(n_queries):
                result_distances[i] = 1 - similarities[i, indices[i]]
        
        query_time = time.time() - start_time
        
        result = SearchResult(
            indices=indices,
            distances=result_distances,
            query_time=query_time,
            queries_per_second=n_queries / query_time,
            avg_query_time_ms=(query_time / n_queries) * 1000
        )
        
        print(f"Search completed in {query_time:.3f} seconds")
        print(f"Queries per second: {result.queries_per_second:.2f}")
        print(f"Average query time: {result.avg_query_time_ms:.3f} ms")
        
        return result
    
    def get_stats(self):
        """Get index statistics"""
        return {
            'method': 'BruteForce',
            'metric': self.metric,
            'n_vectors': self.n_vectors,
            'vector_dim': self.dim,
            'build_time': self.build_time,
            'index_size_mb': self.database.nbytes / 1024 / 1024 if self.database is not None else 0
        }


def main():
    parser = argparse.ArgumentParser(description='Brute-Force k-NN Baseline')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (sift10k, sift1m, glove, fashion, synthetic)')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Data directory')
    parser.add_argument('--k', type=int, default=10,
                        help='Number of neighbors to retrieve')
    parser.add_argument('--metric', type=str, default='euclidean',
                        choices=['euclidean', 'cosine'],
                        help='Distance metric')
    parser.add_argument('--max-vectors', type=int, default=None,
                        help='Maximum number of vectors to index')
    parser.add_argument('--output', type=str, default='./results/baseline',
                        help='Output directory for results')
    
    args = parser.parse_args()
    
    # Setup paths
    data_path = Path(args.data_dir) / args.dataset
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Brute-Force k-NN Baseline")
    print("="*60)
    print(f"Dataset: {args.dataset}")
    print(f"Metric: {args.metric}")
    print(f"k: {args.k}")
    print("="*60)
    
    # Load dataset
    base_vectors, query_vectors, groundtruth = load_dataset(
        data_path, 
        max_samples=args.max_vectors
    )
    
    if query_vectors is None:
        print("No query vectors found, using random subset of base vectors")
        n_queries = min(1000, len(base_vectors) // 10)
        indices = np.random.choice(len(base_vectors), n_queries, replace=False)
        query_vectors = base_vectors[indices]
    
    # Initialize and fit
    knn = BruteForceKNN(metric=args.metric)
    knn.fit(base_vectors)
    
    # Search
    result = knn.search(query_vectors, k=args.k)
    
    # Compute metrics
    if groundtruth is not None:
        metrics = compute_metrics(
            result.indices,
            groundtruth,
            result.query_time,
            len(query_vectors)
        )
        print_metrics(metrics, "Evaluation Metrics")
    
    # Save results
    results_dict = {
        'method': 'BruteForce',
        'dataset': args.dataset,
        'metric': args.metric,
        'k': args.k,
        'n_vectors': len(base_vectors),
        'n_queries': len(query_vectors),
        'vector_dim': base_vectors.shape[1],
        **knn.get_stats(),
        'query_time': result.query_time,
        'avg_query_time_ms': result.avg_query_time_ms,
        'queries_per_second': result.queries_per_second,
    }
    
    if groundtruth is not None:
        results_dict.update(metrics)
    
    save_results(
        results_dict,
        output_path / f'bruteforce_{args.dataset}_{args.metric}.json'
    )
    
    print(f"\n{'='*60}")
    print("Brute-Force Baseline Complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
