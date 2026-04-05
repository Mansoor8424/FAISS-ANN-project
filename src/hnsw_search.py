#!/usr/bin/env python3
"""
HNSW (Hierarchical Navigable Small World) Implementation
Alternative to FAISS for comparison
"""

import argparse
import time
import numpy as np
from pathlib import Path
import sys

try:
    import hnswlib
except ImportError:
    print("Error: hnswlib not installed. Install with: pip install hnswlib")
    sys.exit(1)

sys.path.append(str(Path(__file__).parent))
from utils import (
    load_dataset, compute_metrics, print_metrics,
    save_results, Timer, measure_memory, SearchResult
)


class HNSWSearch:
    """HNSW-based approximate nearest neighbor search"""
    
    def __init__(self,
                 space: str = 'l2',
                 ef_construction: int = 200,
                 M: int = 16,
                 ef_search: int = 50):
        """
        Args:
            space: Distance metric ('l2', 'ip' for inner product, 'cosine')
            ef_construction: Controls index construction quality/speed tradeoff
            M: Number of bi-directional links per element
            ef_search: Controls search quality/speed tradeoff
        """
        self.space = space
        self.ef_construction = ef_construction
        self.M = M
        self.ef_search = ef_search
        
        self.index = None
        self.dim = 0
        self.n_vectors = 0
        self.build_time = 0
    
    def fit(self, vectors: np.ndarray):
        """
        Build the HNSW index
        
        Args:
            vectors: Database vectors, shape (n, dim)
        """
        self.n_vectors, self.dim = vectors.shape
        vectors = vectors.astype(np.float32)
        
        print(f"\nBuilding HNSW index...")
        print(f"  Vectors: {self.n_vectors:,}")
        print(f"  Dimensions: {self.dim}")
        print(f"  M: {self.M}")
        print(f"  ef_construction: {self.ef_construction}")
        
        start_memory = measure_memory()
        
        with Timer("Index building") as t:
            # Initialize index
            self.index = hnswlib.Index(space=self.space, dim=self.dim)
            
            # Declare total number of elements and create index
            self.index.init_index(
                max_elements=self.n_vectors,
                ef_construction=self.ef_construction,
                M=self.M
            )
            
            # Add vectors to index
            print("  Adding vectors to index...")
            labels = np.arange(self.n_vectors)
            self.index.add_items(vectors, labels)
            
            # Set ef for search
            self.index.set_ef(self.ef_search)
        
        self.build_time = t.elapsed
        end_memory = measure_memory()
        
        print(f"  Build time: {self.build_time:.3f} seconds")
        print(f"  Memory increase: {end_memory - start_memory:.2f} MB")
    
    def search(self, queries: np.ndarray, k: int = 10) -> SearchResult:
        """
        Search for k nearest neighbors
        
        Args:
            queries: Query vectors, shape (n_queries, dim)
            k: Number of neighbors to return
        
        Returns:
            SearchResult with indices, distances, and timing
        """
        if self.index is None:
            raise ValueError("Must call fit() before search()")
        
        n_queries = queries.shape[0]
        queries = queries.astype(np.float32)
        
        print(f"\nSearching for {k} nearest neighbors for {n_queries:,} queries...")
        print(f"  ef_search: {self.ef_search}")
        
        start_time = time.time()
        indices, distances = self.index.knn_query(queries, k=k)
        query_time = time.time() - start_time
        
        result = SearchResult(
            indices=indices,
            distances=distances,
            query_time=query_time,
            queries_per_second=n_queries / query_time,
            avg_query_time_ms=(query_time / n_queries) * 1000
        )
        
        print(f"  Search time: {query_time:.3f} seconds")
        print(f"  Queries per second: {result.queries_per_second:.2f}")
        print(f"  Average query time: {result.avg_query_time_ms:.4f} ms")
        
        return result
    
    def get_stats(self):
        """Get index statistics"""
        return {
            'method': 'HNSW',
            'space': self.space,
            'n_vectors': self.n_vectors,
            'vector_dim': self.dim,
            'M': self.M,
            'ef_construction': self.ef_construction,
            'ef_search': self.ef_search,
            'build_time': self.build_time,
        }


def run_parameter_sweep(base_vectors: np.ndarray,
                       query_vectors: np.ndarray,
                       groundtruth: np.ndarray,
                       k: int = 10):
    """
    Sweep through different HNSW parameter configurations
    """
    print("\n" + "="*60)
    print("Parameter Sweep for HNSW")
    print("="*60)
    
    results = []
    
    # Different M values (connectivity)
    M_values = [8, 16, 32, 48]
    # Different ef_search values
    ef_search_values = [10, 20, 50, 100, 200]
    
    for M in M_values:
        # Build index once for each M
        print(f"\nBuilding index with M={M}...")
        hnsw = HNSWSearch(M=M, ef_construction=200, ef_search=50)
        hnsw.fit(base_vectors)
        
        for ef_search in ef_search_values:
            print(f"\n  Testing ef_search={ef_search}")
            
            # Update search parameter
            hnsw.index.set_ef(ef_search)
            hnsw.ef_search = ef_search
            
            result = hnsw.search(query_vectors, k=k)
            
            metrics = compute_metrics(
                result.indices,
                groundtruth,
                result.query_time,
                len(query_vectors)
            )
            
            results.append({
                'M': M,
                'ef_search': ef_search,
                'recall@10': metrics.get('recall@10', 0),
                'avg_query_time_ms': result.avg_query_time_ms,
                'queries_per_second': result.queries_per_second
            })
            
            print(f"    Recall@10: {metrics.get('recall@10', 0):.4f}")
            print(f"    QPS: {result.queries_per_second:.2f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='HNSW Approximate Nearest Neighbor Search')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Data directory')
    parser.add_argument('--k', type=int, default=10,
                        help='Number of neighbors')
    parser.add_argument('--space', type=str, default='l2',
                        choices=['l2', 'ip', 'cosine'],
                        help='Distance metric')
    parser.add_argument('--M', type=int, default=16,
                        help='Number of connections per element')
    parser.add_argument('--ef-construction', type=int, default=200,
                        help='Construction time quality parameter')
    parser.add_argument('--ef-search', type=int, default=50,
                        help='Search time quality parameter')
    parser.add_argument('--max-vectors', type=int, default=None,
                        help='Maximum number of vectors')
    parser.add_argument('--sweep', action='store_true',
                        help='Run parameter sweep')
    parser.add_argument('--output', type=str, default='./results/hnsw',
                        help='Output directory')
    
    args = parser.parse_args()
    
    # Setup paths
    data_path = Path(args.data_dir) / args.dataset
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("HNSW Approximate Nearest Neighbor Search")
    print("="*60)
    print(f"Dataset: {args.dataset}")
    print(f"Space: {args.space}")
    print(f"k: {args.k}")
    print("="*60)
    
    # Load dataset
    base_vectors, query_vectors, groundtruth = load_dataset(
        data_path,
        max_samples=args.max_vectors
    )
    
    if query_vectors is None:
        print("No query vectors found, using random subset")
        n_queries = min(1000, len(base_vectors) // 10)
        indices = np.random.choice(len(base_vectors), n_queries, replace=False)
        query_vectors = base_vectors[indices]
    
    # Parameter sweep
    if args.sweep:
        sweep_results = run_parameter_sweep(
            base_vectors, query_vectors, groundtruth, k=args.k
        )
        save_results(
            {'sweep_results': sweep_results},
            output_path / f'sweep_{args.dataset}.json'
        )
        return
    
    # Standard run
    hnsw = HNSWSearch(
        space=args.space,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search
    )
    
    hnsw.fit(base_vectors)
    result = hnsw.search(query_vectors, k=args.k)
    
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
        'dataset': args.dataset,
        'k': args.k,
        'n_vectors': len(base_vectors),
        'n_queries': len(query_vectors),
        'vector_dim': base_vectors.shape[1],
        **hnsw.get_stats(),
        'query_time': result.query_time,
        'avg_query_time_ms': result.avg_query_time_ms,
        'queries_per_second': result.queries_per_second,
    }
    
    if groundtruth is not None:
        results_dict.update(metrics)
    
    save_results(
        results_dict,
        output_path / f'hnsw_{args.dataset}.json'
    )
    
    print(f"\n{'='*60}")
    print("HNSW Search Complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
