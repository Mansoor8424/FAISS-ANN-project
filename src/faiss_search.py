#!/usr/bin/env python3
"""
FAISS Implementation for Approximate Nearest Neighbor Search
Supports multiple index types: Flat, IVF, IVF-PQ, HNSW
"""

import argparse
import time
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import sys

try:
    import faiss
except ImportError:
    print("Error: FAISS not installed. Install with: pip install faiss-cpu")
    sys.exit(1)

sys.path.append(str(Path(__file__).parent))
from utils import (
    load_dataset, compute_metrics, print_metrics,
    save_results, Timer, measure_memory, SearchResult
)


class FAISSSearch:
    """FAISS-based approximate nearest neighbor search"""
    
    def __init__(self, 
                 index_type: str = 'flat',
                 metric: str = 'l2',
                 n_list: int = 100,
                 n_probe: int = 10,
                 pq_m: int = 8,
                 hnsw_m: int = 32):
        """
        Args:
            index_type: Type of index ('flat', 'ivf', 'ivf_pq', 'hnsw')
            metric: Distance metric ('l2' or 'ip' for inner product)
            n_list: Number of clusters for IVF
            n_probe: Number of clusters to probe during search
            pq_m: Number of subquantizers for Product Quantization
            hnsw_m: Number of connections for HNSW
        """
        self.index_type = index_type
        self.metric = metric
        self.n_list = n_list
        self.n_probe = n_probe
        self.pq_m = pq_m
        self.hnsw_m = hnsw_m
        
        self.index = None
        self.dim = 0
        self.n_vectors = 0
        self.build_time = 0
    
    def fit(self, vectors: np.ndarray):
        """
        Build the FAISS index
        
        Args:
            vectors: Database vectors, shape (n, dim)
        """
        self.n_vectors, self.dim = vectors.shape
        vectors = vectors.astype(np.float32)
        
        print(f"\nBuilding FAISS {self.index_type.upper()} index...")
        print(f"  Vectors: {self.n_vectors:,}")
        print(f"  Dimensions: {self.dim}")
        
        start_memory = measure_memory()
        
        with Timer("Index building") as t:
            if self.index_type == 'flat':
                # Exact search (brute force using FAISS)
                if self.metric == 'l2':
                    self.index = faiss.IndexFlatL2(self.dim)
                else:  # inner product
                    self.index = faiss.IndexFlatIP(self.dim)
                
                self.index.add(vectors)
            
            elif self.index_type == 'ivf':
                # IVF (Inverted File) index - partitions space with k-means
                if self.metric == 'l2':
                    quantizer = faiss.IndexFlatL2(self.dim)
                    self.index = faiss.IndexIVFFlat(quantizer, self.dim, self.n_list)
                else:
                    quantizer = faiss.IndexFlatIP(self.dim)
                    self.index = faiss.IndexIVFFlat(quantizer, self.dim, self.n_list)
                
                # Train the index (cluster the vectors)
                print("  Training IVF index...")
                self.index.train(vectors)
                self.index.add(vectors)
                self.index.nprobe = self.n_probe
            
            elif self.index_type == 'ivf_pq':
                # IVF with Product Quantization - compressed index
                if self.metric == 'l2':
                    quantizer = faiss.IndexFlatL2(self.dim)
                else:
                    quantizer = faiss.IndexFlatIP(self.dim)
                
                # Create IVF-PQ index
                # Each vector is split into pq_m subvectors
                self.index = faiss.IndexIVFPQ(
                    quantizer, 
                    self.dim, 
                    self.n_list, 
                    self.pq_m, 
                    8  # 8 bits per subquantizer
                )
                
                print(f"  Training IVF-PQ index (m={self.pq_m})...")
                self.index.train(vectors)
                self.index.add(vectors)
                self.index.nprobe = self.n_probe
            
            elif self.index_type == 'hnsw':
                # HNSW (Hierarchical Navigable Small World) graph index
                if self.metric == 'l2':
                    self.index = faiss.IndexHNSWFlat(self.dim, self.hnsw_m)
                else:
                    self.index = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
                
                print(f"  Building HNSW index (M={self.hnsw_m})...")
                self.index.add(vectors)
            
            else:
                raise ValueError(f"Unknown index type: {self.index_type}")
        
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
        
        start_time = time.time()
        distances, indices = self.index.search(queries, k)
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
        stats = {
            'method': f'FAISS-{self.index_type.upper()}',
            'metric': self.metric,
            'n_vectors': self.n_vectors,
            'vector_dim': self.dim,
            'build_time': self.build_time,
        }
        
        # Add index-specific parameters
        if self.index_type in ['ivf', 'ivf_pq']:
            stats['n_list'] = self.n_list
            stats['n_probe'] = self.n_probe
        
        if self.index_type == 'ivf_pq':
            stats['pq_m'] = self.pq_m
        
        if self.index_type == 'hnsw':
            stats['hnsw_m'] = self.hnsw_m
        
        return stats


def run_parameter_sweep(base_vectors: np.ndarray, 
                       query_vectors: np.ndarray, 
                       groundtruth: np.ndarray,
                       k: int = 10):
    """
    Sweep through different parameter configurations
    """
    print("\n" + "="*60)
    print("Parameter Sweep for FAISS IVF")
    print("="*60)
    
    results = []
    
    # Different n_list values (number of clusters)
    n_list_values = [50, 100, 200, 400]
    # Different n_probe values (clusters to search)
    n_probe_values = [1, 5, 10, 20, 50]
    
    for n_list in n_list_values:
        for n_probe in n_probe_values:
            if n_probe > n_list:
                continue
            
            print(f"\nTesting n_list={n_list}, n_probe={n_probe}")
            
            faiss_search = FAISSSearch(
                index_type='ivf',
                n_list=n_list,
                n_probe=n_probe
            )
            
            faiss_search.fit(base_vectors)
            result = faiss_search.search(query_vectors, k=k)
            
            metrics = compute_metrics(
                result.indices,
                groundtruth,
                result.query_time,
                len(query_vectors)
            )
            
            results.append({
                'n_list': n_list,
                'n_probe': n_probe,
                'recall@10': metrics.get('recall@10', 0),
                'avg_query_time_ms': result.avg_query_time_ms,
                'queries_per_second': result.queries_per_second
            })
            
            print(f"  Recall@10: {metrics.get('recall@10', 0):.4f}")
            print(f"  QPS: {result.queries_per_second:.2f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='FAISS Approximate Nearest Neighbor Search')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Data directory')
    parser.add_argument('--index-type', type=str, default='ivf',
                        choices=['flat', 'ivf', 'ivf_pq', 'hnsw'],
                        help='FAISS index type')
    parser.add_argument('--k', type=int, default=10,
                        help='Number of neighbors')
    parser.add_argument('--metric', type=str, default='l2',
                        choices=['l2', 'ip'],
                        help='Distance metric (l2 or inner product)')
    parser.add_argument('--n-list', type=int, default=100,
                        help='Number of clusters for IVF')
    parser.add_argument('--n-probe', type=int, default=10,
                        help='Number of clusters to probe')
    parser.add_argument('--pq-m', type=int, default=8,
                        help='Number of subquantizers for PQ')
    parser.add_argument('--hnsw-m', type=int, default=32,
                        help='Number of connections for HNSW')
    parser.add_argument('--max-vectors', type=int, default=None,
                        help='Maximum number of vectors to index')
    parser.add_argument('--sweep', action='store_true',
                        help='Run parameter sweep for IVF')
    parser.add_argument('--output', type=str, default='./results/faiss',
                        help='Output directory')
    
    args = parser.parse_args()
    
    # Setup paths
    data_path = Path(args.data_dir) / args.dataset
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("FAISS Approximate Nearest Neighbor Search")
    print("="*60)
    print(f"Dataset: {args.dataset}")
    print(f"Index type: {args.index_type}")
    print(f"Metric: {args.metric}")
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
    if args.sweep and args.index_type == 'ivf':
        sweep_results = run_parameter_sweep(
            base_vectors, query_vectors, groundtruth, k=args.k
        )
        save_results(
            {'sweep_results': sweep_results},
            output_path / f'sweep_{args.dataset}.json'
        )
        return
    
    # Standard run
    faiss_search = FAISSSearch(
        index_type=args.index_type,
        metric=args.metric,
        n_list=args.n_list,
        n_probe=args.n_probe,
        pq_m=args.pq_m,
        hnsw_m=args.hnsw_m
    )
    
    faiss_search.fit(base_vectors)
    result = faiss_search.search(query_vectors, k=args.k)
    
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
        **faiss_search.get_stats(),
        'query_time': result.query_time,
        'avg_query_time_ms': result.avg_query_time_ms,
        'queries_per_second': result.queries_per_second,
    }
    
    if groundtruth is not None:
        results_dict.update(metrics)
    
    save_results(
        results_dict,
        output_path / f'faiss_{args.index_type}_{args.dataset}.json'
    )
    
    print(f"\n{'='*60}")
    print("FAISS Search Complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
