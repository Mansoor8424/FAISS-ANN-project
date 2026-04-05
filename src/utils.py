#!/usr/bin/env python3
"""
Utility functions for FAISS ANN project
"""

import time
import numpy as np
import psutil
import os
from pathlib import Path
from typing import Tuple, List, Dict, Any
from dataclasses import dataclass
import json


@dataclass
class SearchResult:
    """Container for search results"""
    indices: np.ndarray  # Shape: (n_queries, k)
    distances: np.ndarray  # Shape: (n_queries, k)
    query_time: float  # Total time in seconds
    queries_per_second: float
    avg_query_time_ms: float


@dataclass
class IndexStats:
    """Container for index statistics"""
    build_time: float
    index_size_mb: float
    memory_usage_mb: float
    n_vectors: int
    vector_dim: int


def load_dataset(dataset_path: Path, max_samples: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load dataset from directory
    
    Args:
        dataset_path: Path to dataset directory
        max_samples: Maximum number of base vectors to load
    
    Returns:
        base_vectors, query_vectors, groundtruth (if available)
    """
    base_path = dataset_path / 'base_vectors.npy'
    query_path = dataset_path / 'query_vectors.npy'
    gt_path = dataset_path / 'groundtruth.npy'
    
    if not base_path.exists():
        # Try alternative names
        base_path = dataset_path / 'train_vectors.npy'
        query_path = dataset_path / 'test_vectors.npy'
    
    if not base_path.exists():
        raise FileNotFoundError(f"No base vectors found in {dataset_path}")
    
    # Load base vectors
    base_vectors = np.load(base_path)
    if max_samples is not None and max_samples < len(base_vectors):
        base_vectors = base_vectors[:max_samples]
    
    # Load query vectors
    query_vectors = np.load(query_path) if query_path.exists() else None
    
    # Load ground truth
    groundtruth = np.load(gt_path) if gt_path.exists() else None
    
    print(f"Loaded dataset from {dataset_path}")
    print(f"  Base vectors: {base_vectors.shape}")
    if query_vectors is not None:
        print(f"  Query vectors: {query_vectors.shape}")
    if groundtruth is not None:
        print(f"  Ground truth: {groundtruth.shape}")
    
    return base_vectors, query_vectors, groundtruth


def compute_recall(predictions: np.ndarray, groundtruth: np.ndarray, k: int = None) -> float:
    """
    Compute recall@k
    
    Args:
        predictions: Predicted nearest neighbors, shape (n_queries, k_pred)
        groundtruth: True nearest neighbors, shape (n_queries, k_true)
        k: Number of neighbors to consider (default: use all predictions)
    
    Returns:
        Recall@k score (fraction of true neighbors found)
    """
    if k is None:
        k = predictions.shape[1]
    
    n_queries = predictions.shape[0]
    
    # Ensure we don't exceed available predictions or ground truth
    k_pred = min(k, predictions.shape[1])
    k_true = min(k, groundtruth.shape[1])
    
    recalls = []
    for i in range(n_queries):
        pred_set = set(predictions[i, :k_pred])
        true_set = set(groundtruth[i, :k_true])
        recall = len(pred_set & true_set) / len(true_set)
        recalls.append(recall)
    
    return np.mean(recalls)


def compute_metrics(predictions: np.ndarray, 
                   groundtruth: np.ndarray,
                   query_time: float,
                   n_queries: int) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics
    
    Args:
        predictions: Predicted indices
        groundtruth: True indices
        query_time: Total query time in seconds
        n_queries: Number of queries
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Recall at different k values
    for k in [1, 10, 100]:
        if k <= predictions.shape[1]:
            metrics[f'recall@{k}'] = compute_recall(predictions, groundtruth, k)
    
    # Timing metrics
    metrics['total_query_time'] = query_time
    metrics['avg_query_time_ms'] = (query_time / n_queries) * 1000
    metrics['queries_per_second'] = n_queries / query_time if query_time > 0 else 0
    
    return metrics


def measure_memory() -> float:
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def normalize_vectors(vectors: np.ndarray, norm_type: str = 'l2') -> np.ndarray:
    """
    Normalize vectors
    
    Args:
        vectors: Input vectors
        norm_type: 'l2' or 'none'
    
    Returns:
        Normalized vectors
    """
    if norm_type == 'l2':
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        return vectors / norms
    return vectors


def cosine_similarity(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between query and database vectors
    
    Args:
        query: Query vector(s), shape (n_queries, dim) or (dim,)
        database: Database vectors, shape (n_database, dim)
    
    Returns:
        Similarity scores, shape (n_queries, n_database) or (n_database,)
    """
    if query.ndim == 1:
        query = query.reshape(1, -1)
        squeeze = True
    else:
        squeeze = False
    
    # Normalize
    query_norm = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
    db_norm = database / (np.linalg.norm(database, axis=1, keepdims=True) + 1e-8)
    
    # Compute similarity
    similarity = np.dot(query_norm, db_norm.T)
    
    return similarity.squeeze() if squeeze else similarity


def euclidean_distance(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """
    Compute Euclidean distance between query and database vectors
    
    Args:
        query: Query vector(s), shape (n_queries, dim) or (dim,)
        database: Database vectors, shape (n_database, dim)
    
    Returns:
        Distances, shape (n_queries, n_database) or (n_database,)
    """
    if query.ndim == 1:
        query = query.reshape(1, -1)
        squeeze = True
    else:
        squeeze = False
    
    # Compute squared distances efficiently
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
    query_sq = np.sum(query ** 2, axis=1, keepdims=True)
    db_sq = np.sum(database ** 2, axis=1, keepdims=True).T
    cross_term = 2 * np.dot(query, database.T)
    
    distances_sq = query_sq + db_sq - cross_term
    distances_sq = np.maximum(distances_sq, 0)  # Numerical stability
    distances = np.sqrt(distances_sq)
    
    return distances.squeeze() if squeeze else distances


def save_results(results: Dict[str, Any], output_path: Path):
    """Save results to JSON file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(item) for item in obj]
        return obj
    
    results_converted = convert(results)
    
    with open(output_path, 'w') as f:
        json.dump(results_converted, f, indent=2)
    
    print(f"Results saved to {output_path}")


def print_metrics(metrics: Dict[str, float], title: str = "Metrics"):
    """Pretty print metrics"""
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'recall' in key:
                print(f"  {key:30s}: {value:.4f} ({value*100:.2f}%)")
            elif 'time' in key and 'ms' in key:
                print(f"  {key:30s}: {value:.3f} ms")
            elif 'per_second' in key:
                print(f"  {key:30s}: {value:.2f} QPS")
            else:
                print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")
    print(f"{'='*60}\n")


class Timer:
    """Context manager for timing code blocks"""
    
    def __init__(self, name: str = "Operation", verbose: bool = True):
        self.name = name
        self.verbose = verbose
        self.elapsed = 0
    
    def __enter__(self):
        self.start = time.time()
        return self
    
    def __exit__(self, *args):
        self.end = time.time()
        self.elapsed = self.end - self.start
        if self.verbose:
            print(f"{self.name}: {self.elapsed:.3f} seconds")


def batch_process(func, data, batch_size: int = 1000, desc: str = "Processing"):
    """Process data in batches"""
    from tqdm import tqdm
    
    results = []
    n_batches = (len(data) + batch_size - 1) // batch_size
    
    for i in tqdm(range(0, len(data), batch_size), total=n_batches, desc=desc):
        batch = data[i:i+batch_size]
        result = func(batch)
        results.append(result)
    
    return np.concatenate(results, axis=0)
