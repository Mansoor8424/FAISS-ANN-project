#!/usr/bin/env python3
"""
Dataset Download Script for FAISS ANN Project
Downloads and prepares datasets for experiments

Datasets:
1. SIFT10K/SIFT1M - Standard ANN benchmark
2. GloVe - Word embeddings
3. Fashion-MNIST - Image vectors
4. Synthetic - Generated high-dimensional data
"""

import os
import sys
import argparse
import urllib.request
import tarfile
import zipfile
import gzip
import shutil
import numpy as np
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Progress bar for downloads"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file with progress bar"""
    print(f"Downloading: {url}")
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def read_fvecs(filename):
    """Read .fvecs file format (SIFT datasets)"""
    with open(filename, 'rb') as f:
        while True:
            # Read dimension
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]
            # Read vector
            vec = np.frombuffer(f.read(dim * 4), dtype=np.float32)
            yield vec


def read_ivecs(filename):
    """Read .ivecs file format (ground truth)"""
    with open(filename, 'rb') as f:
        while True:
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]
            vec = np.frombuffer(f.read(dim * 4), dtype=np.int32)
            yield vec


def fvecs_to_numpy(filename):
    """Convert .fvecs to numpy array"""
    vectors = list(read_fvecs(filename))
    return np.array(vectors)


def ivecs_to_numpy(filename):
    """Convert .ivecs to numpy array"""
    vectors = list(read_ivecs(filename))
    return np.array(vectors)


def download_sift(data_dir, variant='1m'):
    """
    Download SIFT dataset
    
    Args:
        data_dir: Base data directory
        variant: '10k' or '1m'
    """
    sift_dir = data_dir / f'sift{variant}'
    sift_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset URLs
    if variant == '10k':
        # SIFT10K is part of SIFT1M
        base_url = "ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz"
        archive_name = "siftsmall.tar.gz"
    else:  # 1m
        base_url = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
        archive_name = "sift.tar.gz"
    
    archive_path = sift_dir / archive_name
    
    # Download if not exists
    if not archive_path.exists():
        print(f"\n{'='*60}")
        print(f"Downloading SIFT{variant.upper()} dataset...")
        print(f"{'='*60}")
        try:
            download_url(base_url, archive_path)
        except Exception as e:
            print(f"Error downloading from FTP. Trying alternative method...")
            print(f"Please manually download from: http://corpus-texmex.irisa.fr/")
            print(f"Save to: {archive_path}")
            return False
    
    # Extract
    print(f"Extracting {archive_name}...")
    with tarfile.open(archive_path, 'r:gz') as tar:
        tar.extractall(sift_dir)
    
    # Convert to numpy format
    print("Converting to numpy arrays...")
    if variant == '10k':
        base_vectors = sift_dir / 'siftsmall' / 'siftsmall_base.fvecs'
        query_vectors = sift_dir / 'siftsmall' / 'siftsmall_query.fvecs'
        groundtruth = sift_dir / 'siftsmall' / 'siftsmall_groundtruth.ivecs'
    else:
        base_vectors = sift_dir / 'sift' / 'sift_base.fvecs'
        query_vectors = sift_dir / 'sift' / 'sift_query.fvecs'
        groundtruth = sift_dir / 'sift' / 'sift_groundtruth.ivecs'
    
    if base_vectors.exists():
        base_data = fvecs_to_numpy(base_vectors)
        np.save(sift_dir / 'base_vectors.npy', base_data)
        print(f"Base vectors: {base_data.shape}")
        
        query_data = fvecs_to_numpy(query_vectors)
        np.save(sift_dir / 'query_vectors.npy', query_data)
        print(f"Query vectors: {query_data.shape}")
        
        gt_data = ivecs_to_numpy(groundtruth)
        np.save(sift_dir / 'groundtruth.npy', gt_data)
        print(f"Ground truth: {gt_data.shape}")
    
    print(f"✓ SIFT{variant.upper()} dataset ready!")
    return True


def download_glove(data_dir, variant='6B'):
    """
    Download GloVe word embeddings
    
    Args:
        data_dir: Base data directory
        variant: '6B' (400K words) or '840B' (2.2M words)
    """
    glove_dir = data_dir / 'glove'
    glove_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset URLs
    if variant == '6B':
        url = "https://nlp.stanford.edu/data/glove.6B.zip"
        archive_name = "glove.6B.zip"
        dims = [50, 100, 200, 300]
    else:  # 840B
        url = "https://nlp.stanford.edu/data/glove.840B.300d.zip"
        archive_name = "glove.840B.300d.zip"
        dims = [300]
    
    archive_path = glove_dir / archive_name
    
    # Download
    if not archive_path.exists():
        print(f"\n{'='*60}")
        print(f"Downloading GloVe {variant} embeddings...")
        print(f"This may take a while (file size: ~{'822 MB' if variant == '6B' else '2.03 GB'})")
        print(f"{'='*60}")
        download_url(url, archive_path)
    
    # Extract
    print(f"Extracting {archive_name}...")
    with zipfile.ZipFile(archive_path, 'r') as zip_ref:
        zip_ref.extractall(glove_dir)
    
    # Convert to numpy (use 300d version)
    print("Converting to numpy format...")
    if variant == '6B':
        txt_file = glove_dir / 'glove.6B.300d.txt'
    else:
        txt_file = glove_dir / 'glove.840B.300d.txt'
    
    if txt_file.exists():
        vectors = []
        words = []
        print("Reading embeddings...")
        with open(txt_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(tqdm(f)):
                if i >= 100000:  # Limit to first 100K for faster experiments
                    break
                parts = line.rstrip().split(' ')
                word = parts[0]
                vector = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                words.append(word)
                vectors.append(vector)
        
        vectors_array = np.array(vectors)
        np.save(glove_dir / 'vectors.npy', vectors_array)
        print(f"GloVe vectors: {vectors_array.shape}")
        
        # Save word list
        with open(glove_dir / 'words.txt', 'w', encoding='utf-8') as f:
            f.write('\n'.join(words))
    
    print(f"✓ GloVe {variant} dataset ready!")
    return True


def download_fashion_mnist(data_dir):
    """Download Fashion-MNIST dataset"""
    fashion_dir = data_dir / 'fashion_mnist'
    fashion_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("Downloading Fashion-MNIST dataset...")
    print(f"{'='*60}")
    
    try:
        from tensorflow.keras.datasets import fashion_mnist
        
        # Load data
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        
        # Flatten images (28x28 -> 784)
        x_train_flat = x_train.reshape(x_train.shape[0], -1).astype(np.float32)
        x_test_flat = x_test.reshape(x_test.shape[0], -1).astype(np.float32)
        
        # Normalize to [0, 1]
        x_train_flat /= 255.0
        x_test_flat /= 255.0
        
        # Save
        np.save(fashion_dir / 'train_vectors.npy', x_train_flat)
        np.save(fashion_dir / 'test_vectors.npy', x_test_flat)
        np.save(fashion_dir / 'train_labels.npy', y_train)
        np.save(fashion_dir / 'test_labels.npy', y_test)
        
        print(f"Train vectors: {x_train_flat.shape}")
        print(f"Test vectors: {x_test_flat.shape}")
        print("✓ Fashion-MNIST dataset ready!")
        return True
        
    except ImportError:
        print("Error: TensorFlow not installed. Install with: pip install tensorflow")
        print("Alternative: Download manually from: https://github.com/zalandoresearch/fashion-mnist")
        return False


def generate_synthetic(data_dir, n_samples=100000, n_dims=512):
    """Generate synthetic high-dimensional data"""
    synthetic_dir = data_dir / 'synthetic'
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Generating synthetic dataset: {n_samples} samples, {n_dims} dimensions")
    print(f"{'='*60}")
    
    # Generate random vectors (normalized)
    np.random.seed(42)
    base_vectors = np.random.randn(n_samples, n_dims).astype(np.float32)
    # L2 normalize
    norms = np.linalg.norm(base_vectors, axis=1, keepdims=True)
    base_vectors = base_vectors / norms
    
    # Generate query vectors
    n_queries = 1000
    query_vectors = np.random.randn(n_queries, n_dims).astype(np.float32)
    query_vectors = query_vectors / np.linalg.norm(query_vectors, axis=1, keepdims=True)
    
    # Save
    np.save(synthetic_dir / 'base_vectors.npy', base_vectors)
    np.save(synthetic_dir / 'query_vectors.npy', query_vectors)
    
    print(f"Base vectors: {base_vectors.shape}")
    print(f"Query vectors: {query_vectors.shape}")
    print("✓ Synthetic dataset ready!")
    return True


def main():
    parser = argparse.ArgumentParser(description='Download datasets for FAISS ANN project')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Directory to store datasets')
    parser.add_argument('--datasets', nargs='+', 
                        choices=['sift10k', 'sift1m', 'glove', 'fashion', 'synthetic', 'all'],
                        default=['all'],
                        help='Datasets to download')
    parser.add_argument('--synthetic-samples', type=int, default=100000,
                        help='Number of samples for synthetic dataset')
    parser.add_argument('--synthetic-dims', type=int, default=512,
                        help='Dimensions for synthetic dataset')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = args.datasets
    if 'all' in datasets:
        datasets = ['sift10k', 'sift1m', 'glove', 'fashion', 'synthetic']
    
    print("="*60)
    print("FAISS ANN Project - Dataset Download Script")
    print("="*60)
    print(f"Data directory: {data_dir.absolute()}")
    print(f"Datasets to download: {', '.join(datasets)}")
    print("="*60)
    
    results = {}
    
    # Download each dataset
    if 'sift10k' in datasets:
        results['SIFT10K'] = download_sift(data_dir, variant='10k')
    
    if 'sift1m' in datasets:
        results['SIFT1M'] = download_sift(data_dir, variant='1m')
    
    if 'glove' in datasets:
        results['GloVe'] = download_glove(data_dir, variant='6B')
    
    if 'fashion' in datasets:
        results['Fashion-MNIST'] = download_fashion_mnist(data_dir)
    
    if 'synthetic' in datasets:
        results['Synthetic'] = generate_synthetic(
            data_dir, 
            n_samples=args.synthetic_samples,
            n_dims=args.synthetic_dims
        )
    
    # Summary
    print("\n" + "="*60)
    print("Download Summary:")
    print("="*60)
    for dataset, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{dataset:20s}: {status}")
    
    print("\n" + "="*60)
    print("Dataset Information:")
    print("="*60)
    print("\nDataset Locations:")
    print(f"  SIFT10K:        {data_dir}/sift10k/")
    print(f"  SIFT1M:         {data_dir}/sift1m/")
    print(f"  GloVe:          {data_dir}/glove/")
    print(f"  Fashion-MNIST:  {data_dir}/fashion_mnist/")
    print(f"  Synthetic:      {data_dir}/synthetic/")
    
    print("\nQuick Start:")
    print("  python src/baseline_knn.py --dataset sift10k")
    print("  python src/faiss_search.py --dataset sift10k --index-type ivf")
    print("\n" + "="*60)


if __name__ == '__main__':
    main()
