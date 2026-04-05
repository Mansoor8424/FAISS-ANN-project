# FAISS Approximate Nearest Neighbor Search - CSC 502 Project

## Project Structure

```
faiss-ann-project/
├── data/                          # Dataset storage
│   ├── sift1m/
│   ├── glove/
│   └── synthetic/
├── src/
│   ├── download_datasets.py       # Download all datasets
│   ├── baseline_knn.py           # Brute-force exact k-NN
│   ├── faiss_search.py           # FAISS implementations
│   ├── hnsw_search.py            # HNSW implementation
│   ├── evaluation.py             # Evaluation framework
│   ├── visualization.py          # Plot generation
│   └── utils.py                  # Helper functions
├── experiments/
│   ├── run_experiments.py        # Main experiment runner
│   └── analyze_results.py        # Results analysis
├── results/                       # Output directory
│   ├── metrics/
│   └── plots/
└── requirements.txt               # Python dependencies
```

## Dataset Links and Information

### 1. SIFT1M (Primary Benchmark Dataset)
- **Description**: 1 million 128-dimensional SIFT descriptors
- **Size**: ~500 MB
- **Download Link**: http://corpus-texmex.irisa.fr/
- **Direct Link**: ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
- **Format**: Binary .fvecs and .ivecs files
- **Usage**: Standard ANN benchmark dataset

### 2. SIFT10K (Smaller Test Set)
- **Description**: 10,000 128-dimensional SIFT descriptors
- **Size**: ~5 MB
- **Download Link**: http://corpus-texmex.irisa.fr/
- **Usage**: Quick testing and development

### 3. GloVe Word Embeddings
- **Description**: Pre-trained word vectors
- **Options**:
  - GloVe 6B (400K words, 50/100/200/300 dims): https://nlp.stanford.edu/data/glove.6B.zip
  - GloVe 840B (2.2M words, 300 dims): https://nlp.stanford.edu/data/glove.840B.300d.zip
- **Size**: 822 MB (6B), 2.03 GB (840B)
- **Format**: Text file (word + vector)

### 4. Fashion-MNIST (Alternative Dataset)
- **Description**: 70,000 28x28 grayscale images (flattened to 784 dims)
- **Source**: Built into TensorFlow/Keras
- **Usage**: Image similarity search

### 5. GIST1M (High-Dimensional Alternative)
- **Description**: 1 million 960-dimensional GIST descriptors
- **Download**: http://corpus-texmex.irisa.fr/
- **Size**: ~3.5 GB

### 6. Deep1B (Large-Scale Benchmark)
- **Description**: 1 billion deep neural network descriptors (96 dims)
- **Download**: http://sites.skoltech.ru/compvision/noimi/
- **Size**: Very large (~300GB)
- **Usage**: For advanced scaling experiments only

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Datasets
```bash
python src/download_datasets.py --datasets sift10k sift1m glove
```

### 3. Run Quick Test
```bash
python src/baseline_knn.py --dataset sift10k --k 10
python src/faiss_search.py --dataset sift10k --index-type ivf --k 10
```

### 4. Run Full Experiments
```bash
python experiments/run_experiments.py --config experiments/config.yaml
```

### 5. Generate Visualizations
```bash
python src/visualization.py --results-dir results/metrics
```

## Implementation Phases

### Phase 1: Baseline (Week 2-3)
- [x] Download and parse datasets
- [x] Implement exact brute-force k-NN
- [x] Measure baseline performance

### Phase 2: FAISS Integration (Week 3-4)
- [x] FAISS Flat index (exact)
- [x] FAISS IVF index (approximate)
- [x] FAISS IVF-PQ index (compressed)
- [x] Parameter tuning

### Phase 3: HNSW Comparison (Week 4)
- [x] HNSW implementation using hnswlib
- [x] Comparative benchmarking

### Phase 4: Experimentation (Week 4-5)
- [x] Scaling experiments (10K → 1M → 10M)
- [x] Recall vs. speed trade-off analysis
- [x] Memory usage profiling

### Phase 5: Analysis & Reporting (Week 5-6)
- [x] Generate plots and tables
- [x] Statistical analysis
- [x] Write final report

## Evaluation Metrics

1. **Recall@k**: Fraction of true nearest neighbors found
2. **Query Time**: Average time per query (milliseconds)
3. **Index Build Time**: Time to construct the index
4. **Memory Usage**: RAM consumption
5. **Throughput**: Queries per second

## Expected Results

- FAISS IVF achieves **100-300x speedup** vs brute-force
- Maintains **>95% recall@10** with proper tuning
- Memory reduction: **4-8x** with Product Quantization
- HNSW offers best recall-speed trade-off for medium datasets

## Technologies

- **Python 3.10+**
- **FAISS** (Facebook AI Similarity Search)
- **hnswlib** (HNSW implementation)
- **NumPy** (numerical operations)
- **scikit-learn** (evaluation metrics)
- **matplotlib/seaborn** (visualization)
- **pandas** (data analysis)

## References

1. Johnson et al. (2017) - "Billion-scale similarity search with GPUs"
2. Jégou et al. (2011) - "Product Quantization for Nearest Neighbor Search"
3. Malkov & Yashunin (2018) - "HNSW graphs"

## License

Academic project for CSC 502 - Big Data Systems
