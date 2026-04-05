# FAISS ANN Project - Quick Start Guide

This guide will help you get started with the FAISS Approximate Nearest Neighbor Search project.

## 📦 Installation

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Important**: Choose the right FAISS version:
- For CPU-only systems: `pip install faiss-cpu`
- For GPU systems: `pip install faiss-gpu` (requires CUDA)

### Step 2: Verify Installation

```bash
python -c "import faiss; import hnswlib; import numpy; print('All dependencies installed!')"
```

## 📥 Download Datasets

### Option 1: Quick Start with SIFT10K (Recommended for Testing)

```bash
python download_datasets.py --datasets sift10k
```

This downloads ~5 MB of data and is perfect for initial testing.

### Option 2: Download All Datasets

```bash
python download_datasets.py --datasets all
```

This will download:
- SIFT10K (~5 MB)
- SIFT1M (~500 MB) 
- GloVe embeddings (~822 MB)
- Fashion-MNIST (auto-downloaded)
- Synthetic data (generated)

### Option 3: Selective Download

```bash
# Download specific datasets
python download_datasets.py --datasets sift10k glove synthetic
```

## 🚀 Running Experiments

### Quick Test (5-10 minutes)

Test all methods on a small dataset:

```bash
# 1. Baseline brute-force
python baseline_knn.py --dataset sift10k --k 10

# 2. FAISS IVF
python faiss_search.py --dataset sift10k --index-type ivf --k 10

# 3. HNSW
python hnsw_search.py --dataset sift10k --k 10
```

### Comprehensive Experiments

Run all experiments automatically:

```bash
# Quick mode (uses sift10k only)
python run_experiments.py --datasets sift10k --quick

# Full mode (all datasets, all methods)
python run_experiments.py --datasets sift10k sift1m glove synthetic
```

### Individual Experiments

#### 1. Baseline Exact Search

```bash
python baseline_knn.py \
  --dataset sift10k \
  --metric euclidean \
  --k 10 \
  --output ./results/baseline
```

#### 2. FAISS IVF (Inverted File)

```bash
python faiss_search.py \
  --dataset sift10k \
  --index-type ivf \
  --n-list 100 \
  --n-probe 10 \
  --k 10 \
  --output ./results/faiss
```

#### 3. FAISS IVF-PQ (Product Quantization)

```bash
python faiss_search.py \
  --dataset sift10k \
  --index-type ivf_pq \
  --n-list 100 \
  --n-probe 10 \
  --pq-m 8 \
  --k 10 \
  --output ./results/faiss
```

#### 4. FAISS HNSW

```bash
python faiss_search.py \
  --dataset sift10k \
  --index-type hnsw \
  --hnsw-m 32 \
  --k 10 \
  --output ./results/faiss
```

#### 5. HNSW (hnswlib)

```bash
python hnsw_search.py \
  --dataset sift10k \
  --M 16 \
  --ef-construction 200 \
  --ef-search 50 \
  --k 10 \
  --output ./results/hnsw
```

### Parameter Sweep Experiments

Find optimal parameters:

```bash
# FAISS IVF sweep
python faiss_search.py \
  --dataset sift10k \
  --index-type ivf \
  --sweep \
  --output ./results/faiss

# HNSW sweep  
python hnsw_search.py \
  --dataset sift10k \
  --sweep \
  --output ./results/hnsw
```

### Scaling Experiments

Test performance at different scales:

```bash
python run_experiments.py \
  --datasets synthetic \
  --phase scaling \
  --output-dir ./results
```

## 📊 Generating Visualizations

After running experiments, generate plots:

```bash
# Combine all results and create visualizations
python visualization.py \
  --results-dir ./results/all_results \
  --output-dir ./results/plots
```

Or run visualization as part of full experiment:

```bash
python run_experiments.py --datasets sift10k --phase viz
```

## 📈 Understanding Results

### Output Files

Each experiment creates a JSON file with results:

```json
{
  "method": "FAISS-IVF",
  "dataset": "sift10k",
  "recall@10": 0.9542,
  "queries_per_second": 1234.56,
  "avg_query_time_ms": 0.81,
  "build_time": 2.34
}
```

### Key Metrics

- **Recall@k**: Fraction of true neighbors found (higher = better)
- **QPS**: Queries per second (higher = faster)
- **Avg Query Time**: Milliseconds per query (lower = faster)
- **Build Time**: Index construction time (lower = faster)

### Generated Plots

1. **recall_vs_speed.png**: Trade-off between accuracy and speed
2. **scaling_analysis.png**: Performance vs dataset size
3. **build_time_comparison.png**: Index construction times
4. **parameter_sweep_*.png**: Parameter tuning results
5. **comparison_table.png**: Summary table

## 🎓 Project Workflow

### For Your CSC 502 Project:

1. **Week 1-2: Setup and Understanding**
   ```bash
   # Download data
   python download_datasets.py --datasets sift10k sift1m
   
   # Test baseline
   python baseline_knn.py --dataset sift10k
   ```

2. **Week 2-3: Baseline Implementation**
   ```bash
   # Run baseline on all datasets
   python run_experiments.py --datasets sift10k sift1m --phase baseline
   ```

3. **Week 3-4: FAISS Integration**
   ```bash
   # Test all FAISS index types
   python run_experiments.py --datasets sift10k sift1m --phase faiss
   
   # Parameter sweep
   python run_experiments.py --datasets sift10k --phase sweep
   ```

4. **Week 4-5: Experimentation**
   ```bash
   # Full experiment suite
   python run_experiments.py --datasets sift10k sift1m glove synthetic
   
   # Generate plots
   python run_experiments.py --phase viz
   ```

5. **Week 5-6: Analysis and Report**
   - Review results in `./results/`
   - Use plots in `./results/plots/`
   - Write final report

## 🔧 Troubleshooting

### FAISS Import Error
```bash
pip install faiss-cpu --upgrade
# OR for GPU:
pip install faiss-gpu --upgrade
```

### Memory Issues
```bash
# Limit dataset size
python baseline_knn.py --dataset sift1m --max-vectors 100000
```

### Slow Downloads
```bash
# Download smallest dataset first
python download_datasets.py --datasets sift10k

# Skip large datasets
python download_datasets.py --datasets sift10k fashion synthetic
```

## 💡 Tips

1. **Start small**: Use `sift10k` for development and testing
2. **Use quick mode**: `--quick` flag runs minimal experiments
3. **Run phases separately**: Use `--phase` to run specific parts
4. **Check results**: Look at JSON files before generating plots
5. **Save intermediate results**: Results are saved after each experiment

## 📚 Dataset Information

| Dataset | Vectors | Dimensions | Size | Use Case |
|---------|---------|------------|------|----------|
| SIFT10K | 10,000 | 128 | 5 MB | Quick testing |
| SIFT1M | 1,000,000 | 128 | 500 MB | Main benchmark |
| GloVe | 100,000 | 300 | 120 MB | Text embeddings |
| Fashion-MNIST | 70,000 | 784 | <50 MB | Image vectors |
| Synthetic | Configurable | Configurable | <100 MB | Scaling tests |

## 🎯 Expected Results

With proper tuning, you should see:

- **FAISS IVF**: 100-300x faster than brute-force, >95% recall@10
- **FAISS IVF-PQ**: 4-8x memory reduction, 90-95% recall@10
- **HNSW**: Best recall-speed trade-off, >98% recall@10

## 📞 Getting Help

If you encounter issues:

1. Check the error message
2. Verify all dependencies are installed
3. Try with `sift10k` first
4. Use `--help` flag on any script for options

```bash
python baseline_knn.py --help
python faiss_search.py --help
python hnsw_search.py --help
```

Good luck with your CSC 502 project! 🚀
