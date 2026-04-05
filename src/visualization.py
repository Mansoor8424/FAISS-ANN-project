#!/usr/bin/env python3
"""
Visualization Script for FAISS ANN Project
Generate plots and analysis from experimental results
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict
import pandas as pd

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def load_results(results_dir: Path) -> List[Dict]:
    """Load all JSON results from directory"""
    results = []
    for json_file in results_dir.glob('*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
            results.append(data)
    return results


def plot_recall_vs_speed(results: List[Dict], output_path: Path):
    """
    Plot recall vs query speed trade-off
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Group by method
    methods = {}
    for r in results:
        method = r.get('method', 'Unknown')
        if method not in methods:
            methods[method] = {'recall': [], 'qps': [], 'labels': []}
        
        recall = r.get('recall@10', 0)
        qps = r.get('queries_per_second', 0)
        
        if recall > 0 and qps > 0:
            methods[method]['recall'].append(recall)
            methods[method]['qps'].append(qps)
            
            # Create label with parameters
            label = method
            if 'n_probe' in r:
                label += f" (probe={r['n_probe']})"
            elif 'ef_search' in r:
                label += f" (ef={r['ef_search']})"
            methods[method]['labels'].append(label)
    
    # Plot each method
    for method, data in methods.items():
        ax.scatter(data['recall'], data['qps'], label=method, s=100, alpha=0.7)
        
        # Add trend line if multiple points
        if len(data['recall']) > 1:
            z = np.polyfit(data['recall'], data['qps'], 1)
            p = np.poly1d(z)
            recall_range = np.linspace(min(data['recall']), max(data['recall']), 100)
            ax.plot(recall_range, p(recall_range), '--', alpha=0.3)
    
    ax.set_xlabel('Recall@10', fontsize=13, fontweight='bold')
    ax.set_ylabel('Queries Per Second (QPS)', fontsize=13, fontweight='bold')
    ax.set_title('Recall vs Speed Trade-off', fontsize=15, fontweight='bold')
    ax.legend(frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'recall_vs_speed.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'recall_vs_speed.png'}")
    plt.close()


def plot_scaling_analysis(results: List[Dict], output_path: Path):
    """
    Plot how performance scales with dataset size
    """
    # Group by method and dataset size
    methods = {}
    for r in results:
        method = r.get('method', 'Unknown')
        n_vectors = r.get('n_vectors', 0)
        qps = r.get('queries_per_second', 0)
        
        if method not in methods:
            methods[method] = {'sizes': [], 'qps': []}
        
        if n_vectors > 0 and qps > 0:
            methods[method]['sizes'].append(n_vectors)
            methods[method]['qps'].append(qps)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for method, data in methods.items():
        if len(data['sizes']) > 0:
            # Sort by size
            sorted_pairs = sorted(zip(data['sizes'], data['qps']))
            sizes, qps = zip(*sorted_pairs)
            
            ax.plot(sizes, qps, marker='o', linewidth=2, markersize=8, label=method)
    
    ax.set_xlabel('Number of Vectors', fontsize=13, fontweight='bold')
    ax.set_ylabel('Queries Per Second (QPS)', fontsize=13, fontweight='bold')
    ax.set_title('Query Performance vs Dataset Size', fontsize=15, fontweight='bold')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend(frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig(output_path / 'scaling_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'scaling_analysis.png'}")
    plt.close()


def plot_build_time_comparison(results: List[Dict], output_path: Path):
    """
    Compare index build times across methods
    """
    # Extract build times
    methods = []
    build_times = []
    
    for r in results:
        method = r.get('method', 'Unknown')
        build_time = r.get('build_time', 0)
        
        if build_time > 0:
            methods.append(method)
            build_times.append(build_time)
    
    if not methods:
        print("No build time data available")
        return
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Create bar plot
    bars = ax.bar(range(len(methods)), build_times, color=sns.color_palette("husl", len(methods)))
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel('Build Time (seconds)', fontsize=13, fontweight='bold')
    ax.set_title('Index Construction Time Comparison', fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}s',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path / 'build_time_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'build_time_comparison.png'}")
    plt.close()


def plot_parameter_sweep(results: List[Dict], output_path: Path, param_name: str):
    """
    Plot results from parameter sweep
    """
    # Look for sweep results
    sweep_data = None
    for r in results:
        if 'sweep_results' in r:
            sweep_data = r['sweep_results']
            break
    
    if not sweep_data:
        print("No parameter sweep data found")
        return
    
    df = pd.DataFrame(sweep_data)
    
    if param_name == 'n_probe':
        # FAISS IVF sweep
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        for n_list in df['n_list'].unique():
            data = df[df['n_list'] == n_list]
            ax1.plot(data['n_probe'], data['recall@10'], marker='o', label=f'n_list={n_list}')
            ax2.plot(data['n_probe'], data['avg_query_time_ms'], marker='o', label=f'n_list={n_list}')
        
        ax1.set_xlabel('n_probe', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Recall@10', fontsize=12, fontweight='bold')
        ax1.set_title('Recall vs n_probe', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('n_probe', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Query Time (ms)', fontsize=12, fontweight='bold')
        ax2.set_title('Query Time vs n_probe', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
    elif param_name == 'ef_search':
        # HNSW sweep
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        for M in df['M'].unique():
            data = df[df['M'] == M]
            ax1.plot(data['ef_search'], data['recall@10'], marker='o', label=f'M={M}')
            ax2.plot(data['ef_search'], data['avg_query_time_ms'], marker='o', label=f'M={M}')
        
        ax1.set_xlabel('ef_search', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Recall@10', fontsize=12, fontweight='bold')
        ax1.set_title('Recall vs ef_search', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('ef_search', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Query Time (ms)', fontsize=12, fontweight='bold')
        ax2.set_title('Query Time vs ef_search', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / f'parameter_sweep_{param_name}.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / f'parameter_sweep_{param_name}.png'}")
    plt.close()


def generate_comparison_table(results: List[Dict], output_path: Path):
    """
    Generate comparison table for all methods
    """
    table_data = []
    
    for r in results:
        row = {
            'Method': r.get('method', 'Unknown'),
            'Dataset': r.get('dataset', 'Unknown'),
            'Vectors': f"{r.get('n_vectors', 0):,}",
            'Dimensions': r.get('vector_dim', 0),
            'Build Time (s)': f"{r.get('build_time', 0):.2f}",
            'Recall@10': f"{r.get('recall@10', 0):.4f}",
            'QPS': f"{r.get('queries_per_second', 0):.2f}",
            'Avg Query (ms)': f"{r.get('avg_query_time_ms', 0):.4f}",
        }
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    
    # Save to CSV
    csv_path = output_path / 'comparison_table.csv'
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    
    # Create formatted table plot
    fig, ax = plt.subplots(figsize=(14, len(df) * 0.5 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=df.values, colLabels=df.columns,
                    cellLoc='center', loc='center',
                    colWidths=[0.15] * len(df.columns))
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#4a7ba7')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(df) + 1):
        for j in range(len(df.columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.savefig(output_path / 'comparison_table.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'comparison_table.png'}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate visualizations from results')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory containing result JSON files')
    parser.add_argument('--output-dir', type=str, default='./results/plots',
                        help='Output directory for plots')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("FAISS ANN Project - Visualization Generator")
    print("="*60)
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    print("="*60)
    
    # Load all results
    print("\nLoading results...")
    results = load_results(results_dir)
    print(f"Loaded {len(results)} result files")
    
    if not results:
        print("No results found!")
        return
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    plot_recall_vs_speed(results, output_dir)
    plot_scaling_analysis(results, output_dir)
    plot_build_time_comparison(results, output_dir)
    plot_parameter_sweep(results, output_dir, 'n_probe')
    plot_parameter_sweep(results, output_dir, 'ef_search')
    generate_comparison_table(results, output_dir)
    
    print(f"\n{'='*60}")
    print("Visualization Complete!")
    print(f"All plots saved to: {output_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
