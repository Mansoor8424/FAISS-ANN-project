#!/usr/bin/env python3
"""
Comprehensive Experiment Runner for FAISS ANN Project
Runs all experiments and generates comparison results
"""

import subprocess
import json
import time
from pathlib import Path
from typing import List, Dict
import argparse


class ExperimentRunner:
    """Orchestrates all experiments"""
    
    def __init__(self, data_dir: str = './data', output_dir: str = './results'):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / 'baseline').mkdir(exist_ok=True)
        (self.output_dir / 'faiss').mkdir(exist_ok=True)
        (self.output_dir / 'hnsw').mkdir(exist_ok=True)
        (self.output_dir / 'plots').mkdir(exist_ok=True)
    
    def run_command(self, cmd: List[str]) -> bool:
        """Run a command and return success status"""
        print(f"\nRunning: {' '.join(cmd)}")
        print("-" * 60)
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            print("-" * 60)
            print("✓ Success\n")
            return True
        except subprocess.CalledProcessError as e:
            print("-" * 60)
            print(f"✗ Failed with error: {e}\n")
            return False
    
    def run_baseline_experiments(self, datasets: List[str], k: int = 10):
        """Run baseline brute-force experiments"""
        print("\n" + "="*60)
        print("PHASE 1: Baseline Brute-Force Experiments")
        print("="*60)
        
        for dataset in datasets:
            for metric in ['euclidean', 'cosine']:
                cmd = [
                    'python', 'baseline_knn.py',
                    '--dataset', dataset,
                    '--data-dir', str(self.data_dir),
                    '--metric', metric,
                    '--k', str(k),
                    '--output', str(self.output_dir / 'baseline')
                ]
                self.run_command(cmd)
    
    def run_faiss_experiments(self, datasets: List[str], k: int = 10):
        """Run FAISS experiments with different index types"""
        print("\n" + "="*60)
        print("PHASE 2: FAISS ANN Experiments")
        print("="*60)
        
        # Index types to test
        index_configs = [
            {'type': 'flat', 'params': {}},
            {'type': 'ivf', 'params': {'n_list': 100, 'n_probe': 10}},
            {'type': 'ivf', 'params': {'n_list': 200, 'n_probe': 20}},
            {'type': 'ivf_pq', 'params': {'n_list': 100, 'n_probe': 10, 'pq_m': 8}},
            {'type': 'hnsw', 'params': {'hnsw_m': 32}},
        ]
        
        for dataset in datasets:
            for config in index_configs:
                cmd = [
                    'python', 'faiss_search.py',
                    '--dataset', dataset,
                    '--data-dir', str(self.data_dir),
                    '--index-type', config['type'],
                    '--k', str(k),
                    '--output', str(self.output_dir / 'faiss')
                ]
                
                # Add type-specific parameters
                for param, value in config['params'].items():
                    cmd.extend([f'--{param.replace("_", "-")}', str(value)])
                
                self.run_command(cmd)
    
    def run_hnsw_experiments(self, datasets: List[str], k: int = 10):
        """Run HNSW experiments"""
        print("\n" + "="*60)
        print("PHASE 3: HNSW ANN Experiments")
        print("="*60)
        
        # HNSW configurations
        hnsw_configs = [
            {'M': 16, 'ef_search': 50},
            {'M': 32, 'ef_search': 100},
            {'M': 48, 'ef_search': 150},
        ]
        
        for dataset in datasets:
            for config in hnsw_configs:
                cmd = [
                    'python', 'hnsw_search.py',
                    '--dataset', dataset,
                    '--data-dir', str(self.data_dir),
                    '--M', str(config['M']),
                    '--ef-search', str(config['ef_search']),
                    '--k', str(k),
                    '--output', str(self.output_dir / 'hnsw')
                ]
                self.run_command(cmd)
    
    def run_parameter_sweeps(self, dataset: str = 'sift10k'):
        """Run parameter sweep experiments"""
        print("\n" + "="*60)
        print("PHASE 4: Parameter Sweep Experiments")
        print("="*60)
        
        # FAISS IVF sweep
        print("\nRunning FAISS IVF parameter sweep...")
        cmd = [
            'python', 'faiss_search.py',
            '--dataset', dataset,
            '--data-dir', str(self.data_dir),
            '--index-type', 'ivf',
            '--sweep',
            '--output', str(self.output_dir / 'faiss')
        ]
        self.run_command(cmd)
        
        # HNSW sweep
        print("\nRunning HNSW parameter sweep...")
        cmd = [
            'python', 'hnsw_search.py',
            '--dataset', dataset,
            '--data-dir', str(self.data_dir),
            '--sweep',
            '--output', str(self.output_dir / 'hnsw')
        ]
        self.run_command(cmd)
    
    def run_scaling_experiments(self, dataset: str = 'synthetic'):
        """Run scaling experiments with different dataset sizes"""
        print("\n" + "="*60)
        print("PHASE 5: Scaling Experiments")
        print("="*60)
        
        # Different dataset sizes
        sizes = [10000, 50000, 100000, 500000, 1000000]
        
        for size in sizes:
            print(f"\n--- Testing with {size:,} vectors ---")
            
            # Generate synthetic data if needed
            if dataset == 'synthetic':
                cmd = [
                    'python', 'download_datasets.py',
                    '--datasets', 'synthetic',
                    '--synthetic-samples', str(size),
                    '--data-dir', str(self.data_dir)
                ]
                self.run_command(cmd)
            
            # Test with FAISS IVF
            cmd = [
                'python', 'faiss_search.py',
                '--dataset', dataset,
                '--data-dir', str(self.data_dir),
                '--index-type', 'ivf',
                '--max-vectors', str(size),
                '--output', str(self.output_dir / 'faiss')
            ]
            self.run_command(cmd)
    
    def generate_visualizations(self):
        """Generate all visualizations"""
        print("\n" + "="*60)
        print("PHASE 6: Generating Visualizations")
        print("="*60)
        
        # Combine all results
        all_results_dir = self.output_dir / 'all_results'
        all_results_dir.mkdir(exist_ok=True)
        
        # Copy all JSON files to one directory
        for subdir in ['baseline', 'faiss', 'hnsw']:
            for json_file in (self.output_dir / subdir).glob('*.json'):
                import shutil
                shutil.copy(json_file, all_results_dir / f"{subdir}_{json_file.name}")
        
        # Generate visualizations
        cmd = [
            'python', 'visualization.py',
            '--results-dir', str(all_results_dir),
            '--output-dir', str(self.output_dir / 'plots')
        ]
        self.run_command(cmd)
    
    def run_all(self, datasets: List[str], quick: bool = False):
        """Run all experiments"""
        print("\n" + "="*60)
        print("FAISS ANN Project - Comprehensive Experiment Runner")
        print("="*60)
        print(f"Datasets: {', '.join(datasets)}")
        print(f"Mode: {'Quick Test' if quick else 'Full Experiments'}")
        print("="*60)
        
        start_time = time.time()
        
        if quick:
            # Quick test mode - run minimal experiments
            print("\nRunning quick test...")
            self.run_baseline_experiments([datasets[0]], k=10)
            self.run_faiss_experiments([datasets[0]], k=10)
            self.run_hnsw_experiments([datasets[0]], k=10)
        else:
            # Full experiment suite
            self.run_baseline_experiments(datasets)
            self.run_faiss_experiments(datasets)
            self.run_hnsw_experiments(datasets)
            self.run_parameter_sweeps(datasets[0])
            
            # Only run scaling if synthetic dataset is available
            if 'synthetic' in datasets:
                self.run_scaling_experiments('synthetic')
        
        # Generate visualizations
        self.generate_visualizations()
        
        total_time = time.time() - start_time
        
        print("\n" + "="*60)
        print("ALL EXPERIMENTS COMPLETE!")
        print("="*60)
        print(f"Total time: {total_time/60:.2f} minutes")
        print(f"Results directory: {self.output_dir}")
        print(f"Plots directory: {self.output_dir / 'plots'}")
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Run comprehensive FAISS ANN experiments')
    parser.add_argument('--datasets', nargs='+',
                        default=['sift10k'],
                        help='Datasets to use')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Data directory')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick test mode')
    parser.add_argument('--phase', type=str,
                        choices=['baseline', 'faiss', 'hnsw', 'sweep', 'scaling', 'viz', 'all'],
                        default='all',
                        help='Which phase to run')
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(data_dir=args.data_dir, output_dir=args.output_dir)
    
    if args.phase == 'all':
        runner.run_all(args.datasets, quick=args.quick)
    elif args.phase == 'baseline':
        runner.run_baseline_experiments(args.datasets)
    elif args.phase == 'faiss':
        runner.run_faiss_experiments(args.datasets)
    elif args.phase == 'hnsw':
        runner.run_hnsw_experiments(args.datasets)
    elif args.phase == 'sweep':
        runner.run_parameter_sweeps(args.datasets[0])
    elif args.phase == 'scaling':
        runner.run_scaling_experiments()
    elif args.phase == 'viz':
        runner.generate_visualizations()


if __name__ == '__main__':
    main()
