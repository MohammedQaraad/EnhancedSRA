import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import binomtest
from statsmodels.stats.contingency_tables import mcnemar

# Set a clean visual style for plots
sns.set_theme(style="whitegrid")

def run_mcnemar_test(results_dir):
    """
    Pools all test predictions from default and searched arms,
    aligns them by image name, and runs McNemar's test.
    """
    print("="*60)
    print("1. RUNNING MCNEMAR'S TEST (Pooled Predictions)")
    print("="*60)
    
    all_pairs = []
    
    # Iterate over all 25 folds
    for repeat in range(5):
        for fold in range(5):
            def_path = results_dir / f"r{repeat}_f{fold}_default_preds.csv"
            srch_path = results_dir / f"r{repeat}_f{fold}_searched_preds.csv"
            
            if def_path.exists() and srch_path.exists():
                df_def = pd.read_csv(def_path)
                df_srch = pd.read_csv(srch_path)
                
                # Align by image name to ensure correct pairing
                df_def = df_def.set_index('name')
                df_srch = df_srch.set_index('name')
                
                # Join on index (name)
                merged = df_def[['true', 'pred']].join(
                    df_srch[['pred']], lsuffix='_def', rsuffix='_srch'
                )
                all_pairs.append(merged)
            else:
                print(f"Warning: Missing prediction files for r{repeat}_f{fold}")

    if not all_pairs:
        print("Error: No prediction files found.")
        return

    pooled = pd.concat(all_pairs)
    pooled = pooled.dropna()
    
    # Calculate contingency table for McNemar
    # n11: Both correct
    # n10: Default correct, Searched wrong
    # n01: Default wrong, Searched correct
    # n00: Both wrong
    n11 = ((pooled['pred_def'] == pooled['true']) & (pooled['pred_srch'] == pooled['true'])).sum()
    n10 = ((pooled['pred_def'] == pooled['true']) & (pooled['pred_srch'] != pooled['true'])).sum()
    n01 = ((pooled['pred_def'] != pooled['true']) & (pooled['pred_srch'] == pooled['true'])).sum()
    n00 = ((pooled['pred_def'] != pooled['true']) & (pooled['pred_srch'] != pooled['true'])).sum()
    
    # McNemar's test table: [[n11, n10], [n01, n00]]
    table = [[n11, n10], [n01, n00]]
    
    # Run exact McNemar test (using binomial distribution for discordant pairs)
    result = mcnemar(table, exact=True)
    
    print(f"Total Pooled Images: {len(pooled)}")
    print(f"Both Correct (n11): {n11}")
    print(f"Default Correct, Searched Wrong (n10): {n10}")
    print(f"Default Wrong, Searched Correct (n01): {n01}")
    print(f"Both Wrong (n00): {n00}")
    print("-" * 40)
    print(f"McNemar's Test Statistic: {result.statistic}")
    print(f"P-value (Exact): {result.pvalue:.4e}")
    print(f"Statistically Significant (p < 0.05): {'Yes' if result.pvalue < 0.05 else 'No'}")
    print("-" * 40)
    print("Interpretation: The searched arm correctly classified")
    print(f"{n01 - n10} more images than the default arm out of {len(pooled)}.")
    print("="*60 + "\n")

def plot_accuracy_boxplot(results_dir, output_dir):
    """
    Generates a boxplot comparing per-fold accuracy.
    """
    print("="*60)
    print("2. GENERATING BOXPLOT")
    print("="*60)
    
    csv_path = results_dir / "all_folds_extracted.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found. Run the extraction script first.")
        return
        
    df = pd.read_csv(csv_path)
    
    plt.figure(figsize=(8, 6))
    
    # Boxplot
    sns.boxplot(x='arm', y='accuracy', data=df, palette=['#1f77b4', '#ff7f0e'], width=0.5)
    
    # Stripplot to show individual fold points
    sns.stripplot(x='arm', y='accuracy', data=df, color='black', alpha=0.6, size=5, jitter=True)
    
    plt.title('Per-Fold Accuracy: Default vs Searched Hyperparameters', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12)
    plt.xlabel('Configuration Arm', fontsize=12)
    
    # Format y-axis as percentages
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    save_path = output_dir / "accuracy_boxplot.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"Boxplot saved to: {save_path}")
    print("="*60 + "\n")

def analyze_hyperparameters(results_dir, output_dir):
    """
    Extracts the searched hyperparameters from all JSON files and summarizes them.
    """
    print("="*60)
    print("3. ANALYZING SEARCHED HYPERPARAMETERS")
    print("="*60)
    
    hp_data = []
    for hp_file in results_dir.glob("r*_f*_searched_hp.json"):
        try:
            with open(hp_file, 'r') as f:
                data = json.load(f)
            hp = data['hp']
            hp_data.append(hp)
        except Exception as e:
            print(f"Error reading {hp_file}: {e}")
            
    if not hp_data:
        print("No searched HP files found.")
        return
        
    df_hp = pd.DataFrame(hp_data)
    
    # Drop metadata columns that aren't hyperparameters
    cols_to_drop = ['best_validation_accuracy', 'search_wall_minutes', 'warm_started_with_default']
    df_hp = df_hp.drop(columns=[c for c in cols_to_drop if c in df_hp.columns])
    
    # Calculate summary statistics
    summary = df_hp.describe().T
    summary['range'] = summary['max'] - summary['min']
    summary = summary[['mean', 'std', 'min', 'max', 'range']]
    
    print("\nSearched Hyperparameter Summary (Across 25 folds):")
    print(summary.round(4).to_string())
    
    # Save to CSV
    summary_path = output_dir / "searched_hyperparameters_summary.csv"
    summary.to_csv(summary_path)
    print(f"\nHyperparameter summary saved to: {summary_path}")
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Analyze K-Fold CV Results")
    parser.add_argument("--dir", type=str, default="kfold_results", 
                        help="Path to the kfold_results directory")
    args = parser.parse_args()
    
    results_dir = Path(args.dir)
    if not results_dir.exists():
        print(f"Error: Directory {results_dir} does not exist.")
        return
        
    output_dir = results_dir
    
    # Run all analyses
    run_mcnemar_test(results_dir)
    plot_accuracy_boxplot(results_dir, output_dir)
    analyze_hyperparameters(results_dir, output_dir)

if __name__ == "__main__":
    main()