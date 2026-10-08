import os
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

def wilson_ci(correct, n, z=1.96):
    """Calculate Wilson score interval for binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

def load_results(results_dir):
    results_dir = Path(results_dir)
    fold_metrics = []
    pooled_preds = {'default': [], 'searched': []}
    
    # 1. Load per-fold JSON metrics
    for jf in results_dir.glob("r*_f*_*.json"):
        if jf.name.endswith("_searched_hp.json") or jf.name.endswith("_search_curve.json"):
            continue
        try:
            with open(jf, 'r') as f:
                d = json.load(f)
            fold_metrics.append({
                'arm': d['arm'],
                'repeat': d['repeat'],
                'fold': d['fold'],
                'accuracy': d['metrics']['accuracy'],
                'macro_f1': d['metrics']['macro_f1'],
                'macro_auc': d['metrics']['macro_auc'],
                'n_test': d['metrics']['n_test']
            })
        except Exception as e:
            print(f"Error reading {jf}: {e}")

    df_folds = pd.DataFrame(fold_metrics)
    if df_folds.empty:
        raise ValueError("No valid fold metrics found. Check the directory path.")

    # 2. Load pooled predictions from CSVs
    for pf in results_dir.glob("r*_f*_*_preds.csv"):
        parts = pf.stem.split('_') # e.g., r0_f0_default_preds -> ['r0', 'f0', 'default', 'preds']
        arm = parts[2]
        if arm in pooled_preds:
            try:
                df_pred = pd.read_csv(pf)
                pooled_preds[arm].append(df_pred)
            except Exception as e:
                print(f"Error reading {pf}: {e}")

    return df_folds, pooled_preds

def generate_report(results_dir, output_dir=None):
    if output_dir is None:
        output_dir = results_dir
    output_dir = Path(output_dir)
    
    print(f"Loading results from: {results_dir}")
    df_folds, pooled_preds = load_results(results_dir)
    
    # --- 1. Per-Fold Summary ---
    summary = df_folds.groupby('arm')[['accuracy', 'macro_f1', 'macro_auc']].agg(['mean', 'std', 'count'])
    # Flatten columns
    summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
    
    # --- 2. Pooled Summary ---
    pooled_results = []
    for arm, dfs in pooled_preds.items():
        if not dfs:
            continue
        all_preds = pd.concat(dfs, ignore_index=True)
        n = len(all_preds)
        correct = int((all_preds['true'] == all_preds['pred']).sum())
        acc = correct / n
        
        # Pooled Macro F1
        from sklearn.metrics import f1_score
        macro_f1 = f1_score(all_preds['true'], all_preds['pred'], average='macro')
        
        lo, hi = wilson_ci(correct, n)
        
        pooled_results.append({
            'arm': arm,
            'n_pooled': n,
            'pooled_acc': acc,
            'acc_ci_low': lo,
            'acc_ci_high': hi,
            'pooled_macro_f1': macro_f1
        })
    df_pooled = pd.DataFrame(pooled_results)
    
    # --- 3. Statistical Test (Paired T-test) ---
    # Align the folds to compare Default vs Searched
    pivoted = df_folds.pivot_table(index=['repeat', 'fold'], columns='arm', values='accuracy')
    if 'default' in pivoted.columns and 'searched' in pivoted.columns:
        valid_pairs = pivoted.dropna()
        t_stat, p_val = stats.ttest_rel(valid_pairs['searched'], valid_pairs['default'])
        mean_diff = valid_pairs['searched'].mean() - valid_pairs['default'].mean()
        stat_text = (
            f"A paired t-test was performed comparing the 'searched' and 'default' arms across the 25 matched folds.\n"
            f"- Mean Accuracy Difference (Searched - Default): **{mean_diff*100:+.2f}%**\n"
            f"- t-statistic: {t_stat:.4f}\n"
            f"- p-value: {p_val:.4e}\n"
            f"- Statistically Significant (p < 0.05): **{'Yes' if p_val < 0.05 else 'No'}**\n"
        )
    else:
        stat_text = "Could not perform paired t-test (missing data for one or both arms).\n"

    # --- 4. Generate Markdown Report ---
    md_lines = [
        "# Final Results: Repeated Stratified K-Fold CV",
        "",
        "## 1. Per-Fold Summary (Mean ± SD across 25 folds)",
        "",
        "| Arm | Accuracy (%) | Macro F1 | Macro AUC |",
        "|---|---|---|---|",
    ]
    
    for arm in ['default', 'searched']:
        if arm in summary.index:
            row = summary.loc[arm]
            md_lines.append(
                f"| {arm} | "
                f"{row['accuracy_mean']*100:.2f} ± {row['accuracy_std']*100:.2f} | "
                f"{row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} | "
                f"{row['macro_auc_mean']:.4f} ± {row['macro_auc_std']:.4f} |"
            )
            
    md_lines.extend([
        "",
        "## 2. Pooled Test Set Performance",
        "",
        "| Arm | Pooled N | Pooled Accuracy (%) | 95% Wilson CI | Pooled Macro F1 |",
        "|---|---|---|---|---|",
    ])
    
    for _, row in df_pooled.iterrows():
        md_lines.append(
            f"| {row['arm']} | {row['n_pooled']} | {row['pooled_acc']*100:.2f} | "
            f"{row['acc_ci_low']*100:.1f} - {row['acc_ci_high']*100:.1f} | {row['pooled_macro_f1']:.4f} |"
        )
        
    md_lines.extend([
        "",
        "## 3. Statistical Significance",
        "",
        stat_text,
        "",
        "## 4. Output Files",
        "- `final_report.md`: This report.",
        "- `final_summary.csv`: Machine-readable per-fold and pooled summary."
    ])
    
    # Save Markdown
    with open(output_dir / "final_report.md", "w") as f:
        f.write("\n".join(md_lines))
        
    # Save CSV
    df_folds.to_csv(output_dir / "all_folds_extracted.csv", index=False)
    df_pooled.to_csv(output_dir / "pooled_summary.csv", index=False)
    
    print("\n".join(md_lines))
    print(f"\n✅ Final results generated in: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate final report from K-Fold results.")
    parser.add_argument("--dir", type=str, default="kfold_results", 
                        help="Path to the kfold_results directory")
    args = parser.parse_args()
    
    generate_report(args.dir)