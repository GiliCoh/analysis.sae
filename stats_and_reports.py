#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_stats_and_reports.py — Decide monosemantic features and generate reports/figures

Inputs (produced by 02_build_prob_mats.py)
- runs/<run_id>/probs/{static,dynamic,both}/P_l_given_j.{parquet|csv}
- runs/<run_id>/probs/{static,dynamic,both}/cooc_counts.{parquet|csv}
- (optional) runs/<run_id>/probs/{static,dynamic,both}/top_examples.{parquet|csv}
- runs/<run_id>/shards/manifest.{parquet|csv}  (for enriching examples; optional)

Outputs
- runs/<run_id>/reports/{static,dynamic,both}/feature_label_table.csv
  Columns: feature_id, label_star, S_mono, delta, support, confidence, decided, reason
- runs/<run_id>/reports/{static,dynamic,both}/summary.json
  (coverage stats, thresholds, counts)
- runs/<run_id>/reports/{static,dynamic,both}/fig_smono_hist.png  (optional)
- runs/<run_id>/reports/{static,dynamic,both}/fig_heatmap_topN.png (optional)

Decision rule (default)
- label_star = argmax_l P(l|j)
- S_mono = max_l P(l|j)  (top1)
- delta   = top1 - top2  (0 when single label only)
- support(j) = sum_l counts[j,l]
- decided = (S_mono >= tau_mono) and (delta >= tau_delta) and (support >= min_support)
- confidence bucket by support: Low/Med/High using support_medium, support_high

CLI example
-----------
python 03_stats_and_reports.py \
  --run_dir runs/2025-10-20__mono-run-001 \
  --spaces static dynamic both \
  --tau_mono 0.6 --tau_delta 0.2 --min_support 50 \
  --support_medium 100 --support_high 200 \
  --figures --topN 20
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time

import numpy as np

# Optional deps
try:
    import pandas as pd  # type: ignore
except Exception:
    pd = None

try:
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore
    _HAS_PARQUET = True
except Exception:
    _HAS_PARQUET = False

# figures
try:
    import matplotlib
    matplotlib.use('Agg')  # headless
    import matplotlib.pyplot as plt  # type: ignore
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False


# -------------------------------
# I/O helpers
# -------------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def read_table(path_parquet: Path, path_csv: Path) -> Optional['pd.DataFrame']:
    if pd is None:
        return None
    if path_parquet.exists():
        return pd.read_parquet(path_parquet)
    if path_csv.exists():
        return pd.read_csv(path_csv)
    return None


def save_csv(df: 'pd.DataFrame', out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


# -------------------------------
# Core logic per space
# -------------------------------

def process_space(space_dir: Path,
                  reports_dir: Path,
                  tau_mono: float,
                  tau_delta: float,
                  min_support: int,
                  support_medium: int,
                  support_high: int,
                  topN_heatmap: int,
                  make_figures: bool,
                  manifest_df: Optional['pd.DataFrame'] = None) -> Dict:
    # Load probs & counts
    probs = read_table(space_dir / 'P_l_given_j.parquet', space_dir / 'P_l_given_j.csv')
    counts = read_table(space_dir / 'cooc_counts.parquet', space_dir / 'cooc_counts.csv')
    tops = read_table(space_dir / 'top_examples.parquet', space_dir / 'top_examples.csv')

    if pd is None:
        raise RuntimeError('pandas is required for reports; please install pandas+pyarrow')
    if probs is None or counts is None:
        raise FileNotFoundError(f"Missing probability or counts tables in {space_dir}")

    # Ensure types
    for col in ('feature_id',):
        if col in probs.columns:
            probs[col] = probs[col].astype(int)
        if col in counts.columns:
            counts[col] = counts[col].astype(int)
    if 'count' in counts.columns:
        counts['count'] = counts['count'].astype(int)

    # Compute support per feature
    support = counts.groupby('feature_id')['count'].sum().astype(int)

    # Aggregate top1/top2 per feature
    probs_sorted = probs.sort_values(['feature_id', 'P'], ascending=[True, False])
    # top1 rows
    top1 = probs_sorted.groupby('feature_id').head(1).copy()
    top1.rename(columns={'label': 'label_star', 'P': 'S_mono', 'count': 'count_star'}, inplace=True)
    # top2 rows (might not exist for all)
    top2 = probs_sorted.groupby('feature_id').head(2).copy()
    # keep only the second by dropping the first
    top2 = top2.groupby('feature_id').nth(1)
    top2 = top2[['feature_id', 'label', 'P']].rename(columns={'label': 'label_second', 'P': 'P_second'})

    # Merge
    df = top1.merge(top2, on='feature_id', how='left')
    df['P_second'] = df['P_second'].fillna(0.0)
    df['delta'] = (df['S_mono'] - df['P_second']).clip(lower=0.0)
    df['support'] = df['feature_id'].map(support).fillna(0).astype(int)

    # Decision
    df['decided'] = (df['S_mono'] >= tau_mono) & (df['delta'] >= tau_delta) & (df['support'] >= min_support)
    # Confidence buckets by support
    def bucket(s: int) -> str:
        if s >= support_high:
            return 'high'
        if s >= support_medium:
            return 'medium'
        return 'low'
    df['confidence'] = df['support'].apply(bucket)

    # Reason text (optional, short)
    def mk_reason(row) -> str:
        reasons = []
        if row['S_mono'] < tau_mono:
            reasons.append(f"S_mono<{tau_mono}")
        if row['delta'] < tau_delta:
            reasons.append(f"delta<{tau_delta}")
        if row['support'] < min_support:
            reasons.append(f"support<{min_support}")
        return 'OK' if row['decided'] else ','.join(reasons)

    df['reason'] = df.apply(mk_reason, axis=1)

    # Reorder/select columns
    out_cols = ['feature_id', 'label_star', 'S_mono', 'delta', 'support', 'confidence', 'decided', 'reason']
    out_df = df[out_cols].sort_values(['decided', 'S_mono', 'delta', 'support'], ascending=[False, False, False, False])

    # Enrich with a few top example rows (optional)
    examples_path = reports_dir / 'top_examples_annotated.csv'
    if tops is not None and manifest_df is not None and not tops.empty:
        # tops: feature_id, label, sample_idx
        tops = tops.merge(out_df[['feature_id', 'label_star']], on='feature_id', how='left')
        # keep only rows where label==label_star
        tops = tops[tops['label'] == tops['label_star']]
        # attach manifest data by sample_idx if exists
        if 'video_id' in manifest_df.columns:
            annotate_cols = ['video_id', 'frame_idx', 'h', 'w', 'labels_static', 'labels_dynamic']
            man_sel = manifest_df.reset_index().rename(columns={'index': 'sample_idx'})
            # Some manifests may not have these columns; guard
            for c in annotate_cols:
                if c not in man_sel.columns:
                    man_sel[c] = None
            tops = tops.merge(man_sel[['sample_idx'] + annotate_cols], on='sample_idx', how='left')
        save_csv(tops, examples_path)

    # Save main table
    ensure_dir(reports_dir)
    table_path = reports_dir / 'feature_label_table.csv'
    save_csv(out_df, table_path)

    # Summary
    summary = {
        'features_total': int(out_df.shape[0]),
        'features_decided': int(out_df['decided'].sum()),
        'coverage_pct': round(100.0 * float(out_df['decided'].sum()) / max(1, out_df.shape[0]), 2),
        'tau_mono': tau_mono,
        'tau_delta': tau_delta,
        'min_support': min_support,
        'support_medium': support_medium,
        'support_high': support_high,
    }
    (reports_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    # Figures
    if make_figures and _HAS_MPL and out_df.shape[0] > 0:
        # Histogram of S_mono
        plt.figure(figsize=(8, 5))
        plt.hist(out_df['S_mono'].values, bins=40)
        plt.xlabel('S_mono (max P(label|feature))')
        plt.ylabel('count')
        plt.title('Distribution of S_mono')
        plt.tight_layout()
        plt.savefig(reports_dir / 'fig_smono_hist.png', dpi=120)
        plt.close()

        # Heatmap-like topN by P (simple image)
        # Build a small matrix [topN features x top labels] by pivot of probs
        # Read full probs small subset again
        probs = read_table(space_dir / 'P_l_given_j.parquet', space_dir / 'P_l_given_j.csv')
        if probs is not None and not probs.empty:
            top_feats = out_df.head(topN_heatmap)['feature_id'].tolist()
            small = probs[probs['feature_id'].isin(top_feats)].copy()
            # Pivot (cap to 50 labels to keep small)
            labels_sorted = small['label'].drop_duplicates().tolist()[:50]
            pivot = np.zeros((len(top_feats), len(labels_sorted)), dtype=np.float32)
            feat_to_row = {f:i for i,f in enumerate(top_feats)}
            lab_to_col = {l:i for i,l in enumerate(labels_sorted)}
            for _, r in small.iterrows():
                i = feat_to_row.get(int(r['feature_id']))
                j = lab_to_col.get(r['label'])
                if i is not None and j is not None:
                    pivot[i, j] = float(r['P'])
            plt.figure(figsize=(max(6, len(labels_sorted)*0.12), 0.35*len(top_feats)+2))
            plt.imshow(pivot, aspect='auto')
            plt.colorbar(label='P(label|feature)')
            plt.yticks(range(len(top_feats)), [str(f) for f in top_feats])
            plt.xticks(range(len(labels_sorted)), labels_sorted, rotation=90)
            plt.title('Top-N features vs labels (P)')
            plt.tight_layout()
            plt.savefig(reports_dir / 'fig_heatmap_topN.png', dpi=120)
            plt.close()

    return summary


# -------------------------------
# Main
# -------------------------------

def main():
    ap = argparse.ArgumentParser(description='Decide monosemantic features and generate reports')
    ap.add_argument('--run_dir', type=str, required=True)
    ap.add_argument('--spaces', type=str, nargs='+', default=['static', 'dynamic', 'both'], choices=['static','dynamic','both'])
    ap.add_argument('--tau_mono', type=float, default=0.6)
    ap.add_argument('--tau_delta', type=float, default=0.2)
    ap.add_argument('--min_support', type=int, default=50)
    ap.add_argument('--support_medium', type=int, default=100)
    ap.add_argument('--support_high', type=int, default=200)
    ap.add_argument('--figures', action='store_true')
    ap.add_argument('--topN', type=int, default=20)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    probs_dir = run_dir / 'probs'
    reports_dir = run_dir / 'reports'
    ensure_dir(reports_dir)

    # Load manifest (for example enrichment)
    manifest_df = None
    if pd is not None:
        man_pq = run_dir / 'shards' / 'manifest.parquet'
        man_csv = run_dir / 'shards' / 'manifest.csv'
        if man_pq.exists() or man_csv.exists():
            manifest_df = read_table(man_pq, man_csv)

    global_summary: Dict[str, Dict] = {}

    for space in args.spaces:
        sdir = probs_dir / space
        rdir = reports_dir / space
        ensure_dir(rdir)
        t0 = time.time()
        summary = process_space(
            space_dir=sdir,
            reports_dir=rdir,
            tau_mono=args.tau_mono,
            tau_delta=args.tau_delta,
            min_support=args.min_support,
            support_medium=args.support_medium,
            support_high=args.support_high,
            topN_heatmap=args.topN,
            make_figures=args.figures,
            manifest_df=manifest_df,
        )
        summary['duration_sec'] = round(time.time() - t0, 2)
        global_summary[space] = summary

    # Save global summary
    (reports_dir / 'summary.json').write_text(json.dumps(global_summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
