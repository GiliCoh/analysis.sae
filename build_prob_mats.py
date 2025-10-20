#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_build_prob_mats.py — Build Feature→Label probability tables from a shard

What it does
- Loads sampled vectors (X.npy) + manifest from runs/<run_id>/shards/
- Loads SAE weights (encoder.weight, latent_bias, pre_bias) from a training checkpoint
- Runs fast batched inference on GPU/CPU to compute Top-K latents (indices only)
- Accumulates co-occurrence counts C[j, ℓ] for three label spaces: static, dynamic, and both (union)
- Produces sparse probability tables P(ℓ | j) and optional top-5 example indices per (j,ℓ)

Outputs
- runs/<run_id>/probs/{static,dynamic,both}/cooc_counts.parquet|csv
- runs/<run_id>/probs/{static,dynamic,both}/P_l_given_j.parquet|csv
- runs/<run_id>/probs/{static,dynamic,both}/top_examples.parquet|csv (optional)
- runs/<run_id>/probs/meta.json

CLI example
-----------
python 02_build_prob_mats.py \
  --run_dir runs/2025-10-20__mono-run-001 \
  --ckpt_path /home/you/sparse_autoencoder/checkpoints/latest.pt \
  --K 128 \
  --batch_size 16384 \
  --device cuda \
  --dtype_compute fp16 \
  --save_top_examples 5

Notes
- Expects that 01_build_shard.py has produced shards/X.npy and shards/manifest.parquet|csv
- Checkpoint is expected to have keys: encoder.weight, pre_bias, latent_bias
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable
import time

import numpy as np
import torch
import torch.nn.functional as F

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


# -------------------------------
# I/O helpers
# -------------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_manifest(manifest_path: Path):
    if manifest_path.suffix == ".parquet":
        if pd is None:
            raise RuntimeError("pandas/pyarrow required to read Parquet manifest")
        return pd.read_parquet(manifest_path)
    if manifest_path.suffix == ".csv":
        if pd is None:
            # minimal CSV to list-of-dicts if pandas missing
            import csv
            rows = []
            with open(manifest_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    # parse list-like columns if present
                    for key in ("labels_static", "labels_dynamic"):
                        if key in row and isinstance(row[key], str) and row[key].startswith("["):
                            try:
                                row[key] = json.loads(row[key])
                            except Exception:
                                row[key] = [x.strip() for x in row[key].split(",") if x.strip()]
                    rows.append(row)
            if not rows:
                return None
            # Return a lightweight mock with .iloc/.iterrows via pandas if available
            try:
                import pandas as _pd
                return _pd.DataFrame(rows)
            except Exception:
                return rows
        else:
            return pd.read_csv(manifest_path)
    raise RuntimeError(f"Unsupported manifest extension: {manifest_path.suffix}")


def save_table(df_rows: List[Dict], out_path_parquet: Path, out_path_csv: Path):
    if not df_rows:
        # create empty marker file
        out_path_csv.write_text("feature_id,label,value,count\n", encoding="utf-8")
        return out_path_csv

    if pd is None:
        import csv
        with open(out_path_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(df_rows[0].keys()))
            writer.writeheader()
            writer.writerows(df_rows)
        return out_path_csv

    df = pd.DataFrame(df_rows)
    if _HAS_PARQUET:
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, out_path_parquet)
        return out_path_parquet
    else:
        df.to_csv(out_path_csv, index=False)
        return out_path_csv


# -------------------------------
# Label utilities
# -------------------------------

def build_label_vocab(labels_series: Iterable[List[str]]) -> Tuple[Dict[str,int], List[str]]:
    vocab: Dict[str,int] = {}
    for labels in labels_series:
        if labels is None:
            continue
        for l in labels:
            if l not in vocab:
                vocab[l] = len(vocab)
    inv = [None] * len(vocab)
    for k, i in vocab.items():
        inv[i] = k
    return vocab, inv  # type: ignore


# -------------------------------
# Core accumulation
# -------------------------------
@torch.no_grad()
def run_topk_and_counts(
    X_mmap: np.memmap,
    manifest,  # pandas DataFrame
    enc_weight: torch.Tensor,       # [J, D]
    latent_bias: torch.Tensor,      # [J]
    pre_bias: torch.Tensor,         # [D]
    K: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    which: str,  # 'static'|'dynamic'|'both'
    save_top_examples: int = 0,
):
    """Return (counts_rows, probs_rows, tops_rows) for the requested label space.
    counts_rows: [{feature_id, label, count}]
    probs_rows:  [{feature_id, label, P}]
    tops_rows:   [{feature_id, label, sample_idx}] * up to save_top_examples per (j,l)
    """
    N, D = int(X_mmap.shape[0]), int(X_mmap.shape[1])

    # Build label vocab
    if which == 'static':
        labels_list = manifest['labels_static']
    elif which == 'dynamic':
        labels_list = manifest['labels_dynamic']
    else:
        # both = union per row
        labels_list = [sorted(set((manifest['labels_static'].iloc[i] or []) + (manifest['labels_dynamic'].iloc[i] or []))) for i in range(len(manifest))]

    label_vocab, inv_labels = build_label_vocab(labels_list)

    # Sparse dicts
    counts: Dict[Tuple[int,int], int] = {}
    support: Dict[int, int] = {}
    tops: Dict[Tuple[int,int], List[int]] = {} if save_top_examples > 0 else {}

    # torch views
    W = enc_weight.to(device=device, dtype=dtype, non_blocking=True)  # [J, D]
    b = latent_bias.to(device=device, dtype=dtype, non_blocking=True) # [J]
    pre = pre_bias.to(device=device, dtype=dtype, non_blocking=True)  # [D]

    J = int(W.shape[0])

    # Iterate in batches over X
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        x = torch.from_numpy(X_mmap[start:end]).to(device=device, dtype=dtype, non_blocking=True)
        # z_pre = (x - pre_bias) @ W^T + latent_bias
        z_pre = F.linear(x - pre, W, b)
        # Top-K indices only
        topk = torch.topk(z_pre, k=min(K, J), dim=-1, largest=True, sorted=False)
        inds = topk.indices  # [B, K]

        # accumulate counts per sample
        for i in range(end - start):
            row_idx = start + i
            js = inds[i].tolist()
            row_labels = labels_list[row_idx]
            if not row_labels:
                continue
            for j in js:
                support[j] = support.get(j, 0) + 1
                for lbl in row_labels:
                    l_id = label_vocab.get(lbl)
                    if l_id is None:
                        continue
                    key = (j, l_id)
                    counts[key] = counts.get(key, 0) + 1
                    if save_top_examples > 0:
                        lst = tops.setdefault(key, [])
                        if len(lst) < save_top_examples:
                            lst.append(row_idx)

    # Build rows
    counts_rows: List[Dict] = []
    probs_rows: List[Dict] = []
    tops_rows: List[Dict] = []

    # Precompute per-feature denom
    for (j, l_id), c in counts.items():
        counts_rows.append({"feature_id": int(j), "label": inv_labels[l_id], "count": int(c)})

    # Convert support→prob
    # Collect per feature list to avoid repeated lookups
    per_feature: Dict[int, List[Tuple[int,int]]] = {}
    for (j, l_id), c in counts.items():
        per_feature.setdefault(j, []).append((l_id, c))

    for j, pairs in per_feature.items():
        denom = float(support.get(j, 0))
        if denom <= 0:
            continue
        for (l_id, c) in pairs:
            P = float(c) / denom
            probs_rows.append({"feature_id": int(j), "label": inv_labels[l_id], "P": P, "count": int(c)})

    if save_top_examples > 0 and tops:
        for (j, l_id), idxs in tops.items():
            for sidx in idxs:
                tops_rows.append({"feature_id": int(j), "label": inv_labels[l_id], "sample_idx": int(sidx)})

    return counts_rows, probs_rows, tops_rows


# -------------------------------
# Main
# -------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build Feature→Label probability tables (static/dynamic/both)")
    ap.add_argument('--run_dir', type=str, required=True, help='Run directory with shards/{X.npy, manifest.*}')
    ap.add_argument('--ckpt_path', type=str, required=True, help='Path to SAE checkpoint (contains state_dict)')
    ap.add_argument('--K', type=int, default=128, help='Top-K latents per sample')
    ap.add_argument('--batch_size', type=int, default=16384, help='Batch size for encoder passes')
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype_compute', type=str, default='fp16', choices=['fp16','fp32'])
    ap.add_argument('--save_top_examples', type=int, default=5, help='Save up to N sample indices per (feature,label)')
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    shards_dir = run_dir / 'shards'
    probs_dir = run_dir / 'probs'
    ensure_dir(probs_dir)

    # Load shard
    X_path = shards_dir / 'X.npy'
    if not X_path.exists():
        raise FileNotFoundError(f"Missing shard vectors: {X_path}")

    # manifest (parquet preferred)
    manifest_path = shards_dir / 'manifest.parquet'
    if not manifest_path.exists():
        manifest_path = shards_dir / 'manifest.csv'
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {shards_dir}/manifest.parquet|csv")

    manifest = load_manifest(manifest_path)
    if pd is None:
        raise RuntimeError("pandas is required for convenient manifest handling; please install pandas+pyarrow")

    # Normalize label columns to lists
    for col in ("labels_static", "labels_dynamic"):
        if col not in manifest.columns:
            manifest[col] = [[] for _ in range(len(manifest))]
        else:
            manifest[col] = manifest[col].apply(lambda x: x if isinstance(x, (list, tuple)) else ([] if pd.isna(x) else [str(x)]))

    # Torch dtype/device
    device = torch.device(args.device)
    dtype = torch.float16 if args.dtype_compute == 'fp16' else torch.float32

    # Load checkpoint (encoder.weight, latent_bias, pre_bias)
    ckpt = torch.load(args.ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)

    enc_w = state.get('encoder.weight', None)
    lat_b = state.get('latent_bias', None)
    pre_b = state.get('pre_bias', None)
    if enc_w is None or lat_b is None or pre_b is None:
        raise KeyError("Checkpoint missing required keys: encoder.weight, latent_bias, pre_bias")

    enc_w = enc_w.detach().contiguous()  # [J, D]
    lat_b = lat_b.detach().contiguous()  # [J]
    pre_b = pre_b.detach().contiguous()  # [D]

    # Load X with memmap
    X_mmap = np.load(X_path, mmap_mode='r')  # [N, D]

    # Pass 1: static
    for which in ("static", "dynamic", "both"):
        subdir = probs_dir / which
        ensure_dir(subdir)
        t0 = time.time()
        counts_rows, probs_rows, tops_rows = run_topk_and_counts(
            X_mmap=X_mmap,
            manifest=manifest,
            enc_weight=enc_w,
            latent_bias=lat_b,
            pre_bias=pre_b,
            K=args.K,
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
            which=which,
            save_top_examples=args.save_top_examples,
        )
        # save
        counts_pq = subdir / 'cooc_counts.parquet'
        counts_csv = subdir / 'cooc_counts.csv'
        probs_pq  = subdir / 'P_l_given_j.parquet'
        probs_csv = subdir / 'P_l_given_j.csv'
        tops_pq   = subdir / 'top_examples.parquet'
        tops_csv  = subdir / 'top_examples.csv'

        save_table(counts_rows, counts_pq, counts_csv)
        save_table(probs_rows, probs_pq, probs_csv)
        if args.save_top_examples > 0:
            save_table(tops_rows, tops_pq, tops_csv)

        dt = time.time() - t0
        (subdir / 'meta.json').write_text(json.dumps({
            'which': which,
            'K': args.K,
            'batch_size': args.batch_size,
            'device': str(device),
            'dtype_compute': args.dtype_compute,
            'duration_sec': round(dt, 2),
        }, ensure_ascii=False, indent=2), encoding='utf-8')

    # global meta
    (probs_dir / 'meta.json').write_text(json.dumps({
        'K': args.K,
        'batch_size': args.batch_size,
        'device': str(device),
        'dtype_compute': args.dtype_compute,
        'ckpt_path': str(Path(args.ckpt_path).resolve()),
        'shard_vectors': str(X_path.resolve()),
        'manifest': str(manifest_path.resolve()),
    }, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
