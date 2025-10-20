#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_build_shard.py — Efficient sampler + shard builder for LTX video tokens

Design goals
- Simple: one script to scan videos, sample ~N tokens per video (t=last), and build a shard
- Fast: streamy I/O, minimal allocations, and optional FP16 output
- Robust: handles basic format variations and logs what it skips

Assumptions (per user spec)
- Data layout: <data_root>/<video_id>/{tokens.pt, metadata.json, prompt.txt}
- tokens.pt contains a 5D tensor shaped [T, F, H, W, D] (e.g., [7, 11, 22, 38, 4096])
  * We select the "last" diffusion step at t=6 by default (configurable)
- We sample exactly `samples_per_video` (default 20) unique (frame, h, w) per video
  * Frames sampled uniformly
  * (h, w) sampled with gaussian bias toward center (no duplicates per (frame, h, w))
- We save:
  * X.npy : stacked vectors [N_total, D] (FP16 by default)
  * manifest.parquet (or manifest.csv fallback) with metadata per row
  * selection_stats.json + logs.txt

CLI example
-----------
python 01_build_shard.py \
  --data_root /cs/azencot_fsas/LTX-dataset-13b \
  --run_dir runs/2025-10-20__mono-run-001 \
  --samples_per_video 20 \
  --t_last 6 \
  --dtype_tokens fp16

"""

from __future__ import annotations
import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch

# Optional deps
try:
    import pandas as pd
except Exception:
    pd = None

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _HAS_PARQUET = True
except Exception:
    _HAS_PARQUET = False


# -------------------------------
# Helpers
# -------------------------------

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, fh=None):
    line = f"[{now()}] {msg}"
    print(line)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_metadata_json(meta_path: Path) -> Optional[Dict]:
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def load_tokens_pt(tokens_path: Path) -> torch.Tensor:
    """Load tokens.pt and return a torch.Tensor of shape [T, F, H, W, D].
    We support a few common variants and raise an error if incompatible.
    """
    obj = torch.load(tokens_path, map_location='cpu')

    # Direct tensor
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 5:
            return obj
        raise ValueError(f"Unsupported tensor shape in {tokens_path}: {tuple(obj.shape)} (expected 5D [T,F,H,W,D])")

    # Dict-like
    if isinstance(obj, dict):
        # Try common keys
        for k in ("tokens", "x", "data", "z"):
            v = obj.get(k, None)
            if isinstance(v, torch.Tensor) and v.ndim == 5:
                return v
        # Could also be a flat [N, D] with separate indices, but per user spec we assume 5D
        raise ValueError(f"Dict in {tokens_path} lacks a 5D tensor under keys tokens/x/data/z")

    raise ValueError(f"Unsupported tokens.pt object type in {tokens_path}: {type(obj)}")


def gaussian_center_indices(H: int, W: int, n: int, rng: random.Random, sigma_frac: float = 0.15) -> List[Tuple[int, int]]:
    """Sample (h, w) with a stronger gaussian bias toward the center.
    sigma per axis = max(1.0, sigma_frac * size). Smaller sigma_frac => stronger center bias.
    Ensures uniqueness; falls back to uniform if needed.
    """
    mu_h, mu_w = (H - 1) / 2.0, (W - 1) / 2.0
    sig_h = max(1.0, float(sigma_frac) * H)
    sig_w = max(1.0, float(sigma_frac) * W)

    seen = set()
    out: List[Tuple[int, int]] = []
    attempts = 0
    max_attempts = n * 40  # allow more tries for stronger bias
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        h = int(round(rng.gauss(mu_h, sig_h)))
        w = int(round(rng.gauss(mu_w, sig_w)))
        h = max(0, min(H - 1, h))
        w = max(0, min(W - 1, w))
        if (h, w) not in seen:
            seen.add((h, w))
            out.append((h, w))
    # If we failed to get n uniques (tiny HxW), fill uniformly
    while len(out) < n:
        h = rng.randrange(H)
        w = rng.randrange(W)
        if (h, w) not in seen:
            seen.add((h, w))
            out.append((h, w))
    return out


def uniform_frames(F: int, n: int, rng: random.Random) -> List[int]:
    """Pick n frames approximately uniformly from [0..F-1]."""
    if n <= F:
        # Stratified: sample without replacement and sort
        frames = list(range(F))
        rng.shuffle(frames)
        return sorted(frames[:n])
    # Need repeats: tile then trim
    reps = math.ceil(n / F)
    frames = (list(range(F)) * reps)[:n]
    return frames


def infer_run_dir(run_dir: Optional[str]) -> Path:
    if run_dir:
        return Path(run_dir)
    stamp = datetime.now().strftime("%Y-%m-%d__%H%M%S")
    return Path("runs") / f"{stamp}__build-shard"


def save_manifest(df_rows: List[Dict], out_dir: Path, log_fh) -> Path:
    out_path_parquet = out_dir / "manifest.parquet"
    out_path_csv = out_dir / "manifest.csv"

    if pd is None:
        # Fallback to CSV when pandas is unavailable
        import csv
        with open(out_path_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(df_rows[0].keys()))
            writer.writeheader()
            writer.writerows(df_rows)
        log(f"[manifest] Wrote CSV: {out_path_csv}", log_fh)
        return out_path_csv

    df = pd.DataFrame(df_rows)

    if _HAS_PARQUET:
        # Convert list columns to pyarrow lists (if present)
        try:
            table = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table, out_path_parquet)
            log(f"[manifest] Wrote Parquet: {out_path_parquet}", log_fh)
            return out_path_parquet
        except Exception as e:
            log(f"[manifest] Parquet failed ({e}); falling back to CSV", log_fh)

    out_path_csv = out_dir / "manifest.csv"
    df.to_csv(out_path_csv, index=False)
    log(f"[manifest] Wrote CSV: {out_path_csv}", log_fh)
    return out_path_csv


# -------------------------------
# Main pipeline
# -------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build shard by sampling tokens from each video (t=last)")
    ap.add_argument('--data_root', type=str, required=True, help='Root folder containing <video_id>/tokens.pt & metadata.json')
    ap.add_argument('--run_dir', type=str, default=None, help='Output run dir (default runs/<timestamp>__build-shard)')
    ap.add_argument('--samples_per_video', type=int, default=20, help='How many samples to take per video (exact)')
    ap.add_argument('--t_last', type=int, default=6, help='Index of last diffusion step (default 6)')
    ap.add_argument('--dtype_tokens', type=str, default='fp16', choices=['fp16', 'fp32'], help='dtype for saved X.npy when saving vectors')
    ap.add_argument('--sigma_frac', type=float, default=0.15, help='Gaussian center bias: sigma as fraction of size (smaller => stronger center bias). Default 0.15')
    ap.add_argument('--save_tokens_array', action='store_true', help='If set, save the sampled vectors to X.npy as well')
    ap.add_argument('--videos_limit', type=int, default=None, help='Optional limit on number of videos to process')
    ap.add_argument('--require_metadata', action='store_true', default=True, help='Skip videos without metadata.json')
    ap.add_argument('--seed', type=int, default=0)

    args = ap.parse_args()

    rng = random.Random(args.seed)

    data_root = Path(args.data_root)
    run_dir = infer_run_dir(args.run_dir)
    shards_dir = run_dir / 'shards'
    ensure_dir(shards_dir)

    log_path = shards_dir / 'logs.txt'
    stats_path = shards_dir / 'selection_stats.json'
    X_path = shards_dir / 'X.npy'

    with open(log_path, 'w', encoding='utf-8') as log_fh:
        log("=== 01_build_shard.py starting ===", log_fh)
        log(f"data_root={data_root}", log_fh)
        log(f"run_dir={run_dir}", log_fh)
        log(f"samples_per_video={args.samples_per_video}", log_fh)
        log(f"t_last={args.t_last}", log_fh)
        log(f"save_tokens_array={args.save_tokens_array} dtype={args.dtype_tokens}", log_fh)
        log(f"sigma_frac={args.sigma_frac}", log_fh)

        if not data_root.exists():
            log(f"[FATAL] data_root does not exist: {data_root}", log_fh)
            sys.exit(1)

        # Discover videos (subdirectories with tokens.pt)
        video_dirs = [p for p in sorted(data_root.iterdir()) if p.is_dir()]
        if args.videos_limit is not None:
            video_dirs = video_dirs[: args.videos_limit]
        log(f"[scan] Found {len(video_dirs)} video folders", log_fh)

        rows: List[Dict] = []
        total_saved = 0
        total_skipped = 0
        total_videos_used = 0
        total_videos_skipped = 0
        start_time = time.time()

        # Pre-size memmap only if we know N_total; we don't. So we accumulate per video and append
        # We'll first collect all per-video vectors in a list if --save_tokens_array and then concatenate once to npy
        # To control memory, we dump per video to a tmp list and extend a Python list of numpy arrays, then stack once.
        X_chunks: List[np.ndarray] = [] if args.save_tokens_array else None

        for vid_dir in video_dirs:
            tokens_path = vid_dir / 'tokens.pt'
            meta_path = vid_dir / 'metadata.json'

            if not tokens_path.exists():
                total_videos_skipped += 1
                log(f"[skip][no tokens] {vid_dir}", log_fh)
                continue

            meta = load_metadata_json(meta_path) if meta_path.exists() else None
            if meta is None:
                if args.require_metadata:
                    total_videos_skipped += 1
                    log(f"[skip][no metadata] {vid_dir}", log_fh)
                    continue
                labels_static = []
                labels_dynamic = []
                video_id = vid_dir.name
            else:
                labels_static = meta.get('labels_static', []) or []
                labels_dynamic = meta.get('labels_dynamic', []) or []
                video_id = str(meta.get('id', vid_dir.name))

            try:
                t0 = time.time()
                tokens = load_tokens_pt(tokens_path)  # [T,F,H,W,D]
                T, F, H, W, D = tokens.shape
                # Validate t_last
                if not (0 <= args.t_last < T):
                    log(f"[warn] t_last={args.t_last} out of range [0,{T-1}] in {vid_dir}; using last index {T-1}", log_fh)
                    t_sel = T - 1
                else:
                    t_sel = args.t_last

                # Sample frames and (h,w)
                n = args.samples_per_video
                frames = uniform_frames(F, n, rng)
                hw_pairs = gaussian_center_indices(H, W, n, rng, sigma_frac=args.sigma_frac)

                # Enforce unique (frame,h,w)
                seen = set()
                triplets: List[Tuple[int,int,int]] = []
                for f_idx, (h, w) in zip(frames, hw_pairs):
                    if (f_idx, h, w) in seen:
                        # Resolve collision uniformly
                        # Try a few random attempts to find a free (h,w) on same frame
                        found = False
                        for _ in range(20):
                            h2 = rng.randrange(H)
                            w2 = rng.randrange(W)
                            if (f_idx, h2, w2) not in seen:
                                h, w = h2, w2
                                found = True
                                break
                        if not found:
                            # As a fallback, rotate to another frame
                            for f2 in range(F):
                                if (f2, h, w) not in seen:
                                    f_idx = f2
                                    found = True
                                    break
                        if not found:
                            # give up uniqueness; still add to keep sample count consistent
                            pass
                    seen.add((f_idx, h, w))
                    triplets.append((f_idx, h, w))

                # Extract vectors
                if args.save_tokens_array:
                    # Stack vectors for this video as np array [n, D]
                    with torch.no_grad():
                        vecs = tokens[t_sel, [f for f,_,_ in triplets], [h for _,h,_ in triplets], [w for _,_,w in triplets], :]
                        # Convert dtype and move to CPU numpy
                        if args.dtype_tokens == 'fp16':
                            vecs = vecs.to(torch.float16)
                        else:
                            vecs = vecs.to(torch.float32)
                        X_chunks.append(vecs.cpu().numpy(copy=False))

                # Append manifest rows
                for i, (f_idx, h, w) in enumerate(triplets):
                    rows.append({
                        'video_id': video_id,
                        'token_path': str(tokens_path.resolve()),
                        't': int(t_sel),
                        'frame_idx': int(f_idx),
                        'h': int(h),
                        'w': int(w),
                        'labels_static': labels_static,
                        'labels_dynamic': labels_dynamic,
                    })

                total_videos_used += 1
                total_saved += len(triplets)
                log(f"[ok] {vid_dir.name}: took {len(triplets)} samples | shape[T,F,H,W,D]={T,F,H,W,D} | {time.time()-t0:.2f}s", log_fh)

            except Exception as e:
                total_videos_skipped += 1
                total_skipped += 1
                log(f"[skip][error] {vid_dir} :: {e}", log_fh)
                continue

        # Save X.npy
        if args.save_tokens_array:
            if len(X_chunks) == 0:
                log("[warn] save_tokens_array=True but no vectors extracted.", log_fh)
            else:
                # Concatenate lazily; allow different chunk sizes
                dtype = np.float16 if args.dtype_tokens == 'fp16' else np.float32
                X = np.concatenate(X_chunks, axis=0).astype(dtype, copy=False)
                np.save(X_path, X)
                log(f"[X.npy] Wrote {X.shape} to {X_path}", log_fh)

        # Save manifest
        if len(rows) == 0:
            log("[FATAL] No rows were collected; nothing to write.", log_fh)
            sys.exit(2)
        manifest_path = save_manifest(rows, shards_dir, log_fh)

        # Stats
        stats = {
            'videos_total': len(video_dirs),
            'videos_used': total_videos_used,
            'videos_skipped': total_videos_skipped,
            'samples_total': total_saved,
            'rows_in_manifest': len(rows),
            'save_tokens_array': bool(args.save_tokens_array),
            'dtype_tokens': args.dtype_tokens,
            'duration_sec': round(time.time() - start_time, 2),
        }
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        log(f"[stats] {json.dumps(stats)}", log_fh)
        log("=== done ===", log_fh)


if __name__ == '__main__':
    main()
