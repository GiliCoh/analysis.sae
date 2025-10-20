# analysis-sae — Lightweight SAE Analysis Pipeline for LTX-Video

Three small scripts to: (1) build a sampled shard, (2) compute Feature→Label probabilities from an SAE encoder, and (3) generate monosemanticity reports.

## What’s included

* **`build_shard.py`** — Samples ~N tokens per video at the last diffusion step (t=6), writes `X.npy` (vectors) and a `manifest` table.
* **`build_prob_mats.py`** — Runs the SAE encoder over `X.npy`, takes Top‑K latents, accumulates co‑occurrence counts and (P(label\mid feature)) for **static**, **dynamic**, and **both** label spaces.
* **`stats_and_reports.py`** — Decides monosemantic features and produces CSV reports and optional figures.

## Requirements

* Python 3.10+
* PyTorch (GPU recommended), NumPy
* Optional: pandas + pyarrow (for Parquet), matplotlib (for figures)

Quick install:

```bash
pip install torch numpy pandas pyarrow matplotlib
```

## Expected data layout

A root folder with one subfolder per video, e.g.:

```
/data/LTX-dataset-13b/
  ├─ 109/
  │   ├─ tokens.pt
  │   ├─ metadata.json   # {"id": "109", "labels_static": [...], "labels_dynamic": [...]}  
  │   └─ prompt.txt
  ├─ 245/
  │   ├─ tokens.pt
  │   ├─ metadata.json
  │   └─ prompt.txt
  └─ ...
```

## Quick start (3 commands)

> Adjust paths for your environment.

### 1) Build shard

```bash
python build_shard.py \
  --data_root /data/LTX-dataset-13b \
  --run_dir runs/$(date +%Y-%m-%d)__mono-run-001 \
  --samples_per_video 20 \
  --t_last 6 \
  --dtype_tokens fp16 \
  --save_tokens_array \
  --sigma_frac 0.12
```

Artifacts: `shards/X.npy`, `shards/manifest.parquet|csv`, `shards/selection_stats.json`.

### 2) Probabilities with SAE

```bash
python build_prob_mats.py \
  --run_dir runs/<RUN_ID> \
  --ckpt_path /path/to/sae_checkpoint.pt \
  --K 128 \
  --batch_size 16384 \
  --device cuda \
  --dtype_compute fp16 \
  --save_top_examples 5
```

Outputs: `probs/{static,dynamic,both}/(cooc_counts|P_l_given_j|top_examples).*`, plus `probs/meta.json`.

### 3) Reports and decisions

```bash
python stats_and_reports.py \
  --run_dir runs/<RUN_ID> \
  --spaces static dynamic both \
  --tau_mono 0.6 --tau_delta 0.2 --min_support 50 \
  --support_medium 100 --support_high 200 \
  --figures --topN 20
```

Outputs: `reports/{space}/feature_label_table.csv`, `reports/{space}/summary.json`, and PNG figures if `--figures` is set.

## Key parameters

* `samples_per_video` — tokens sampled per video (default 20)
* `t_last` — index of the last diffusion step (default 6)
* `sigma_frac` — Gaussian center bias for (h,w) sampling (smaller ⇒ stronger center focus)
* `K` — Top‑K latent units per sample (e.g., 128)
* `tau_mono`, `tau_delta`, `min_support` — decision thresholds for monosemanticity

## Column reference (reports)

* **feature_label_table.csv**: `feature_id`, `label_star`, `S_mono`, `delta`, `support`, `confidence`, `decided`, `reason`.
* **P_l_given_j.csv**: `feature_id`, `label`, `P`, `count`.
* **cooc_counts.csv**: `feature_id`, `label`, `count`.
* **top_examples_annotated.csv**: `feature_id`, `label_star`, `sample_idx`, `video_id`, `frame_idx`, `h`, `w`, `labels_static`, `labels_dynamic`.

## Performance tips

* Keep `X.npy` in FP16; large batches if VRAM allows.
* Parquet is used if `pyarrow` is installed; otherwise CSV fallback is automatic.

## Troubleshooting

* **Missing shard vectors**: run step 1 first; ensure `shards/X.npy` exists.
* **Missing probability tables**: run step 2 before step 3.
* **Path not found**: check `--data_root`, `--run_dir`, `--ckpt_path`.

## License

Add a license of your choice (e.g., MIT).
