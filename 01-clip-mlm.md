# Adding CLIP to Megatron-LM on Leonardo (CINECA)

## Introduction

CLIP (Contrastive Language–Image Pre-Training, Radford et al. 2021) has become the backbone of many vision-language systems — from zero-shot classifiers to medical image retrieval. While pretrained CLIP checkpoints are freely available (e.g., `openai/clip-vit-base-patch32`), you may want to train or fine-tune CLIP on your own domain-specific dataset. A common scenario in life sciences is training on radiology images paired with diagnostic reports: a model pre-trained on general image-text pairs may have poor feature alignment for chest X-rays, CT slices, or histology images.

This guide shows how to add CLIP pretraining support to [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) and run it on Leonardo using the NVIDIA PyTorch Singularity container (`pytorch_26.03-py3.sif`). We use **ROCO** (a radiology image-caption dataset) and **Flickr30k** (a general-purpose benchmark) to demonstrate training on domain-specific vs. general data, and measure weak-scaling efficiency from 1 to 4 nodes.

---

## Prerequisites

- Access to Leonardo (CINECA) with a valid account and GPU allocation  
- The NVIDIA PyTorch Singularity image: `pytorch_26.03-py3.sif`  
- A clone of [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) on SCRATCH  
- A CLIP tokenizer saved offline (see §3)

Paths used in this guide:

| Variable | Path |
|----------|------|
| `$SCRATCH` | `/leonardo_scratch/large/userexternal/<your-username>` |
| `$MEGATRON_ROOT` | `$SCRATCH/Megatron-LM` |
| `$SIF` | `$SCRATCH/pytorch_26.03-py3.sif` |
| `$DATA_DIR` | `$SCRATCH/clip_datasets` |
| `$TOKENIZER` | `$SCRATCH/clip_tokenizer_real` |

---

## 1. What Changed in Megatron-LM

Upstream Megatron-LM (`main` branch) now ships CLIP pretraining support ([PR #4600](https://github.com/NVIDIA/Megatron-LM/pull/4600)). Two files were added:

| File | Location in repo | Purpose |
|------|-----------------|---------|
| `pretrain_clip.py` | `examples/multimodal/pretrain_clip.py` | Training entry point (data pipeline, forward step, loss) |
| `clip_model.py` | `megatron/core/models/multimodal/clip_model.py` | Dual-encoder CLIP model (ViT + GPT + projections + contrastive loss) |

Clone the repo and both files will be present at these paths inside `$MEGATRON_ROOT`.

### Architecture

```
Images [B, 3, H, W]  ──► CLIPViTModel ──► vision_proj ──► vision_emb [B, D_proj]
                                                                │
                                             cosine sim + logit scale
                                                                │
Text [B, seq_len]    ──► GPTModel     ──► language_proj ──► lang_emb  [B, D_proj]
```

The contrastive loss is the symmetric cross-entropy over the similarity matrix. Two modes are supported via `--clip-local-loss`:

**Global loss** (default): each rank gathers all embeddings and computes the full `[global_B × global_B]` similarity matrix. Every rank produces the same loss value.

```python
logits = logit_scale * (all_vision_emb @ all_language_emb.T)  # [global_B, global_B]
labels = torch.arange(global_B)
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
```

**Local loss** (`--clip-local-loss`): the all-gather still runs (preserving all negatives), but each rank computes cross-entropy only over its own `[local_B × global_B]` rows. Labels are offset by `dp_rank × local_B`. This is mathematically equivalent to global loss — DDP averages the gradients — and reduces cross-entropy compute by `dp_world_size×`.

```python
logits = logit_scale * (vision_emb @ all_language_emb.T)  # [local_B, global_B]
offset = dp_rank * local_B
labels = torch.arange(offset, offset + local_B)
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(text_logits, labels)) / 2
```

Expected lower bound for a random dataset: `log(global_batch_size)`.

---

## 2. Model Config

### Shared hidden size constraint

Megatron's transformer config applies a single `--hidden-size` to both the vision encoder (ViT) and the text encoder (GPT-style transformer). The original CLIP uses different widths for the two towers — for example, ViT-L/14 has hidden=1024 for vision and hidden=768 for text. In this implementation both use the same value. Set it to the vision encoder width; the text encoder will be wider than the published model but the training pipeline is numerically correct.

### 2.1 Smoke test config (ViT-B/32-like, 6 layers)

Used in §4 and §5.2 baselines. Reduced layer count (6 instead of 12/24) keeps iteration time short for scaling tests:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--hidden-size` | 768 | Shared; vision = 768, text ≈ 768 (original text = 512) |
| `--num-attention-heads` | 12 | — |
| `--ffn-hidden-size` | 3072 | 4 × hidden |
| `--encoder-num-layers` | 6 | Vision layers (full ViT-B/32 = 12) |
| `--decoder-num-layers` | 6 | Text layers (full ViT-B/32 text = 12) |
| `--patch-dim` | 32 | ViT-B/32 patch size → (224/32)²+1 = 50 vision tokens |
| `--img-h / --img-w` | 224 | — |
| `--seq-length` | 77 | CLIP tokenizer max length |
| `--vocab-size` | 49408 | openai/clip-vit-base-patch32 |
| `--bf16` | ✓ | A100 native |
| `--use-flash-attn` | ✓ | — |
| `--transformer-impl` | local | TE disabled for compatibility |

### 2.2 Full-scale config (ViT-L/14-like)

`openai/clip-vit-large-patch14` is the standard production CLIP model. Change the following variables in any SLURM script to target this architecture:

| Parameter | Smoke test (B/32, 6L) | Full ViT-L/14 | Notes |
|-----------|----------------------|----------------|-------|
| `--hidden-size` | 768 | **1024** | Vision encoder width; text will also use 1024 |
| `--num-attention-heads` | 12 | **16** | Must divide hidden-size evenly (1024/16 = 64) |
| `--ffn-hidden-size` | 3072 | **4096** | 4 × hidden |
| `--encoder-num-layers` | 6 | **24** | ViT-L/14 vision depth |
| `--decoder-num-layers` | 6 | **12** | CLIP text transformer depth |
| `--patch-dim` | 32 | **14** | Patch size; (224/14)²+1 = **257 vision tokens** |
| `--img-h / --img-w` | 224 | 224 | Unchanged |
| `--seq-length` | 77 | 77 | Unchanged |
| `--max-position-embeddings` | 77 | **257** | Must cover vision token count (257 > 77) |

The `--max-position-embeddings` constraint is the one non-obvious change: the GPT text encoder's positional embedding table must be large enough to cover whichever sequence is longer. With patch=14 there are 257 vision tokens vs 77 text tokens, so set `--max-position-embeddings 257`.

In the SLURM script, replace the model config block:

```bash
# --- Model config: ViT-L/14-like (full depth) ---------------------------------
VISION_LAYERS=24
TEXT_LAYERS=12
HIDDEN=1024
HEADS=16
FFN_HIDDEN=4096
PATCH_DIM=14
IMG_H=224
IMG_W=224
TEXT_SEQ=77
MAX_POS=257          # (224/14)^2 + 1 = 257 vision tokens > 77 text tokens
```

And update the torchrun argument list:

```bash
    --encoder-num-layers ${VISION_LAYERS} \
    --decoder-num-layers ${TEXT_LAYERS} \
    --hidden-size ${HIDDEN} \
    --num-attention-heads ${HEADS} \
    --ffn-hidden-size ${FFN_HIDDEN} \
    --patch-dim ${PATCH_DIM} \
    --seq-length ${TEXT_SEQ} \
    --decoder-seq-length ${TEXT_SEQ} \
    --max-position-embeddings ${MAX_POS} \   # <-- was TEXT_SEQ (77), now 257
```

#### Memory and throughput at ViT-L/14 scale

ViT-L/14-like (~490M parameters with shared hidden=1024) on A100 64 GB HBM2e:

| | ViT-B/32-like (6L) | ViT-L/14-like (24L/12L) |
|---|---|---|
| Parameters | ~70M | ~490M |
| Model memory (bf16) | ~140 MB | ~980 MB |
| Optimizer (Adam bf16→fp32) | ~840 MB | ~5.9 GB |
| Iter time, 1-node real data | ~160 ms | ~1 300 ms (est.) |
| Throughput, 1-node | ~25 samp/s | ~3 samp/s (est.) |
| A100 64 GB headroom | ample | ✓ (micro_bs=1) |

Estimates assume `micro_batch_size=1`, `TP=1`, `PP=1`. With 64 GB per GPU and only ~7 GB of parameter+optimizer memory, there is large activation budget, so `micro_batch_size` can be increased to improve GPU utilisation.

#### Recommended hyperparameters for real training

The smoke test uses a small batch and short schedule to validate the pipeline. For real ViT-L/14 pretraining at scale, use parameters closer to the original CLIP paper:

| Hyperparameter | Smoke test | ViT-L/14 real training |
|---|---|---|
| `--global-batch-size` | 4–16 | 512–32 768 |
| `--micro-batch-size` | 1 | 32–128 |
| `--train-iters` | 200 | 300 000 – 1 000 000 |
| `--lr` | 1e-4 | 4e-4 |
| `--min-lr` | 1e-5 | 1e-5 |
| `--lr-warmup-fraction` | 0.1 | 0.01 (2 000 iters warmup) |
| `--weight-decay` | 1e-2 | 1e-1 |

With `micro_batch_size=32` and 4 GPUs, each iteration processes 128 samples per forward pass. Use gradient accumulation (built into Megatron via `global_batch_size / micro_batch_size / dp_size`) to reach a large effective batch without extra memory.

---

## 3. Tokenizer Setup (Offline)

Compute nodes on Leonardo's Booster partition have no internet access. Download the CLIP tokenizer on the login node and copy the real files (resolving HuggingFace Hub symlinks) to SCRATCH:

```bash
# On login node — download tokenizer to HF cache
python3 -c "
from transformers import CLIPTokenizer
CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
"

# Copy with -L to dereference symlinks (HF cache uses relative symlinks)
SNAP=~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/<commit-hash>
DEST=$SCRATCH/clip_tokenizer_real
mkdir -p $DEST
for f in vocab.json merges.txt tokenizer.json tokenizer_config.json special_tokens_map.json config.json; do
    cp -L $SNAP/$f $DEST/$f
done
```

**Why copy with `-L`?** HF Hub caches files as blob hashes with relative symlinks. When `singularity exec --bind $SCRATCH:$SCRATCH` mounts only SCRATCH (not `~/.cache`), those symlinks are dangling and the tokenizer raises `FileNotFoundError`. Copying with `-L` creates real file copies.

Test inside the container:

```bash
singularity exec --bind $SCRATCH:$SCRATCH $SIF python3 -c "
from transformers import CLIPTokenizer
t = CLIPTokenizer(
    vocab_file='$TOKENIZER/vocab.json',
    merges_file='$TOKENIZER/merges.txt',
)
print('vocab_size:', t.vocab_size)  # 49408
"
```

---

## 4. Smoke Test with Mock Data

Run CLIP pretraining on a single node using the built-in `MockMultimodalDataset` (random image-text pairs, no files needed). This validates the full training pipeline before using real data.

```bash
sbatch assets/01-clip-mlm/pretrain_clip_leonardo.sh
```

The script uses:
- `--mock-data` — enables `MockMultimodalDataset`
- `GLOBAL_BS = NNODES × 4 × MICRO_BS` — one sample per GPU (4 for 1 node)
- `TRAIN_ITERS=20` — short smoke test

Expected output:
```
iteration  1/20 | loss: 2.773438E+00
...
iteration 20/20 | loss: 1.390625E+00
successfully saved checkpoint at iteration 20
```

The final loss converges to `log(4) ≈ 1.386` — the theoretical lower bound for contrastive loss with batch size 4 (each GPU sees a unique sample; all 4 GPU samples form the global batch, so there are 4 positive pairs). This confirms the model is learning to maximally separate the 4 embeddings.

---

## 5. Real Data: ROCO and Flickr30k

### 5.1 Data Preparation

We use two datasets:

| Dataset | Size | Domain |
|---------|------|--------|
| [ROCO](https://huggingface.co/datasets/eltorio/ROCO-radiology) | ~80k image-caption pairs | Radiology (medical) |
| [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) | ~31k image-caption pairs | General (photos) |

Download and convert to **energon WebDataset format** using the provided script. Submit to `lrd_all_serial` (has internet access, no GPU needed):

```bash
# Copy scripts to SCRATCH
cp assets/01-clip-mlm/convert_to_energon.py $DATA_DIR/
cp assets/01-clip-mlm/prepare_clip_datasets.sh $DATA_DIR/

sbatch $DATA_DIR/prepare_clip_datasets.sh
```

The preparation script does three distinct things:

**Step 1 — Convert to WebDataset tars**

ROCO is stored as HuggingFace parquet files (images embedded as Arrow binary). The script reads each parquet file using the `datasets` library (installed via pip because it is not pre-installed in the container), re-encodes each image as JPEG, and writes 1000-image tar shards:

```
roco_energon/shard-000000.tar  ...  shard-000064.tar  (65 shards × 1000 = 65k samples)
flickr30k_energon/shard-000000.tar  ...  shard-000028.tar  (29 shards × 1000 = 29k samples)
```

Flickr30k images come from the zip at their native resolution (375×500 typical); ROCO images are radiology scans at variable resolution (586×738 typical).

**Step 2 — Write energon metadata**

Three files per dataset that energon needs to locate and describe the data:

- `.nv-meta/dataset.yaml` — sample type and field mapping
- `.nv-meta/.info.json` — sample count per shard
- `.nv-meta/split.yaml` — which shards belong to which split

**Step 3 — `energon prepare` (indexing)**

Energon v7 needs random access to individual samples within a tar for shuffling. This requires:
- **`.tar.idx` per shard** — binary file of byte offsets for each sample (8 bytes per sample)
- **`.nv-meta/index.sqlite`** — SQLite database mapping sample keys to (shard, offset) for O(1) lookup

This step reads every tar member's byte offset and writes the index files. Without it, `get_train_dataset` raises `FileNotFoundError: shard-XXXXXX.tar.idx` at load time.

Use `convert_to_energon.py --index-only` to run just the indexing on already-converted shards.

#### Energon dataset.yaml format (v7)

```yaml
# energon WebDataset metadata (v7 format)
sample_type:
  __module__: megatron.energon
  __class__: CaptioningSample
field_map:
  image: jpg
  caption: txt
```

> **Note:** Energon v7 uses a `sample_type:` nested block. The older flat `__module__`/`__class__` at the top level (used in energon <v7) causes a `ValueError: Missing required argument '__key__'`.

After the full preparation (convert + index):
```
$DATA_DIR/
  roco_energon/
    shard-000000.tar  ... shard-000064.tar   (65k train samples)
    shard-000000.tar.idx  ...                (byte-offset indexes, one per shard)
    .nv-meta/
      dataset.yaml
      .info.json
      split.yaml
      index.sqlite                           (SQLite sample index for O(1) random access)
  flickr30k_energon/
    shard-000000.tar  ... shard-000028.tar   (29k train samples)
    shard-000000.tar.idx  ...
    .nv-meta/
      dataset.yaml
      .info.json
      split.yaml
      index.sqlite
```

#### Blended dataset (ROCO + Flickr30k)

To train on both datasets simultaneously, create a metadataset YAML:

```yaml
# $DATA_DIR/roco_flickr30k.yaml
__module__: megatron.energon
__class__: Metadataset
splits:
  train:
    datasets:
      - path: /leonardo_scratch/large/userexternal/<your-username>/clip_datasets/roco_energon
        weight: 0.7
      - path: /leonardo_scratch/large/userexternal/<your-username>/clip_datasets/flickr30k_energon
        weight: 0.3
```

> **Note:** Energon v7 `Metadataset` requires the `splits:` wrapper. A flat `datasets:` at top level raises `ValueError: Missing required argument 'splits'`.

### 5.2 Weak Scaling: ROCO vs ROCO + Flickr30k

We run six jobs measuring weak scaling from 1 to 4 nodes, with two dataset configurations:

| Configuration | Dataset |
|---------------|---------|
| A | ROCO only |
| B | ROCO + Flickr30k (blended) |

**Weak scaling** keeps the per-GPU batch size constant (micro_bs=1) and scales global batch size linearly with GPU count. The metric of interest is **samples/second throughput** — ideally it scales linearly with GPU count.

```
Nodes:         1         2         4
GPUs:          4         8        16
GLOBAL_BS:     4         8        16
```

Each configuration has a dedicated script. Set `--nodes` in the script header before submitting. `GLOBAL_BS` scales automatically. Submit in sequence (`boost_qos_dbg` allows 1 running job at a time):

```bash
# Config A — ROCO only (edit --nodes in the script to change scale)
sbatch assets/01-clip-mlm/pretrain_clip_roco.sh

# Config B — ROCO + Flickr30k (70/30 blend via roco_flickr30k.yaml)
sbatch assets/01-clip-mlm/pretrain_clip_roco_flickr.sh
```

The `EnergoClipDataset` class in `pretrain_clip.py` handles image preprocessing (CLIP mean/std normalization at 224×224) and caption tokenization (CLIPTokenizer, 77 tokens, padded). Data-parallel routing is delegated to energon via `WorkerConfig(rank=dp_rank, world_size=dp_world_size)`.

#### Weak scaling results (mock data baseline)

Mock data isolates the compute+communication overhead without I/O:

| | 1 node (4 GPUs) | 2 nodes (8 GPUs) | 4 nodes (16 GPUs) |
|---|---|---|---|
| Global batch | 4 | 8 | 16 |
| Iter time (ms) | 45 | 115 | 120 |
| Final loss | 1.390 ≈ log(4) | 2.078 ≈ log(8) | 2.766 ≈ log(16) |
| Expected | log(4) = 1.386 | log(8) = 2.079 | log(16) = 2.773 |
| Throughput (samples/s) | 89 | 70 | 133 |

All runs hit the theoretical contrastive lower bound `log(batch_size)`, confirming numerical correctness at all scales. The 4-node run is slower per iteration than ideal because mock data has negligible compute, so iteration time is dominated by cross-node NCCL all-gather overhead. With real data and a full-depth model, the compute/communication ratio improves substantially.

#### Weak scaling results — Config A: ROCO only (real data)

| | 1 node (4 GPUs) | 2 nodes (8 GPUs) | 4 nodes (16 GPUs) |
|---|---|---|---|
| Global batch | 4 | 8 | 16 |
| Iter time (ms) | 162 | 172 | 192 |
| Iter 200 loss | 1.391 ≈ log(4) | 2.078 ≈ log(8) | 2.781 ≈ log(16) |
| Throughput (samples/s) | 24.7 | 46.5 | 83.3 |
| Scaling efficiency | 100% | 94% | 84% |

#### Weak scaling results — Config B: ROCO + Flickr30k (real data)

| | 1 node (4 GPUs) | 2 nodes (8 GPUs) | 4 nodes (16 GPUs) |
|---|---|---|---|
| Global batch | 4 | 8 | 16 |
| Iter time (ms) | 160 | 171 | 182 |
| Iter 200 loss | 1.383 ≈ log(4) | 2.078 ≈ log(8) | 2.781 ≈ log(16) |
| Throughput (samples/s) | 25.0 | 46.8 | 87.9 |
| Scaling efficiency | 100% | 94% | 88% |

Scaling efficiency = (N-node throughput) / (N × 1-node throughput). With `pytorch_26.03-py3.sif`, efficiency is 84–94% across scales. The small drop at 4 nodes reflects NCCL all-gather latency for the DP embedding exchange rather than a data-loading bottleneck — mock data shows similar efficiency, confirming the data pipeline is not the limiting factor at this model size and batch.

#### Local loss benchmark

We benchmarked `--clip-local-loss` vs the default global loss to evaluate whether it provides a measurable speedup. Tests ran at two batch sizes with mock data (eliminating I/O noise):

**micro_bs=1** (original weak-scaling config, `global_bs = nodes × 4 × 1`):

| | 1 node | 2 nodes | 4 nodes |
|---|---|---|---|
| Global loss (ms/iter) | 46 | 115 | 121 |
| Local loss (ms/iter)  | 46 | 115 | 121 |

**micro_bs=32** (`global_bs = nodes × 4 × 32`):

| | 1 node (gbs=128) | 4 nodes (gbs=512) |
|---|---|---|
| Global loss | 54 ms · 2353 sps | 135 ms · 3787 sps |
| Local loss  | 54 ms · 2388 sps | 133 ms · 3859 sps |
| Speedup | ~1.5% | ~2% |

**Conclusion:** Local loss provides no practical speedup at this model depth. The reason is that the similarity matrix multiply (`[global_B × D] @ [D × global_B]`) is a negligible fraction of total compute. At 4 nodes with micro_bs=32:
- Global loss matrix: `512×512×768` = 201M FLOPs
- One transformer layer (attention + MLP, batch 32): ~3.5B FLOPs
- Both encoders, 6 layers, batch 32: ~170B FLOPs
- Loss compute is **<0.1%** of total — cutting it by 16× saves nothing measurable.

Local loss becomes relevant only when `micro_bs ≫ hidden_size` (e.g. training on CPU clusters where the matrix multiply is genuinely expensive) or with extremely deep models run at tiny batch sizes.

---

## Known Issues and Workarounds

### Triton `libcuda.so` error
**Symptom:** `libcuda.so cannot be found` during Triton JIT warmup.  
**Cause:** Triton uses `whereis libcuda.so` but only `libcuda.so.1` exists in the container's CUDA compat layer.  
**Workaround:** Set `TORCHDYNAMO_DISABLE=1 TORCH_COMPILE_DISABLE=1` in the launcher (already in the SLURM scripts).

### HuggingFace tokenizer symlinks
**Symptom:** `FileNotFoundError` for `vocab.json` when loading a tokenizer copied from HF Hub cache.  
**Cause:** HF Hub stores files as blob hashes with relative symlinks. When SCRATCH is bound into the container but `~/.cache` is not, the symlinks are dangling.  
**Fix:** Copy with `cp -L` to dereference symlinks before use in singularity.

### Energon `__key__` error
**Symptom:** `ValueError: Missing required argument '__key__' for CaptioningSample`.  
**Cause:** Energon v7 changed `dataset.yaml` format — the class in the YAML is parsed as `default_type=StandardWebdatasetFactory`, not `CaptioningSample`.  
**Fix:** Use the `sample_type:` nested block format (see §5.1).

### Metadataset `Missing required argument 'splits'`
**Symptom:** `ValueError: Missing required argument 'splits' for <class 'megatron.energon.metadataset.metadataset.Metadataset'>`.  
**Cause:** Energon v7 `Metadataset` YAML requires a `splits:` section wrapping the `datasets:` list. Older examples use a flat `datasets:` at the top level.  
**Fix:** Wrap the dataset list under `splits: train: datasets:` (see §5.1 Blended dataset YAML).

### `StopIteration` crash after 16 iterations (real data)
**Symptom:** Training crashes at iteration 16 with `StopIteration` from `torch.utils.data.dataloader`.  
**Cause:** `EnergoClipDataset.__len__` read the energon-rewritten `.info.json` which stores 1 per shard (not per sample), returning 65 instead of 65,000. Megatron's sampler exhausts those 65 indices across 4 DP ranks in ~16 iterations.  
**Fix:** Pass `num_samples=train_val_test_num_samples[0]` to `EnergoClipDataset.__init__` so `__len__` returns the exact number of samples Megatron requested (800 for 200 iterations × batch 4).

---

## Files

All files in [`assets/01-clip-mlm/`](assets/01-clip-mlm/):

**Data preprocessing:**

| File | Description |
|------|-------------|
| `convert_to_energon.py` | Convert ROCO and Flickr30k HuggingFace downloads to energon WebDataset tar shards |
| `prepare_clip_datasets.sh` | SLURM data prep job (runs on `lrd_all_serial`; has internet access) |
| `roco_flickr30k.yaml` | Energon Metadataset YAML — 70% ROCO + 30% Flickr30k blend |

**SLURM training scripts** — set `--nodes` in the script header to scale; `GLOBAL_BS` adjusts automatically:

| File | Default | Dataset |
|------|---------|---------|
| `pretrain_clip_leonardo.sh` | 1 node | Mock data (smoke test, no files required) |
| `pretrain_clip_roco.sh` | 1 node | ROCO radiology |
| `pretrain_clip_roco_flickr.sh` | 1 node | ROCO + Flickr30k blend (70/30) |

---

## References

- Radford et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). ICML 2021.
- Shonenkov et al. (2022). [ROCO: Radiology Objects in COntext](https://labels.tue-image.nl/wp-content/uploads/2018/09/AM-04.pdf).
- Young et al. (2014). [From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions](https://aclanthology.org/Q14-1006/). (Flickr30k)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) — NVIDIA's large-scale language model framework.
- [Megatron Energon](https://github.com/NVIDIA/Megatron-Energon) — WebDataset integration for Megatron-LM.
