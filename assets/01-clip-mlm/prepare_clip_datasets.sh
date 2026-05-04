#!/bin/bash
#SBATCH --job-name=clip_data_prep
#SBATCH --partition=lrd_all_serial
#SBATCH --account=cin_extern02_1   # <- change to your project allocation
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# ==============================================================================
# CLIP data preparation — ROCO and Flickr30k → energon WebDataset format
#
# Runs on lrd_all_serial (serial CPU queue with internet access).
# No GPU required.
#
# Output:
#   $DATA_DIR/roco_energon/      — 65 shards, 65k samples
#   $DATA_DIR/flickr30k_energon/ — 29 shards, 29k samples
#   Both indexed with .tar.idx + index.sqlite for energon random access.
#
# Usage: sbatch assets/01-clip-mlm/prepare_clip_datasets.sh
# ==============================================================================

# === User configuration =======================================================
SCRATCH=/leonardo_scratch/large/userexternal/$(whoami)   # your scratch root
# ==============================================================================

SIF=${SCRATCH}/pytorch_26.03-py3.sif
DATA_DIR=${SCRATCH}/clip_datasets
TOKENIZER=${SCRATCH}/clip_tokenizer_real

SING="singularity exec --bind ${SCRATCH}:${SCRATCH} ${SIF}"

echo "=== Step 1: Install missing Python packages (datasets, pyarrow) ==="
# lrd_all_serial has internet access; install to user site (accessible inside singularity)
${SING} pip install --quiet --user datasets pyarrow
echo "  Install done"

echo "=== Step 2: Test CLIP tokenizer ==="
${SING} python3 -c "
from transformers import CLIPTokenizer
t = CLIPTokenizer(vocab_file='${TOKENIZER}/vocab.json', merges_file='${TOKENIZER}/merges.txt')
ids = t('A chest X-ray showing pneumonia', max_length=77, truncation=True,
        padding='max_length', return_tensors='pt')
print('Tokenizer OK, vocab_size:', t.vocab_size)
print('Sample token ids:', ids['input_ids'][0][:10].tolist())
"

echo "=== Step 3: Convert ROCO to energon WebDataset ==="
if [ -d "${DATA_DIR}/roco_energon" ] && [ -f "${DATA_DIR}/roco_energon/.nv-meta/index.sqlite" ]; then
    echo "  roco_energon already indexed, skipping"
elif [ -d "${DATA_DIR}/roco_energon" ] && ls "${DATA_DIR}/roco_energon"/*.tar 2>/dev/null | head -1; then
    echo "  roco_energon shards exist but not indexed — running indexing only"
    ${SING} python3 ${DATA_DIR}/convert_to_energon.py \
        --scratch ${SCRATCH} --datasets roco --index-only
else
    rm -rf ${DATA_DIR}/roco_energon
    ${SING} python3 ${DATA_DIR}/convert_to_energon.py \
        --scratch ${SCRATCH} --datasets roco
fi

echo "=== Step 4: Convert Flickr30k to energon WebDataset ==="
if [ -f "${DATA_DIR}/flickr30k_energon/.nv-meta/index.sqlite" ]; then
    echo "  flickr30k_energon already indexed, skipping"
else
    ${SING} python3 ${DATA_DIR}/convert_to_energon.py \
        --scratch ${SCRATCH} --datasets flickr30k --index-only
fi

echo "=== Step 5: Verify datasets ==="
${SING} python3 - << 'PYEOF'
import json, os, tarfile
from pathlib import Path

scratch = '${SCRATCH}'
for ds_name in ['roco_energon', 'flickr30k_energon']:
    ds_path = Path(f'{scratch}/clip_datasets/{ds_name}')
    meta = ds_path / '.nv-meta'
    if not ds_path.exists():
        print(ds_name, '- NOT FOUND'); continue
    shards = sorted(f for f in os.listdir(ds_path) if f.endswith('.tar'))
    print(f'{ds_name}: {len(shards)} shards')
    for fname in ['split.yaml', 'dataset.yaml', 'index.sqlite']:
        status = 'OK' if (meta / fname).exists() else 'MISSING'
        print(f'  {fname}: {status}')
    if shards:
        with tarfile.open(ds_path / shards[0]) as tf:
            txt = next(m for m in tf.getmembers() if m.name.endswith('.txt'))
            print(f'  sample caption: {tf.extractfile(txt).read().decode()[:80]}')
PYEOF

echo "=== Step 6: Test energon dataloader ==="
${SING} python3 -c "
import sys
sys.path.insert(0, '${SCRATCH}/Megatron-LM')
from megatron.energon import get_train_dataset, get_loader, WorkerConfig
worker_config = WorkerConfig(rank=0, world_size=1, num_workers=0)
data_dir = '${DATA_DIR}'
for ds_name in ['roco_energon', 'flickr30k_energon']:
    ds = get_train_dataset(f'{data_dir}/{ds_name}', batch_size=4,
        shuffle_buffer_size=100, max_samples_per_sequence=100,
        worker_config=worker_config)
    loader = get_loader(ds, worker_config=worker_config)
    batch = next(iter(loader))
    print(f'{ds_name}: image={batch.image.shape}, caption[:60]={batch.caption[0][:60]}')
print('All datasets OK')
"

echo "=== All done ==="
