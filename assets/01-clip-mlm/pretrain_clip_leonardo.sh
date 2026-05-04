#!/bin/bash
#SBATCH --job-name=clip_mock
#SBATCH --account=cin_extern02_1   # <- change to your project allocation
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1                  # <- change to scale (2, 4, ...)
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00            # <- increase for more nodes / longer runs
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# ==============================================================================
# CLIP pretraining — mock data smoke test (N nodes, 4× A100 64 GB per node)
#
# Uses MockMultimodalDataset (random image-text pairs, no files needed).
# Validates the full training pipeline before using real data.
#
# To scale: change --nodes above. GLOBAL_BS scales automatically.
# Expected: loss converges near log(GLOBAL_BS) ≈ log(4) ≈ 1.386 in ~20 iters.
#
# Usage: sbatch assets/01-clip-mlm/pretrain_clip_leonardo.sh
# ==============================================================================

module purge

# === User configuration =======================================================
SCRATCH=/leonardo_scratch/large/userexternal/$(whoami)   # your scratch root
# ==============================================================================

MEGATRON_ROOT=${SCRATCH}/Megatron-LM
SIF=${SCRATCH}/pytorch_26.03-py3.sif
OUTPUT_DIR=${SCRATCH}/clip_pretrain_mock

mkdir -p "${OUTPUT_DIR}/checkpoints"
mkdir -p "${OUTPUT_DIR}/tensorboard"
mkdir -p "${OUTPUT_DIR}/logs/jobs/${SLURM_JOB_ID}"

exec > >(tee -a "${OUTPUT_DIR}/logs/jobs/${SLURM_JOB_ID}/slurm.out") \
     2> >(tee -a "${OUTPUT_DIR}/logs/jobs/${SLURM_JOB_ID}/slurm.err" >&2)

# --- Distributed setup --------------------------------------------------------
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 15000 + SLURM_JOB_ID % 20000 ))
GPUS_PER_NODE=$SLURM_NTASKS_PER_NODE
NNODES=$SLURM_NNODES

export MASTER_ADDR MASTER_PORT GPUS_PER_NODE NNODES

# --- Environment --------------------------------------------------------------
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_SL=1
export NVTE_APPLY_QK_LAYER_SCALING=0
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# --- Model config: ViT-B/32-like (6 layers each encoder) ----------------------
VISION_LAYERS=6
TEXT_LAYERS=6
HIDDEN=768
HEADS=12
FFN_HIDDEN=3072
PATCH_DIM=32
IMG_H=224
IMG_W=224
TEXT_SEQ=77
TP=1
PP=1
MICRO_BS=1
GLOBAL_BS=$(( NNODES * GPUS_PER_NODE * MICRO_BS ))
TRAIN_ITERS=20

DATASET_ARGS="--mock-data"

# --- Launcher -----------------------------------------------------------------
LAUNCHER_CMD="export PYTHONPATH=${MEGATRON_ROOT}:\$PYTHONPATH && \
torchrun \
    --nproc_per_node=${GPUS_PER_NODE} \
    --nnodes=${NNODES} \
    --rdzv_id=${SLURM_JOB_ID} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    ${MEGATRON_ROOT}/examples/multimodal/pretrain_clip.py \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --decoder-num-layers ${TEXT_LAYERS} \
    --encoder-num-layers ${VISION_LAYERS} \
    --hidden-size ${HIDDEN} \
    --num-attention-heads ${HEADS} \
    --ffn-hidden-size ${FFN_HIDDEN} \
    --seq-length ${TEXT_SEQ} \
    --decoder-seq-length ${TEXT_SEQ} \
    --max-position-embeddings ${TEXT_SEQ} \
    --patch-dim ${PATCH_DIM} \
    --img-h ${IMG_H} \
    --img-w ${IMG_W} \
    --micro-batch-size ${MICRO_BS} \
    --global-batch-size ${GLOBAL_BS} \
    --train-iters ${TRAIN_ITERS} \
    --tokenizer-type NullTokenizer \
    --vocab-size 49408 \
    --bf16 \
    --use-flash-attn \
    --transformer-impl local \
    --disable-bias-linear \
    --no-masked-softmax-fusion \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --weight-decay 1e-2 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --lr 1e-4 \
    --min-lr 1e-5 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.1 \
    --lr-decay-iters ${TRAIN_ITERS} \
    --split 98,1,1 \
    --log-interval 1 \
    --eval-interval 100 \
    --eval-iters 2 \
    --save-interval 200 \
    --save ${OUTPUT_DIR}/checkpoints \
    --tensorboard-dir ${OUTPUT_DIR}/tensorboard \
    --ckpt-format torch \
    --distributed-timeout-minutes 10 \
    ${DATASET_ARGS}"

# --- Submit -------------------------------------------------------------------
srun --ntasks=${NNODES} --ntasks-per-node=1 --cpu-bind=none \
    --output="${OUTPUT_DIR}/logs/jobs/${SLURM_JOB_ID}/train.out" \
    --error="${OUTPUT_DIR}/logs/jobs/${SLURM_JOB_ID}/train.err" \
    singularity exec --nv --writable-tmpfs \
    --bind "${MEGATRON_ROOT}:${MEGATRON_ROOT}" \
    --bind "${OUTPUT_DIR}:${OUTPUT_DIR}" \
    --pwd "${MEGATRON_ROOT}" \
    "${SIF}" bash -c "${LAUNCHER_CMD}"
