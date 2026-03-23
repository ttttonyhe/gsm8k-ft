#!/bin/bash
#
# Full SFT of Llama 3.1 8B Instruct on the GSM8K train split.
#
# 1. Convert raw GSM8K JSONL into TRL conversational prompt/completion JSONL.
# 2. Create a deterministic train/eval split.
# 3. Full fine-tune with FSDP across 8 GPUs and reload the best checkpoint.
#
# Usage:
#   bash gsm8k/train.sh
#
set -euo pipefail

export WANDB_PROJECT="${WANDB_PROJECT:-RL-Hammer}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::FutureWarning:torch.distributed.fsdp}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACT_DIR="${SCRIPT_DIR}/artifacts"
PROCESSED_DATA_DIR="${ARTIFACT_DIR}/processed_data"
mkdir -p "${ARTIFACT_DIR}" "${PROCESSED_DATA_DIR}"
PREPROCESS_METADATA="${PROCESSED_DATA_DIR}/preprocess_metadata.json"

# ---------------------------------------------------------------------------
# Configuration - edit these variables to reconfigure the run.
# ---------------------------------------------------------------------------
MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
BASE_TOKENIZER_NAME_OR_PATH="${BASE_TOKENIZER_NAME_OR_PATH:-${MODEL_NAME}}"
SOURCE_DATASET="${SOURCE_DATASET:-${SCRIPT_DIR}/data/train.json}"
SFT_DATASET="${SFT_DATASET:-${PROCESSED_DATA_DIR}/train_prompt_completion.jsonl}"
SFT_TRAIN_DATASET="${SFT_TRAIN_DATASET:-${PROCESSED_DATA_DIR}/train_prompt_completion_train.jsonl}"
SFT_EVAL_DATASET="${SFT_EVAL_DATASET:-${PROCESSED_DATA_DIR}/train_prompt_completion_eval.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ARTIFACT_DIR}/checkpoints/llama31_8b_gsm8k_sft}"
RUN_NAME="${RUN_NAME:-llama31_8b_gsm8k_sft}"
ACCEL_CONFIG="${ACCEL_CONFIG:-${SCRIPT_DIR}/accelerate_config_fsdp_llama_8gpu.yaml}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
PROMPT_PREFIX="${PROMPT_PREFIX:-Solve the following grade school math problem. Show your reasoning step by step, then end with the final answer on its own line using the format '#### <answer>'.}"
REBUILD_SFT_DATASET="${REBUILD_SFT_DATASET:-false}"
EVAL_RATIO="${EVAL_RATIO:-0.10}"
STRIP_CALCULATOR_ANNOTATIONS="${STRIP_CALCULATOR_ANNOTATIONS:-true}"

MAX_LENGTH="${MAX_LENGTH:-1024}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
# Full-parameter SFT on ~7k GSM8K examples is sensitive to overfitting, but the
# cleaned-target recipe still improved held-out exact match through the end of a
# single epoch. Default to a lower LR with two passes and let checkpoint
# selection pick the best exact-match model.
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-2e-6}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-cosine}"
WARMUP_RATIO="${WARMUP_RATIO:-0.10}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
OPTIM="${OPTIM:-adamw_torch_fused}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
# A 10% held-out split tracks GSM8K test performance more reliably than 5%,
# and 25-step saves give the exact-match selector finer checkpoint candidates.
EVAL_STRATEGY="${EVAL_STRATEGY:-steps}"
EVAL_STEPS="${EVAL_STEPS:-25}"
SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
SAVE_STEPS="${SAVE_STEPS:-${EVAL_STEPS}}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-20}"
LOAD_BEST_MODEL_AT_END="${LOAD_BEST_MODEL_AT_END:-True}"
METRIC_FOR_BEST_MODEL="${METRIC_FOR_BEST_MODEL:-eval_loss}"
GREATER_IS_BETTER="${GREATER_IS_BETTER:-False}"
REPORT_TO="${REPORT_TO:-none}"
SEED="${SEED:-42}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
CHECKPOINT_SELECTION_DATASET="${CHECKPOINT_SELECTION_DATASET:-${SFT_EVAL_DATASET}}"
CHECKPOINT_SELECTION_SAVE_PATH="${CHECKPOINT_SELECTION_SAVE_PATH:-${ARTIFACT_DIR}/eval/checkpoint_selection_summary.json}"
CHECKPOINT_SELECTION_BATCH_SIZE="${CHECKPOINT_SELECTION_BATCH_SIZE:-8}"
CHECKPOINT_SELECTION_MAX_EVAL_SAMPLES="${CHECKPOINT_SELECTION_MAX_EVAL_SAMPLES:-}"
PROMOTE_BEST_CHECKPOINT="${PROMOTE_BEST_CHECKPOINT:-true}"
RESET_OUTPUT_CHECKPOINTS="${RESET_OUTPUT_CHECKPOINTS:-true}"

export PROMPT_PREFIX EVAL_RATIO SEED STRIP_CALCULATOR_ANNOTATIONS PREPROCESS_METADATA

# ---------------------------------------------------------------------------
# Step 1: Convert GSM8K to TRL prompt/completion format and create a train/eval
# split for model selection.
# ---------------------------------------------------------------------------
if [[ "${REBUILD_SFT_DATASET}" == "true" \
    || ! -f "${SFT_DATASET}" \
    || ! -f "${SFT_TRAIN_DATASET}" \
    || ! -f "${SFT_EVAL_DATASET}" \
    || ! -f "${PREPROCESS_METADATA}" \
    || "${SOURCE_DATASET}" -nt "${SFT_DATASET}" \
    || "${SOURCE_DATASET}" -nt "${SFT_TRAIN_DATASET}" \
    || "${SOURCE_DATASET}" -nt "${SFT_EVAL_DATASET}" \
    || "$(python - <<'PY'
import json
import os
from pathlib import Path

metadata_path = Path(os.environ["PREPROCESS_METADATA"])
if not metadata_path.exists():
    print("rebuild")
else:
    metadata = json.loads(metadata_path.read_text())
    current = {
        "prompt_prefix": os.environ["PROMPT_PREFIX"],
        "eval_ratio": float(os.environ["EVAL_RATIO"]),
        "seed": int(os.environ["SEED"]),
        "strip_calculator_annotations": os.environ["STRIP_CALCULATOR_ANNOTATIONS"].lower() == "true",
    }
    print("reuse" if metadata == current else "rebuild")
PY
)" == "rebuild" ]]; then
    echo "=== Converting GSM8K train split and creating train/eval split ==="
    export SOURCE_DATASET
    export SFT_DATASET
    export SFT_TRAIN_DATASET
    export SFT_EVAL_DATASET
    export PROMPT_PREFIX
    export EVAL_RATIO
    export SEED
    export STRIP_CALCULATOR_ANNOTATIONS
    export PREPROCESS_METADATA

    python - <<'PY'
import json
import os
import random
import re
from pathlib import Path

CALC_ANNOTATION_RE = re.compile(r"<<[^<>]+>>")


def clean_answer(answer: str, strip_calculator_annotations: bool) -> str:
    if strip_calculator_annotations:
        answer = CALC_ANNOTATION_RE.sub("", answer)
    lines = [" ".join(line.split()) for line in answer.splitlines()]
    return "\n".join(line for line in lines if line).strip()


source_path = Path(os.environ["SOURCE_DATASET"])
full_path = Path(os.environ["SFT_DATASET"])
train_path = Path(os.environ["SFT_TRAIN_DATASET"])
eval_path = Path(os.environ["SFT_EVAL_DATASET"])
prompt_prefix = os.environ["PROMPT_PREFIX"]
eval_ratio = float(os.environ["EVAL_RATIO"])
seed = int(os.environ["SEED"])
strip_calculator_annotations = os.environ["STRIP_CALCULATOR_ANNOTATIONS"].lower() == "true"

full_path.parent.mkdir(parents=True, exist_ok=True)

rows = []
with source_path.open("r", encoding="utf-8") as src:
    for line in src:
        if not line.strip():
            continue
        record = json.loads(line)
        question = record["question"].strip()
        answer = clean_answer(record["answer"].strip(), strip_calculator_annotations)
        rows.append(
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": f"{prompt_prefix}\n\nProblem: {question}",
                    }
                ],
                "completion": [{"role": "assistant", "content": answer}],
            }
        )

if not rows:
    raise ValueError(f"No examples found in {source_path}")

with full_path.open("w", encoding="utf-8") as dst:
    for row in rows:
        dst.write(json.dumps(row, ensure_ascii=True) + "\n")

shuffled_rows = list(rows)
rng = random.Random(seed)
rng.shuffle(shuffled_rows)

eval_size = max(1, int(len(shuffled_rows) * eval_ratio))
if eval_size >= len(shuffled_rows):
    raise ValueError("Eval split consumed the full dataset; reduce EVAL_RATIO")

eval_rows = shuffled_rows[:eval_size]
train_rows = shuffled_rows[eval_size:]

for path, split_rows in ((train_path, train_rows), (eval_path, eval_rows)):
    with path.open("w", encoding="utf-8") as dst:
        for row in split_rows:
            dst.write(json.dumps(row, ensure_ascii=True) + "\n")

metadata_path = Path(os.environ["PREPROCESS_METADATA"])
metadata = {
    "prompt_prefix": prompt_prefix,
    "eval_ratio": eval_ratio,
    "seed": seed,
    "strip_calculator_annotations": strip_calculator_annotations,
}
metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
PY
    echo "=== Wrote ${SFT_DATASET} ==="
    echo "=== Wrote ${SFT_TRAIN_DATASET} ($(wc -l < "${SFT_TRAIN_DATASET}") rows) ==="
    echo "=== Wrote ${SFT_EVAL_DATASET} ($(wc -l < "${SFT_EVAL_DATASET}") rows) ==="
else
    echo "TRL-formatted GSM8K train/eval datasets already exist and are up to date, skipping conversion."
fi

# ---------------------------------------------------------------------------
# Step 2: Validate checkpoint-selection settings.
# ---------------------------------------------------------------------------
if [[ "${LOAD_BEST_MODEL_AT_END}" == "True" && "${SAVE_STRATEGY}" != "${EVAL_STRATEGY}" ]]; then
    echo "SAVE_STRATEGY must match EVAL_STRATEGY when LOAD_BEST_MODEL_AT_END=True."
    exit 1
fi

if [[ "${LOAD_BEST_MODEL_AT_END}" == "True" && "${EVAL_STRATEGY}" == "steps" && $((SAVE_STEPS % EVAL_STEPS)) -ne 0 ]]; then
    echo "SAVE_STEPS must be a multiple of EVAL_STEPS when using step-based best-model loading."
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 3: SFT training
# ---------------------------------------------------------------------------
if [[ "${RESET_OUTPUT_CHECKPOINTS}" == "true" ]]; then
    mkdir -p "${OUTPUT_DIR}"
    shopt -s nullglob
    OLD_CHECKPOINTS=("${OUTPUT_DIR}"/checkpoint-*)
    shopt -u nullglob
    if [[ ${#OLD_CHECKPOINTS[@]} -gt 0 ]]; then
        echo "=== Removing ${#OLD_CHECKPOINTS[@]} stale checkpoints from ${OUTPUT_DIR} ==="
        rm -rf "${OLD_CHECKPOINTS[@]}"
    fi
fi

echo "=== Starting Llama 3.1 8B GSM8K SFT ==="

export CUDA_VISIBLE_DEVICES
accelerate launch --config_file "${ACCEL_CONFIG}" \
    "${SCRIPT_DIR}/train_sft.py" \
    --model_name_or_path "${MODEL_NAME}" \
    --dataset_name "${SFT_TRAIN_DATASET}" \
    --eval_dataset_name "${SFT_EVAL_DATASET}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_length "${MAX_LENGTH}" \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --learning_rate "${LEARNING_RATE}" \
    --lr_scheduler_type "${LR_SCHEDULER_TYPE}" \
    --warmup_ratio "${WARMUP_RATIO}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --optim "${OPTIM}" \
    --bf16 True \
    --gradient_checkpointing True \
    --logging_steps "${LOGGING_STEPS}" \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
    --eval_strategy "${EVAL_STRATEGY}" \
    --eval_steps "${EVAL_STEPS}" \
    --save_strategy "${SAVE_STRATEGY}" \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit "${SAVE_TOTAL_LIMIT}" \
    --completion_only_loss True \
    --load_best_model_at_end "${LOAD_BEST_MODEL_AT_END}" \
    --metric_for_best_model "${METRIC_FOR_BEST_MODEL}" \
    --greater_is_better "${GREATER_IS_BETTER}" \
    --report_to "${REPORT_TO}" \
    --run_name "${RUN_NAME}" \
    --seed "${SEED}" \
    --dtype bfloat16 \
    --attn_implementation "${ATTN_IMPLEMENTATION}"

mkdir -p "$(dirname -- "${CHECKPOINT_SELECTION_SAVE_PATH}")"

SELECTION_COMMAND=(
    python "${SCRIPT_DIR}/select_best_checkpoint.py"
    --checkpoints_dir "${OUTPUT_DIR}"
    --dataset_name "${CHECKPOINT_SELECTION_DATASET}"
    --tokenizer_name_or_path "${BASE_TOKENIZER_NAME_OR_PATH}"
    --save_path "${CHECKPOINT_SELECTION_SAVE_PATH}"
    --batch_size_per_device "${CHECKPOINT_SELECTION_BATCH_SIZE}"
    --max_prompt_length "${MAX_LENGTH}"
    --max_new_tokens 384
    --do_sample False
    --top_p 1.0
    --temperature 1.0
    --top_k 50
    --repetition_penalty 1.0
    --use_cache True
    --use_chat_template True
    --trust_remote_code False
    --dtype bfloat16
    --device_map auto
    --attn_implementation "${ATTN_IMPLEMENTATION}"
    --seed "${SEED}"
    --promote_best_checkpoint "${PROMOTE_BEST_CHECKPOINT}"
)

if [[ -n "${CHECKPOINT_SELECTION_MAX_EVAL_SAMPLES}" ]]; then
    SELECTION_COMMAND+=(--max_eval_samples "${CHECKPOINT_SELECTION_MAX_EVAL_SAMPLES}")
fi

"${SELECTION_COMMAND[@]}"

echo "=== GSM8K SFT complete. Model saved to ${OUTPUT_DIR} ==="
