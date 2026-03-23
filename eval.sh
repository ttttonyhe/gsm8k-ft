#!/bin/bash
#
# One-click GSM8K evaluation for the fine-tuned Llama 3.1 8B model.
#
# Usage:
#   bash gsm8k/eval.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACT_DIR="${SCRIPT_DIR}/artifacts"
EVAL_OUTPUT_DIR="${ARTIFACT_DIR}/eval"
mkdir -p "${EVAL_OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# Configuration - edit these variables to reconfigure the run.
# ---------------------------------------------------------------------------
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${ARTIFACT_DIR}/checkpoints/llama31_8b_gsm8k_sft}"
DATASET_NAME="${DATASET_NAME:-${SCRIPT_DIR}/data/test.json}"
SAVE_PATH="${SAVE_PATH:-${EVAL_OUTPUT_DIR}/gsm8k_test_eval.json}"
BASE_TOKENIZER_NAME_OR_PATH="${BASE_TOKENIZER_NAME_OR_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH:-${BASE_TOKENIZER_NAME_OR_PATH}}"

BATCH_SIZE_PER_DEVICE="${BATCH_SIZE_PER_DEVICE:-8}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}"
DO_SAMPLE="${DO_SAMPLE:-False}"
TOP_P="${TOP_P:-1.0}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_K="${TOP_K:-50}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
USE_CACHE="${USE_CACHE:-True}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-True}"
PRINT_EXAMPLES_DURING_EVAL="${PRINT_EXAMPLES_DURING_EVAL:-True}"
NUM_EXAMPLES_TO_PRINT="${NUM_EXAMPLES_TO_PRINT:-4}"
EXAMPLE_PREVIEW_CHARS="${EXAMPLE_PREVIEW_CHARS:-2048}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-False}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
SEED="${SEED:-42}"

COMMAND=(
    python "${SCRIPT_DIR}/eval.py"
    --model_name_or_path "${MODEL_NAME_OR_PATH}"
    --dataset_name "${DATASET_NAME}"
    --save_path "${SAVE_PATH}"
    --batch_size_per_device "${BATCH_SIZE_PER_DEVICE}"
    --max_prompt_length "${MAX_PROMPT_LENGTH}"
    --max_new_tokens "${MAX_NEW_TOKENS}"
    --do_sample "${DO_SAMPLE}"
    --top_p "${TOP_P}"
    --temperature "${TEMPERATURE}"
    --top_k "${TOP_K}"
    --repetition_penalty "${REPETITION_PENALTY}"
    --use_cache "${USE_CACHE}"
    --use_chat_template "${USE_CHAT_TEMPLATE}"
    --print_examples_during_eval "${PRINT_EXAMPLES_DURING_EVAL}"
    --num_examples_to_print "${NUM_EXAMPLES_TO_PRINT}"
    --example_preview_chars "${EXAMPLE_PREVIEW_CHARS}"
    --trust_remote_code "${TRUST_REMOTE_CODE}"
    --dtype "${DTYPE}"
    --device_map "${DEVICE_MAP}"
    --attn_implementation "${ATTN_IMPLEMENTATION}"
    --seed "${SEED}"
)

if [[ -n "${TOKENIZER_NAME_OR_PATH}" ]]; then
    COMMAND+=(--tokenizer_name_or_path "${TOKENIZER_NAME_OR_PATH}")
fi

if [[ -n "${MAX_EVAL_SAMPLES}" ]]; then
    COMMAND+=(--max_eval_samples "${MAX_EVAL_SAMPLES}")
fi

"${COMMAND[@]}"
