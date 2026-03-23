"""Local SFT training script for the self-contained GSM8K bundle.

Uses TRL SFTTrainer with full fine-tuning (no LoRA) on the conversational
JSONL dataset produced by the corresponding data-generation script.

Launch via:
    accelerate launch --config_file gsm8k/accelerate_config_fsdp_llama_8gpu.yaml \
        gsm8k/train_sft.py \
        --model_name_or_path <model> \
        --dataset_name <path_to_sft_dataset.jsonl> \
        --output_dir <output_dir>
"""

import re
import warnings
from dataclasses import dataclass, field

warnings.filterwarnings(
    "ignore",
    message="FSDP.state_dict_type\\(\\)",
    category=FutureWarning,
    module=r"torch\.distributed\.fsdp",
)

from datasets import load_dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import ModelConfig, SFTConfig, SFTTrainer, TrlParser  # noqa: E402

_QWEN3_THINK_UNCONDITIONAL = re.compile(
    r"\{%-\s*if\s+loop\.last\s+or\s+\(not\s+loop\.last\s+and\s+reasoning_content\)\s*%\}"
)


def _patch_qwen3_chat_template(tokenizer) -> None:
    """Prevent Qwen3's chat template from inserting empty <think></think>
    blocks around assistant messages that have no reasoning content.

    The stock Qwen3 template unconditionally wraps the *last* assistant
    message with ``<think>\\n\\n</think>\\n\\n`` (via a ``loop.last``
    guard).  This is fine for the base model which was pretrained to
    generate ``<think>`` as its first token, but SFT on small datasets
    destroys that ability, creating a train/inference mismatch.  Replacing
    the condition with a simple ``reasoning_content`` check makes training
    targets match what ``add_generation_prompt`` produces at inference.
    """
    tpl = tokenizer.chat_template
    if not isinstance(tpl, str):
        return
    if not _QWEN3_THINK_UNCONDITIONAL.search(tpl):
        return
    patched = _QWEN3_THINK_UNCONDITIONAL.sub("{%- if reasoning_content %}", tpl)
    tokenizer.chat_template = patched


@dataclass
class ScriptArgs:
    dataset_name: str = field(metadata={"help": "Path to the training JSONL dataset"})
    eval_dataset_name: str | None = field(
        default=None,
        metadata={"help": "Path to the eval JSONL dataset (optional)"},
    )


def main(script_args: ScriptArgs, sft_config: SFTConfig, model_config: ModelConfig) -> None:
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name_or_path,
        dtype=model_config.dtype,
        attn_implementation=model_config.attn_implementation,
        trust_remote_code=model_config.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
    )
    _patch_qwen3_chat_template(tokenizer)

    train_dataset = load_dataset("json", data_files=script_args.dataset_name, split="train")
    eval_dataset = None
    if script_args.eval_dataset_name:
        eval_dataset = load_dataset("json", data_files=script_args.eval_dataset_name, split="train")

    sft_config.gradient_checkpointing_kwargs = {"use_reentrant": False}

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train()
    trainer.save_model(sft_config.output_dir)
    print(f"Model saved to {sft_config.output_dir}")


if __name__ == "__main__":
    parser = TrlParser((ScriptArgs, SFTConfig, ModelConfig))
    script_args, sft_config, model_config = parser.parse_args_and_config()
    main(script_args, sft_config, model_config)
