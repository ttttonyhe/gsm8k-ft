from __future__ import annotations

import gc
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from eval import ScriptArguments as EvalArguments
from eval import evaluate_model
from transformers import HfArgumentParser


@dataclass
class ScriptArguments:
    checkpoints_dir: str = field(metadata={"help": "Directory containing checkpoint-* subdirectories"})
    dataset_name: str = field(metadata={"help": "Held-out dataset used for checkpoint selection"})
    tokenizer_name_or_path: str = field(metadata={"help": "Tokenizer to use for all checkpoint evaluations"})
    save_path: str = field(metadata={"help": "Where to save checkpoint selection summary JSON"})
    batch_size_per_device: int = field(default=8, metadata={"help": "Evaluation batch size"})
    max_eval_samples: int | None = field(
        default=None,
        metadata={"help": "Optional limit on evaluation examples per checkpoint"},
    )
    max_prompt_length: int = field(default=1024, metadata={"help": "Maximum prompt length"})
    max_new_tokens: int = field(default=384, metadata={"help": "Maximum number of generated tokens"})
    do_sample: bool = field(default=False, metadata={"help": "Whether to sample during evaluation"})
    top_p: float = field(default=1.0, metadata={"help": "Top-p for sampling"})
    temperature: float = field(default=1.0, metadata={"help": "Sampling temperature"})
    top_k: int = field(default=50, metadata={"help": "Top-k for sampling"})
    repetition_penalty: float = field(default=1.0, metadata={"help": "Repetition penalty"})
    use_cache: bool = field(default=True, metadata={"help": "Whether to use KV cache"})
    use_chat_template: bool = field(default=True, metadata={"help": "Whether to apply the tokenizer chat template"})
    trust_remote_code: bool = field(default=False, metadata={"help": "Whether to trust remote model/tokenizer code"})
    dtype: str = field(default="bfloat16", metadata={"help": "One of: auto, bfloat16, float16, float32"})
    device_map: str = field(default="auto", metadata={"help": "Device map for model loading"})
    attn_implementation: str = field(default="flash_attention_2", metadata={"help": "Attention implementation"})
    seed: int = field(default=42, metadata={"help": "Random seed"})
    promote_best_checkpoint: bool = field(
        default=True,
        metadata={"help": "Whether to copy the best checkpoint weights/configs to the top-level checkpoints dir"},
    )


def _checkpoint_step(checkpoint_path: Path) -> int:
    suffix = checkpoint_path.name.split("-", 1)[-1]
    return int(suffix)


def _list_checkpoints(checkpoints_dir: Path) -> list[Path]:
    checkpoints = [path for path in checkpoints_dir.glob("checkpoint-*") if path.is_dir()]
    checkpoints.sort(key=_checkpoint_step)
    if not checkpoints:
        raise ValueError(f"No checkpoint-* directories found in {checkpoints_dir}")
    return checkpoints


def _evaluate_checkpoint(args: ScriptArguments, checkpoint_path: Path) -> dict[str, Any]:
    eval_args = EvalArguments(
        model_name_or_path=str(checkpoint_path),
        dataset_name=args.dataset_name,
        tokenizer_name_or_path=args.tokenizer_name_or_path,
        save_path=None,
        print_examples_during_eval=False,
        num_examples_to_print=0,
        example_preview_chars=0,
        batch_size_per_device=args.batch_size_per_device,
        max_eval_samples=args.max_eval_samples,
        max_prompt_length=args.max_prompt_length,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        top_p=args.top_p,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        use_cache=args.use_cache,
        use_chat_template=args.use_chat_template,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        seed=args.seed,
    )
    payload = evaluate_model(eval_args)
    metrics = payload["metrics"]
    metrics["checkpoint_path"] = str(checkpoint_path)
    metrics["checkpoint_step"] = _checkpoint_step(checkpoint_path)
    del payload
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def _promote_best_checkpoint(best_checkpoint: Path, checkpoints_dir: Path) -> None:
    for child in best_checkpoint.iterdir():
        if child.is_file():
            shutil.copy2(child, checkpoints_dir / child.name)


def main() -> None:
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]

    checkpoints_dir = Path(args.checkpoints_dir).resolve()
    save_path = Path(args.save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_paths = _list_checkpoints(checkpoints_dir)
    summaries = [_evaluate_checkpoint(args, checkpoint_path) for checkpoint_path in checkpoint_paths]
    best_summary = max(
        summaries,
        key=lambda summary: (summary["accuracy"], -summary["checkpoint_step"]),
    )

    if args.promote_best_checkpoint:
        _promote_best_checkpoint(Path(best_summary["checkpoint_path"]), checkpoints_dir)

    payload = {
        "config": asdict(args),
        "best_checkpoint": best_summary,
        "all_checkpoints": summaries,
    }
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
        f.write("\n")

    print(json.dumps(best_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
