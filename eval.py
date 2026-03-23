from __future__ import annotations

import json
import re
import textwrap
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

BUNDLE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BUNDLE_DIR / "data" / "test.json"

FINAL_ANSWER_RE = re.compile(r"####\s*(-?[$0-9.,]+)")
NUMBER_RE = re.compile(r"-?[$]?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Gsm8kExample:
    example_id: int
    question: str
    prompt_messages: list[dict[str, str]]
    reference_solution: str
    reference_answer: str


@dataclass
class ScriptArguments:
    model_name_or_path: str = field(metadata={"help": "Model or checkpoint to evaluate"})
    dataset_name: str = field(
        default=str(DEFAULT_DATASET_PATH),
        metadata={"help": "Path to a GSM8K JSON/JSONL file"},
    )
    tokenizer_name_or_path: str | None = field(
        default=None,
        metadata={"help": "Optional tokenizer path; defaults to model_name_or_path"},
    )
    prompt_prefix: str = field(
        default=(
            "Solve the following grade school math problem. Show your reasoning "
            "step by step, then end with the final answer on its own line using "
            "the format '#### <answer>'."
        ),
        metadata={"help": "Prefix used when evaluating raw GSM8K question/answer rows"},
    )
    save_path: str | None = field(
        default=None,
        metadata={"help": "Optional path to save metrics and per-example results as JSON"},
    )
    print_examples_during_eval: bool = field(
        default=True,
        metadata={"help": "Whether to print a small number of generation examples during evaluation"},
    )
    num_examples_to_print: int = field(
        default=4,
        metadata={"help": "Maximum number of generation examples to print across the whole run"},
    )
    example_preview_chars: int = field(
        default=2048,
        metadata={"help": "Maximum number of characters to print for question and generation previews"},
    )
    batch_size_per_device: int = field(
        default=8,
        metadata={"help": "Generation batch size"},
    )
    max_eval_samples: int | None = field(
        default=None,
        metadata={"help": "Optional limit on the number of evaluation samples"},
    )
    max_prompt_length: int = field(
        default=1024,
        metadata={"help": "Maximum prompt token length"},
    )
    max_new_tokens: int = field(
        default=384,
        metadata={"help": "Maximum number of new tokens to generate"},
    )
    do_sample: bool = field(default=False, metadata={"help": "Whether to sample during generation"})
    top_p: float = field(default=1.0, metadata={"help": "Top-p for sampling"})
    temperature: float = field(default=1.0, metadata={"help": "Sampling temperature"})
    top_k: int = field(default=50, metadata={"help": "Top-k for sampling"})
    repetition_penalty: float = field(default=1.0, metadata={"help": "Repetition penalty"})
    use_cache: bool = field(default=True, metadata={"help": "Whether to enable KV cache"})
    use_chat_template: bool = field(
        default=True,
        metadata={"help": "Whether to format prompts with tokenizer.apply_chat_template"},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Whether to trust remote model/tokenizer code"},
    )
    dtype: str = field(
        default="bfloat16",
        metadata={"help": "One of: auto, bfloat16, float16, float32"},
    )
    device_map: str = field(
        default="auto",
        metadata={"help": "Device map for from_pretrained; use 'none' to disable"},
    )
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "Attention implementation to request when loading the model"},
    )
    seed: int = field(default=42, metadata={"help": "Random seed"})


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item.strip())
            continue
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if text is None:
            text = item.get("content")
        if isinstance(text, str):
            parts.append(text.strip())
    return "\n".join(part for part in parts if part).strip()


def _normalize_messages(data: Any) -> list[dict[str, str]]:
    if isinstance(data, str):
        return [{"role": "user", "content": data.strip()}]
    if not isinstance(data, list):
        raise ValueError(f"Expected a string or list of messages, got {type(data)!r}")

    messages: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = _extract_text(item.get("content"))
        if not isinstance(role, str) or not content:
            continue
        messages.append({"role": role, "content": content})
    if not messages:
        raise ValueError("No usable messages found in prompt/completion entry")
    return messages


def _extract_completion_text(data: Any) -> str:
    messages = _normalize_messages(data)
    parts = [message["content"] for message in messages if message["role"] == "assistant"]
    if not parts:
        parts = [message["content"] for message in messages]
    return "\n".join(parts).strip()


def _infer_question(messages: list[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        content = message["content"].strip()
        if "Problem:" in content:
            return content.rsplit("Problem:", 1)[-1].strip()
        return content
    return ""


def _normalize_answer(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None

    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return cleaned.lower()

    if value == value.to_integral_value():
        return format(value.quantize(Decimal("1")), "f")
    return format(value.normalize(), "f").rstrip("0").rstrip(".")


def extract_final_answer(text: str) -> str | None:
    match = FINAL_ANSWER_RE.search(text)
    if match:
        return _normalize_answer(match.group(1))

    candidates = NUMBER_RE.findall(text)
    if not candidates:
        return None
    return _normalize_answer(candidates[-1])


def build_examples(dataset_name: str, prompt_prefix: str, max_eval_samples: int | None) -> list[Gsm8kExample]:
    dataset = load_dataset("json", data_files=dataset_name, split="train")
    if max_eval_samples is not None:
        dataset = dataset.select(range(min(max_eval_samples, len(dataset))))

    examples: list[Gsm8kExample] = []
    for index, row in enumerate(dataset):
        if "question" in row and "answer" in row:
            question = str(row["question"]).strip()
            reference_solution = str(row["answer"]).strip()
            prompt_messages = [
                {
                    "role": "user",
                    "content": f"{prompt_prefix}\n\nProblem: {question}",
                }
            ]
        elif "prompt" in row and "completion" in row:
            prompt_messages = _normalize_messages(row["prompt"])
            question = _infer_question(prompt_messages)
            reference_solution = _extract_completion_text(row["completion"])
        elif "messages" in row:
            all_messages = _normalize_messages(row["messages"])
            if len(all_messages) < 2:
                raise ValueError("messages dataset requires at least one prompt turn and one assistant turn")
            prompt_messages = all_messages[:-1]
            question = _infer_question(prompt_messages)
            reference_solution = all_messages[-1]["content"]
        else:
            raise ValueError(f"Unsupported GSM8K row format: {sorted(row.keys())}")

        reference_answer = extract_final_answer(reference_solution)
        if reference_answer is None:
            raise ValueError(f"Could not extract a GSM8K answer from reference example {index}")

        examples.append(
            Gsm8kExample(
                example_id=index,
                question=question,
                prompt_messages=prompt_messages,
                reference_solution=reference_solution,
                reference_answer=reference_answer,
            )
        )
    return examples


def _build_prompt_text(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    *,
    use_chat_template: bool,
) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass

    if len(messages) == 1 and messages[0]["role"] == "user":
        return messages[0]["content"]

    lines = [f"{message['role'].capitalize()}: {message['content']}" for message in messages]
    lines.append("Assistant:")
    return "\n\n".join(lines)


def _resolve_torch_dtype(name: str) -> str | torch.dtype:
    if name == "auto":
        return "auto"
    if not hasattr(torch, name):
        raise ValueError(f"Unsupported dtype: {name}")
    return getattr(torch, name)


def _build_print_indices(total_examples: int, num_examples_to_print: int) -> set[int]:
    if total_examples <= 0 or num_examples_to_print <= 0:
        return set()
    if num_examples_to_print >= total_examples:
        return set(range(total_examples))
    if num_examples_to_print == 1:
        return {0}
    return {round(idx * (total_examples - 1) / (num_examples_to_print - 1)) for idx in range(num_examples_to_print)}


def _preview_text(text: str, max_chars: int) -> str:
    flattened = " ".join(text.split())
    if max_chars <= 0:
        return flattened
    return textwrap.shorten(flattened, width=max_chars, placeholder="...")


def _print_generation_example(
    *,
    printed_index: int,
    total_prints: int,
    example: Gsm8kExample,
    generated_text: str,
    predicted_answer: str | None,
    is_correct: bool,
    running_accuracy: float,
    example_preview_chars: int,
) -> None:
    tqdm.write(
        "\n".join(
            [
                (
                    f"[generation example {printed_index}/{total_prints}] "
                    f"sample={example.example_id} running_accuracy={running_accuracy:.2%}"
                ),
                f"question: {_preview_text(example.question, example_preview_chars)}",
                f"predicted_answer: {predicted_answer}",
                f"reference_answer: {example.reference_answer}",
                f"correct: {is_correct}",
                f"generation: {_preview_text(generated_text, example_preview_chars)}",
            ]
        )
    )


def evaluate_model(args: ScriptArguments) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    examples = build_examples(
        dataset_name=args.dataset_name,
        prompt_prefix=args.prompt_prefix,
        max_eval_samples=args.max_eval_samples,
    )

    tokenizer_name_or_path = args.tokenizer_name_or_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path,
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define either pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    device_map = None if args.device_map.lower() == "none" else args.device_map
    torch_dtype = _resolve_torch_dtype(args.dtype)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map=device_map,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
        use_cache=args.use_cache,
    )
    model.eval()
    model_device = next(model.parameters()).device

    all_results: list[dict[str, Any]] = []
    total_correct = 0
    unparsable = 0
    example_print_indices = _build_print_indices(
        total_examples=len(examples),
        num_examples_to_print=args.num_examples_to_print if args.print_examples_during_eval else 0,
    )
    total_example_prints = len(example_print_indices)
    printed_examples = 0
    prompt_texts = [
        _build_prompt_text(
            tokenizer,
            example.prompt_messages,
            use_chat_template=args.use_chat_template,
        )
        for example in examples
    ]

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "use_cache": args.use_cache,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": args.repetition_penalty,
    }
    if args.do_sample:
        generation_kwargs["top_p"] = args.top_p
        generation_kwargs["temperature"] = args.temperature
        generation_kwargs["top_k"] = args.top_k

    start_time = time.time()
    with torch.inference_mode():
        for start in tqdm(range(0, len(examples), args.batch_size_per_device), desc="Evaluating GSM8K"):
            end = min(start + args.batch_size_per_device, len(examples))
            batch_examples = examples[start:end]
            batch_prompts = prompt_texts[start:end]

            tokenized = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_prompt_length,
            )
            tokenized = {key: value.to(model_device) for key, value in tokenized.items()}

            outputs = model.generate(**tokenized, **generation_kwargs)
            padded_input_length = tokenized["input_ids"].shape[1]
            generated_token_ids = outputs[:, padded_input_length:]
            generated_texts = tokenizer.batch_decode(
                generated_token_ids,
                skip_special_tokens=True,
            )

            for batch_offset, (example, generated_text) in enumerate(zip(batch_examples, generated_texts)):
                global_example_index = start + batch_offset
                predicted_answer = extract_final_answer(generated_text)
                is_correct = predicted_answer == example.reference_answer
                if predicted_answer is None:
                    unparsable += 1
                total_correct += int(is_correct)
                running_total = len(all_results) + 1
                running_accuracy = total_correct / running_total
                all_results.append(
                    {
                        "example_id": example.example_id,
                        "question": example.question,
                        "reference_answer": example.reference_answer,
                        "predicted_answer": predicted_answer,
                        "correct": is_correct,
                        "prediction_text": generated_text,
                    }
                )
                if global_example_index in example_print_indices:
                    printed_examples += 1
                    _print_generation_example(
                        printed_index=printed_examples,
                        total_prints=total_example_prints,
                        example=example,
                        generated_text=generated_text,
                        predicted_answer=predicted_answer,
                        is_correct=is_correct,
                        running_accuracy=running_accuracy,
                        example_preview_chars=args.example_preview_chars,
                    )

    elapsed_seconds = time.time() - start_time
    total_examples = len(examples)
    metrics = {
        "model_name_or_path": args.model_name_or_path,
        "dataset_name": args.dataset_name,
        "total_examples": total_examples,
        "correct": total_correct,
        "accuracy": (total_correct / total_examples) if total_examples else 0.0,
        "unparsable": unparsable,
        "elapsed_seconds": elapsed_seconds,
    }
    return {
        "config": asdict(args),
        "metrics": metrics,
        "results": all_results,
    }


def maybe_save_results(save_path: str | None, payload: dict[str, Any]) -> None:
    if save_path is None:
        return

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
        f.write("\n")


def main() -> None:
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    payload = evaluate_model(args)
    maybe_save_results(args.save_path, payload)
    print(json.dumps(payload["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
