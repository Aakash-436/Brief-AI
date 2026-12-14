"""Week 3 Task 1: Fine-Tune DistilGPT-2 / GPT-2 on Custom Q&A Dataset Using LoRA (PEFT)."""

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.lora_finetuner import run_lora_finetune  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning Demo for GPT-2 / DistilGPT-2")
    parser.add_argument("--model", default="distilgpt2", help="Base Hugging Face model (distilgpt2 or gpt2)")
    parser.add_argument("--r", type=int, default=8, help="LoRA rank r")
    parser.add_argument("--alpha", type=int, default=16, help="LoRA scaling alpha")
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs")
    parser.add_argument("--max-steps", type=int, default=20, help="Max gradient steps for quick demo")
    args = parser.parse_args()

    result = run_lora_finetune(
        base_model_name=args.model,
        r=args.r,
        lora_alpha=args.alpha,
        epochs=args.epochs,
        max_steps=args.max_steps,
    )

    print(f"Base Model        : {result.base_model_name}")
    print(f"Compute Device    : {result.device}")
    print(f"Dataset Examples  : {result.dataset_size}")
    print(
        f"Trainable Params  : {result.trainable_params:,} / {result.total_params:,} "
        f"({result.trainable_percent}%)"
    )
    print(f"Loss Progression  : {list(result.loss_history)}")
    print(f"Saved Checkpoint  : {result.checkpoint_dir}\n")

    for idx, (question, base_ans, lora_ans) in enumerate(result.comparisons, start=1):
        print(f"=== Evaluation Prompt {idx}: {question} ===")
        print(f"[Base {result.base_model_name}] -> {base_ans}")
        print(f"[LoRA Fine-Tuned] -> {lora_ans}\n")


if __name__ == "__main__":
    main()
