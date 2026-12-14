"""GPT-2 + PEFT LoRA fine-tuning and Base vs. LoRA comparison utilities."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import CHECKPOINTS_DIR, CUSTOM_QA_DATASET_PATH


@dataclass(frozen=True)
class QAExample:
    """Single instruction-response training sample."""

    question: str
    answer: str


@dataclass(frozen=True)
class LoraRunResult:
    """Metrics, loss curve, and base-vs-LoRA comparison outputs after fine-tuning."""

    base_model_name: str
    device: str
    dataset_size: int
    trainable_params: int
    total_params: int
    trainable_percent: float
    loss_history: tuple[float, ...]
    checkpoint_dir: Path
    comparisons: tuple[tuple[str, str, str], ...]


def load_qa_dataset(path: Path = CUSTOM_QA_DATASET_PATH) -> list[QAExample]:
    """Load Q&A pairs from JSON into typed `QAExample` objects."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        QAExample(question=str(item["question"]).strip(), answer=str(item["answer"]).strip())
        for item in raw
        if item.get("question") and item.get("answer")
    ]


def format_qa_prompt(question: str, answer: str | None = None, eos_token: str = "") -> str:
    """Format a Q&A pair cleanly for causal LM training or inference."""
    prefix = f"Question: {question.strip()}\nAnswer:"
    if answer is None:
        return prefix
    return f"{prefix} {answer.strip()}{eos_token}"


class _TokenizedQADataset(Dataset):
    def __init__(self, encodings: list[dict[str, torch.Tensor]]) -> None:
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.encodings[idx]


def count_trainable_parameters(model: torch.nn.Module) -> tuple[int, int, float]:
    """Return `(trainable_params, total_params, trainable_percent)` for any PyTorch/PEFT model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return trainable, total, round(pct, 4)


def detect_compute_device() -> torch.device:
    """Use CUDA GPU when available, otherwise fall back cleanly to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_lora_config(*, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05) -> LoraConfig:
    """Create a PEFT LoRA configuration targeting GPT-2 attention projections."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["c_attn"],
        fan_in_fan_out=True,
        bias="none",
    )


def _generate_answer(
    model: Any,
    tokenizer: Any,
    question: str,
    device: torch.device,
    *,
    max_new_tokens: int = 45,
) -> str:
    prompt = format_qa_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if "Answer:" in decoded:
        return decoded.split("Answer:", maxsplit=1)[1].strip()
    return decoded.strip()


def run_lora_finetune(
    *,
    base_model_name: str = "distilgpt2",
    dataset_path: Path = CUSTOM_QA_DATASET_PATH,
    checkpoint_dir: Path = CHECKPOINTS_DIR / "gpt2-lora-qa",
    r: int = 8,
    lora_alpha: int = 16,
    epochs: int = 2,
    max_steps: int = 24,
    batch_size: int = 4,
    learning_rate: float = 5e-4,
    eval_questions: list[str] | None = None,
) -> LoraRunResult:
    """Fine-tune GPT-2/DistilGPT-2 with PEFT LoRA and compare base vs. adapted answers."""
    examples = load_qa_dataset(dataset_path)
    if not examples:
        raise ValueError(f"Dataset at {dataset_path} is empty.")

    device = detect_compute_device()
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    base_model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = build_lora_config(r=r, lora_alpha=lora_alpha)
    peft_model: PeftModel = get_peft_model(base_model, lora_config)
    peft_model.to(device)

    trainable_params, total_params, trainable_pct = count_trainable_parameters(peft_model)

    encoded_samples: list[dict[str, torch.Tensor]] = []
    for ex in examples:
        full_text = format_qa_prompt(ex.question, ex.answer, eos_token=tokenizer.eos_token or "")
        tok = tokenizer(
            full_text,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].squeeze(0)
        attention_mask = tok["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        encoded_samples.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )

    loader = DataLoader(_TokenizedQADataset(encoded_samples), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(
        (p for p in peft_model.parameters() if p.requires_grad),
        lr=learning_rate,
    )

    test_prompts = eval_questions or [
        "What is LoRA in LLM fine-tuning?",
        "What do the LoRA hyperparameters r and lora_alpha control?",
    ]

    peft_model.eval()
    base_outputs: list[str] = []
    with peft_model.disable_adapter():
        for q in test_prompts:
            base_outputs.append(_generate_answer(peft_model, tokenizer, q, device))

    peft_model.train()
    loss_history: list[float] = []
    step = 0
    for _ in range(max(1, epochs)):
        for batch in loader:
            if max_steps > 0 and step >= max_steps:
                break
            optimizer.zero_grad()
            batch_gpu = {k: v.to(device) for k, v in batch.items()}
            outputs = peft_model(**batch_gpu)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            loss_history.append(round(float(loss.detach().cpu().item()), 4))
            step += 1
        if max_steps > 0 and step >= max_steps:
            break

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))

    peft_model.eval()
    lora_outputs: list[str] = []
    for q in test_prompts:
        lora_outputs.append(_generate_answer(peft_model, tokenizer, q, device))

    comparisons = tuple(zip(test_prompts, base_outputs, lora_outputs))
    return LoraRunResult(
        base_model_name=base_model_name,
        device=str(device),
        dataset_size=len(examples),
        trainable_params=trainable_params,
        total_params=total_params,
        trainable_percent=trainable_pct,
        loss_history=tuple(loss_history),
        checkpoint_dir=checkpoint_dir,
        comparisons=comparisons,
    )
