"""Fine-tuning LoRA de Qwen/Qwen2.5-1.5B-Instruct pour classer des tâches de maintenance.

Le modèle produit un objet JSON avec trois champs : category, priorite, bloquant.

Étapes :
1. Évaluer le modèle de base sur validation.jsonl.
2. Entraîner un adaptateur LoRA sur train.jsonl (SFT).
3. Enregistrer l'adaptateur, puis le recharger avec le modèle de base.
4. Évaluer le modèle adapté sur validation.jsonl et comparer avec le modèle de base.
5. Fusionner l'adaptateur avec le modèle de base et sauvegarder le modèle fusionné.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FIELDS = ("category", "priorite", "bloquant")
CATEGORIES = ("plomberie", "electricite", "climatisation", "mecanique", "securite", "informatique")
PRIORITES = ("basse", "moyenne", "haute", "critique")
SYSTEM_PROMPT = (
    "Classe la demande de maintenance. Réponds uniquement par un objet JSON valide : "
    '{"category": plomberie|electricite|climatisation|mecanique|securite|informatique, '
    '"priorite": basse|moyenne|haute|critique, "bloquant": true|false}. '
    "Aucun texte autour du JSON."
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def target_dict(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "category": example["category"],
        "priorite": example["priorite"],
        "bloquant": bool(example["bloquant"]),
    }


def build_messages(description: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Description de la tâche : {description}"},
    ]


def parse_prediction(text: str) -> dict[str, Any]:
    """Extrait le premier objet JSON de la réponse et normalise ses champs."""
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return {"category": None, "priorite": None, "bloquant": None, "json_valid": False}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"category": None, "priorite": None, "bloquant": None, "json_valid": False}
    if not isinstance(payload, dict):
        return {"category": None, "priorite": None, "bloquant": None, "json_valid": False}
    category = payload.get("category")
    priorite = payload.get("priorite")
    bloquant = payload.get("bloquant")
    if isinstance(category, str):
        category = category.strip().lower()
    if isinstance(priorite, str):
        priorite = priorite.strip().lower()
        priorite = priorite.replace("é", "e").replace("è", "e")
    if isinstance(bloquant, str):
        bloquant = bloquant.strip().lower() in {"true", "vrai", "oui", "1"}
    elif not isinstance(bloquant, bool):
        bloquant = None
    return {
        "category": category if category in CATEGORIES else None,
        "priorite": priorite if priorite in PRIORITES else None,
        "bloquant": bloquant,
        "json_valid": True,
    }


def build_prompt(tokenizer: Any, description: str) -> str:
    return tokenizer.apply_chat_template(
        build_messages(description),
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    max_new_tokens: int = 48,
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch

    model.eval()
    per_sample: list[dict[str, Any]] = []
    field_correct = {field: 0 for field in FIELDS}
    json_valid = 0
    exact = 0
    started = time.time()
    original_padding_side = tokenizer.padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            prompts = [build_prompt(tokenizer, example["description"]) for example in batch]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            input_length = inputs["input_ids"].shape[1]
            for row, example in enumerate(batch):
                output_ids = generated[row][input_length:]
                raw_output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
                prediction = parse_prediction(raw_output)
                expected = target_dict(example)
                json_valid += int(prediction["json_valid"])
                matches = {
                    field: prediction[field] is not None and prediction[field] == expected[field]
                    for field in FIELDS
                }
                for field in FIELDS:
                    field_correct[field] += int(matches[field])
                sample_exact = all(matches.values())
                exact += int(sample_exact)
                per_sample.append(
                    {
                        "description": example["description"],
                        "expected": expected,
                        "prediction": {field: prediction[field] for field in FIELDS},
                        "raw_output": raw_output,
                        "exact_match": sample_exact,
                    }
                )
            done = min(start + batch_size, len(examples))
            print(f"  évaluation {done}/{len(examples)}", flush=True)
    tokenizer.padding_side = original_padding_side
    model.train()
    total = max(len(examples), 1)
    metrics = {
        "samples": len(examples),
        "json_valid_rate": json_valid / total,
        "exact_match_rate": exact / total,
        "field_accuracy": {field: field_correct[field] / total for field in FIELDS},
        "duration_seconds": round(time.time() - started, 1),
    }
    return {"metrics": metrics, "samples": per_sample}


def tokenize_example(tokenizer: Any, example: dict[str, Any], max_length: int) -> dict[str, list[int]]:
    prompt = build_prompt(tokenizer, example["description"])
    full_messages = build_messages(example["description"]) + [
        {
            "role": "assistant",
            "content": json.dumps(target_dict(example), ensure_ascii=False),
        }
    ]
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    full_ids = full_ids[:max_length]
    labels = list(full_ids)
    for position in range(min(len(prompt_ids), len(labels))):
        labels[position] = -100
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def train_adapter(
    tokenizer: Any,
    train_examples: list[dict[str, Any]],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    print("Chargement du modèle de base quantifié en 4 bits pour l'entraînement...", flush=True)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quantization_config,
        device_map={"": "cpu"},
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )
    model.config.use_cache = False
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenized = [tokenize_example(tokenizer, example, args.max_seq_length) for example in train_examples]
    tokenized = [item for item in tokenized if any(label != -100 for label in item["labels"])]
    print(f"Exemples d'entraînement tokenisés : {len(tokenized)}", flush=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_state"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        bf16=False,
        fp16=False,
        optim="adamw_torch",
        dataloader_pin_memory=False,
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    del trainer, model
    import gc

    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def load_quantized_model(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quantization_config,
        device_map={"": "cpu"},
    )
    return model, tokenizer


def evaluate_base(args: argparse.Namespace, validation: list[dict[str, Any]]) -> dict[str, Any]:
    print("Chargement du modèle de base pour l'évaluation...", flush=True)
    model, tokenizer = load_quantized_model(args)
    result = evaluate(model, tokenizer, validation, args.max_new_tokens, args.eval_batch_size)
    del model
    import gc

    gc.collect()
    return result


def evaluate_adapter(args: argparse.Namespace, validation: list[dict[str, Any]]) -> dict[str, Any]:
    import gc
    from peft import PeftModel

    print("Rechargement du modèle de base avec l'adaptateur LoRA...", flush=True)
    base_model, tokenizer = load_quantized_model(args)
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    result = evaluate(model, tokenizer, validation, args.max_new_tokens, args.eval_batch_size)
    del model, base_model
    gc.collect()
    return result


def merge_adapter(args: argparse.Namespace) -> None:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Fusion de l'adaptateur LoRA avec le modèle de base...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    merged = model.merge_and_unload()
    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.merged_dir))
    print(f"Modèle fusionné sauvegardé dans {args.merged_dir}", flush=True)
    del merged, model, base_model
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def print_comparison(base: dict[str, Any], adapted: dict[str, Any]) -> None:
    print("\nComparaison sur validation.jsonl")
    header = f"{'Métrique':<24}{'Base':>10}{'LoRA':>10}{'Écart':>10}"
    print(header)
    print("-" * len(header))
    rows = [
        ("JSON valide", base["json_valid_rate"], adapted["json_valid_rate"]),
        ("Exactitude complète", base["exact_match_rate"], adapted["exact_match_rate"]),
    ]
    for field in FIELDS:
        rows.append(
            (f"Exactitude {field}", base["field_accuracy"][field], adapted["field_accuracy"][field])
        )
    for label, base_value, adapted_value in rows:
        print(f"{label:<24}{base_value:>10.3f}{adapted_value:>10.3f}{adapted_value - base_value:>+10.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--train-file", type=Path, default=ROOT / "train.jsonl")
    parser.add_argument("--validation-file", type=Path, default=ROOT / "validation.jsonl")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "models" / "lora_adapter")
    parser.add_argument("--merged-dir", type=Path, default=ROOT / "models" / "qwen2.5-1.5b-instruct-lora-merged")
    parser.add_argument("--results-file", type=Path, default=ROOT / "outputs" / "finetuning_results.json")
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 = tous les exemples")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="0 = tous les exemples")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=10, help="0 = threads PyTorch par défaut")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=176)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Moins de mémoire, mais environ deux fois plus lent")
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_examples = load_jsonl(args.train_file)
    validation_examples = load_jsonl(args.validation_file)
    if args.max_train_samples > 0:
        train_examples = train_examples[: args.max_train_samples]
    if args.max_eval_samples > 0:
        validation_examples = validation_examples[: args.max_eval_samples]
    print(
        f"Jeu de données : {len(train_examples)} entraînement, "
        f"{len(validation_examples)} validation",
        flush=True,
    )

    args.results_file.parent.mkdir(parents=True, exist_ok=True)
    base_result = evaluate_base(args, validation_examples)
    print("Résultats modèle de base :", json.dumps(base_result["metrics"], ensure_ascii=False))
    args.results_file.with_name("base_eval.json").write_text(
        json.dumps(base_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_adapter(tokenizer, train_examples, args.adapter_dir, args)

    adapted_result = evaluate_adapter(args, validation_examples)
    print("Résultats modèle adapté :", json.dumps(adapted_result["metrics"], ensure_ascii=False))
    args.results_file.with_name("adapted_eval.json").write_text(
        json.dumps(adapted_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print_comparison(base_result["metrics"], adapted_result["metrics"])

    if not args.skip_merge:
        merge_adapter(args)

    args.results_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": args.model_name,
        "train_file": str(args.train_file),
        "validation_file": str(args.validation_file),
        "adapter_dir": str(args.adapter_dir),
        "merged_dir": None if args.skip_merge else str(args.merged_dir),
        "base": base_result,
        "adapted": adapted_result,
        "comparison": {
            "json_valid_rate_delta": adapted_result["metrics"]["json_valid_rate"]
            - base_result["metrics"]["json_valid_rate"],
            "exact_match_rate_delta": adapted_result["metrics"]["exact_match_rate"]
            - base_result["metrics"]["exact_match_rate"],
            "field_accuracy_delta": {
                field: adapted_result["metrics"]["field_accuracy"][field]
                - base_result["metrics"]["field_accuracy"][field]
                for field in FIELDS
            },
        },
    }
    args.results_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Résultats enregistrés dans {args.results_file}", flush=True)


if __name__ == "__main__":
    main()
