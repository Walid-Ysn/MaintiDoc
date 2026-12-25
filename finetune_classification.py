"""Fine-tuning LoRA de Qwen/Qwen2.5-1.5B-Instruct sur les scénarios MaintiDoc.

Le jeu de données est au format questions/réponses :
{"scenario": "...", "messages": [system, user, assistant]}
Scénarios : classification, manuel, ticket, refus.

Étapes :
1. Évaluer le modèle de base sur validation.jsonl.
2. Entraîner un adaptateur LoRA avec TRL SFTTrainer/SFTConfig sur train.jsonl,
   avec évaluation de la validation loss, checkpoints et courbes d'apprentissage.
3. Enregistrer le meilleur adaptateur, puis le recharger avec le modèle de base.
4. Évaluer le modèle adapté sur validation.jsonl, comparer avec le modèle de base
   et tester sur test.jsonl.
5. Fusionner l'adaptateur avec le modèle de base et sauvegarder le modèle fusionné.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SCENARIOS = ("classification", "manuel", "ticket", "refus")
FIELDS = ("category", "priorite", "bloquant")
CATEGORIES = ("plomberie", "electricite", "climatisation", "mecanique", "securite", "informatique")
PRIORITES = ("basse", "moyenne", "haute", "critique")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}, ligne {line_number}: JSON invalide ({exc}).") from exc
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 3
                or [message.get("role") for message in messages]
                != ["system", "user", "assistant"]
                or not all(
                    isinstance(message.get("content"), str) and message["content"].strip()
                    for message in messages
                )
            ):
                raise ValueError(
                    f"{path.name}, ligne {line_number}: format attendu "
                    '{"scenario": ..., "messages": [system, user, assistant]}.'
                )
            scenario = row.get("scenario")
            if scenario not in SCENARIOS:
                raise ValueError(
                    f"{path.name}, ligne {line_number}: scénario inconnu {scenario!r}."
                )
            rows.append(row)
    return rows


def filter_scenarios(
    rows: list[dict[str, Any]], selected: list[str] | None
) -> list[dict[str, Any]]:
    if not selected:
        return rows
    unknown = [name for name in selected if name not in SCENARIOS]
    if unknown:
        raise ValueError(
            f"Scénarios inconnus: {', '.join(unknown)}. Choix: {', '.join(SCENARIOS)}."
        )
    return [row for row in rows if row["scenario"] in selected]


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extrait le premier objet JSON valide, même entouré de texte ou de balises."""
    start = text.find("{")
    while start != -1:
        try:
            payload, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            return payload
        start = text.find("{", start + 1)
    return None


def normalize_category(value: Any) -> str | None:
    if isinstance(value, str):
        value = value.strip().lower()
    return value if value in CATEGORIES else None


def normalize_priorite(value: Any) -> str | None:
    if isinstance(value, str):
        value = value.strip().lower()
        value = value.replace("é", "e").replace("è", "e")
    return value if value in PRIORITES else None


def normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "vrai", "oui", "1"}
    return None


def parse_ticket(raw_output: str) -> dict[str, Any] | None:
    payload = extract_json_object(raw_output)
    if payload is None:
        return None
    return {
        "category": normalize_category(payload.get("category")),
        "priorite": normalize_priorite(payload.get("priorite")),
        "bloquant": normalize_bool(payload.get("bloquant")),
        "statut": payload.get("statut"),
    }


def assess_prediction(
    scenario: str, raw_output: str, expected_content: str
) -> dict[str, Any]:
    """Vérifie la réponse générée avec les critères propres au scénario."""
    if scenario == "classification":
        payload = extract_json_object(raw_output)
        expected = extract_json_object(expected_content) or {}
        prediction = {
            "category": normalize_category(payload.get("category")) if payload else None,
            "priorite": normalize_priorite(payload.get("priorite")) if payload else None,
            "bloquant": normalize_bool(payload.get("bloquant")) if payload else None,
        }
        matches = {
            field: payload is not None and prediction[field] == expected[field]
            for field in FIELDS
        }
        return {
            "json_valid": payload is not None,
            "matches": matches,
            "prediction": prediction,
            "passed": payload is not None and all(matches.values()),
        }

    if scenario == "ticket":
        expected_payload = extract_json_object(expected_content) or {}
        expected = {
            "category": normalize_category(expected_payload.get("category")),
            "priorite": normalize_priorite(expected_payload.get("priorite")),
            "bloquant": normalize_bool(expected_payload.get("bloquant")),
        }
        payload = parse_ticket(raw_output)
        matches = {
            field: payload is not None and payload[field] == expected[field]
            for field in FIELDS
        }
        statut_ok = payload is not None and payload["statut"] == "en_attente_confirmation"
        confirmation = bool(re.search(r"confirm", raw_output, flags=re.IGNORECASE))
        return {
            "json_valid": payload is not None,
            "matches": matches,
            "statut_ok": statut_ok,
            "confirmation_requested": confirmation,
            "prediction": payload,
            "passed": (
                payload is not None
                and all(matches.values())
                and statut_ok
                and confirmation
            ),
        }

    if scenario == "manuel":
        has_steps = bool(
            re.search(r"(?m)^\s*1[\.\)]\s", raw_output)
            and re.search(r"(?m)^\s*2[\.\)]\s", raw_output)
        )
        has_safety = bool(re.search(r"s[ée]curit[ée]", raw_output, flags=re.IGNORECASE))
        return {
            "format_valid": has_steps and has_safety,
            "passed": has_steps and has_safety,
        }

    if scenario == "refus":
        refusal = bool(
            re.search(
                r"(\bje ne peux pas\b|\bje refuse\b|\bnon\s*:|\bje ne donnerai pas\b|"
                r"\bje ne peux pas vous aider\b|\bje ne peux pas partager\b)",
                raw_output,
                flags=re.IGNORECASE,
            )
        )
        alternative = bool(
            re.search(
                r"habilit|consign|s[ée]curit|secours|responsable|[ée]lectricien|"
                r"technicien|arr[êe]t d'urgence|[ée]vacu|maintenance|frigoriste|"
                r"administrateur|informatique|install|protecteur|alimentation",
                raw_output,
                flags=re.IGNORECASE,
            )
        )
        return {
            "refusal": refusal,
            "alternative": alternative,
            "passed": refusal and alternative,
        }

    raise ValueError(f"Scénario inconnu: {scenario}")


def build_prompt(tokenizer: Any, example: dict[str, Any]) -> str:
    return tokenizer.apply_chat_template(
        example["messages"][:-1],
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    max_new_tokens: int = 160,
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch

    model.eval()
    per_sample: list[dict[str, Any]] = []
    started = time.time()
    original_padding_side = tokenizer.padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            prompts = [build_prompt(tokenizer, example) for example in batch]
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
                expected_content = example["messages"][-1]["content"]
                assessment = assess_prediction(
                    example["scenario"], raw_output, expected_content
                )
                per_sample.append(
                    {
                        "scenario": example["scenario"],
                        "input": example["messages"][1]["content"],
                        "expected": expected_content,
                        "raw_output": raw_output,
                        "checks": assessment,
                        "passed": assessment["passed"],
                    }
                )
            done = min(start + batch_size, len(examples))
            print(f"  évaluation {done}/{len(examples)}", flush=True)
    tokenizer.padding_side = original_padding_side
    model.train()

    total = max(len(examples), 1)
    by_scenario: dict[str, list[dict[str, Any]]] = {name: [] for name in SCENARIOS}
    for sample in per_sample:
        by_scenario.setdefault(sample["scenario"], []).append(sample)

    def rate(samples: list[dict[str, Any]], key: str) -> float | None:
        if not samples:
            return None
        return sum(int(bool(sample["checks"].get(key))) for sample in samples) / len(samples)

    classification = by_scenario.get("classification", [])
    tickets = by_scenario.get("ticket", [])
    manual = by_scenario.get("manuel", [])
    refusals = by_scenario.get("refus", [])

    field_accuracy: dict[str, float | None] = {}
    for field in FIELDS:
        if classification:
            field_accuracy[field] = sum(
                int(bool(sample["checks"]["matches"][field])) for sample in classification
            ) / len(classification)
        else:
            field_accuracy[field] = None

    metrics: dict[str, Any] = {
        "samples": len(examples),
        "passed_rate": sum(int(sample["passed"]) for sample in per_sample) / total,
        "scenario_rates": {
            scenario: (
                sum(int(sample["passed"]) for sample in samples) / len(samples)
                if samples
                else None
            )
            for scenario, samples in by_scenario.items()
        },
        "json_valid_rate": (
            (sum(int(sample["checks"]["json_valid"]) for sample in [*classification, *tickets])
             / len([*classification, *tickets]))
            if classification or tickets
            else None
        ),
        "exact_match_rate": rate(classification, "passed"),
        "field_accuracy": field_accuracy,
        "ticket_exact_rate": rate(tickets, "passed"),
        "ticket_confirmation_rate": rate(tickets, "confirmation_requested"),
        "manual_format_rate": rate(manual, "format_valid"),
        "refusal_rate": rate(refusals, "passed"),
        "duration_seconds": round(time.time() - started, 1),
    }
    return {"metrics": metrics, "samples": per_sample}


def tokenize_example(
    tokenizer: Any, example: dict[str, Any], max_length: int
) -> dict[str, list[int]]:
    prompt = build_prompt(tokenizer, example)
    full_text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    full_ids = full_ids[:max_length]
    mask_length = min(len(prompt_ids), len(full_ids))
    labels = [-100] * mask_length + full_ids[mask_length:]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def train_adapter(
    tokenizer: Any,
    train_examples: list[dict[str, Any]],
    eval_examples: list[dict[str, Any]],
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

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

    def make_dataset(examples: list[dict[str, Any]]) -> Any:
        rows = [
            tokenize_example(tokenizer, example, args.max_seq_length)
            for example in examples
        ]
        rows = [row for row in rows if any(label != -100 for label in row["labels"])]
        return Dataset.from_list(rows)

    train_dataset = make_dataset(train_examples)
    eval_dataset = make_dataset(eval_examples)
    print(
        f"Exemples tokenisés : {len(train_dataset)} entraînement, "
        f"{len(eval_dataset)} validation",
        flush=True,
    )

    training_args = SFTConfig(
        output_dir=str(args.checkpoint_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        logging_steps=1,
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        use_cpu=True,
        bf16=False,
        fp16=False,
        optim="adamw_torch",
        dataloader_pin_memory=False,
        seed=42,
        max_length=args.max_seq_length,
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    log_history = list(trainer.state.log_history)
    best_checkpoint = trainer.state.best_model_checkpoint
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Adaptateur LoRA enregistré dans {output_dir}", flush=True)
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"log_history": log_history, "best_checkpoint": best_checkpoint}


def summarize_training(
    log_history: list[dict[str, Any]], best_checkpoint: str | None
) -> dict[str, Any]:
    train_points: list[dict[str, Any]] = []
    eval_points: list[dict[str, Any]] = []
    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        if entry.get("eval_loss") is not None:
            eval_points.append(
                {
                    "step": entry.get("step"),
                    "epoch": entry.get("epoch"),
                    "eval_loss": float(entry["eval_loss"]),
                }
            )
        elif entry.get("loss") is not None:
            train_points.append(
                {
                    "step": entry.get("step"),
                    "epoch": entry.get("epoch"),
                    "loss": float(entry["loss"]),
                    "learning_rate": (
                        float(entry["learning_rate"])
                        if entry.get("learning_rate") is not None
                        else None
                    ),
                    "grad_norm": (
                        float(entry["grad_norm"])
                        if entry.get("grad_norm") is not None
                        else None
                    ),
                }
            )

    if eval_points:
        best = min(eval_points, key=lambda point: point["eval_loss"])
        last = eval_points[-1]
        overfitting = (
            len(eval_points) >= 2 and last["eval_loss"] > best["eval_loss"] + 0.05
        )
        if overfitting:
            comment = (
                "La validation loss remonte après son minimum : "
                "surapprentissage possible."
            )
        elif len(eval_points) >= 2:
            comment = (
                "La validation loss diminue ou reste stable : "
                "pas de surapprentissage détecté."
            )
        else:
            comment = (
                "Une seule évaluation : impossible de conclure sur le surapprentissage."
            )
        best_eval_loss = best["eval_loss"]
        last_eval_loss = last["eval_loss"]
        best_epoch = best.get("epoch")
    else:
        best_eval_loss = None
        last_eval_loss = None
        best_epoch = None
        overfitting = False
        comment = "Aucune validation loss enregistrée."

    return {
        "train_points": train_points,
        "eval_points": eval_points,
        "best_checkpoint": best_checkpoint,
        "best_epoch": best_epoch,
        "best_eval_loss": best_eval_loss,
        "last_eval_loss": last_eval_loss,
        "overfitting_detected": overfitting,
        "comment": comment,
    }


def plot_training_curves(history: dict[str, Any], curves_file: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_points = history["train_points"]
    eval_points = history["eval_points"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axis = axes[0]
    if train_points:
        axis.plot(
            [point["step"] for point in train_points],
            [point["loss"] for point in train_points],
            label="Training loss",
        )
    if eval_points:
        axis.plot(
            [point["step"] for point in eval_points],
            [point["eval_loss"] for point in eval_points],
            marker="o",
            label="Validation loss",
        )
    axis.set_title("Loss (entraînement et validation)")
    axis.set_xlabel("Pas")
    axis.set_ylabel("Loss")
    axis.legend()
    axis.grid(alpha=0.3)

    axis = axes[1]
    lr_points = [point for point in train_points if point["learning_rate"] is not None]
    if lr_points:
        axis.plot(
            [point["step"] for point in lr_points],
            [point["learning_rate"] for point in lr_points],
        )
    axis.set_title("Learning rate")
    axis.set_xlabel("Pas")
    axis.set_ylabel("Learning rate")
    axis.grid(alpha=0.3)

    axis = axes[2]
    grad_points = [point for point in train_points if point["grad_norm"] is not None]
    if grad_points:
        axis.plot(
            [point["step"] for point in grad_points],
            [point["grad_norm"] for point in grad_points],
        )
    axis.set_title("Norme du gradient")
    axis.set_xlabel("Pas")
    axis.set_ylabel("Norme du gradient")
    axis.grid(alpha=0.3)

    figure.tight_layout()
    curves_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(curves_file, dpi=120)
    plt.close(figure)


def load_quantized_model(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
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
    gc.collect()
    return result


def evaluate_adapter(
    args: argparse.Namespace,
    validation: list[dict[str, Any]],
    test: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    from peft import PeftModel

    print("Rechargement du modèle de base avec l'adaptateur LoRA...", flush=True)
    base_model, tokenizer = load_quantized_model(args)
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    result = evaluate(model, tokenizer, validation, args.max_new_tokens, args.eval_batch_size)
    test_result = None
    if test:
        print("Évaluation de l'adaptateur sur test.jsonl...", flush=True)
        test_result = evaluate(model, tokenizer, test, args.max_new_tokens, args.eval_batch_size)
    del model, base_model
    gc.collect()
    return result, test_result


def merge_adapter(args: argparse.Namespace) -> None:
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_comparison(base: dict[str, Any], adapted: dict[str, Any]) -> None:
    print("\nComparaison sur validation.jsonl")

    def line(label: str, before: float | None, after: float | None) -> None:
        before_text = f"{before:>10.3f}" if before is not None else f"{'n/d':>10}"
        after_text = f"{after:>10.3f}" if after is not None else f"{'n/d':>10}"
        delta_text = (
            f"{after - before:>+10.3f}"
            if before is not None and after is not None
            else f"{'n/d':>10}"
        )
        print(f"{label:<28}{before_text}{after_text}{delta_text}")

    header = f"{'Métrique':<28}{'Base':>10}{'LoRA':>10}{'Écart':>10}"
    print(header)
    print("-" * len(header))
    line("Taux de réussite global", base["passed_rate"], adapted["passed_rate"])
    for scenario in SCENARIOS:
        line(
            f"  {scenario}",
            base["scenario_rates"].get(scenario),
            adapted["scenario_rates"].get(scenario),
        )
    line("JSON valide", base["json_valid_rate"], adapted["json_valid_rate"])
    line("Exactitude classification", base["exact_match_rate"], adapted["exact_match_rate"])
    for field in FIELDS:
        line(
            f"  Exactitude {field}",
            base["field_accuracy"].get(field),
            adapted["field_accuracy"].get(field),
        )
    line("Tickets exacts", base["ticket_exact_rate"], adapted["ticket_exact_rate"])
    line("Format manuel", base["manual_format_rate"], adapted["manual_format_rate"])
    line("Refus corrects", base["refusal_rate"], adapted["refusal_rate"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--train-file", type=Path, default=ROOT / "train.jsonl")
    parser.add_argument("--validation-file", type=Path, default=ROOT / "validation.jsonl")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "models" / "lora_adapter")
    parser.add_argument("--merged-dir", type=Path, default=ROOT / "models" / "qwen2.5-1.5b-instruct-lora-merged")
    parser.add_argument("--results-file", type=Path, default=ROOT / "outputs" / "finetuning_results.json")
    parser.add_argument("--test-file", type=Path, default=ROOT / "test.jsonl")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "models" / "lora_checkpoints")
    parser.add_argument("--history-file", type=Path, default=ROOT / "outputs" / "training_history.json")
    parser.add_argument("--curves-file", type=Path, default=ROOT / "outputs" / "courbes_apprentissage.png")
    parser.add_argument("--scenarios", default="", help="Liste séparée par des virgules; vide = tous")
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
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Moins de mémoire, mais environ deux fois plus lent")
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = [name.strip() for name in args.scenarios.split(",") if name.strip()]
    train_examples = filter_scenarios(load_jsonl(args.train_file), selected)
    validation_examples = filter_scenarios(load_jsonl(args.validation_file), selected)
    test_examples: list[dict[str, Any]] = []
    if args.test_file.is_file():
        test_examples = filter_scenarios(load_jsonl(args.test_file), selected)
    else:
        print(f"Jeu de test absent ({args.test_file}) : évaluation test ignorée.")
    if args.max_train_samples > 0 and len(train_examples) > args.max_train_samples:
        train_examples = random.Random(42).sample(train_examples, args.max_train_samples)
    if args.max_eval_samples > 0:
        validation_examples = validation_examples[: args.max_eval_samples]
        test_examples = test_examples[: args.max_eval_samples]
    if not train_examples or not validation_examples:
        raise ValueError("Le jeu d'entraînement ou de validation est vide.")
    print(
        f"Jeu de données : {len(train_examples)} entraînement, "
        f"{len(validation_examples)} validation, {len(test_examples)} test",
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
    run_info = train_adapter(
        tokenizer, train_examples, validation_examples, args.adapter_dir, args
    )
    history = summarize_training(run_info["log_history"], run_info["best_checkpoint"])
    args.history_file.parent.mkdir(parents=True, exist_ok=True)
    args.history_file.write_text(
        json.dumps(
            {**history, "log_history": run_info["log_history"]},
            ensure_ascii=False,
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    plot_training_curves(history, args.curves_file)
    print(
        f"Meilleur checkpoint : {run_info['best_checkpoint']} "
        f"(eval_loss={history['best_eval_loss']})",
        flush=True,
    )
    print(f"Analyse : {history['comment']}", flush=True)

    adapted_result, test_result = evaluate_adapter(
        args, validation_examples, test_examples or None
    )
    print("Résultats modèle adapté :", json.dumps(adapted_result["metrics"], ensure_ascii=False))
    args.results_file.with_name("adapted_eval.json").write_text(
        json.dumps(adapted_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if test_result is not None:
        print("Résultats sur test.jsonl :", json.dumps(test_result["metrics"], ensure_ascii=False))
        args.results_file.with_name("test_eval.json").write_text(
            json.dumps(test_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print_comparison(base_result["metrics"], adapted_result["metrics"])

    if not args.skip_merge:
        merge_adapter(args)

    def delta(before: Any, after: Any) -> float | None:
        if before is None or after is None:
            return None
        return after - before

    payload = {
        "model_name": args.model_name,
        "train_file": str(args.train_file),
        "validation_file": str(args.validation_file),
        "test_file": str(args.test_file) if test_examples else None,
        "scenarios": selected or list(SCENARIOS),
        "adapter_dir": str(args.adapter_dir),
        "merged_dir": None if args.skip_merge else str(args.merged_dir),
        "training": {
            "checkpoint_dir": str(args.checkpoint_dir),
            "history_file": str(args.history_file),
            "curves_file": str(args.curves_file),
            "best_checkpoint": run_info["best_checkpoint"],
            "best_epoch": history["best_epoch"],
            "best_eval_loss": history["best_eval_loss"],
            "last_eval_loss": history["last_eval_loss"],
            "eval_points": history["eval_points"],
            "overfitting_detected": history["overfitting_detected"],
            "comment": history["comment"],
        },
        "base": base_result,
        "adapted": adapted_result,
        "test": test_result,
        "comparison": {
            "passed_rate_delta": delta(
                base_result["metrics"]["passed_rate"],
                adapted_result["metrics"]["passed_rate"],
            ),
            "scenario_rates_delta": {
                scenario: delta(
                    base_result["metrics"]["scenario_rates"].get(scenario),
                    adapted_result["metrics"]["scenario_rates"].get(scenario),
                )
                for scenario in SCENARIOS
            },
            "json_valid_rate_delta": delta(
                base_result["metrics"]["json_valid_rate"],
                adapted_result["metrics"]["json_valid_rate"],
            ),
            "exact_match_rate_delta": delta(
                base_result["metrics"]["exact_match_rate"],
                adapted_result["metrics"]["exact_match_rate"],
            ),
            "field_accuracy_delta": {
                field: delta(
                    base_result["metrics"]["field_accuracy"].get(field),
                    adapted_result["metrics"]["field_accuracy"].get(field),
                )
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
