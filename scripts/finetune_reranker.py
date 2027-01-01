from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_pairs(path: Path) -> list[dict[str, Any]]:
    pairs = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON invalide à la ligne {line_number}.") from exc
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("query"), str)
                or not row["query"].strip()
                or not isinstance(row.get("passage"), str)
                or not row["passage"].strip()
                or row.get("relevance") not in (0, 1)
                or row.get("verified") is not True
            ):
                raise ValueError(
                    f"Ligne {line_number} invalide: query/passage, relevance 0/1 et verified=true sont requis."
                )
            pairs.append(row)
    if not pairs:
        raise ValueError("Le fichier ne contient aucune paire exploitable.")
    if {int(pair["relevance"]) for pair in pairs} != {0, 1}:
        raise ValueError("Le jeu doit contenir des exemples pertinents et non pertinents.")
    return pairs


def train(
    train_path: Path,
    base_model: str,
    output_path: Path,
    epochs: int,
    batch_size: int,
    minimum_pairs: int,
    device: str,
    seed: int,
) -> None:
    pairs = load_pairs(train_path)
    if len(pairs) < minimum_pairs:
        raise ValueError(
            f"{len(pairs)} paires trouvées; {minimum_pairs} sont requises. "
            "Utilisez --minimum-pairs uniquement pour un test technique."
        )
    if output_path.exists() and any(output_path.iterdir()):
        raise ValueError(f"Le dossier de sortie n'est pas vide: {output_path}")

    import torch
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    random.seed(seed)
    torch.manual_seed(seed)
    examples = [
        InputExample(
            texts=[pair["query"], pair["passage"]],
            label=float(pair["relevance"]),
        )
        for pair in pairs
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    model = CrossEncoder(base_model, num_labels=1, max_length=512, device=device)
    total_steps = len(loader) * epochs
    model.fit(
        train_dataloader=loader,
        epochs=epochs,
        loss_fct=torch.nn.BCEWithLogitsLoss(),
        warmup_steps=max(1, int(total_steps * 0.1)),
        output_path=str(output_path),
        save_best_model=False,
    )
    print(
        json.dumps(
            {
                "base_model": base_model,
                "output_model": str(output_path),
                "training_pairs": len(pairs),
                "positive_pairs": sum(int(pair["relevance"]) for pair in pairs),
                "epochs": epochs,
                "seed": seed,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adapte un CrossEncoder sur des paires de pertinence vérifiées."
    )
    parser.add_argument("--train", type=Path, required=True, help="Fichier JSONL query/passage/relevance")
    parser.add_argument(
        "--base-model",
        default=os.getenv("RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
    )
    parser.add_argument("--output", type=Path, required=True, help="Nouveau dossier de modèle versionné")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--minimum-pairs", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.minimum_pairs < 2:
        parser.error("epochs/batch-size doivent être positifs et minimum-pairs >= 2.")
    train(
        args.train,
        args.base_model,
        args.output,
        args.epochs,
        args.batch_size,
        args.minimum_pairs,
        args.device,
        args.seed,
    )


if __name__ == "__main__":
    main()