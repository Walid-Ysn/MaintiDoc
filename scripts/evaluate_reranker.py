from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval_metrics import mean_ranking_metrics


def load_queries(path: Path) -> list[dict[str, Any]]:
    queries = []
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
                or not isinstance(row.get("results"), list)
                or not row["results"]
            ):
                raise ValueError(f"Entrée invalide à la ligne {line_number}.")
            for candidate in row["results"]:
                if (
                    not isinstance(candidate, dict)
                    or not isinstance(candidate.get("text"), str)
                    or not isinstance(candidate.get("relevance"), (int, float))
                    or candidate["relevance"] < 0
                ):
                    raise ValueError(f"Passage invalide à la ligne {line_number}.")
            queries.append(row)
    if not queries:
        raise ValueError("Le fichier ne contient aucune requête exploitable.")
    return queries


def score_model(queries: list[dict[str, Any]], model_name: str) -> dict[str, float]:
    reranker = None
    if model_name.casefold() != "none":
        from sentence_transformers import CrossEncoder

        resolved_name = Path(model_name)
        if not resolved_name.is_absolute() and (ROOT / resolved_name).is_dir():
            model_name = str(ROOT / resolved_name)
        reranker = CrossEncoder(model_name, device="cpu")

    rankings = []
    for query in queries:
        candidates = query["results"]
        if reranker is None:
            ordered = candidates
        else:
            scores = reranker.predict(
                [(query["query"], candidate["text"]) for candidate in candidates],
                show_progress_bar=False,
            )
            ordered = [
                candidate
                for _, candidate in sorted(
                    zip(scores, candidates), key=lambda item: float(item[0]), reverse=True
                )
            ]
        rankings.append([float(candidate["relevance"]) for candidate in ordered])
    return mean_ranking_metrics(rankings)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare l'ordre initial et un ou plusieurs CrossEncoders (nDCG@5, MRR@10)."
    )
    parser.add_argument("dataset", type=Path, help="JSONL de requêtes et passages annotés")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Nom Hugging Face ou chemin local; utiliser 'none' pour l'ordre initial (répétable)",
    )
    parser.add_argument("--output", type=Path, help="Écrire le rapport JSON dans ce chemin")
    args = parser.parse_args()

    queries = load_queries(args.dataset)
    models = args.model or ["none"]
    report = {
        "dataset": str(args.dataset),
        "query_count": len(queries),
        "candidate_count": sum(len(query["results"]) for query in queries),
        "metrics": {
            model: score_model(queries, model)
            for model in models
        },
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()