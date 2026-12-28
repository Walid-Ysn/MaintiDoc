"""Évaluation du modèle de base (Ollama, qwen2.5vl:3b) sur les factures de test.

Équivalent « Avant fine-tuning » de la Partie 2, exécutable sur CPU sans
entraînement du modèle Hugging Face. Écrit outputs/partie2_base_eval.json.

Usage : python fine_tuning/partie2/eval_base_ollama.py [--limite N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from multimodal_extraction import (  # noqa: E402
    evaluer_sorties,
    extraire_facture,
    get_extraction_settings,
)

DATA_DIR = ROOT / "fine_tuning" / "partie2" / "data" / "factures"
SORTIE = ROOT / "outputs" / "partie2_base_eval.json"


def charger_jsonl(nom: str) -> list[dict]:
    with open(DATA_DIR / nom, encoding="utf-8") as handle:
        return [json.loads(ligne) for ligne in handle if ligne.strip()]


def evaluer(split: str, limite: int | None, settings: dict) -> dict:
    lignes = charger_jsonl(split)
    if limite:
        lignes = lignes[:limite]
    sorties = []
    for i, ligne in enumerate(lignes, 1):
        image = (DATA_DIR / ligne["image"]).read_bytes()
        debut = time.time()
        resultat = extraire_facture(image, settings)
        sorties.append(resultat["sortie_brute"])
        print(
            f"[base/{split}] {i}/{len(lignes)} {ligne['id']} — "
            f"{time.time() - debut:.1f} s — JSON conforme : {resultat['conformite_json']}",
            flush=True,
        )
    metriques, resultats = evaluer_sorties(lignes, sorties)
    return {"metriques": metriques, "resultats": resultats}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args()
    settings = get_extraction_settings()
    resultat = {
        "modele": settings["extract_model"],
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": (
            "Modèle vision de base évalué via Ollama, sans fine-tuning LoRA. "
            "L'évaluation « Après fine-tuning » exige l'exécution du notebook sur GPU."
        ),
    }
    for split in ("test.jsonl", "nouvelles.jsonl", "validation.jsonl"):
        resultat[split.removesuffix(".jsonl")] = evaluer(split, args.limite, settings)
        SORTIE.parent.mkdir(exist_ok=True)
        SORTIE.write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Résultats écrits dans", SORTIE)


if __name__ == "__main__":
    main()
