from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STOPWORDS = {
    "about", "after", "also", "avec", "been", "being", "between", "could", "dans",
    "dans", "des", "dont", "elle", "elles", "être", "from", "have", "into", "leur",
    "leurs", "mais", "more", "most", "notre", "nous", "over", "para", "pour", "quel",
    "quelle", "quels", "qui", "said", "some", "such", "than", "that", "their", "them",
    "there", "these", "they", "this", "those", "through", "under", "using", "very", "was",
    "were", "when", "where", "which", "while", "with", "would", "ainsi", "alors", "comme",
    "comment", "cette", "cettes", "chaque", "chez", "donc", "entre", "leurs", "leurs",
    "leurs", "lorsque", "notamment", "peut", "plus", "sans", "sera", "sont", "tous", "tout",
    "très", "vers", "votre", "leurs", "dans", "pourquoi", "ainsi", "leur", "celles", "ceux",
    "peuvent", "utilisé", "utilisée", "utiliser", "utilisant", "using", "based", "model", "models",
}


def _clean_page_text(text: str) -> str:
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL_MASQUE]",
        text,
    )
    return " ".join(text.split())


def _text_chunks(pdf_directory: Path, words_per_chunk: int) -> list[dict[str, Any]]:
    import pymupdf

    chunks = []
    seen_documents: set[str] = set()
    seen_chunks: set[str] = set()
    for pdf_path in sorted(pdf_directory.glob("*.pdf")):
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        if digest in seen_documents:
            continue
        seen_documents.add(digest)
        document = pymupdf.open(pdf_path)
        for page_number, page in enumerate(document, start=1):
            words = _clean_page_text(page.get_text("text")).split()
            for start in range(0, len(words), words_per_chunk):
                passage = " ".join(words[start : start + words_per_chunk]).strip()
                if len(passage) < 180 or len(passage.split()) < 24:
                    continue
                passage_hash = hashlib.sha256(passage.casefold().encode("utf-8")).hexdigest()
                if passage_hash in seen_chunks:
                    continue
                seen_chunks.add(passage_hash)
                chunks.append(
                    {
                        "passage": passage,
                        "source_file": pdf_path.name,
                        "page": page_number,
                        "document_hash": digest,
                    }
                )
        document.close()
    return chunks


def _query_for_passage(passage: str) -> str:
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", passage.casefold())
    counts = Counter(token for token in tokens if token not in STOPWORDS)
    keywords = [token for token, _ in counts.most_common(5)]
    if len(keywords) < 2:
        raise ValueError("Un passage ne contient pas assez de termes pour générer une requête.")
    return "Que précise le passage au sujet de " + ", ".join(keywords) + " ?"


def generate_candidates(
    pdf_directory: Path, output_path: Path, pair_count: int, seed: int, words_per_chunk: int
) -> int:
    if pair_count < 2 or pair_count % 2:
        raise ValueError("Le nombre de lignes demandé doit être pair et supérieur ou égal à 2.")
    chunks = _text_chunks(pdf_directory, words_per_chunk)
    query_count = pair_count // 2
    random.Random(seed).shuffle(chunks)
    if len(chunks) < query_count + 1:
        raise ValueError(
            f"Seulement {len(chunks)} passages uniques sont disponibles; "
            f"{query_count + 1} sont requis pour {pair_count} lignes."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generated = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as destination:
        for query_index, positive in enumerate(chunks[:query_count]):
            negative = next(
                candidate
                for offset in range(1, len(chunks))
                if (candidate := chunks[(query_index + offset) % len(chunks)])[
                    "document_hash"
                ]
                != positive["document_hash"]
            )
            query = _query_for_passage(positive["passage"])
            for relevance, candidate, kind in (
                (1, positive, "same_passage_keyword_candidate"),
                (0, negative, "cross_document_negative_candidate"),
            ):
                row = {
                    "query_id": f"seed-{query_index + 1:04d}",
                    "query": query,
                    "passage": candidate["passage"],
                    "relevance": relevance,
                    "verified": False,
                    "candidate_type": kind,
                    "source_file": candidate["source_file"],
                    "page": candidate["page"],
                    "generation_method": "keyword-template-v1; human review required",
                }
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                generated += 1
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère des paires candidates non vérifiées depuis les PDF du projet."
    )
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "reranker_seed_candidates.jsonl")
    parser.add_argument("--pairs", type=int, default=800, help="Nombre de lignes, positif et pair")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--words-per-chunk", type=int, default=42)
    args = parser.parse_args()
    generated = generate_candidates(
        args.pdf_dir, args.output, args.pairs, args.seed, args.words_per_chunk
    )
    print(
        f"{generated} candidats écrits dans {args.output}. "
        "Ils portent tous verified=false et doivent être validés avant entraînement."
    )


if __name__ == "__main__":
    main()