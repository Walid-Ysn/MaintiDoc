"""Indexe un ou plusieurs PDF dans PGVector, avec le même pipeline que l'interface.

Usage : python scripts/index_pdf.py data/mon_manuel.pdf
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc_rag import (  # noqa: E402
    build_index,
    build_visual_index,
    check_connection,
    extract_pdf,
)

DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "extracted_images"
load_dotenv()


def get_settings() -> dict[str, Any]:
    return {
        "db_uri": os.getenv(
            "PGVECTOR_CONNECTION",
            "postgresql+psycopg://postgres:postgres@localhost:5432/maintidoc",
        ),
        "database": os.getenv("PGDATABASE", "maintidoc"),
        "db_host": os.getenv("PGHOST", "localhost"),
        "db_port": os.getenv("PGPORT", "5432"),
        "db_user": os.getenv("PGUSER", "postgres"),
        "db_password": os.getenv("PGPASSWORD", "postgres"),
        "table_name": os.getenv("PGVECTOR_TABLE", "maintidoc_documents_multilingual"),
        "clip_table_name": os.getenv("PGVECTOR_CLIP_TABLE", "maintidoc_images"),
        "embed_dim": int(os.getenv("EMBED_DIM", "384")),
        "clip_embed_dim": int(os.getenv("CLIP_EMBED_DIM", "512")),
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "vision_model": os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
        "embed_model": os.getenv(
            "EMBED_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        "clip_image_model": os.getenv("CLIP_IMAGE_MODEL", "clip-ViT-B-32"),
        "max_pdf_pages": int(os.getenv("MAX_PDF_PAGES", "50")),
        "max_images_per_pdf": int(os.getenv("MAX_IMAGES_PER_PDF", "50")),
        "max_pdf_bytes": int(os.getenv("MAX_PDF_SIZE_MB", "25")) * 1024 * 1024,
        "model_timeout": float(os.getenv("MODEL_TIMEOUT_SECONDS", "650")),
        "vision_timeout": float(os.getenv("VISION_TIMEOUT_SECONDS", "600")),
        "enable_ocr": os.getenv("ENABLE_OCR", "false").lower() == "true",
        "ocr_language": os.getenv("OCR_LANGUAGE", "fra+eng"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Indexe le texte seulement, sans descriptions ni index CLIP des figures.",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Indexe le texte et les tableaux sans appeler le modèle vision sur les figures.",
    )
    args = parser.parse_args()

    settings = get_settings()
    check_connection(settings["db_uri"])
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from sentence_transformers import SentenceTransformer

    embed_model = HuggingFaceEmbedding(model_name=settings["embed_model"])
    clip_model = None
    DATA_DIR.mkdir(exist_ok=True)
    IMAGE_DIR.mkdir(exist_ok=True)

    for source_path in args.pdfs:
        if not source_path.is_file():
            raise SystemExit(f"PDF introuvable: {source_path}")
        pdf_bytes = source_path.read_bytes()
        if len(pdf_bytes) > settings["max_pdf_bytes"]:
            raise SystemExit(
                f"{source_path.name}: dépasse la limite de "
                f"{settings['max_pdf_bytes'] // (1024 * 1024)} Mo."
            )
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        target = DATA_DIR / f"{digest[:12]}_{source_path.name}"
        if not target.is_file() or target.read_bytes() != pdf_bytes:
            target.write_bytes(pdf_bytes)
        print(f"Extraction de {target.name}...", flush=True)
        describer = (lambda data: "") if args.text_only else None
        nodes, figures, warnings = extract_pdf(
            target, IMAGE_DIR, settings, image_describer=describer
        )
        for warning in warnings:
            if args.text_only and "non indexée" in warning:
                continue
            print(f"  avertissement: {warning}", flush=True)
        indexed_nodes = len(nodes)
        if nodes:
            build_index(nodes, settings, embed_model)
        indexed_figures = 0
        if figures and not args.skip_figures and not args.text_only:
            if clip_model is None:
                clip_model = SentenceTransformer(settings["clip_image_model"])
            indexed_figures = build_visual_index(figures, settings, clip_model)
        print(
            f"{target.name}: {indexed_nodes} éléments texte/tableaux/descriptions "
            f"et {indexed_figures} figures indexées.",
            flush=True,
        )


if __name__ == "__main__":
    main()
