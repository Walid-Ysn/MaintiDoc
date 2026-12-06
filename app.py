from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

from maintidoc_rag import (
    answer_question,
    build_index,
    build_visual_index,
    check_connection,
    extract_pdf,
)

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = BASE_DIR / "extracted_images"
DATA_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="MaintiDoc — assistant documentaire",
    page_icon="🛠️",
    layout="wide",
)
st.title("MaintiDoc")
st.caption(
    "Assistant documentaire expérimental. Les réponses restent limitées aux sources "
    "retrouvées; aucune commande ni intervention sur un équipement n'est exécutée."
)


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
        "table_name": os.getenv(
            "PGVECTOR_TABLE",
            "maintidoc_documents_multilingual",
        ),
        "clip_table_name": os.getenv("PGVECTOR_CLIP_TABLE", "maintidoc_images"),
        "embed_dim": int(os.getenv("EMBED_DIM", "384")),
        "clip_embed_dim": int(os.getenv("CLIP_EMBED_DIM", "512")),
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b"),
        "vision_model": os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
        "embed_model": os.getenv(
            "EMBED_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        "clip_image_model": os.getenv("CLIP_IMAGE_MODEL", "clip-ViT-B-32"),
        "clip_text_model": os.getenv(
            "CLIP_TEXT_MODEL",
            "sentence-transformers/clip-ViT-B-32-multilingual-v1",
        ),
        "retrieval_top_k": int(os.getenv("RETRIEVAL_TOP_K", "5")),
        "model_timeout": float(os.getenv("MODEL_TIMEOUT_SECONDS", "300")),
        "max_pdf_pages": int(os.getenv("MAX_PDF_PAGES", "50")),
        "max_images_per_pdf": int(os.getenv("MAX_IMAGES_PER_PDF", "50")),
        "max_pdf_bytes": int(os.getenv("MAX_PDF_SIZE_MB", "25")) * 1024 * 1024,
        "max_photo_pixels": int(os.getenv("MAX_PHOTO_PIXELS", "20000000")),
        "image_dir": str(IMAGE_DIR),
        "max_vision_images": int(os.getenv("MAX_VISION_IMAGES", "1")),
        "max_source_image_bytes": (
            int(os.getenv("MAX_SOURCE_IMAGE_SIZE_MB", "5")) * 1024 * 1024
        ),
        "enable_ocr": os.getenv("ENABLE_OCR", "false").lower() == "true",
        "ocr_language": os.getenv("OCR_LANGUAGE", "fra+eng"),
    }


@st.cache_resource
def load_embedding_model(model_name: str) -> Any:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_name)


@st.cache_resource
def load_clip_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    has_figure_image = any(
        source.get("content_type") == "image"
        and source.get("image_path")
        and not Path(source["image_path"]).name.casefold().endswith("_page.png")
        for source in sources
    )
    with st.expander(
        f"Sources vérifiables ({len(sources)})",
        expanded=has_figure_image,
    ):
        for source in sources:
            st.text(
                f"[{source['citation_id']}] {source['file_name']} — "
                f"page {source['page']} — {source['content_type']}"
            )
            image_path = source.get("image_path")
            if image_path and Path(image_path).name.casefold().endswith("_page.png"):
                image_path = None
            if image_path:
                try:
                    resolved_image = Path(image_path).resolve(strict=True)
                    image_root = IMAGE_DIR.resolve()
                except (OSError, RuntimeError):
                    resolved_image = None
                    image_root = IMAGE_DIR.resolve()
                if (
                    resolved_image
                    and image_root in resolved_image.parents
                    and resolved_image.is_file()
                ):
                    st.image(
                        str(resolved_image),
                        caption=f"Figure indexée — page {source['page']}",
                        alt=f"Figure issue de {source['file_name']}, page {source['page']}",
                        width="stretch",
                    )
            st.code(source["text"], language=None)


def clear_conversation() -> None:
    st.session_state["messages"] = []


settings = get_settings()
st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("Documents et configuration")
    st.code(
        f"LLM : {settings['llm_model']}\n"
        f"Vision : {settings['vision_model']}\n"
        f"Embeddings texte : {settings['embed_model']}\n"
        f"CLIP : {settings['clip_text_model']}\n"
        f"PGVector : {settings['db_host']}:{settings['db_port']}"
    )
    if st.button("Tester PostgreSQL", icon=":material/database:"):
        try:
            check_connection(settings["db_uri"])
            st.success("Connexion PostgreSQL réussie.")
        except Exception as exc:
            st.error(f"Connexion PostgreSQL impossible : {exc}")

    uploaded_pdfs = st.file_uploader(
        "Charger un ou plusieurs manuels PDF",
        type=["pdf"],
        accept_multiple_files=True,
        max_upload_size=int(os.getenv("MAX_PDF_SIZE_MB", "25")),
        help=(
            "La taille maximale et le nombre de pages sont définis par "
            "MAX_PDF_SIZE_MB et MAX_PDF_PAGES dans .env."
        ),
    )
    if st.button("Indexer les documents", type="primary", icon=":material/search:"):
        selected: list[tuple[str, bytes]] = [
            (Path(upload.name).name, upload.getvalue())
            for upload in (uploaded_pdfs or [])
        ]
        if not selected:
            recommended = DATA_DIR / "attentionisallyouneed.pdf"
            if recommended.is_file():
                selected = [(recommended.name, recommended.read_bytes())]
            else:
                st.error("Chargez un PDF avant de lancer l'indexation.")

        if selected:
            try:
                check_connection(settings["db_uri"])
                embed_model = load_embedding_model(settings["embed_model"])
                indexed_nodes = 0
                indexed_figures = 0
                warnings: list[str] = []
                with st.spinner("Extraction du texte, des tableaux et des figures…"):
                    for filename, pdf_bytes in selected:
                        if len(pdf_bytes) > settings["max_pdf_bytes"]:
                            raise ValueError(
                                f"{filename}: le PDF dépasse la limite de "
                                f"{settings['max_pdf_bytes'] // (1024 * 1024)} Mo."
                            )
                        digest = hashlib.sha256(pdf_bytes).hexdigest()
                        safe_name = f"{digest[:12]}_{filename}"
                        pdf_path = DATA_DIR / safe_name
                        pdf_path.write_bytes(pdf_bytes)
                        nodes, figures, extraction_warnings = extract_pdf(
                            pdf_path,
                            IMAGE_DIR,
                            settings,
                        )
                        if nodes:
                            build_index(nodes, settings, embed_model)
                            indexed_nodes += len(nodes)
                        else:
                            warnings.append(
                                f"{filename}: aucun texte, tableau ou descriptif d'image "
                                "exploitable n'a été extrait; les figures seront indexées "
                                "séparément si CLIP est disponible."
                            )
                        warnings.extend(extraction_warnings)
                        if figures:
                            try:
                                clip_model = load_clip_model(settings["clip_image_model"])
                                indexed_figures += build_visual_index(
                                    figures,
                                    settings,
                                    clip_model,
                                )
                            except Exception as exc:
                                warnings.append(
                                    f"{filename}: l'index CLIP des figures a échoué: {exc}"
                                )

                if indexed_nodes or indexed_figures:
                    st.success(
                        f"Indexation terminée : {indexed_nodes} éléments textuels/tableaux/"
                        f"descriptions et {indexed_figures} figures indexées avec CLIP."
                    )
                for warning in warnings:
                    st.warning(warning)
                if not indexed_nodes and not indexed_figures:
                    st.error("Aucun contenu n'a été ajouté à l'index.")
            except Exception as exc:
                st.error(f"Échec de l'indexation : {exc}")

    if st.button("Nouvelle conversation", icon=":material/add_comment:"):
        clear_conversation()

    st.caption(
        "Prototype local mono-utilisateur. Les accès, groupes et actions MCP ne sont "
        "pas configurés dans cette version."
    )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        if message.get("image_bytes"):
            st.image(
                message["image_bytes"],
                caption=message.get("image_name", "Photo jointe"),
                alt="Photo jointe à la question",
                width=350,
            )
        if message["role"] == "user":
            st.text(message["content"])
        else:
            st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))
            if message.get("uncertainties"):
                st.warning("Points à confirmer : " + " ".join(message["uncertainties"]))
            if message.get("clarification_question"):
                st.info(
                    message["clarification_question"],
                    title="Clarification nécessaire",
                )

submission = st.chat_input(
    "Posez une question sur les documents ou joignez une photo",
    accept_file=True,
    file_type=["png", "jpg", "jpeg", "webp"],
    max_upload_size=10,
    submit_mode="disable",
)

if submission:
    question = submission.text.strip()
    attached = submission.files[0] if submission.files else None
    image_bytes = attached.getvalue() if attached else None
    image_name = Path(attached.name).name if attached else None
    if attached and len(submission.files) > 1:
        st.error("Joignez une seule photo par message.")
    elif not question and not image_bytes:
        st.error("Saisissez une question ou joignez une photo.")
    else:
        if not question:
            question = "Décris les éléments visibles et retrouve les sources documentaires pertinentes."

        if image_bytes:
            if len(image_bytes) > 10 * 1024 * 1024:
                st.error("La photo dépasse la limite de 10 Mo.")
                st.stop()
            try:
                from PIL import Image, UnidentifiedImageError

                with Image.open(attached) as uploaded_image:
                    if uploaded_image.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("Formats acceptés : JPEG, PNG et WEBP.")
                    if uploaded_image.width * uploaded_image.height > settings["max_photo_pixels"]:
                        raise ValueError(
                            "La photo dépasse la limite de pixels configurée."
                        )
                    preview = uploaded_image.copy()
                    preview.thumbnail((1000, 1000))
                    preview_buffer = io.BytesIO()
                    preview.convert("RGB").save(
                        preview_buffer,
                        format="JPEG",
                        quality=75,
                        optimize=True,
                    )
                    image_preview = preview_buffer.getvalue()
                    uploaded_image.verify()
            except (
                UnidentifiedImageError,
                Image.DecompressionBombError,
                OSError,
                ValueError,
            ) as exc:
                st.error(f"Le fichier joint n'est pas une image valide : {exc}")
                st.stop()

        with st.chat_message("user"):
            st.text(question)
            if image_bytes:
                st.image(
                    image_bytes,
                    caption=image_name,
                    alt="Photo fournie avec la question",
                    width=350,
                )
        st.session_state["messages"].append(
            {
                "role": "user",
                "content": question,
                "image_bytes": image_preview if image_bytes else None,
                "image_name": image_name,
            }
        )
        del st.session_state["messages"][:-40]

        with st.chat_message("assistant"):
            try:
                with st.status(
                    ":shimmer[Analyse de la demande et recherche des sources]",
                    type="compact",
                ) as progress:
                    embed_model = load_embedding_model(settings["embed_model"])
                    answer, sources = answer_question(
                        question=question,
                        settings=settings,
                        embed_model=embed_model,
                        clip_text_model=load_clip_model(settings["clip_text_model"]),
                        clip_image_model=(
                            load_clip_model(settings["clip_image_model"])
                            if image_bytes
                            else None
                        ),
                        history=st.session_state["messages"][:-1],
                        image_bytes=image_bytes,
                    )
                    progress.update(
                        label="Recherche et vérification des références terminées",
                        state="complete",
                    )
                st.markdown(answer.answer)
                cited_sources = [
                    source
                    for source in sources
                    if source["citation_id"] in answer.citation_ids
                ]
                render_sources(cited_sources)
                if answer.uncertainties:
                    st.warning("Points à confirmer : " + " ".join(answer.uncertainties))
                if answer.clarification_question:
                    st.info(
                        answer.clarification_question,
                        title="Clarification nécessaire",
                    )
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer.answer,
                        "sources": cited_sources,
                        "uncertainties": answer.uncertainties,
                        "clarification_question": answer.clarification_question,
                    }
                )
                del st.session_state["messages"][:-40]
            except httpx.TimeoutException:
                st.error(
                    "Ollama n'a pas répondu avant le délai de "
                    f"{settings['model_timeout']:g} s. Réessayez sans photo "
                    "ou demande d'analyse visuelle détaillée, choisissez un "
                    "modèle plus léger, ou augmentez MODEL_TIMEOUT_SECONDS "
                    "dans .env. Aucune réindexation n'est nécessaire."
                )
            except Exception as exc:
                st.error(
                    "La recherche ou la génération a échoué. Vérifiez PostgreSQL, "
                    "Ollama, les modèles configurés et les dépendances."
                )
                st.exception(exc)
