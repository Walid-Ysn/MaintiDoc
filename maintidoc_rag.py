from __future__ import annotations

import base64
import hashlib
import json
import re
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

ImageDescriber = Callable[[bytes], str]
PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
_VISUAL_INSPECTION_ACTIONS = re.compile(
    r"\b(?:d[eé]cris?|d[eé]crire|analyses?|analyser|examines?|examiner|"
    r"observes?|observer|identifies?|identifier|rep[eè]res?|rep[eè]rer|"
    r"compare|comparer|interpr[eè]tes?|interpr[eè]ter)\b.{0,60}\b"
    r"(?:image|images|figure|figures|photo|photos|photographie|photographies|"
    r"illustration|illustrations|sch[eé]ma|sch[eé]mas|diagramme|diagrammes|"
    r"graphique|graphiques|picture|pictures|chart|charts)\b",
    re.IGNORECASE,
)
_VISUAL_DETAIL_TERMS = re.compile(
    r"\b(?:couleur|couleurs|fl[eè]che|fl[eè]ches|forme|formes|disposition|"
    r"orientation|visuellement|arrière-plan|premier plan)\b",
    re.IGNORECASE,
)
_FIGURE_DISPLAY_REQUEST = re.compile(
    r"\b(?:montre(?:-moi)?|affiche(?:-moi)?|pr[eé]sente(?:-moi)?|show|display)\b"
    r".{0,80}\b(?:figure|figures|image|images|illustration|illustrations|"
    r"sch[eé]ma|sch[eé]mas|diagramme|diagrammes)\b",
    re.IGNORECASE,
)


class GroundedAnswer(BaseModel):
    status: Literal["answered", "needs_clarification"]
    answer: str
    citation_ids: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None


class RagState(TypedDict, total=False):
    question: str
    history: list[dict[str, Any]]
    image_bytes: bytes | None
    visual_description: str
    sources: list[dict[str, Any]]
    answer: GroundedAnswer


@lru_cache(maxsize=4)
def load_prompt(version: str) -> dict[str, str]:
    import yaml

    if version not in {"answer_v1", "visual_analysis_v1"}:
        raise ValueError(f"Version de prompt inconnue: {version}")
    path = PROMPT_DIR / f"{version}.yaml"
    with path.open(encoding="utf-8") as prompt_file:
        prompt = yaml.safe_load(prompt_file)
    if not isinstance(prompt, dict) or not all(
        isinstance(prompt.get(key), str) and prompt[key].strip()
        for key in ("version", "system", "user")
    ):
        raise ValueError(f"Le fichier de prompt {path.name} a un format invalide.")
    if prompt["version"] != version:
        raise ValueError(
            f"La version déclarée dans {path.name} ne correspond pas à son nom."
        )
    return prompt


def describe_image(image_bytes: bytes, settings: dict[str, Any]) -> str:
    import ollama

    prompt = load_prompt("visual_analysis_v1")
    client = ollama.Client(
        host=settings["ollama_url"],
        timeout=float(settings.get("vision_timeout", settings["model_timeout"])),
    )
    response = client.chat(
        model=settings["vision_model"],
        messages=[
            {
                "role": "system",
                "content": prompt["system"],
            },
            {
                "role": "user",
                "content": prompt["user"],
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            }
        ],
        options={"temperature": 0.1, "num_predict": 256},
        keep_alive="30m",
    )
    description = response.message.content.strip()
    if not description:
        raise RuntimeError("Le modèle vision n'a renvoyé aucune description.")
    return description


def prepare_uploaded_image(image_bytes: bytes, max_pixels: int) -> bytes:
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(image_bytes)) as verifier:
        verifier.verify()

    with Image.open(BytesIO(image_bytes)) as uploaded_image:
        if uploaded_image.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Formats acceptés : JPEG, PNG et WEBP.")
        if uploaded_image.width * uploaded_image.height > max_pixels:
            raise ValueError("La photo dépasse la limite de pixels configurée.")
        preview = uploaded_image.copy()
        preview.thumbnail((1000, 1000))
        preview_buffer = BytesIO()
        preview.convert("RGB").save(
            preview_buffer,
            format="JPEG",
            quality=75,
            optimize=True,
        )
    return preview_buffer.getvalue()


def _stable_id(*parts: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, ":".join(parts)))


def _read_description_cache(
    cache_path: Path,
    image_digest: str,
    vision_model: str,
) -> tuple[str | None, str | None]:
    if not cache_path.exists():
        return None, None
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Cache de description illisible ({exc}); régénération."

    if not isinstance(cache, dict):
        return None, "Cache de description invalide; régénération."

    description = cache.get("description")
    if (
        cache.get("image_sha256") != image_digest
        or cache.get("vision_model") != vision_model
        or not isinstance(description, str)
        or not description.strip()
    ):
        return None, None
    return description.strip(), None


def _write_description_cache(
    cache_path: Path,
    image_digest: str,
    vision_model: str,
    description: str,
) -> None:
    temporary_path = cache_path.with_name(f"{cache_path.name}.tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "image_sha256": image_digest,
                "vision_model": vision_model,
                "description": description,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)


def _format_table(rows: Sequence[Sequence[Any]]) -> str:
    return "\n".join(
        " | ".join(str(cell or "").strip() for cell in row)
        for row in rows
        if any(str(cell or "").strip() for cell in row)
    )


def extract_pdf(
    pdf_path: Path,
    image_dir: Path,
    settings: dict[str, Any],
    image_describer: ImageDescriber | None = None,
) -> tuple[list[Any], list[dict[str, Any]], list[str]]:
    import pymupdf
    from llama_index.core.schema import TextNode

    describer = image_describer or (lambda data: describe_image(data, settings))
    document_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:20]
    nodes: list[Any] = []
    figures: list[dict[str, Any]] = []
    warnings: list[str] = []
    image_dir.mkdir(parents=True, exist_ok=True)
    max_pages = int(settings["max_pdf_pages"])
    max_images = int(settings["max_images_per_pdf"])
    if max_pages < 1 or max_images < 1:
        raise ValueError("Les limites de pages et d'images doivent être positives.")
    image_limit_warned = False

    with pymupdf.open(pdf_path) as document:
        if len(document) > max_pages:
            raise ValueError(
                f"Le PDF contient {len(document)} pages; la limite configurée est {max_pages}."
            )

        for page_index, page in enumerate(document):
            page_number = page_index + 1
            page_text = page.get_text("text").strip()
            if not page_text and settings["enable_ocr"]:
                try:
                    text_page = page.get_textpage_ocr(
                        language=settings["ocr_language"],
                        dpi=200,
                    )
                    page_text = page.get_text("text", textpage=text_page).strip()
                except RuntimeError as exc:
                    warnings.append(
                        f"OCR indisponible pour la page {page_number}: {exc}"
                    )

            if page_text:
                nodes.append(
                    TextNode(
                        id_=_stable_id(document_id, str(page_number), "text"),
                        text=page_text,
                        metadata={
                            "document_id": document_id,
                            "file_name": pdf_path.name,
                            "page": str(page_number),
                            "element_id": f"{document_id}-p{page_number}-text",
                            "content_type": "text",
                        },
                    )
                )
            else:
                warnings.append(
                    f"Aucun texte extrait de la page {page_number}; "
                    + (
                        "l'OCR n'a fourni aucun texte exploitable."
                        if settings["enable_ocr"]
                        else "activez l'OCR et installez Tesseract pour les pages numérisées."
                    )
                )

            try:
                for table_index, table in enumerate(page.find_tables().tables, start=1):
                    table_text = _format_table(table.extract())
                    if table_text:
                        nodes.append(
                            TextNode(
                                id_=_stable_id(
                                    document_id, str(page_number), "table", str(table_index)
                                ),
                                text=f"Tableau de la page {page_number}:\n{table_text}",
                                metadata={
                                    "document_id": document_id,
                                    "file_name": pdf_path.name,
                                    "page": str(page_number),
                                    "element_id": (
                                        f"{document_id}-p{page_number}-table{table_index}"
                                    ),
                                    "content_type": "table",
                                },
                            )
                        )
            except Exception as exc:
                warnings.append(f"Tableaux de la page {page_number} ignorés: {exc}")

            page_images = page.get_images(full=True)
            image_entries = [(image[0], index) for index, image in enumerate(page_images, 1)]
            if not image_entries and page.get_drawings():
                if len(figures) < max_images:
                    image_path = image_dir / f"{document_id}_p{page_number}_page.png"
                    if not image_path.is_file():
                        page.get_pixmap(
                            matrix=pymupdf.Matrix(1.5, 1.5),
                            alpha=False,
                        ).save(image_path)
                    image_entries.append((0, 1))
                elif not image_limit_warned:
                    warnings.append(
                        f"Limite de {max_images} images par PDF atteinte; "
                        "les figures restantes n'ont pas été indexées."
                    )
                    image_limit_warned = True

            for xref, image_index in image_entries:
                if len(figures) >= max_images:
                    if not image_limit_warned:
                        warnings.append(
                            f"Limite de {max_images} images par PDF atteinte; "
                            "les figures restantes n'ont pas été indexées."
                        )
                        image_limit_warned = True
                    break
                if xref:
                    try:
                        extracted = document.extract_image(xref)
                        image_bytes = extracted["image"]
                        extension = extracted.get("ext", "png")
                    except Exception as exc:
                        warnings.append(
                            f"Image {image_index} de la page {page_number} ignorée: {exc}"
                        )
                        continue
                    image_path = image_dir / (
                        f"{document_id}_p{page_number}_img{image_index}.{extension}"
                    )
                    if not image_path.is_file() or image_path.read_bytes() != image_bytes:
                        image_path.write_bytes(image_bytes)
                else:
                    image_path = image_dir / f"{document_id}_p{page_number}_page.png"
                    image_bytes = image_path.read_bytes()

                element_id = (
                    f"{document_id}-p{page_number}-page"
                    if not xref
                    else f"{document_id}-p{page_number}-img{image_index}"
                )
                figure = {
                    "page": page_number,
                    "path": str(image_path),
                    "description": "",
                    "element_id": element_id,
                    "document_id": document_id,
                    "file_name": pdf_path.name,
                    "indexed": False,
                }
                image_digest = hashlib.sha256(image_bytes).hexdigest()
                description_cache = image_path.with_name(
                    f"{image_path.name}.description.json"
                )
                try:
                    description, cache_warning = _read_description_cache(
                        description_cache,
                        image_digest,
                        str(settings["vision_model"]),
                    )
                    if cache_warning:
                        warnings.append(
                            f"Figure page {page_number}: {cache_warning}"
                        )
                    generated_description = description is None
                    if description is None:
                        try:
                            description = describer(image_bytes).strip()
                        except Exception as exc:
                            warning = str(exc)
                            if "timed out" not in warning.casefold():
                                raise
                            warnings.append(
                                f"Description différée pour la figure page {page_number}: "
                                f"délai VLM dépassé ({warning}). CLIP reste disponible."
                            )
                            description = ""
                    if description:
                        if generated_description:
                            try:
                                _write_description_cache(
                                    description_cache,
                                    image_digest,
                                    str(settings["vision_model"]),
                                    description,
                                )
                            except OSError as exc:
                                warnings.append(
                                    f"Description de la figure page {page_number} "
                                    f"non mise en cache: {exc}"
                                )
                        figure["description"] = description
                        figure["indexed"] = True
                        nodes.append(
                        TextNode(
                            id_=_stable_id(document_id, str(page_number), "image", str(image_index)),
                            text=f"Description de la figure de la page {page_number}: {description}",
                            metadata={
                                "document_id": document_id,
                                "file_name": pdf_path.name,
                                "page": str(page_number),
                                "element_id": element_id,
                                "content_type": "image",
                                "image_path": str(image_path),
                                "description_origin": settings["vision_model"],
                            },
                        )
                    )
                except Exception as exc:
                    warnings.append(
                        f"Image extraite page {page_number}, mais non indexée: {exc}"
                    )
                figures.append(figure)

    from llama_index.core.node_parser import SentenceSplitter

    chunks = SentenceSplitter(chunk_size=700, chunk_overlap=100).get_nodes_from_documents(
        nodes
    )
    element_ids = [str(chunk.metadata.get("element_id", chunk.node_id)) for chunk in chunks]
    element_totals = Counter(element_ids)
    chunk_counts: dict[str, int] = {}
    for chunk in chunks:
        original_element_id = str(chunk.metadata.get("element_id", chunk.node_id))
        chunk_index = chunk_counts.get(original_element_id, 0) + 1
        chunk_counts[original_element_id] = chunk_index
        chunk.metadata["element_id"] = (
            original_element_id
            if element_totals[original_element_id] == 1
            else f"{original_element_id}-chunk{chunk_index}"
        )
        chunk.id_ = _stable_id(document_id, chunk.metadata["element_id"], chunk.text)

    return chunks, figures, warnings


def _make_vector_store(settings: dict[str, Any]) -> Any:
    from llama_index.vector_stores.postgres import PGVectorStore

    return PGVectorStore.from_params(
        database=settings["database"],
        host=settings["db_host"],
        password=settings["db_password"],
        port=settings["db_port"],
        user=settings["db_user"],
        table_name=settings["table_name"],
        embed_dim=settings["embed_dim"],
        connection_string=settings["db_uri"],
    )


def _make_clip_vector_store(settings: dict[str, Any]) -> Any:
    from llama_index.vector_stores.postgres import PGVectorStore

    return PGVectorStore.from_params(
        database=settings["database"],
        host=settings["db_host"],
        password=settings["db_password"],
        port=settings["db_port"],
        user=settings["db_user"],
        table_name=settings["clip_table_name"],
        embed_dim=settings["clip_embed_dim"],
        connection_string=settings["db_uri"],
    )


def build_index(
    nodes: list[Any],
    settings: dict[str, Any],
    embed_model: Any,
) -> None:
    from llama_index.core import StorageContext, VectorStoreIndex

    storage_context = StorageContext.from_defaults(
        vector_store=_make_vector_store(settings)
    )
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )


def build_visual_index(
    figures: list[dict[str, Any]],
    settings: dict[str, Any],
    clip_image_model: Any,
) -> int:
    from llama_index.core.schema import TextNode
    from PIL import Image

    if not figures:
        return 0

    embedding_dim = clip_image_model.get_sentence_embedding_dimension()
    if embedding_dim != int(settings["clip_embed_dim"]):
        raise ValueError(
            f"Le modèle CLIP produit des vecteurs de dimension {embedding_dim}, "
            f"mais la table est configurée pour {settings['clip_embed_dim']}."
        )

    nodes = []
    for figure in figures:
        with Image.open(figure["path"]) as image:
            vector = clip_image_model.encode(
                [image.convert("RGB")],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0].tolist()
        description = figure.get("description", "").strip()
        nodes.append(
            TextNode(
                id_=_stable_id(
                    figure["document_id"],
                    figure["element_id"],
                    "clip",
                ),
                embedding=vector,
                text=description or "Figure extraite; description automatique indisponible.",
                metadata={
                    "document_id": figure["document_id"],
                    "file_name": figure["file_name"],
                    "page": str(figure["page"]),
                    "element_id": figure["element_id"],
                    "content_type": "image",
                    "image_path": figure["path"],
                    "description_origin": settings["vision_model"]
                    if description
                    else "none",
                },
            )
        )

    return len(_make_clip_vector_store(settings).add(nodes))


def _clip_search(
    query: str,
    settings: dict[str, Any],
    clip_text_model: Any,
    clip_image_model: Any | None,
    image_bytes: bytes | None,
) -> list[dict[str, Any]]:
    from io import BytesIO

    from llama_index.core.vector_stores import VectorStoreQuery
    from PIL import Image

    store = _make_clip_vector_store(settings)
    text_embedding = clip_text_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].tolist()
    embeddings = [text_embedding]
    expected_dim = int(settings["clip_embed_dim"])
    if len(embeddings[0]) != expected_dim:
        raise ValueError(
            f"Le modèle CLIP texte produit {len(embeddings[0])} dimensions; "
            f"la table attend {expected_dim}."
        )
    if image_bytes is not None:
        if clip_image_model is None:
            raise ValueError("Le modèle CLIP image est requis pour comparer une photo.")

        with Image.open(BytesIO(image_bytes)) as uploaded_image:
            image_embedding = clip_image_model.encode(
                [uploaded_image.convert("RGB")],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0].tolist()
        if len(image_embedding) != expected_dim:
            raise ValueError(
                f"Le modèle CLIP image produit {len(image_embedding)} dimensions; "
                f"la table attend {expected_dim}."
            )
        embeddings.insert(0, image_embedding)

    ranked: list[list[dict[str, Any]]] = []
    candidate_top_k = max(int(settings["retrieval_top_k"]) * 4, int(settings["retrieval_top_k"]))
    for embedding in embeddings:
        result = store.query(
            VectorStoreQuery(
                query_embedding=embedding,
                similarity_top_k=candidate_top_k,
            )
        )
        hits = []
        for index, node in enumerate(result.nodes or []):
            scores = result.similarities if result.similarities is not None else []
            score = scores[index] if index < len(scores) else None
            hits.append(
                _source_from_hit(SimpleNamespace(node=node, score=score))
            )
        ranked.append(hits)
    return _merge_ranked_sources(ranked, int(settings["retrieval_top_k"]))


def _merge_ranked_sources(
    result_lists: list[list[dict[str, Any]]],
    top_k: int,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    fused_scores: dict[str, float] = {}
    for results in result_lists:
        seen_in_results: set[str] = set()
        rank = 0
        for source in results:
            if _is_full_page_image_source(source):
                continue
            citation_id = source["citation_id"]
            if citation_id in seen_in_results:
                continue
            seen_in_results.add(citation_id)
            rank += 1
            by_id.setdefault(citation_id, source)
            fused_scores[citation_id] = fused_scores.get(citation_id, 0.0) + 1 / (
                60 + rank
            )

    ordered_ids = sorted(
        fused_scores,
        key=lambda citation_id: fused_scores[citation_id],
        reverse=True,
    )[:top_k]
    return [
        {**by_id[citation_id], "score": fused_scores[citation_id]}
        for citation_id in ordered_ids
    ]


@lru_cache(maxsize=1)
def _cross_encoder(model_name: str) -> Any:
    from sentence_transformers import CrossEncoder

    local_path = PROMPT_DIR.parent / model_name
    if local_path.is_dir():
        model_name = str(local_path)
    return CrossEncoder(model_name, device="cpu")


def _rerank_sources(
    query: str,
    sources: list[dict[str, Any]],
    top_k: int,
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    """Classe les sources avec un cross-encoder, puis garde les top_k meilleures."""
    if not sources:
        return []
    model_name = str(settings.get("reranker_model") or "").strip()
    if not model_name or len(sources) <= 1:
        return sources[:top_k]
    try:
        scorer = _cross_encoder(model_name)
        scores = scorer.predict(
            [(query, str(source.get("text") or "")) for source in sources]
        )
    except Exception as exc:
        print(
            f"Avertissement : reranker indisponible ({exc}); ordre initial conservé.",
            flush=True,
        )
        return sources[:top_k]
    ranked = sorted(
        zip(sources, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:top_k]
    return [
        {**source, "score": float(score), "rerank_score": float(score)}
        for source, score in ranked
    ]


def _is_full_page_image_source(source: dict[str, Any]) -> bool:
    image_path = source.get("image_path")
    return bool(
        source.get("content_type") == "image"
        and image_path
        and Path(image_path).name.casefold().endswith("_page.png")
    )


def _prioritize_image_page_sources(
    sources: list[dict[str, Any]],
    image_source: dict[str, Any] | None,
    restrict_to_image_page: bool = False,
    include_previous_page: bool = False,
) -> list[dict[str, Any]]:
    if image_source is None:
        return sources

    image_page = (
        image_source.get("document_id"),
        image_source.get("file_name"),
        image_source.get("page"),
    )
    matching_page = [
        source
        for source in sources
        if (
            source.get("document_id"),
            source.get("file_name"),
            source.get("page"),
        )
        == image_page
    ]
    matching_page.sort(key=lambda source: source.get("content_type") != "text")
    previous_page: list[dict[str, Any]] = []
    image_page_number = image_source.get("page", "")
    if include_previous_page and str(image_page_number).isdigit():
        previous_page_number = int(image_page_number) - 1
        if previous_page_number > 0:
            previous_page = [
                source
                for source in sources
                if source.get("document_id") == image_page[0]
                and source.get("file_name") == image_page[1]
                and str(source.get("page")) == str(previous_page_number)
            ]
            previous_page.sort(
                key=lambda source: source.get("content_type") != "text"
            )
    prioritized = [*matching_page, *previous_page]
    other_sources = [source for source in sources if source not in prioritized]
    if restrict_to_image_page and prioritized:
        return prioritized
    return [*prioritized, *other_sources]


def _find_matching_image_source(
    image_bytes: bytes,
    image_sources: list[dict[str, Any]],
    image_root: str,
) -> dict[str, Any] | None:
    from io import BytesIO

    from PIL import Image, ImageChops, ImageStat

    root = Path(image_root).resolve()
    with Image.open(BytesIO(image_bytes)) as image:
        uploaded = image.convert("RGB")
        uploaded.thumbnail((128, 128))
        uploaded_canvas = Image.new("RGB", (128, 128), "white")
        uploaded_canvas.paste(
            uploaded,
            ((128 - uploaded.width) // 2, (128 - uploaded.height) // 2),
        )

    for source in image_sources:
        image_path_value = source.get("image_path")
        if source.get("content_type") != "image" or not image_path_value:
            continue
        image_path = Path(image_path_value).resolve()
        if root not in image_path.parents or not image_path.is_file():
            continue
        candidate_bytes = image_path.read_bytes()
        if hashlib.sha256(candidate_bytes).digest() == hashlib.sha256(
            image_bytes
        ).digest():
            return source
        with Image.open(BytesIO(candidate_bytes)) as image:
            candidate = image.convert("RGB")
            candidate.thumbnail((128, 128))
            candidate_canvas = Image.new("RGB", (128, 128), "white")
            candidate_canvas.paste(
                candidate,
                ((128 - candidate.width) // 2, (128 - candidate.height) // 2),
            )
        difference = ImageChops.difference(uploaded_canvas, candidate_canvas)
        if ImageStat.Stat(difference).rms[0] <= 8:
            return source
    return None


def _extract_pdf_page_sources(
    image_source: dict[str, Any],
    page_numbers: list[int],
    image_root: str,
) -> list[dict[str, Any]]:
    file_name = str(image_source.get("file_name", ""))
    document_id = str(image_source.get("document_id", ""))
    if not file_name or Path(file_name).name != file_name:
        return []

    data_root = Path(image_root).resolve().parent / "data"
    pdf_path = (data_root / file_name).resolve()
    if data_root not in pdf_path.parents or not pdf_path.is_file():
        return []

    pdf_bytes = pdf_path.read_bytes()
    if hashlib.sha256(pdf_bytes).hexdigest()[:20] != document_id:
        return []

    import pymupdf

    page_sources = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_number in page_numbers:
            if page_number < 1 or page_number > len(document):
                continue
            text = document[page_number - 1].get_text().strip()
            if not text:
                continue
            page_sources.append(
                {
                    "citation_id": f"{document_id}-p{page_number}-pdf-text",
                    "document_id": document_id,
                    "file_name": file_name,
                    "page": str(page_number),
                    "content_type": "text",
                    "image_path": None,
                    "text": text[:5000],
                    "score": 1.0,
                }
            )
    return page_sources


def _ensure_requested_figure_citation(
    answer: GroundedAnswer,
    question: str,
    sources: list[dict[str, Any]],
) -> GroundedAnswer:
    if not _FIGURE_DISPLAY_REQUEST.search(question):
        return answer

    figure_source = next(
        (
            source
            for source in sources
            if source.get("content_type") == "image"
            and source.get("image_path")
            and not _is_full_page_image_source(source)
        ),
        None,
    )
    if figure_source is None or figure_source["citation_id"] in answer.citation_ids:
        return answer
    return answer.model_copy(
        update={
            "citation_ids": [*answer.citation_ids, figure_source["citation_id"]]
        }
    )


def _ensure_answer_citation(
    answer: GroundedAnswer,
    sources: list[dict[str, Any]],
) -> GroundedAnswer:
    if answer.status != "answered" or not sources:
        return answer

    allowed_ids = {source["citation_id"] for source in sources}
    valid_ids = [
        citation_id
        for citation_id in answer.citation_ids
        if citation_id in allowed_ids
    ]

    image_source = next(
        (source for source in sources if source.get("content_type") == "image"),
        None,
    )
    related_text_sources = []
    if image_source:
        page = str(image_source.get("page", ""))
        if page.isdigit():
            related_pages = {page}
            if int(page) > 1:
                related_pages.add(str(int(page) - 1))
            related_text_sources = [
                source
                for source in sources
                if source.get("content_type") == "text"
                and source.get("document_id") == image_source.get("document_id")
                and source.get("file_name") == image_source.get("file_name")
                and str(source.get("page")) in related_pages
            ]

    if related_text_sources:
        citation_sources = related_text_sources
    elif answer.citation_ids and valid_ids == answer.citation_ids:
        return answer
    else:
        citation_sources = [
            next(
                (
                    source
                    for source in sources
                    if source.get("content_type") == "text"
                    and source["citation_id"] not in valid_ids
                ),
                next(
                    (
                        source
                        for source in sources
                        if source["citation_id"] not in valid_ids
                    ),
                    sources[0],
                ),
            )
        ]
    citation_ids = [
        *valid_ids,
        *[
            source["citation_id"]
            for source in citation_sources
            if source["citation_id"] not in valid_ids
        ],
    ]
    if (
        answer.citation_ids
        and valid_ids == answer.citation_ids
        and citation_ids == answer.citation_ids
    ):
        return answer
    return answer.model_copy(
        update={
            "citation_ids": citation_ids,
            "uncertainties": [
                *answer.uncertainties,
                "Les références ont été complétées automatiquement, car le modèle "
                "n'a pas cité toutes les sources récupérées pertinentes.",
            ],
        }
    )


def check_connection(uri: str) -> None:
    from sqlalchemy import create_engine, text

    with create_engine(uri, pool_pre_ping=True).connect() as connection:
        connection.execute(text("SELECT 1"))


def validate_answer(
    raw_json: str,
    sources: list[dict[str, Any]],
) -> GroundedAnswer:
    answer = GroundedAnswer.model_validate_json(raw_json)
    return validate_answer_payload(answer, sources)


def validate_answer_payload(
    answer: GroundedAnswer,
    sources: list[dict[str, Any]],
) -> GroundedAnswer:
    allowed_ids = {source["citation_id"] for source in sources}
    unknown_ids = set(answer.citation_ids) - allowed_ids
    if unknown_ids:
        raise ValueError(
            "Le modèle a cité des références absentes des résultats de recherche: "
            + ", ".join(sorted(unknown_ids))
        )
    if answer.status == "answered" and not answer.citation_ids:
        raise ValueError("Une réponse sans référence retrouvée ne peut pas être validée.")
    if answer.status == "needs_clarification" and not answer.clarification_question:
        raise ValueError(
            "La réponse demande une clarification mais ne contient pas de question."
        )
    return answer


def _source_from_hit(hit: Any) -> dict[str, Any]:
    metadata = hit.node.metadata
    file_name = metadata.get("file_name", metadata.get("file_path", "Document inconnu"))
    page = str(metadata.get("page", metadata.get("page_label", "?")))
    content_type = metadata.get("content_type", "text")
    document_id = metadata.get("document_id", file_name)
    citation_id = metadata.get("element_id") or _stable_id(
        str(document_id),
        page,
        str(content_type),
        str(hit.node.node_id),
    )
    return {
        "citation_id": citation_id,
        "document_id": document_id,
        "file_name": file_name,
        "page": page,
        "content_type": content_type,
        "image_path": metadata.get("image_path"),
        "text": hit.node.text[:1800],
        "score": hit.score,
    }


def _retrieve_image_page_text(
    index: Any,
    image_sources: list[dict[str, Any]],
    query: str,
    top_k: int,
    include_previous_page: bool = False,
) -> list[dict[str, Any]]:
    from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

    page_keys: set[tuple[str, str]] = set()
    page_sources: list[dict[str, Any]] = []
    for source in image_sources:
        if source.get("content_type") != "image":
            continue
        file_name = str(source.get("file_name", ""))
        page = str(source.get("page", ""))
        if not file_name or not page or (file_name, page) in page_keys:
            continue
        page_numbers = [page]
        if include_previous_page and page.isdigit() and int(page) > 1:
            page_numbers.append(str(int(page) - 1))
        for page_number in page_numbers:
            page_key = (file_name, page_number)
            if page_key in page_keys:
                continue
            page_keys.add(page_key)
            page_filters = MetadataFilters(
                filters=[
                    MetadataFilter(key="file_name", value=file_name),
                    MetadataFilter(key="page", value=page_number),
                    MetadataFilter(key="content_type", value="text"),
                ]
            )
            hits = index.as_retriever(
                similarity_top_k=top_k,
                filters=page_filters,
            ).retrieve(query)
            page_sources.extend(
                _source_from_hit(hit)
                for hit in hits
                if hit.node.metadata.get("content_type") == "text"
            )
    return page_sources


def _prepare_vision_context(
    image_bytes: bytes | None,
    sources: list[dict[str, Any]],
    settings: dict[str, Any],
) -> tuple[list[bytes], list[str]]:
    from io import BytesIO

    from PIL import Image

    max_images = int(settings["max_vision_images"])
    if max_images < 1:
        raise ValueError("MAX_VISION_IMAGES doit être supérieur à zéro.")
    image_root = Path(settings["image_dir"]).resolve()
    images: list[bytes] = []
    labels: list[str] = []

    def prepare(data: bytes, label: str) -> None:
        with Image.open(BytesIO(data)) as image:
            image.thumbnail((768, 768))
            output = BytesIO()
            image.convert("RGB").save(
                output,
                format="JPEG",
                quality=80,
                optimize=True,
            )
        images.append(output.getvalue())
        labels.append(label)

    if image_bytes:
        prepare(image_bytes, "photo jointe par l'utilisateur (observation, pas une source)")

    for source in sources:
        image_path_value = source.get("image_path")
        if source["content_type"] != "image" or not image_path_value:
            continue
        if len(images) >= max_images:
            break
        image_path = Path(image_path_value).resolve(strict=True)
        if image_root not in image_path.parents:
            raise ValueError("Une source image pointe hors du dossier d'images autorisé.")
        if image_path.stat().st_size > int(settings["max_source_image_bytes"]):
            raise ValueError(
                f"L'image source {source['citation_id']} dépasse la taille maximale autorisée."
            )
        prepare(
            image_path.read_bytes(),
            f"[{source['citation_id']}] {source['file_name']}, page {source['page']}",
        )

    return images, labels


def _should_use_vision_model(
    question: str,
    history: Sequence[dict[str, Any]],
    image_bytes: bytes | None,
) -> bool:
    if image_bytes or (
        _VISUAL_INSPECTION_ACTIONS.search(question)
        or _VISUAL_DETAIL_TERMS.search(question)
    ):
        return True

    return any(
        message.get("role") == "user"
        and (
            message.get("image_bytes")
            or _VISUAL_INSPECTION_ACTIONS.search(str(message.get("content", "")))
            or _VISUAL_DETAIL_TERMS.search(str(message.get("content", "")))
        )
        for message in history[-2:]
    )


def answer_question(
    question: str,
    settings: dict[str, Any],
    embed_model: Any,
    clip_text_model: Any,
    clip_image_model: Any | None = None,
    history: list[dict[str, str]] | None = None,
    image_bytes: bytes | None = None,
) -> tuple[GroundedAnswer, list[dict[str, Any]]]:
    from langgraph.graph import END, START, StateGraph
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_ollama import ChatOllama
    from llama_index.core import VectorStoreIndex

    def retrieve_sources(state: RagState) -> dict[str, Any]:
        query = state["question"]
        top_k = int(settings["retrieval_top_k"])
        reranker_enabled = bool(str(settings.get("reranker_model") or "").strip())
        candidate_k = max(top_k * 4, top_k) if reranker_enabled else top_k
        vector_store = _make_vector_store(settings)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=embed_model,
        )
        hits = index.as_retriever(
            similarity_top_k=candidate_k
        ).retrieve(query)
        text_sources = [_source_from_hit(hit) for hit in hits]
        clip_sources = _clip_search(
            query,
            settings,
            clip_text_model,
            clip_image_model,
            state.get("image_bytes"),
        )
        image_sources = [
            source
            for source in [*text_sources, *clip_sources]
            if source.get("content_type") == "image"
        ]
        image_page_sources = _retrieve_image_page_text(
            index,
            image_sources,
            query,
            candidate_k,
        )
        sources = _merge_ranked_sources(
            [text_sources, clip_sources, image_page_sources],
            candidate_k,
        )
        preferred_image = next(
            (
                source
                for source in clip_sources
                if source.get("content_type") == "image"
            ),
            None,
        )
        if state.get("image_bytes"):
            matching_image = _find_matching_image_source(
                state["image_bytes"],
                image_sources,
                settings["image_dir"],
            )
            if matching_image:
                page_number = str(matching_image.get("page", ""))
                adjacent_pages = [int(page_number)] if page_number.isdigit() else []
                if page_number.isdigit() and int(page_number) > 1:
                    adjacent_pages.append(int(page_number) - 1)
                matching_page_text = _retrieve_image_page_text(
                    index,
                    [matching_image],
                    query,
                    candidate_k,
                    include_previous_page=True,
                )
                pdf_page_sources = _extract_pdf_page_sources(
                    matching_image,
                    adjacent_pages,
                    settings["image_dir"],
                )
                pdf_page_keys = {
                    (source["file_name"], source["page"])
                    for source in pdf_page_sources
                }
                if pdf_page_keys:
                    sources = [
                        source
                        for source in sources
                        if not (
                            source.get("content_type") == "text"
                            and (source.get("file_name"), source.get("page"))
                            in pdf_page_keys
                        )
                    ]
                    matching_page_text = [
                        source
                        for source in matching_page_text
                        if (source.get("file_name"), source.get("page"))
                        not in pdf_page_keys
                    ]
                    matching_page_text.extend(pdf_page_sources)
                sources = _merge_ranked_sources(
                    [sources, matching_page_text],
                    max(
                        candidate_k,
                        len(sources) + len(matching_page_text),
                    ),
                )
            sources = _rerank_sources(query, sources, top_k, settings)
            sources = _prioritize_image_page_sources(
                sources,
                matching_image or preferred_image,
                restrict_to_image_page=matching_image is not None,
                include_previous_page=matching_image is not None,
            )
        else:
            sources = _rerank_sources(query, sources, top_k, settings)
        return {
            "sources": sources
        }

    def generate_answer(state: RagState) -> dict[str, Any]:
        sources = state.get("sources", [])
        if not sources:
            visual_note = (
                " La photo jointe reste une observation, "
                "mais aucune source documentaire pertinente n'a été retrouvée."
                if state.get("image_bytes")
                else ""
            )
            return {
                "answer": GroundedAnswer(
                    status="needs_clarification",
                    answer=(
                        "Je ne peux pas répondre à partir des documents indexés."
                        + visual_note
                    ),
                    uncertainties=["Aucun passage ou élément visuel pertinent n'a été retrouvé."],
                    clarification_question=(
                        "Pouvez-vous préciser l'équipement ou ajouter le manuel correspondant ?"
                    ),
                )
            }

        history = state.get("history") or []
        use_vision_model = _should_use_vision_model(
            state["question"],
            history,
            state.get("image_bytes"),
        )
        vision_images, vision_labels = _prepare_vision_context(
            state.get("image_bytes"),
            sources if use_vision_model else [],
            settings,
        )
        context = "\n\n".join(
            f"[{source['citation_id']}] {source['file_name']}, "
            f"page {source['page']}, type {source['content_type']}:\n{source['text']}"
            for source in sources
        )
        recent_history = history[-6:]
        conversation = "\n".join(
            f"{message['role']}: {message['content']}" for message in recent_history
        )
        answer_prompt = load_prompt("answer_v1")

        def format_answer_prompt(
            visual_description: str,
            image_labels: str,
        ) -> str:
            return answer_prompt["user"].format(
                conversation=conversation or "(aucune)",
                question=state["question"],
                visual_description=visual_description,
                context=context,
                vision_labels=image_labels,
                schema=GroundedAnswer.model_json_schema(),
            )

        prompt = format_answer_prompt(
            visual_description=(
                state.get("visual_description")
                or (
                    "La photo jointe est transmise comme observation."
                    if state.get("image_bytes")
                    else "Aucune photo n'a été fournie dans cette requête; ne fais aucune affirmation sur une image."
                )
            ),
            image_labels="\n".join(vision_labels) or "(aucune)",
        )

        def generate_with_text_model(text_prompt: str) -> GroundedAnswer:
            chat_model = ChatOllama(
                model=settings["llm_model"],
                base_url=settings["ollama_url"],
                temperature=0.1,
                num_predict=512,
                client_kwargs={"timeout": float(settings["model_timeout"])},
                keep_alive="30m",
            )
            structured_model = chat_model.with_structured_output(
                GroundedAnswer,
                method="json_schema",
            )
            response = structured_model.invoke(
                [
                    SystemMessage(content=answer_prompt["system"]),
                    HumanMessage(content=text_prompt),
                ]
            )
            if isinstance(response, GroundedAnswer):
                return response
            if isinstance(response, dict):
                return GroundedAnswer.model_validate(response)
            raise TypeError(
                "La sortie structurée LangChain n'est ni un objet Pydantic "
                "ni un dictionnaire."
            )

        if vision_images:
            import httpx
            import ollama

            try:
                response = ollama.Client(
                    host=settings["ollama_url"],
                    timeout=float(
                        settings.get("vision_timeout", settings["model_timeout"])
                    ),
                ).chat(
                    model=settings["vision_model"],
                    messages=[
                        {
                            "role": "system",
                            "content": answer_prompt["system"],
                        },
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [
                                base64.b64encode(image).decode("ascii")
                                for image in vision_images
                            ],
                        },
                    ],
                    format=GroundedAnswer.model_json_schema(),
                    options={"temperature": 0.1, "num_predict": 512},
                    keep_alive="30m",
                )
                payload = GroundedAnswer.model_validate_json(
                    response.message.content
                )
            except Exception as exc:
                if not isinstance(
                    exc,
                    (httpx.TimeoutException, ollama.ResponseError, TimeoutError, RuntimeError),
                ):
                    error_name = type(exc).__name__
                    if "ValidationError" not in error_name and "JSON" not in str(exc):
                        raise
                fallback_prompt = (
                    format_answer_prompt(
                        visual_description=(
                            "La photo jointe n'a pas pu être analysée visuellement."
                        ),
                        image_labels=(
                            "(aucune : le modèle texte ne reçoit pas d'image)"
                        ),
                    )
                    + "\n\nLa sortie visuelle structurée n'était pas complète ou valide. "
                    "Aucune photo n'a été fournie à cette requête; ne fais aucune affirmation sur une image reçue. "
                    "L'analyse visuelle a échoué ou dépassé son délai. "
                    "Tu ne reçois "
                    "pas la photo : réponds uniquement à partir des sources "
                    "documentaires récupérées et signale cette limite. Si le texte "
                    "de la page associée décrit les composants ou leur ordre, "
                    "utilise ces éléments pour répondre au lieu de déclarer "
                    "l'information absente parce que l'image n'a pas été analysée."
                )
                payload = generate_with_text_model(fallback_prompt)
                payload = payload.model_copy(
                    update={
                        "uncertainties": [
                            *payload.uncertainties,
                            "La photo n'a pas pu être analysée visuellement; "
                            "la réponse s'appuie uniquement sur les sources "
                            "documentaires récupérées.",
                        ]
                    }
                )
        else:
            payload = generate_with_text_model(prompt)
        payload = _ensure_requested_figure_citation(
            payload,
            state["question"],
            sources,
        )
        payload = _ensure_answer_citation(payload, sources)
        parsed = validate_answer_payload(payload, sources)
        return {"answer": parsed}

    workflow = StateGraph(RagState)
    workflow.add_node("retrieve_sources", retrieve_sources)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_edge(START, "retrieve_sources")
    workflow.add_edge("retrieve_sources", "generate_answer")
    workflow.add_edge("generate_answer", END)
    result = workflow.compile().invoke(
        {
            "question": question,
            "history": history or [],
            "image_bytes": image_bytes,
        }
    )
    return result["answer"], result.get("sources", [])
