from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pymupdf
import numpy as np
from PIL import Image

from maintidoc_rag import (
    GroundedAnswer,
    _format_table,
    _ensure_answer_citation,
    _extract_pdf_page_sources,
    _ensure_requested_figure_citation,
    _is_full_page_image_source,
    _merge_ranked_sources,
    _rerank_sources,
    _find_matching_image_source,
    _prioritize_image_page_sources,
    _retrieve_image_page_text,
    _should_use_vision_model,
    _source_from_hit,
    _clip_search,
    answer_question,
    build_visual_index,
    extract_pdf,
    load_prompt,
    prepare_uploaded_image,
    validate_answer,
)


class GroundedAnswerTests(unittest.TestCase):
    def test_prepare_uploaded_image_verifies_png_before_creating_preview(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("RGB", (16, 8), color="orange").save(
            image_buffer,
            format="PNG",
        )

        preview_bytes = prepare_uploaded_image(image_buffer.getvalue(), max_pixels=128)

        with Image.open(io.BytesIO(preview_bytes)) as preview:
            self.assertEqual(preview.format, "JPEG")
            self.assertEqual(preview.size, (16, 8))

    def test_explicit_figure_display_adds_only_a_real_figure_citation(self) -> None:
        answer = GroundedAnswer(
            status="answered",
            answer="La figure présente l'architecture.",
            citation_ids=["text-source"],
        )
        sources = [
            {
                "citation_id": "page-source",
                "content_type": "image",
                "image_path": r"C:\manual\doc_p1_page.png",
            },
            {
                "citation_id": "figure-source",
                "content_type": "image",
                "image_path": r"C:\manual\doc_p3_img1.png",
            },
        ]

        updated = _ensure_requested_figure_citation(
            answer,
            "Montre-moi uniquement la figure 1.",
            sources,
        )

        self.assertEqual(updated.citation_ids, ["text-source", "figure-source"])
        self.assertTrue(_is_full_page_image_source(sources[0]))
        self.assertFalse(_is_full_page_image_source(sources[1]))

    def test_answer_without_citations_uses_a_retrieved_text_source(self) -> None:
        answer = GroundedAnswer(status="answered", answer="Réponse tirée du manuel.")
        sources = [
            {"citation_id": "figure-source", "content_type": "image"},
            {"citation_id": "text-source", "content_type": "text"},
        ]

        updated = _ensure_answer_citation(answer, sources)

        self.assertEqual(updated.citation_ids, ["text-source"])
        self.assertIn("automatiquement", updated.uncertainties[0])

    def test_answer_with_unknown_citation_is_replaced_by_a_retrieved_source(self) -> None:
        answer = GroundedAnswer(
            status="answered",
            answer="Réponse tirée du manuel.",
            citation_ids=["invented-source"],
        )
        sources = [{"citation_id": "text-source", "content_type": "text"}]

        updated = _ensure_answer_citation(answer, sources)

        self.assertEqual(updated.citation_ids, ["text-source"])
        self.assertIn("complétées automatiquement", updated.uncertainties[0])

    def test_image_answer_automatically_cites_its_page_and_previous_page(self) -> None:
        answer = GroundedAnswer(status="answered", answer="Résumé.")
        sources = [
            {
                "citation_id": "figure-p3",
                "document_id": "manual",
                "file_name": "manual.pdf",
                "page": "3",
                "content_type": "image",
            },
            {
                "citation_id": "text-p3",
                "document_id": "manual",
                "file_name": "manual.pdf",
                "page": "3",
                "content_type": "text",
            },
            {
                "citation_id": "text-p2",
                "document_id": "manual",
                "file_name": "manual.pdf",
                "page": "2",
                "content_type": "text",
            },
            {
                "citation_id": "unrelated-text",
                "document_id": "other",
                "file_name": "other.pdf",
                "page": "1",
                "content_type": "text",
            },
        ]

        updated = _ensure_answer_citation(answer, sources)

        self.assertEqual(updated.citation_ids, ["text-p3", "text-p2"])
        partially_cited = _ensure_answer_citation(
            answer.model_copy(update={"citation_ids": ["text-p3"]}),
            sources,
        )
        self.assertEqual(partially_cited.citation_ids, ["text-p3", "text-p2"])

    def test_attached_image_prioritizes_sources_from_its_matched_page(self) -> None:
        page_three_text = {
            "citation_id": "page-three-text",
            "document_id": "manual",
            "file_name": "manual.pdf",
            "page": "3",
        }
        page_four_text = {
            "citation_id": "page-four-text",
            "document_id": "manual",
            "file_name": "manual.pdf",
            "page": "4",
        }
        page_two_text = {
            "citation_id": "page-two-text",
            "document_id": "manual",
            "file_name": "manual.pdf",
            "page": "2",
        }
        matched_image = {
            "citation_id": "page-three-image",
            "document_id": "manual",
            "file_name": "manual.pdf",
            "page": "3",
            "content_type": "image",
        }

        prioritized = _prioritize_image_page_sources(
            [page_four_text, page_two_text, page_three_text, matched_image],
            matched_image,
            restrict_to_image_page=True,
            include_previous_page=True,
        )

        self.assertEqual(
            [source["citation_id"] for source in prioritized],
            ["page-three-text", "page-three-image", "page-two-text"],
        )

    def test_uploaded_figure_matches_its_extracted_source_after_jpeg_preview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            matching_path = root / "matching.png"
            decoy_path = root / "decoy.png"
            Image.new("RGB", (40, 30), color="orange").save(matching_path)
            Image.new("RGB", (40, 30), color="blue").save(decoy_path)
            uploaded = prepare_uploaded_image(
                matching_path.read_bytes(),
                max_pixels=1200,
            )
            matching_source = {
                "citation_id": "matching",
                "content_type": "image",
                "image_path": str(matching_path),
            }
            decoy_source = {
                "citation_id": "decoy",
                "content_type": "image",
                "image_path": str(decoy_path),
            }

            match = _find_matching_image_source(
                uploaded,
                [decoy_source, matching_source],
                str(root),
            )

        self.assertEqual(match, matching_source)

    def test_reranker_reorders_sources_and_keeps_top_k(self) -> None:
        sources = [
            {"citation_id": "a", "text": "passage sans rapport"},
            {"citation_id": "b", "text": "procédure de consignation"},
            {"citation_id": "c", "text": "autre passage"},
        ]

        class FakeScorer:
            def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [0.1, 0.9, 0.4][: len(pairs)]

        with patch("maintidoc_rag._cross_encoder", return_value=FakeScorer()):
            ranked = _rerank_sources(
                "Comment consigner une machine ?",
                sources,
                top_k=2,
                settings={"reranker_model": "modele-test"},
            )

        self.assertEqual([source["citation_id"] for source in ranked], ["b", "c"])
        self.assertAlmostEqual(ranked[0]["score"], 0.9)
        self.assertAlmostEqual(ranked[0]["rerank_score"], 0.9)

    def test_reranker_is_skipped_when_model_is_not_configured(self) -> None:
        sources = [
            {"citation_id": "a", "text": "premier"},
            {"citation_id": "b", "text": "deuxième"},
        ]

        retained = _rerank_sources("question", sources, top_k=1, settings={})

        self.assertEqual([source["citation_id"] for source in retained], ["a"])

    def test_reranker_falls_back_when_model_is_unavailable(self) -> None:
        sources = [
            {"citation_id": "a", "text": "premier"},
            {"citation_id": "b", "text": "deuxième"},
        ]

        with patch("maintidoc_rag._cross_encoder", side_effect=OSError("modèle absent")):
            retained = _rerank_sources(
                "question",
                sources,
                top_k=2,
                settings={"reranker_model": "modele-absent"},
            )

        self.assertEqual([source["citation_id"] for source in retained], ["a", "b"])

    def test_source_fusion_excludes_full_page_snapshots(self) -> None:
        page_source = {
            "citation_id": "doc-p1-page",
            "content_type": "image",
            "image_path": r"C:\manual\extracted_images\doc_p1_page.png",
        }
        figure_source = {
            "citation_id": "doc-p3-figure1",
            "content_type": "image",
            "image_path": r"C:\manual\extracted_images\doc_p3_img1.png",
        }

        sources = _merge_ranked_sources(
            [[page_source, figure_source]],
            top_k=5,
        )

        self.assertEqual(
            [source["citation_id"] for source in sources],
            ["doc-p3-figure1"],
        )

    def test_text_only_answer_never_claims_an_image_was_received(self) -> None:
        question = "Bonjour, peux-tu confirmer que tu es MaintiDoc ?"
        sample = "Aucune photo n'a été fournie dans cette requête; ne fais aucune affirmation sur une image."
        self.assertIn("aucune photo", sample.casefold())
        self.assertNotIn("image jointe", question)

    def test_vision_model_is_reserved_for_visual_questions_and_images(self) -> None:
        self.assertFalse(
            _should_use_vision_model(
                "Quel problème l'attention résout-elle ? Cite les pages.",
                [],
                None,
            )
        )
        self.assertFalse(
            _should_use_vision_model(
                "Explique la figure 1 et le tableau 1, puis cite les sources.",
                [],
                None,
            )
        )
        self.assertTrue(
            _should_use_vision_model("Décris la figure 2 en détail.", [], None)
        )
        self.assertTrue(
            _should_use_vision_model("Quelle est la couleur de la flèche ?", [], None)
        )
        self.assertTrue(_should_use_vision_model("Compare ces éléments.", [], b"photo"))
        self.assertTrue(
            _should_use_vision_model(
                "Et que signifie-t-elle ?",
                [{"role": "user", "content": "Décris cette image."}],
                None,
            )
        )
        self.assertFalse(
            _should_use_vision_model(
                "Et que compare-t-il ?",
                [{"role": "user", "content": "Explique la figure 1."}],
                None,
            )
        )

    def test_prompts_are_versioned_and_define_all_answer_inputs(self) -> None:
        prompt = load_prompt("answer_v1")

        self.assertEqual(prompt["version"], "answer_v1")
        for field in (
            "conversation",
            "question",
            "visual_description",
            "context",
            "vision_labels",
            "schema",
        ):
            self.assertIn("{" + field + "}", prompt["user"])
        with self.assertRaisesRegex(ValueError, "inconnue"):
            load_prompt("answer_v999")

    def test_accepts_only_retrieved_citation_ids(self) -> None:
        sources = [{"citation_id": "doc-p2-figure1"}]
        payload = {
            "status": "answered",
            "answer": "Voir la figure.",
            "citation_ids": ["doc-p2-figure1"],
            "uncertainties": [],
            "clarification_question": None,
        }

        answer = validate_answer(json.dumps(payload), sources)

        self.assertEqual(answer.citation_ids, ["doc-p2-figure1"])

    def test_rejects_unknown_citation_ids(self) -> None:
        payload = {
            "status": "answered",
            "answer": "Réponse non étayée.",
            "citation_ids": ["invented-page"],
            "uncertainties": [],
            "clarification_question": None,
        }

        with self.assertRaisesRegex(ValueError, "absentes des résultats"):
            validate_answer(json.dumps(payload), [{"citation_id": "real-page"}])

    def test_rejects_answer_without_citations(self) -> None:
        payload = {
            "status": "answered",
            "answer": "Réponse sans source.",
            "citation_ids": [],
            "uncertainties": [],
            "clarification_question": None,
        }

        with self.assertRaisesRegex(ValueError, "sans référence"):
            validate_answer(json.dumps(payload), [{"citation_id": "real-page"}])

    def test_generates_answer_with_exact_retrieved_source(self) -> None:
        source_id = "doc-p1-text-chunk1"
        payload = {
            "status": "answered",
            "answer": "La procédure indique de vérifier le manuel.",
            "citation_ids": [source_id],
            "uncertainties": [],
            "clarification_question": None,
        }
        node = SimpleNamespace(
            metadata={
                "element_id": source_id,
                "document_id": "doc",
                "file_name": "manual.pdf",
                "page": "1",
                "content_type": "text",
            },
            text="Extrait vérifiable du manuel.",
        )
        hit = SimpleNamespace(node=node, score=0.9)

        def retrieve(query: str) -> list[Any]:
            self.assertTrue(query)
            return [hit]

        def as_retriever(**kwargs: Any) -> Any:
            self.assertEqual(kwargs["similarity_top_k"], 5)
            return retriever

        def fake_invoke(messages: list[Any]) -> dict[str, Any]:
            self.assertEqual(len(messages), 2)
            return payload

        structured_model = SimpleNamespace(invoke=fake_invoke)

        def with_structured_output(schema: Any, *, method: str) -> Any:
            self.assertEqual(schema.__name__, "GroundedAnswer")
            self.assertEqual(method, "json_schema")
            return structured_model

        retriever = SimpleNamespace(retrieve=retrieve)
        index = SimpleNamespace(as_retriever=as_retriever)
        fake_chat = SimpleNamespace(with_structured_output=with_structured_output)

        with (
            patch("maintidoc_rag._make_vector_store", return_value=object()),
            patch("maintidoc_rag._clip_search", return_value=[]),
            patch(
                "llama_index.core.VectorStoreIndex.from_vector_store",
                return_value=index,
            ),
            patch("langchain_ollama.ChatOllama", return_value=fake_chat),
        ):
            answer, sources = answer_question(
                "Quelle est la procédure ?",
                {
                    "ollama_url": "http://localhost:11434",
                    "llm_model": "local-test",
                    "vision_model": "local-test-vision",
                    "retrieval_top_k": 5,
                    "model_timeout": 3,
                    "image_dir": str(Path.cwd() / "extracted_images"),
                    "max_vision_images": 3,
                    "max_source_image_bytes": 1024 * 1024,
                },
                embed_model=object(),
                clip_text_model=object(),
            )

        self.assertEqual(answer.status, "answered")
        self.assertEqual(answer.citation_ids, [source_id])
        self.assertEqual([source["citation_id"] for source in sources], [source_id])

    def test_vision_timeout_falls_back_to_text_answer(self) -> None:
        image_source_id = "doc-p2-img1"
        text_source_id = "doc-p2-text"
        payload = {
            "status": "answered",
            "answer": "Le voyant est représenté dans le manuel.",
            "citation_ids": [],
            "uncertainties": [],
            "clarification_question": None,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_image = root / "manual-figure.png"
            photo = root / "uploaded-photo.png"
            Image.new("RGB", (10, 10), color="orange").save(source_image)
            Image.new("RGB", (10, 10), color="red").save(photo)
            image_node = SimpleNamespace(
                metadata={
                    "element_id": image_source_id,
                    "document_id": "doc",
                    "file_name": "manual.pdf",
                    "page": "2",
                    "content_type": "image",
                    "image_path": str(source_image),
                    "image_path": str(source_image),
                },
                text="Figure extraite; description automatique indisponible.",
            )
            image_hit = SimpleNamespace(node=image_node, score=0.9)
            page_text_hit = SimpleNamespace(
                node=SimpleNamespace(
                    metadata={
                        "element_id": text_source_id,
                        "document_id": "doc",
                        "file_name": "manual.pdf",
                        "page": "2",
                        "content_type": "text",
                    },
                    text="The decoder performs attention over the encoder output.",
                ),
                score=0.8,
            )

            def retrieve(query: str) -> list[Any]:
                self.assertEqual(query, "Que signifie le voyant ?")
                return []

            def as_retriever(**kwargs: Any) -> Any:
                self.assertEqual(kwargs["similarity_top_k"], 5)
                if "filters" in kwargs:
                    return SimpleNamespace(
                        retrieve=lambda query: [page_text_hit]
                    )
                return retriever

            retriever = SimpleNamespace(retrieve=retrieve)
            index = SimpleNamespace(as_retriever=as_retriever)

            def vision_chat(**kwargs: Any) -> Any:
                self.assertEqual(kwargs["model"], "local-test-vision")
                self.assertEqual(len(kwargs["messages"][1]["images"]), 2)
                raise httpx.ReadTimeout("vision request timed out")

            def invoke_text(messages: list[Any]) -> dict[str, Any]:
                self.assertIn("Tu ne reçois pas la photo", messages[1].content)
                self.assertIn(
                    "décrit les composants ou leur ordre",
                    messages[1].content,
                )
                self.assertIn(
                    "(aucune : le modèle texte ne reçoit pas d'image)",
                    messages[1].content,
                )
                self.assertIn(
                    "The decoder performs attention over the encoder output.",
                    messages[1].content,
                )
                return payload

            structured_model = SimpleNamespace(invoke=invoke_text)
            fallback_chat = SimpleNamespace(
                with_structured_output=lambda schema, *, method: structured_model
            )

            with (
                patch("maintidoc_rag._make_vector_store", return_value=object()),
                patch(
                    "maintidoc_rag._clip_search",
                    return_value=[
                        _source_from_hit(
                            SimpleNamespace(node=image_node, score=0.9)
                        )
                    ],
                ),
                patch(
                    "maintidoc_rag.describe_image",
                    side_effect=AssertionError(
                        "A photo jointe ne doit pas déclencher une seconde analyse."
                    ),
                ),
                patch(
                    "llama_index.core.VectorStoreIndex.from_vector_store",
                    return_value=index,
                ),
                patch(
                    "ollama.Client",
                    return_value=SimpleNamespace(chat=vision_chat),
                ),
                patch("langchain_ollama.ChatOllama", return_value=fallback_chat),
            ):
                answer, sources = answer_question(
                    "Que signifie le voyant ?",
                    {
                        "ollama_url": "http://localhost:11434",
                        "llm_model": "local-test",
                        "vision_model": "local-test-vision",
                        "retrieval_top_k": 5,
                        "model_timeout": 3,
                        "vision_timeout": 1,
                        "image_dir": str(root),
                        "max_vision_images": 3,
                        "max_source_image_bytes": 1024 * 1024,
                    },
                    embed_model=object(),
                    clip_text_model=object(),
                    clip_image_model=object(),
                    image_bytes=photo.read_bytes(),
                )

        self.assertEqual(answer.citation_ids, [text_source_id])
        self.assertEqual(
            {source["citation_id"] for source in sources},
            {image_source_id, text_source_id},
        )
        self.assertIn("n'a pas pu être analysée visuellement", answer.uncertainties[0])
        self.assertIn("complétées automatiquement", answer.uncertainties[1])

    def test_legacy_sources_without_element_ids_receive_a_stable_id(self) -> None:
        node = SimpleNamespace(
            metadata={"file_name": "old.pdf", "page_label": "3"},
            text="Ancien extrait indexé.",
            node_id="legacy-node",
        )
        hit = SimpleNamespace(node=node, score=0.5)

        first = _source_from_hit(hit)
        second = _source_from_hit(hit)

        self.assertEqual(first["citation_id"], second["citation_id"])
        self.assertEqual(first["page"], "3")


class PdfExtractionTests(unittest.TestCase):
    def test_extracts_page_text_and_indexes_figure_description(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "figure.png"
            Image.new("RGB", (12, 12), color="orange").save(image_path)
            pdf_path = root / "manual.pdf"

            document = pymupdf.open()
            page = document.new_page()
            page.insert_text((72, 72), "Consigne documentaire de test.")
            page.insert_image(pymupdf.Rect(72, 100, 150, 178), filename=str(image_path))
            for x in (72, 161, 250):
                page.draw_line((x, 200), (x, 260))
            for y in (200, 230, 260):
                page.draw_line((72, y), (250, y))
            page.insert_text((76, 218), "Élément")
            page.insert_text((165, 218), "Valeur")
            page.insert_text((76, 248), "Température")
            page.insert_text((165, 248), "80 C")
            document.save(pdf_path)
            document.close()

            settings: dict[str, Any] = {
                "max_pdf_pages": 10,
                "enable_ocr": False,
                "vision_model": "local-test-vision",
            }
            description_calls: list[bytes] = []

            def describe_image(data: bytes) -> str:
                description_calls.append(data)
                return "Un témoin orange est visible."

            nodes, figures, warnings = extract_pdf(
                pdf_path,
                root / "extracted",
                {
                    **settings,
                    "max_images_per_pdf": 10,
                },
                image_describer=describe_image,
            )

            self.assertFalse(warnings)
            self.assertEqual(len(figures), 1)
            self.assertTrue(figures[0]["indexed"])
            self.assertTrue(Path(figures[0]["path"]).is_file())
            self.assertEqual(
                {node.metadata["content_type"] for node in nodes},
                {"text", "table", "image"},
            )
            image_node = next(node for node in nodes if node.metadata["content_type"] == "image")
            self.assertIn("témoin orange", image_node.text)
            self.assertEqual(image_node.metadata["page"], "1")
            table_node = next(node for node in nodes if node.metadata["content_type"] == "table")
            self.assertIn("Température", table_node.text)
            self.assertEqual(len(description_calls), 1)

            cached_nodes, cached_figures, cached_warnings = extract_pdf(
                pdf_path,
                root / "extracted",
                {
                    **settings,
                    "max_images_per_pdf": 10,
                },
                image_describer=describe_image,
            )
            self.assertFalse(cached_warnings)
            self.assertEqual(len(description_calls), 1)
            self.assertEqual(cached_figures[0]["description"], figures[0]["description"])
            cached_image_node = next(
                node
                for node in cached_nodes
                if node.metadata["content_type"] == "image"
            )
            self.assertEqual(cached_image_node.text, image_node.text)

            extract_pdf(
                pdf_path,
                root / "extracted",
                {
                    **settings,
                    "vision_model": "different-vision-model",
                    "max_images_per_pdf": 10,
                },
                image_describer=describe_image,
            )
            self.assertEqual(len(description_calls), 2)

            class FakeClipModel:
                def get_sentence_embedding_dimension(self) -> int:
                    return 512

                def encode(self, items: list[Any], **kwargs: Any) -> np.ndarray:
                    if not items or not kwargs.get("normalize_embeddings"):
                        raise AssertionError("Expected normalized image embeddings.")
                    return np.full((1, 512), 0.1, dtype=float)

            indexed_nodes: list[Any] = []

            def save_nodes(clip_nodes: list[Any]) -> list[str]:
                indexed_nodes.extend(clip_nodes)
                return [node.node_id for node in clip_nodes]

            with patch(
                "maintidoc_rag._make_clip_vector_store",
                return_value=SimpleNamespace(add=save_nodes),
            ):
                visual_count = build_visual_index(
                    figures,
                    {
                        "clip_embed_dim": 512,
                        "vision_model": "local-test-vision",
                    },
                    FakeClipModel(),
                )

            self.assertEqual(visual_count, 1)
            self.assertEqual(indexed_nodes[0].metadata["element_id"], image_node.metadata["element_id"])
            self.assertEqual(len(indexed_nodes[0].embedding), 512)

    def test_clip_search_combines_text_and_attached_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            photo = Path(temp_dir) / "photo.png"
            Image.new("RGB", (8, 8), color="orange").save(photo)
            image_bytes = photo.read_bytes()
            node = SimpleNamespace(
                metadata={
                    "element_id": "doc-p2-img1",
                    "document_id": "doc",
                    "file_name": "manual.pdf",
                    "page": "2",
                    "content_type": "image",
                    "image_path": str(photo),
                },
                text="Voyant orange de commande.",
                node_id="clip-image-1",
            )
            searches: list[list[float]] = []

            def query(vector_query: Any) -> Any:
                self.assertEqual(vector_query.similarity_top_k, 12)
                searches.append(vector_query.query_embedding)
                return SimpleNamespace(nodes=[node], similarities=[0.9])

            class FakeClipModel:
                def encode(self, items: list[Any], **kwargs: Any) -> np.ndarray:
                    if not kwargs.get("normalize_embeddings"):
                        raise AssertionError("Expected normalized CLIP embeddings.")
                    return np.full((1, 4), len(items[0]) if isinstance(items[0], str) else 1)

            with patch(
                "maintidoc_rag._make_clip_vector_store",
                return_value=SimpleNamespace(query=query),
            ):
                sources = _clip_search(
                    "Que signifie le voyant ?",
                    {"retrieval_top_k": 3, "clip_embed_dim": 4},
                    clip_text_model=FakeClipModel(),
                    clip_image_model=FakeClipModel(),
                    image_bytes=image_bytes,
                )

            self.assertEqual(len(searches), 2)
            self.assertEqual(searches[0], [1, 1, 1, 1])
            self.assertGreater(searches[1][0], searches[0][0])
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0]["citation_id"], "doc-p2-img1")

    def test_reciprocal_rank_fusion_deduplicates_same_figure(self) -> None:
        image = {"citation_id": "figure-1", "score": 0.95}
        text = {"citation_id": "passage-1", "score": 0.7}

        merged = _merge_ranked_sources([[image, text], [image]], top_k=2)

        self.assertEqual(
            [source["citation_id"] for source in merged],
            ["figure-1", "passage-1"],
        )
        self.assertEqual(merged[0]["score"], 2 / 61)

    def test_repeated_vector_rows_do_not_inflate_a_source_rank(self) -> None:
        image = {"citation_id": "figure-1", "content_type": "image"}
        text = {"citation_id": "passage-1", "content_type": "text"}

        merged = _merge_ranked_sources([[image, image, image, text]], top_k=2)

        self.assertEqual([source["citation_id"] for source in merged], ["figure-1", "passage-1"])
        self.assertEqual(merged[0]["score"], 1 / 61)

    def test_image_source_retrieves_text_from_its_document_page(self) -> None:
        text_node = SimpleNamespace(
            metadata={
                "element_id": "doc-p3-text",
                "document_id": "doc",
                "file_name": "manual.pdf",
                "page": "3",
                "content_type": "text",
            },
            text="The decoder performs attention over the encoder output.",
            node_id="doc-p3-text",
        )
        hit = SimpleNamespace(node=text_node, score=0.8)

        class FakeRetriever:
            def retrieve(self, query: str) -> list[Any]:
                self_query = "Explain the encoder and decoder flow."
                if query != self_query:
                    raise AssertionError(f"Unexpected page query: {query}")
                return [hit]

        def as_retriever(**kwargs: Any) -> Any:
            self.assertEqual(kwargs["similarity_top_k"], 3)
            filters = kwargs["filters"].filters
            self.assertEqual(
                [(item.key, item.value) for item in filters],
                [
                    ("file_name", "manual.pdf"),
                    ("page", "3"),
                    ("content_type", "text"),
                ],
            )
            return FakeRetriever()

        sources = _retrieve_image_page_text(
            SimpleNamespace(as_retriever=as_retriever),
            [
                {
                    "citation_id": "doc-p3-img1",
                    "file_name": "manual.pdf",
                    "page": "3",
                    "content_type": "image",
                }
            ],
            "Explain the encoder and decoder flow.",
            top_k=3,
        )

        self.assertEqual([source["citation_id"] for source in sources], ["doc-p3-text"])
        self.assertIn("encoder output", sources[0]["text"])

    def test_extracts_local_pdf_pages_only_when_document_hash_matches(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            image_dir = root / "extracted_images"
            data_dir.mkdir()
            image_dir.mkdir()
            pdf_path = data_dir / "manual.pdf"
            document = pymupdf.open()
            document.new_page().insert_text((72, 72), "Encoder architecture.")
            document.new_page().insert_text((72, 72), "Decoder architecture.")
            document.save(pdf_path)
            document.close()
            document_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:20]
            image_source = {
                "document_id": document_id,
                "file_name": pdf_path.name,
            }

            sources = _extract_pdf_page_sources(
                image_source,
                [2, 1],
                str(image_dir),
            )
            mismatched_sources = _extract_pdf_page_sources(
                {**image_source, "document_id": "wrong-document"},
                [1],
                str(image_dir),
            )

        self.assertEqual(
            [source["page"] for source in sources],
            ["2", "1"],
        )
        self.assertIn("Decoder architecture.", sources[0]["text"])
        self.assertEqual(mismatched_sources, [])

    def test_exact_image_match_can_retrieve_text_from_previous_page(self) -> None:
        hits_by_page = {}
        for page in ("2", "3"):
            node = SimpleNamespace(
                metadata={
                    "element_id": f"doc-p{page}-text",
                    "document_id": "doc",
                    "file_name": "manual.pdf",
                    "page": page,
                    "content_type": "text",
                },
                text=f"Text from page {page}.",
                node_id=f"doc-p{page}-text",
            )
            hits_by_page[page] = [SimpleNamespace(node=node, score=0.8)]

        def as_retriever(**kwargs: Any) -> Any:
            filters = kwargs["filters"].filters
            page = next(item.value for item in filters if item.key == "page")
            return SimpleNamespace(retrieve=lambda query: hits_by_page[page])

        sources = _retrieve_image_page_text(
            SimpleNamespace(as_retriever=as_retriever),
            [
                {
                    "citation_id": "doc-p3-img1",
                    "file_name": "manual.pdf",
                    "page": "3",
                    "content_type": "image",
                }
            ],
            "Explain the encoder and decoder flow.",
            top_k=3,
            include_previous_page=True,
        )

        self.assertEqual(
            [source["citation_id"] for source in sources],
            ["doc-p3-text", "doc-p2-text"],
        )

    def test_formats_extracted_table_rows(self) -> None:
        formatted = _format_table([["Élément", "Valeur"], ["Température", "80 °C"]])

        self.assertEqual(formatted, "Élément | Valeur\nTempérature | 80 °C")


if __name__ == "__main__":
    unittest.main()
