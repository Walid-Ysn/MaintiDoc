from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pymupdf
import numpy as np
from PIL import Image

from maintidoc_rag import (
    GroundedAnswer,
    _format_table,
    _ensure_requested_figure_citation,
    _is_full_page_image_source,
    _merge_ranked_sources,
    _should_use_vision_model,
    _source_from_hit,
    _clip_search,
    answer_question,
    build_visual_index,
    extract_pdf,
    load_prompt,
    validate_answer,
)


class GroundedAnswerTests(unittest.TestCase):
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

    def test_vision_model_receives_photo_and_retrieved_figure(self) -> None:
        source_id = "doc-p2-img1"
        payload = {
            "status": "answered",
            "answer": "Le voyant est représenté dans le manuel.",
            "citation_ids": [source_id],
            "uncertainties": [],
            "clarification_question": None,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_image = root / "manual-figure.png"
            photo = root / "uploaded-photo.png"
            Image.new("RGB", (10, 10), color="orange").save(source_image)
            Image.new("RGB", (10, 10), color="red").save(photo)
            node = SimpleNamespace(
                metadata={
                    "element_id": source_id,
                    "document_id": "doc",
                    "file_name": "manual.pdf",
                    "page": "2",
                    "content_type": "image",
                    "image_path": str(source_image),
                    "image_path": str(source_image),
                },
                text="Description d'un voyant orange.",
            )
            hit = SimpleNamespace(node=node, score=0.9)

            def retrieve(query: str) -> list[Any]:
                self.assertTrue(query)
                return [hit]

            def as_retriever(**kwargs: Any) -> Any:
                self.assertEqual(kwargs["similarity_top_k"], 5)
                return retriever

            retriever = SimpleNamespace(retrieve=retrieve)
            index = SimpleNamespace(as_retriever=as_retriever)

            def vision_chat(**kwargs: Any) -> Any:
                self.assertEqual(kwargs["model"], "local-test-vision")
                self.assertEqual(len(kwargs["messages"][1]["images"]), 2)
                return SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )

            with (
                patch("maintidoc_rag._make_vector_store", return_value=object()),
                patch("maintidoc_rag._clip_search", return_value=[]),
                patch("maintidoc_rag.describe_image", return_value="Voyant orange."),
                patch(
                    "llama_index.core.VectorStoreIndex.from_vector_store",
                    return_value=index,
                ),
                patch(
                    "ollama.Client",
                    return_value=SimpleNamespace(chat=vision_chat),
                ),
            ):
                answer, sources = answer_question(
                    "Que signifie le voyant ?",
                    {
                        "ollama_url": "http://localhost:11434",
                        "llm_model": "local-test",
                        "vision_model": "local-test-vision",
                        "retrieval_top_k": 5,
                        "model_timeout": 3,
                        "image_dir": str(root),
                        "max_vision_images": 3,
                        "max_source_image_bytes": 1024 * 1024,
                    },
                    embed_model=object(),
                    clip_text_model=object(),
                    clip_image_model=object(),
                    image_bytes=photo.read_bytes(),
                )

        self.assertEqual(answer.citation_ids, [source_id])
        self.assertEqual(sources[0]["citation_id"], source_id)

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

    def test_formats_extracted_table_rows(self) -> None:
        formatted = _format_table([["Élément", "Valeur"], ["Température", "80 °C"]])

        self.assertEqual(formatted, "Élément | Valeur\nTempérature | 80 °C")


if __name__ == "__main__":
    unittest.main()
