"""Serveur MCP MaintiDoc (FastMCP, transport streamable-http).

Outils exposés :
- rechercher_documents : recherche des passages dans les manuels indexés (PGVector).
- classer_demande : classe une demande (catégorie, priorité, bloquant) avec Ollama.
- creer_ticket : enregistre un ticket de maintenance dans SQLite.
- lister_tickets : liste les tickets enregistrés.
- consulter_ticket : consulte un ticket par son identifiant.

Lancement : python mcp_server.py
Point d'accès : http://127.0.0.1:23000/mcp
"""

from __future__ import annotations

import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from maintidoc_rag import (
    DEFAULT_RERANKER_MODEL,
    _make_vector_store,
    _rerank_sources,
    _source_from_hit,
)
from ticket_approval import verify_ticket_approval

load_dotenv()

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("plomberie", "electricite", "climatisation", "mecanique", "securite", "informatique")
PRIORITES = ("basse", "moyenne", "haute", "critique")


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
        "embed_dim": int(os.getenv("EMBED_DIM", "384")),
        "embed_model": os.getenv(
            "EMBED_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        "retrieval_top_k": int(os.getenv("RETRIEVAL_TOP_K", "5")),
        "reranker_model": os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b"),
        "classifier_model": os.getenv(
            "OLLAMA_CLASSIFIER_MODEL", os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
        ),
        "model_timeout": float(os.getenv("MODEL_TIMEOUT_SECONDS", "650")),
    }


def get_tickets_db_path() -> Path:
    return Path(
        os.getenv("TICKETS_DB_PATH", str(ROOT / "data" / "maintidoc_tickets.db"))
    )


@lru_cache(maxsize=1)
def _embedding_model(model_name: str) -> Any:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_name)


class ClassificationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Literal[
        "plomberie", "electricite", "climatisation", "mecanique", "securite", "informatique"
    ]
    priorite: Literal["basse", "moyenne", "haute", "critique"]
    bloquant: bool


CLASSIFICATION_PROMPT = (
    "Tu es l'assistant MaintiDoc. Classe la demande de maintenance en JSON strict "
    "avec les clés category, priorite et bloquant. Catégories : plomberie pour eau, "
    "canalisations, sanitaires et pompes de relevage; electricite pour câbles, circuits "
    "et tableaux; climatisation pour ventilation et froid; mecanique pour moteurs, "
    "transmissions, convoyeurs et machines; securite pour protections, incendie et "
    "évacuation; informatique pour logiciels et réseaux. Choisis le domaine de "
    "l'équipement concerné, pas le niveau de risque. Priorité critique seulement en cas "
    "de danger immédiat ou d'arrêt total explicitement décrit; haute pour une panne "
    "importante ou un équipement inutilisable; moyenne si un contournement reste possible; "
    "basse pour le confort ou le préventif mineur. bloquant=true seulement si la demande "
    "indique que l'activité ou l'usage de l'équipement est empêché. N'invente pas de "
    "conséquence absente de la description. N'ajoute aucun texte hors du JSON."
)


def _connect_tickets(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_tickets_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            priorite TEXT NOT NULL,
            bloquant INTEGER NOT NULL,
            description TEXT NOT NULL,
            statut TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            approval_id TEXT UNIQUE,
            approval_payload_hash TEXT,
            approved_by TEXT,
            equipment_id TEXT NOT NULL DEFAULT '',
            requested_by TEXT NOT NULL DEFAULT ''
        )
        """
    )
    existing_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(tickets)").fetchall()
    }
    for column, column_type in (
        ("approval_id", "TEXT"),
        ("approval_payload_hash", "TEXT"),
        ("approved_by", "TEXT"),
        ("equipment_id", "TEXT NOT NULL DEFAULT ''"),
        ("requested_by", "TEXT NOT NULL DEFAULT ''"),
    ):
        if column not in existing_columns:
            connection.execute(f"ALTER TABLE tickets ADD COLUMN {column} {column_type}")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS tickets_approval_id ON tickets(approval_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS tickets_equipment_status ON tickets(equipment_id, statut)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS equipment_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            equipment_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            ticket_id INTEGER UNIQUE
        )
        """
    )
    return connection


def create_ticket_record(
    title: str,
    category: str,
    priorite: str,
    bloquant: bool,
    description: str,
    db_path: Path | None = None,
    approval_token: str | None = None,
    approved_by: str = "",
    equipment_id: str = "",
    requested_by: str = "",
) -> dict[str, Any]:
    title = title.strip()
    description = description.strip()
    category = category.strip().lower()
    priorite = priorite.strip().lower()
    equipment_id = equipment_id.strip()
    if not title or not description:
        raise ValueError("Le titre et la description du ticket sont obligatoires.")
    if category not in CATEGORIES:
        raise ValueError(
            f"Catégorie invalide: {category!r}. Choix: {', '.join(CATEGORIES)}."
        )
    if priorite not in PRIORITES:
        raise ValueError(
            f"Priorité invalide: {priorite!r}. Choix: {', '.join(PRIORITES)}."
        )
    if not isinstance(bloquant, bool):
        raise ValueError("Le champ bloquant doit être un booléen.")

    approval = verify_ticket_approval(
        approval_token,
        {
            "title": title,
            "equipment_id": equipment_id,
            "category": category,
            "priorite": priorite,
            "bloquant": bloquant,
            "description": description,
        },
        approved_by,
        os.getenv("TICKET_APPROVAL_SECRET"),
    )

    connection = _connect_tickets(db_path)
    try:
        cursor = connection.execute(
            """
            INSERT INTO tickets (
                title, category, priorite, bloquant, description, statut,
                approval_id, approval_payload_hash, approved_by, equipment_id, requested_by
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(approval_id) DO NOTHING
            """,
            (
                title,
                category,
                priorite,
                int(bloquant),
                description,
                "ouvert",
                approval["approval_id"],
                approval["payload_hash"],
                approval["approved_by"],
                equipment_id,
                requested_by.strip() or approval["approved_by"],
            ),
        )
        connection.commit()
        if cursor.rowcount:
            row = connection.execute(
                "SELECT * FROM tickets WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            if equipment_id:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO equipment_history (
                        equipment_id, event_type, summary, ticket_id
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (equipment_id, "ticket_created", title, row["id"]),
                )
                connection.commit()
        else:
            row = connection.execute(
                "SELECT * FROM tickets WHERE approval_id = ?",
                (approval["approval_id"],),
            ).fetchone()
            if (
                row is None
                or row["approval_payload_hash"] != approval["payload_hash"]
                or row["approved_by"] != approval["approved_by"]
            ):
                raise ValueError("Cette approbation a déjà été utilisée pour un autre ticket.")
    finally:
        connection.close()
    return _ticket_from_row(row)


def list_ticket_records(
    db_path: Path | None = None, equipment_id: str | None = None
) -> list[dict[str, Any]]:
    connection = _connect_tickets(db_path)
    try:
        if equipment_id is None:
            rows = connection.execute("SELECT * FROM tickets ORDER BY id DESC").fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM tickets WHERE equipment_id = ? ORDER BY id DESC",
                (equipment_id.strip(),),
            ).fetchall()
    finally:
        connection.close()
    return [_ticket_from_row(row) for row in rows]


def get_open_ticket_records(equipment_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    connection = _connect_tickets(db_path)
    try:
        rows = connection.execute(
            "SELECT * FROM tickets WHERE equipment_id = ? AND statut = 'ouvert' ORDER BY id DESC",
            (equipment_id.strip(),),
        ).fetchall()
    finally:
        connection.close()
    return [_ticket_from_row(row) for row in rows]


def get_equipment_history_records(
    equipment_id: str, db_path: Path | None = None
) -> list[dict[str, Any]]:
    connection = _connect_tickets(db_path)
    try:
        rows = connection.execute(
            """
            SELECT id, equipment_id, event_type, summary, created_at, ticket_id
            FROM equipment_history WHERE equipment_id = ? ORDER BY id DESC
            """,
            (equipment_id.strip(),),
        ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


def get_ticket_record(
    ticket_id: int, db_path: Path | None = None
) -> dict[str, Any] | None:
    connection = _connect_tickets(db_path)
    try:
        row = connection.execute(
            "SELECT * FROM tickets WHERE id = ?", (int(ticket_id),)
        ).fetchone()
    finally:
        connection.close()
    return _ticket_from_row(row) if row is not None else None


def _ticket_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "category": row["category"],
        "priorite": row["priorite"],
        "bloquant": bool(row["bloquant"]),
        "description": row["description"],
        "statut": row["statut"],
        "created_at": row["created_at"],
        "equipment_id": row["equipment_id"],
        "requested_by": row["requested_by"],
        "approved_by": row["approved_by"],
    }


def search_documents(question: str, top_k: int | None = None) -> dict[str, Any]:
    """Recherche les passages pertinents dans les manuels indexés (lecture seule)."""
    question = question.strip()
    if not question:
        raise ValueError("La question est obligatoire.")
    settings = get_settings()
    requested_k = top_k if top_k is not None else int(settings["retrieval_top_k"])
    requested_k = max(1, min(int(requested_k), 10))
    try:
        from llama_index.core import VectorStoreIndex

        vector_store = _make_vector_store(settings)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=_embedding_model(settings["embed_model"]),
        )
        reranker_enabled = bool(str(settings.get("reranker_model") or "").strip())
        candidate_k = max(requested_k * 4, requested_k) if reranker_enabled else requested_k
        hits = index.as_retriever(similarity_top_k=candidate_k).retrieve(question)
        sources = []
        for hit in hits:
            source = _source_from_hit(hit)
            sources.append(
                {
                    "citation_id": source["citation_id"],
                    "file_name": source["file_name"],
                    "page": source["page"],
                    "content_type": source["content_type"],
                    "score": source["score"],
                    "text": source["text"],
                }
            )
        sources = _rerank_sources(question, sources, requested_k, settings)
        return {"question": question, "sources": sources}
    except Exception as exc:
        return {
            "question": question,
            "sources": [],
            "error": f"Recherche documentaire indisponible : {exc}",
        }


def classify_request(description: str) -> dict[str, Any]:
    """Classe une demande de maintenance avec le modèle Ollama configuré."""
    import ollama

    description = description.strip()
    if not description:
        raise ValueError("La description est obligatoire.")
    settings = get_settings()
    client = ollama.Client(
        host=settings["ollama_url"],
        timeout=float(settings["model_timeout"]),
    )
    try:
        response = client.chat(
            model=settings["classifier_model"],
            messages=[
                {"role": "system", "content": CLASSIFICATION_PROMPT},
                {"role": "user", "content": description},
            ],
            format=ClassificationOutput.model_json_schema(),
            options={"temperature": 0, "num_predict": 80},
            keep_alive="30m",
        )
        result = ClassificationOutput.model_validate_json(response.message.content)
        return {"description": description, **result.model_dump()}
    except Exception as exc:
        return {"description": description, "error": f"Classification indisponible : {exc}"}


def extract_invoice_image(image_path: str) -> dict[str, Any]:
    """Extrait une facture image située dans le dossier du projet (lecture seule)."""
    from multimodal_extraction import extraire_facture

    chemin = Path(image_path.strip())
    if not chemin.is_absolute():
        chemin = ROOT / chemin
    try:
        resolu = chemin.resolve(strict=True)
    except (OSError, RuntimeError):
        return {"error": f"Image introuvable : {image_path}"}
    if ROOT.resolve() not in resolu.parents:
        return {"error": "L'image doit se trouver dans le dossier du projet."}
    if resolu.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        return {"error": "Format d'image non pris en charge (jpg, jpeg, png, webp)."}
    if resolu.stat().st_size > 10 * 1024 * 1024:
        return {"error": "L'image dépasse la limite de 10 Mo."}
    settings = get_settings()
    runtime = {
        "ollama_url": settings["ollama_url"],
        "extract_model": os.getenv(
            "OLLAMA_EXTRACT_MODEL",
            os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
        ),
        "timeout": settings["model_timeout"],
    }
    try:
        result = extraire_facture(resolu.read_bytes(), runtime)
    except Exception as exc:
        return {"error": f"Extraction indisponible : {exc}"}
    result["image"] = str(resolu.relative_to(ROOT.resolve()))
    return result


mcp = None


def _build_server():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP(
        name="maintidoc-mcp",
        host=os.getenv("MCP_HOST", "127.0.0.1"),
        port=int(os.getenv("MCP_PORT", "23000")),
    )

    @server.tool()
    def rechercher_documents(question: str, top_k: int = 5) -> str:
        """Recherche des passages dans les manuels de maintenance indexés.

        Args:
            question: Question ou mots-clés en français.
            top_k: Nombre de passages à renvoyer (1 à 10).
        """
        result = search_documents(question, top_k=top_k)
        return json.dumps(result, ensure_ascii=False)

    @server.tool()
    def classer_demande(description: str) -> str:
        """Classe une demande de maintenance : category, priorite et bloquant.

        Args:
            description: Description en texte libre de la panne ou de la demande.
        """
        result = classify_request(description)
        return json.dumps(result, ensure_ascii=False)

    @server.tool()
    def creer_ticket(
        title: str,
        category: str,
        priorite: str,
        bloquant: bool,
        description: str,
        equipment_id: str,
        approval_token: str,
        approved_by: str,
    ) -> str:
        """Crée un ticket uniquement avec une preuve d'approbation valide.

        Args:
            title: Titre court du ticket.
            category: plomberie, electricite, climatisation, mecanique, securite ou informatique.
            priorite: basse, moyenne, haute ou critique.
            bloquant: true si la panne bloque la production ou l'équipement.
            description: Description détaillée de la demande.
            equipment_id: Identifiant de l'équipement concerné.
            approval_token: Jeton signé émis après confirmation humaine, lié au contenu.
            approved_by: Identifiant déclaré de l'approbateur associé au jeton.
        """
        try:
            ticket = create_ticket_record(
                title,
                category,
                priorite,
                bloquant,
                description,
                approval_token=approval_token,
                approved_by=approved_by,
                equipment_id=equipment_id,
            )
            return json.dumps({"ticket": ticket}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @server.tool()
    def extraire_facture(image_path: str) -> str:
        """Extrait les champs d'une facture au format image en JSON structuré (lecture seule).

        Args:
            image_path: Chemin local d'une image de facture (jpg, jpeg, png, webp).
        """
        result = extract_invoice_image(image_path)
        return json.dumps(result, ensure_ascii=False)

    @server.tool()
    def lister_tickets() -> str:
        """Liste les tickets de maintenance enregistrés (lecture seule)."""
        return json.dumps(
            {"tickets": list_ticket_records()}, ensure_ascii=False
        )

    @server.tool()
    def get_equipment_history(equipment_id: str) -> str:
        """Consulte l'historique MaintiDoc simulé d'un équipement.

        Args:
            equipment_id: Identifiant de l'équipement.
        """
        return json.dumps(
            {"equipment_id": equipment_id, "history": get_equipment_history_records(equipment_id)},
            ensure_ascii=False,
        )

    @server.tool()
    def get_open_tickets(equipment_id: str) -> str:
        """Liste les tickets ouverts d'un équipement.

        Args:
            equipment_id: Identifiant de l'équipement.
        """
        return json.dumps(
            {"equipment_id": equipment_id, "tickets": get_open_ticket_records(equipment_id)},
            ensure_ascii=False,
        )

    @server.tool()
    def consulter_ticket(ticket_id: int) -> str:
        """Consulte un ticket de maintenance par son identifiant (lecture seule).

        Args:
            ticket_id: Identifiant numérique du ticket.
        """
        ticket = get_ticket_record(ticket_id)
        if ticket is None:
            return json.dumps(
                {"error": f"Ticket introuvable: {ticket_id}"},
                ensure_ascii=False,
            )
        return json.dumps({"ticket": ticket}, ensure_ascii=False)

    return server


def get_server():
    global mcp
    if mcp is None:
        mcp = _build_server()
    return mcp


if __name__ == "__main__":
    get_server().run(transport="streamable-http")
