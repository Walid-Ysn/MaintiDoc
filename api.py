from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()

ROOT = Path(__file__).resolve().parent
DEFAULT_ANALYZE_QUESTION = (
    "Décris les éléments visibles et retrouve les sources documentaires pertinentes."
)
DRAFT_TTL_SECONDS = 30 * 60
EQUIPMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")

app = FastAPI(
    title="MaintiDoc API",
    description="API documentaire et tickets de maintenance avec approbation humaine.",
    version="1.0.0",
)
_rate_lock = Lock()
_rate_buckets: dict[str, deque[float]] = {}


@dataclass(frozen=True)
class Principal:
    subject: str
    roles: frozenset[str]
    equipment_ids: frozenset[str]


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


class TicketDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equipment_id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=160)
    category: Literal[
        "plomberie", "electricite", "climatisation", "mecanique", "securite", "informatique"
    ]
    priorite: Literal["basse", "moyenne", "haute", "critique"]
    bloquant: bool
    description: str = Field(min_length=1, max_length=4000)


def _api_key_config() -> dict[str, Any]:
    raw = os.getenv("MAINTIDOC_API_KEYS", "").strip()
    if not raw:
        return {}
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=503, detail="Configuration des identités invalide.") from exc
    if not isinstance(config, dict):
        raise HTTPException(status_code=503, detail="Configuration des identités invalide.")
    return config


def get_principal(authorization: str | None = Header(default=None)) -> Principal:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Authentification requise.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    supplied = authorization[7:].strip()
    identities = _api_key_config()
    if not identities:
        raise HTTPException(status_code=503, detail="Aucune identité API n'est configurée.")

    identity: Any = None
    for configured_token, metadata in identities.items():
        if isinstance(configured_token, str) and hmac.compare_digest(
            supplied.encode("utf-8"), configured_token.encode("utf-8")
        ):
            identity = metadata
    if not isinstance(identity, dict):
        raise HTTPException(
            status_code=401,
            detail="Jeton invalide.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    subject = str(identity.get("subject", "")).strip()
    roles = identity.get("roles", [])
    equipment_ids = identity.get("equipment_ids", [])
    if (
        len(supplied) < 32
        or not subject
        or not isinstance(roles, list)
        or not isinstance(equipment_ids, list)
    ):
        raise HTTPException(status_code=503, detail="Identité API mal configurée.")
    principal = Principal(
        subject=subject,
        roles=frozenset(str(role) for role in roles),
        equipment_ids=frozenset(str(item) for item in equipment_ids),
    )
    _enforce_rate_limit(principal)
    return principal


def _require_role(principal: Principal, role: str) -> None:
    if role not in principal.roles and "admin" not in principal.roles:
        raise HTTPException(status_code=403, detail="Permission insuffisante.")


def _enforce_rate_limit(principal: Principal) -> None:
    limit = int(os.getenv("API_RATE_LIMIT_PER_MINUTE", "60"))
    now = time.monotonic()
    with _rate_lock:
        requests = _rate_buckets.setdefault(principal.subject, deque())
        while requests and requests[0] <= now - 60:
            requests.popleft()
        if len(requests) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Limite de requêtes atteinte; réessayez dans une minute.",
                headers={"Retry-After": "60"},
            )
        requests.append(now)


def _require_equipment(principal: Principal, equipment_id: str) -> None:
    if not EQUIPMENT_ID_PATTERN.fullmatch(equipment_id):
        raise HTTPException(status_code=422, detail="Identifiant d'équipement invalide.")
    if "admin" not in principal.roles and equipment_id not in principal.equipment_ids:
        raise HTTPException(status_code=403, detail="Accès à cet équipement refusé.")


def _service_connection():
    from mcp_server import _connect_tickets

    connection = _connect_tickets()
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ticket_drafts (
            draft_id TEXT PRIMARY KEY,
            equipment_id TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            priorite TEXT NOT NULL,
            bloquant INTEGER NOT NULL,
            description TEXT NOT NULL,
            requested_by TEXT NOT NULL,
            approved_by TEXT,
            approval_token TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            ticket_id INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            expires_at INTEGER NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS drafts_equipment_status ON ticket_drafts(equipment_id, status)"
    )
    return connection


def _draft_payload(row: Any) -> dict[str, Any]:
    return {
        "draft_id": row["draft_id"],
        "equipment_id": row["equipment_id"],
        "title": row["title"],
        "category": row["category"],
        "priorite": row["priorite"],
        "bloquant": bool(row["bloquant"]),
        "description": row["description"],
        "requested_by": row["requested_by"],
        "status": row["status"],
        "created_at": row["created_at"],
        "expires_at": row["expires_at"],
    }


def _rag_settings() -> dict[str, Any]:
    from mcp_server import get_settings

    settings = get_settings()
    settings.update(
        {
            "clip_table_name": os.getenv("PGVECTOR_CLIP_TABLE", "maintidoc_images"),
            "clip_embed_dim": int(os.getenv("CLIP_EMBED_DIM", "512")),
            "clip_image_model": os.getenv("CLIP_IMAGE_MODEL", "clip-ViT-B-32"),
            "clip_text_model": os.getenv(
                "CLIP_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
            ),
            "vision_model": os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
            "vision_timeout": float(os.getenv("VISION_TIMEOUT_SECONDS", "600")),
            "max_vision_images": int(os.getenv("MAX_VISION_IMAGES", "1")),
            "max_source_image_bytes": int(os.getenv("MAX_SOURCE_IMAGE_SIZE_MB", "5")) * 1024 * 1024,
            "max_photo_pixels": int(os.getenv("MAX_PHOTO_PIXELS", "20000000")),
            "image_dir": str(ROOT / "extracted_images"),
        }
    )
    return settings


@lru_cache(maxsize=2)
def _embedding_model(model_name: str) -> Any:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_name)


@lru_cache(maxsize=2)
def _clip_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _run_grounded_answer(
    question: str, history: list[dict[str, str]], image_bytes: bytes | None = None
) -> dict[str, Any]:
    from maintidoc_rag import answer_question
    from agent_mcp import (
        REFUSAL_MESSAGE,
        SECRET_REFUSAL_MESSAGE,
        detect_dangerous_request,
        detect_secret,
        redact_pii,
    )

    question = question.strip() or DEFAULT_ANALYZE_QUESTION
    if detect_dangerous_request(question):
        return {
            "status": "needs_clarification",
            "answer": REFUSAL_MESSAGE,
            "citations": [],
            "uncertainties": [],
            "clarification_question": None,
        }
    if detect_secret(question):
        return {
            "status": "needs_clarification",
            "answer": SECRET_REFUSAL_MESSAGE,
            "citations": [],
            "uncertainties": [],
            "clarification_question": None,
        }
    safe_history = []
    for message in history[-20:]:
        content = str(message.get("content", ""))
        if detect_secret(content):
            content = "[MESSAGE MASQUÉ: secret détecté]"
        else:
            content = redact_pii(content)
        safe_history.append({"role": message["role"], "content": content})
    question = redact_pii(question)

    settings = _rag_settings()
    answer, sources = answer_question(
        question=question.strip() or DEFAULT_ANALYZE_QUESTION,
        settings=settings,
        embed_model=_embedding_model(settings["embed_model"]),
        clip_text_model=_clip_model(settings["clip_text_model"]),
        clip_image_model=_clip_model(settings["clip_image_model"]) if image_bytes else None,
        history=safe_history,
        image_bytes=image_bytes,
    )
    cited = [source for source in sources if source["citation_id"] in answer.citation_ids]
    citations = [
        {
            key: source.get(key)
            for key in ("citation_id", "file_name", "page", "content_type", "text")
        }
        for source in cited
    ]
    answer_text = answer.answer
    if image_bytes is None:
        forbidden_phrases = (
            "image jointe",
            "photo jointe",
            "photo fournie",
            "les images fournies",
            "dans les images fournies",
        )
        if any(phrase in answer_text.casefold() for phrase in forbidden_phrases):
            answer_text = (
                "Aucune image n'a été fournie avec cette question. "
                "La réponse doit être fondée uniquement sur les sources documentaires disponibles."
            )
            answer = answer.model_copy(
                update={"status": "needs_clarification", "answer": answer_text}
            )
    return {
        "status": answer.status,
        "answer": answer_text,
        "citations": citations,
        "uncertainties": answer.uncertainties,
        "clarification_question": answer.clarification_question,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/ask")
def ask(
    request: QuestionRequest,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    _require_role(principal, "documents:read")
    history = [message.model_dump() for message in request.history]
    return _run_grounded_answer(request.question, history)


@app.post("/api/v1/analyze")
def analyze_photo(
    photo: UploadFile = File(...),
    question: str = Form(default=DEFAULT_ANALYZE_QUESTION, max_length=4000),
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    _require_role(principal, "documents:read")
    max_bytes = int(os.getenv("MAX_PHOTO_SIZE_MB", "10")) * 1024 * 1024
    image_bytes = photo.file.read(max_bytes + 1)
    if len(image_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="La photo dépasse la taille maximale autorisée.")
    try:
        from maintidoc_rag import prepare_uploaded_image

        image_bytes = prepare_uploaded_image(image_bytes, _rag_settings()["max_photo_pixels"])
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Fichier image invalide ou non pris en charge.") from exc
    return _run_grounded_answer(question, [], image_bytes)


@app.get("/api/v1/equipment/{equipment_id}/history")
def equipment_history(
    equipment_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    _require_role(principal, "equipment:read")
    _require_equipment(principal, equipment_id)
    from mcp_server import get_equipment_history_records

    return {
        "equipment_id": equipment_id,
        "history": get_equipment_history_records(equipment_id),
        "source": "tickets MaintiDoc créés localement; aucune GMAO externe n'est connectée",
    }


@app.get("/api/v1/equipment/{equipment_id}/tickets")
def open_tickets(
    equipment_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    _require_role(principal, "tickets:read")
    _require_equipment(principal, equipment_id)
    from mcp_server import get_open_ticket_records

    return {"equipment_id": equipment_id, "tickets": get_open_ticket_records(equipment_id)}


@app.post("/api/v1/tickets/drafts", status_code=201)
def create_ticket_draft(
    request: TicketDraftRequest,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    _require_role(principal, "tickets:write")
    _require_equipment(principal, request.equipment_id)
    if not request.title.strip() or not request.description.strip():
        raise HTTPException(status_code=422, detail="Le titre et la description sont obligatoires.")
    draft_id = secrets.token_urlsafe(16)
    expires_at = int(time.time()) + DRAFT_TTL_SECONDS
    connection = _service_connection()
    try:
        connection.execute(
            """
            INSERT INTO ticket_drafts (
                draft_id, equipment_id, title, category, priorite, bloquant,
                description, requested_by, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                draft_id,
                request.equipment_id,
                request.title.strip(),
                request.category,
                request.priorite,
                int(request.bloquant),
                request.description.strip(),
                principal.subject,
                expires_at,
            ),
        )
        connection.commit()
        row = connection.execute(
            "SELECT * FROM ticket_drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
    finally:
        connection.close()
    return _draft_payload(row)


@app.post("/api/v1/tickets/drafts/{draft_id}/approve")
def approve_ticket_draft(
    draft_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    _require_role(principal, "tickets:approve")
    connection = _service_connection()
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM ticket_drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Brouillon introuvable.")
        _require_equipment(principal, row["equipment_id"])
        if row["status"] == "approved":
            ticket_id = row["ticket_id"]
            connection.commit()
            from mcp_server import get_ticket_record

            return {"status": "approved", "ticket": get_ticket_record(ticket_id)}
        if row["status"] == "cancelled" or row["status"] == "expired":
            raise HTTPException(status_code=409, detail="Ce brouillon n'est plus actif.")
        if int(row["expires_at"]) < int(time.time()):
            connection.execute(
                "UPDATE ticket_drafts SET status = 'expired' WHERE draft_id = ?",
                (draft_id,),
            )
            connection.commit()
            raise HTTPException(status_code=410, detail="Le brouillon a expiré.")
        if row["approval_token"] and row["approved_by"] != principal.subject:
            raise HTTPException(status_code=409, detail="Une autre identité a déjà approuvé ce brouillon.")
        if not row["approval_token"]:
            from ticket_approval import issue_ticket_approval

            ticket_fields = {
                "title": row["title"],
                "equipment_id": row["equipment_id"],
                "category": row["category"],
                "priorite": row["priorite"],
                "bloquant": bool(row["bloquant"]),
                "description": row["description"],
            }
            try:
                token = issue_ticket_approval(
                    ticket_fields,
                    principal.subject,
                    os.getenv("TICKET_APPROVAL_SECRET"),
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="La clé d'approbation des tickets n'est pas configurée correctement.",
                ) from exc
            connection.execute(
                """
                UPDATE ticket_drafts
                SET approval_token = ?, approved_by = ?, status = 'approving'
                WHERE draft_id = ?
                """,
                (token, principal.subject, draft_id),
            )
            row = connection.execute(
                "SELECT * FROM ticket_drafts WHERE draft_id = ?", (draft_id,)
            ).fetchone()
        connection.commit()
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
    finally:
        connection.close()

    from mcp_server import create_ticket_record

    try:
        ticket = create_ticket_record(
            title=row["title"],
            category=row["category"],
            priorite=row["priorite"],
            bloquant=bool(row["bloquant"]),
            description=row["description"],
            approval_token=row["approval_token"],
            approved_by=principal.subject,
            equipment_id=row["equipment_id"],
            requested_by=row["requested_by"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    connection = _service_connection()
    try:
        connection.execute(
            "UPDATE ticket_drafts SET status = 'approved', ticket_id = ? WHERE draft_id = ?",
            (ticket["id"], draft_id),
        )
        connection.commit()
    finally:
        connection.close()
    return {"status": "approved", "ticket": ticket}


@app.post("/api/v1/tickets/drafts/{draft_id}/cancel")
def cancel_ticket_draft(
    draft_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, str]:
    _require_role(principal, "tickets:write")
    connection = _service_connection()
    try:
        row = connection.execute(
            "SELECT * FROM ticket_drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Brouillon introuvable.")
        _require_equipment(principal, row["equipment_id"])
        if row["requested_by"] != principal.subject and "admin" not in principal.roles:
            raise HTTPException(status_code=403, detail="Seul le demandeur peut annuler ce brouillon.")
        if row["status"] != "pending":
            raise HTTPException(status_code=409, detail="Ce brouillon n'est plus annulable.")
        connection.execute(
            "UPDATE ticket_drafts SET status = 'cancelled' WHERE draft_id = ?",
            (draft_id,),
        )
        connection.commit()
    finally:
        connection.close()
    return {"status": "cancelled"}