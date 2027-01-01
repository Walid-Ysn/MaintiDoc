from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any


def _canonical_payload(ticket: dict[str, Any]) -> bytes:
    payload = {
        "title": str(ticket.get("title", "")).strip(),
        "equipment_id": str(ticket.get("equipment_id", "")).strip(),
        "category": str(ticket.get("category", "")).strip().lower(),
        "priorite": str(ticket.get("priorite", "")).strip().lower(),
        "bloquant": ticket.get("bloquant"),
        "description": str(ticket.get("description", "")).strip(),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _secret_bytes(secret: str | None) -> bytes:
    value = (secret or "").encode("utf-8")
    if len(value) < 32:
        raise ValueError("TICKET_APPROVAL_SECRET doit contenir au moins 32 caractères.")
    return value


def issue_ticket_approval(
    ticket: dict[str, Any], approved_by: str, secret: str | None, ttl_seconds: int = 300
) -> str:
    actor = approved_by.strip()
    if not actor:
        raise ValueError("L'identifiant de l'approbateur est obligatoire.")
    payload_hash = hashlib.sha256(_canonical_payload(ticket)).hexdigest()
    claims = {
        "approval_id": secrets.token_urlsafe(18),
        "approved_by": actor,
        "payload_hash": payload_hash,
        "expires_at": int(time.time()) + ttl_seconds,
    }
    encoded = base64.urlsafe_b64encode(
        json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=")
    signature = hmac.new(_secret_bytes(secret), encoded, hashlib.sha256).digest()
    return f"{encoded.decode('ascii')}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode('ascii')}"


def verify_ticket_approval(
    token: str | None, ticket: dict[str, Any], approved_by: str, secret: str | None
) -> dict[str, Any]:
    if not token or "." not in token:
        raise ValueError("Une approbation humaine valide est obligatoire avant la création du ticket.")
    encoded, supplied_signature = token.split(".", 1)
    try:
        signature = base64.urlsafe_b64decode(supplied_signature + "=" * (-len(supplied_signature) % 4))
        claims = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError("Jeton d'approbation invalide.") from exc
    expected_signature = hmac.new(
        _secret_bytes(secret), encoded.encode("ascii"), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(signature, expected_signature):
        raise ValueError("Jeton d'approbation invalide.")
    if claims.get("approved_by") != approved_by.strip():
        raise ValueError("L'approbateur ne correspond pas à celui de l'approbation.")
    expected_hash = hashlib.sha256(_canonical_payload(ticket)).hexdigest()
    if not hmac.compare_digest(str(claims.get("payload_hash", "")), expected_hash):
        raise ValueError("Le contenu du ticket a changé depuis son approbation.")
    if int(claims.get("expires_at", 0)) < int(time.time()):
        raise ValueError("L'approbation du ticket a expiré; veuillez recommencer.")
    approval_id = claims.get("approval_id")
    if not isinstance(approval_id, str) or not approval_id:
        raise ValueError("Jeton d'approbation invalide.")
    return claims