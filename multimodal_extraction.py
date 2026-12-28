"""Extraction multimodale de factures et diagnostic d'image (Parties 2 et 4).

Ce module sert de pont entre l'atelier de fine-tuning multimodal, l'interface
Streamlit et l'agent MCP :

- `extraire_facture` envoie une image de facture au modèle vision local
  (Ollama) et renvoie un JSON structuré validé.
- `evaluer_sorties` calcule les métriques de l'atelier (JSON parsable,
  conformité du format, champs correctement extraits, factures correctes).
- `analyser_photo_equipement` produit une hypothèse de diagnostic pour une
  photo d'équipement en panne, sans exécuter d'action ni remplacer un
  technicien habilité.

Le modèle utilisé est `OLLAMA_EXTRACT_MODEL` s'il est défini, sinon
`OLLAMA_VISION_MODEL`. Pour brancher le modèle Qwen2.5-VL-3B fine-tuné, il
suffit de le convertir en GGUF, de le charger dans Ollama et de mettre son nom
dans `OLLAMA_EXTRACT_MODEL`.
"""

from __future__ import annotations

import base64
import json
import os
import re
from typing import Any

import httpx

SYSTEM_PROMPT = (
    "Tu es un assistant spécialisé dans l'extraction de factures. "
    "Réponds uniquement avec un objet JSON valide, sans texte autour."
)

USER_PROMPT = (
    "Extrais toutes les informations de cette facture dans un objet JSON structuré avec exactement ces clés : "
    "numero_facture, date (AAAA-MM-JJ), fournisseur, client, "
    "articles (liste d'objets avec designation, quantite, prix_unitaire, total), "
    "total_ht, taux_tva (en pourcentage), montant_tva, total_ttc, devise. "
    "Les montants sont des nombres. N'ajoute aucune clé ni aucun commentaire."
)

CHAMPS = [
    "numero_facture",
    "date",
    "fournisseur",
    "client",
    "articles",
    "total_ht",
    "taux_tva",
    "montant_tva",
    "total_ttc",
    "devise",
]

DIAGNOSTIC_SYSTEM_PROMPT = (
    "Tu es un assistant de maintenance industrielle. Tu observes la photo d'un équipement "
    "et tu proposes une aide au diagnostic. Tu ne donnes aucune instruction dangereuse. "
    "Tu rappelles de consigner l'équipement et de faire appel à un technicien habilité. "
    "Tu réponds uniquement avec un objet JSON valide, sans texte autour."
)

DIAGNOSTIC_USER_PROMPT = (
    "Observe la photo de l'équipement. Réponds avec un objet JSON contenant exactement ces clés : "
    "observation (ce qui est visible), symptomes_probables (liste de chaînes), "
    "verifications (liste de contrôles simples et sûrs à faire hors tension), "
    "categorie (parmi plomberie, electricite, climatisation, mecanique, securite, informatique), "
    "gravite (parmi basse, moyenne, haute, critique), "
    "consigne_securite (une phrase), "
    "question_documentaire (une question à poser au manuel). "
    "N'invente pas de détail absent de l'image. N'ajoute aucune clé."
)

DIAGNOSTIC_CHAMPS = [
    "observation",
    "symptomes_probables",
    "verifications",
    "categorie",
    "gravite",
    "consigne_securite",
    "question_documentaire",
]


def get_extraction_settings() -> dict[str, Any]:
    return {
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "extract_model": os.getenv(
            "OLLAMA_EXTRACT_MODEL",
            os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
        ),
        "vision_model": os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"),
        "timeout": float(os.getenv("MODEL_TIMEOUT_SECONDS", "650")),
    }


# --- Métriques (identiques au notebook de la Partie 2) ----------------------


def extraire_json(texte: Any) -> dict[str, Any] | None:
    """Extrait le premier objet JSON valide d'une sortie texte."""
    if not isinstance(texte, str):
        return None
    contenu = texte.strip()
    if contenu.startswith("```"):
        contenu = re.sub(r"^```[a-zA-Z]*\s*", "", contenu)
        contenu = re.sub(r"\s*```$", "", contenu)
    try:
        resultat = json.loads(contenu)
        return resultat if isinstance(resultat, dict) else None
    except Exception:
        pass
    debut = contenu.find("{")
    if debut == -1:
        return None
    profondeur = 0
    dans_chaine = False
    echappe = False
    for i in range(debut, len(contenu)):
        c = contenu[i]
        if dans_chaine:
            if echappe:
                echappe = False
            elif c == "\\":
                echappe = True
            elif c == '"':
                dans_chaine = False
        elif c == '"':
            dans_chaine = True
        elif c == "{":
            profondeur += 1
        elif c == "}":
            profondeur -= 1
            if profondeur == 0:
                try:
                    resultat = json.loads(contenu[debut : i + 1])
                    return resultat if isinstance(resultat, dict) else None
                except Exception:
                    return None
    return None


def est_nombre(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def schema_valide(pred: Any) -> bool:
    if not isinstance(pred, dict) or any(champ not in pred for champ in CHAMPS):
        return False
    for champ in ("numero_facture", "date", "fournisseur", "client", "devise"):
        if not isinstance(pred[champ], str):
            return False
    for champ in ("total_ht", "taux_tva", "montant_tva", "total_ttc"):
        if not est_nombre(pred[champ]):
            return False
    if not isinstance(pred["articles"], list):
        return False
    for article in pred["articles"]:
        if not isinstance(article, dict):
            return False
        if any(
            cle not in article for cle in ("designation", "quantite", "prix_unitaire", "total")
        ):
            return False
        if not isinstance(article["designation"], str):
            return False
        if not isinstance(article["quantite"], int) or isinstance(article["quantite"], bool):
            return False
        if not est_nombre(article["prix_unitaire"]) or not est_nombre(article["total"]):
            return False
    return True


def normaliser(texte: Any) -> str:
    return " ".join(str(texte).split()).strip()


def nombres_proches(a: Any, b: Any, tolerance: float = 0.01) -> bool:
    return est_nombre(a) and abs(float(a) - float(b)) <= tolerance


def champ_correct(champ: str, pred: Any, ref: Any) -> bool:
    if pred is None:
        return False
    if champ in ("numero_facture", "date", "devise"):
        return normaliser(pred).upper() == normaliser(ref).upper()
    if champ in ("fournisseur", "client"):
        return normaliser(pred).casefold() == normaliser(ref).casefold()
    if champ in ("total_ht", "taux_tva", "montant_tva", "total_ttc"):
        return nombres_proches(pred, ref)
    if champ == "articles":
        if not isinstance(pred, list) or len(pred) != len(ref):
            return False
        for article_pred, article_ref in zip(pred, ref):
            if not isinstance(article_pred, dict):
                return False
            if (
                normaliser(article_pred.get("designation", "")).casefold()
                != normaliser(article_ref["designation"]).casefold()
            ):
                return False
            if article_pred.get("quantite") != article_ref["quantite"] or isinstance(
                article_pred.get("quantite"), bool
            ):
                return False
            if not nombres_proches(
                article_pred.get("prix_unitaire"), article_ref["prix_unitaire"]
            ):
                return False
            if not nombres_proches(article_pred.get("total"), article_ref["total"]):
                return False
        return True
    return False


def evaluer_sorties(lignes: list[dict[str, Any]], sorties: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resultats = []
    for ligne, sortie in zip(lignes, sorties):
        pred = extraire_json(sortie)
        corrects = {
            champ: isinstance(pred, dict)
            and champ_correct(champ, pred.get(champ), ligne["cible"][champ])
            for champ in CHAMPS
        }
        resultats.append(
            {
                "id": ligne["id"],
                "sortie_brute": sortie,
                "prediction": pred,
                "json_parseable": pred is not None,
                "conformite_json": schema_valide(pred),
                "champs_corrects": corrects,
                "facture_correcte": all(corrects.values()),
            }
        )
    n = len(resultats)
    metriques = {
        "n": n,
        "json_parseable": sum(r["json_parseable"] for r in resultats) / n,
        "conformite_json": sum(r["conformite_json"] for r in resultats) / n,
        "champs_corrects": sum(sum(r["champs_corrects"].values()) for r in resultats)
        / (n * len(CHAMPS)),
        "factures_entierement_correctes": sum(r["facture_correcte"] for r in resultats) / n,
        "par_champ": {
            champ: sum(r["champs_corrects"][champ] for r in resultats) / n for champ in CHAMPS
        },
    }
    return metriques, resultats


# --- Appels au modèle vision local ------------------------------------------


def _chat_vision(
    image_bytes: bytes,
    system_prompt: str,
    user_prompt: str,
    settings: dict[str, Any],
    max_tokens: int = 640,
) -> str:
    payload = {
        "model": settings["extract_model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            },
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": max_tokens},
    }
    with httpx.Client(timeout=settings["timeout"]) as client:
        response = client.post(f"{settings['ollama_url'].rstrip('/')}/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
    return str(data.get("message", {}).get("content", "")).strip()


def extraire_facture(image_bytes: bytes, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extrait une facture au format JSON avec le modèle vision local.

    Renvoie un dict avec `sortie_brute`, `prediction`, `json_parseable`,
    `conformite_json` et `modele`.
    """
    runtime = settings or get_extraction_settings()
    sortie = _chat_vision(image_bytes, SYSTEM_PROMPT, USER_PROMPT, runtime)
    prediction = extraire_json(sortie)
    return {
        "modele": runtime["extract_model"],
        "sortie_brute": sortie,
        "prediction": prediction,
        "json_parseable": prediction is not None,
        "conformite_json": schema_valide(prediction),
    }


def valider_diagnostic(pred: Any) -> bool:
    if not isinstance(pred, dict) or any(champ not in pred for champ in DIAGNOSTIC_CHAMPS):
        return False
    for champ in ("observation", "categorie", "gravite", "consigne_securite", "question_documentaire"):
        if not isinstance(pred[champ], str) or not pred[champ].strip():
            return False
    for champ in ("symptomes_probables", "verifications"):
        if not isinstance(pred[champ], list) or not all(isinstance(x, str) for x in pred[champ]):
            return False
    return True


def _valeur_controlee(valeur: Any, choix: tuple[str, ...], defaut: str) -> str:
    texte = re.sub(r"[\u0300-\u036f]", "", str(valeur or "").strip().lower())
    return texte if texte in choix else defaut


def analyser_photo_equipement(
    image_bytes: bytes,
    settings: dict[str, Any] | None = None,
    contexte: str | None = None,
) -> dict[str, Any]:
    """Propose une hypothèse de diagnostic pour une photo d'équipement en panne."""
    runtime = settings or get_extraction_settings()
    user_prompt = DIAGNOSTIC_USER_PROMPT
    if contexte and contexte.strip():
        user_prompt += f"\nContexte donné par le technicien : {contexte.strip()}"
    sortie = _chat_vision(image_bytes, DIAGNOSTIC_SYSTEM_PROMPT, user_prompt, runtime)
    prediction = extraire_json(sortie)
    if isinstance(prediction, dict):
        prediction = dict(prediction)
        prediction["categorie"] = _valeur_controlee(
            prediction.get("categorie"),
            ("plomberie", "electricite", "climatisation", "mecanique", "securite", "informatique"),
            "mecanique",
        )
        prediction["gravite"] = _valeur_controlee(
            prediction.get("gravite"), ("basse", "moyenne", "haute", "critique"), "moyenne"
        )
    return {
        "modele": runtime["extract_model"],
        "sortie_brute": sortie,
        "diagnostic": prediction,
        "conforme": valider_diagnostic(prediction),
    }
