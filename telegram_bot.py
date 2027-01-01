from __future__ import annotations

import json
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

API_BASE_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TIMEOUT_SECONDS = float(
    os.getenv("TELEGRAM_API_TIMEOUT_SECONDS", "").strip()
    or float(os.getenv("MODEL_TIMEOUT_SECONDS", "650")) + 60
)


def _telegram_tokens() -> dict[str, str]:
    try:
        config = json.loads(os.getenv("TELEGRAM_USER_TOKENS", "{}"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(config, dict):
        return {}
    return {str(user_id): str(token) for user_id, token in config.items()}


def _api_token(update: Update) -> str | None:
    telegram_user = update.effective_user
    if telegram_user is None:
        return None
    return _telegram_tokens().get(str(telegram_user.id))


async def _request(
    update: Update,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    data: dict[str, str] | None = None,
) -> dict[str, Any]:
    token = _api_token(update)
    if token is None:
        raise PermissionError("Ce compte Telegram n'est pas autorisé.")
    async with httpx.AsyncClient(timeout=API_TIMEOUT_SECONDS) as client:
        response = await client.request(
            method,
            f"{API_BASE_URL}{path}",
            headers={"Authorization": f"Bearer {token}"},
            json=json_body,
            files=files,
            data=data,
        )
    if response.is_error:
        try:
            detail = response.json().get("detail", "Erreur API")
        except (ValueError, AttributeError):
            detail = "Erreur API"
        raise RuntimeError(f"{response.status_code}: {detail}")
    result = response.json()
    return result if isinstance(result, dict) else {"result": result}


async def _reply(update: Update, text: str) -> None:
    if update.effective_message:
        while text:
            if len(text) <= 3900:
                chunk, text = text, ""
            else:
                split_at = text.rfind("\n", 0, 3900)
                if split_at < 1000:
                    split_at = 3900
                chunk, text = text[:split_at], text[split_at:].lstrip()
            await update.effective_message.reply_text(chunk)


async def _handle_error(update: Update, error: Exception) -> None:
    if isinstance(error, PermissionError):
        await _reply(update, str(error))
    elif isinstance(error, httpx.TimeoutException):
        await _reply(update, "Le service MaintiDoc n'a pas répondu à temps. Réessayez plus tard.")
    elif isinstance(error, httpx.HTTPError):
        await _reply(update, "Le service MaintiDoc est momentanément indisponible.")
    elif isinstance(error, RuntimeError) and error.args and str(error).startswith(("401:", "403:", "404:", "409:", "410:", "422:")):
        await _reply(update, f"Action refusée par MaintiDoc : {error}")
    else:
        await _reply(update, "Échec de la demande. Vérifiez le service ou réessayez plus tard.")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if _api_token(update) is None:
        await _reply(update, "Ce compte Telegram n'est pas autorisé.")
        return
    await _reply(
        update,
        "MaintiDoc est prêt.\n"
        "/ask question documentaire\n"
        "Envoyez une photo avec la légende /analyze et votre question.\n"
        "/history ID_EQUIPEMENT\n"
        "/tickets ID_EQUIPEMENT\n"
        "/create_ticket ID | catégorie | priorité | bloquant oui/non | titre | description\n"
        "/approve ID_BROUILLON\n"
        "/cancel ID_BROUILLON",
    )


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    question = " ".join(context.args).strip()
    if not question:
        await _reply(update, "Usage : /ask votre question documentaire")
        return
    try:
        if update.effective_chat:
            await update.effective_chat.send_chat_action("typing")
        await _reply(update, "Recherche documentaire en cours. Cela peut prendre plusieurs minutes au premier chargement des modèles.")
        result = await _request(
            update, "POST", "/api/v1/ask", json_body={"question": question}
        )
        await _reply(update, _format_grounded_answer(result))
    except Exception as exc:
        await _handle_error(update, exc)


def _format_grounded_answer(result: dict[str, Any]) -> str:
    parts = [str(result.get("answer", "Aucune réponse."))]
    citations = result.get("citations", [])
    if citations:
        refs = [
            f"[{source.get('citation_id')}] {source.get('file_name')} — p. {source.get('page')}"
            for source in citations
        ]
        parts.append("Sources : " + "; ".join(refs))
    uncertainties = result.get("uncertainties", [])
    if uncertainties:
        parts.append("À confirmer : " + " ".join(str(item) for item in uncertainties))
    clarification = result.get("clarification_question")
    if clarification:
        parts.append("Précision demandée : " + str(clarification))
    return "\n\n".join(parts)


async def analyze_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_message and update.effective_message.photo:
        await _analyze_photo(update, " ".join(context.args).strip())
        return
    await _reply(update, "Envoyez une photo avec la légende /analyze suivie de votre question.")


async def analyze_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or not message.photo:
        return
    caption = (message.caption or "").strip()
    if caption.startswith("/analyze"):
        caption = caption[len("/analyze"):].strip()
    await _analyze_photo(update, caption)


async def _analyze_photo(update: Update, question: str) -> None:
    message = update.effective_message
    if message is None or not message.photo:
        await _reply(update, "Joignez une photo à la commande /analyze.")
        return
    try:
        if update.effective_chat:
            await update.effective_chat.send_chat_action("upload_photo")
        await _reply(update, "Analyse de la photo en cours. Le chargement du modèle vision peut prendre plusieurs minutes.")
        photo_file = await message.photo[-1].get_file()
        image_bytes = bytes(await photo_file.download_as_bytearray())
        max_size = int(os.getenv("MAX_PHOTO_SIZE_MB", "10")) * 1024 * 1024
        if len(image_bytes) > max_size:
            await _reply(update, "La photo dépasse la taille maximale autorisée.")
            return
        result = await _request(
            update,
            "POST",
            "/api/v1/analyze",
            data={"question": question},
            files={"photo": ("photo.jpg", image_bytes, "image/jpeg")},
        )
        await _reply(update, _format_grounded_answer(result))
    except Exception as exc:
        await _handle_error(update, exc)


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    equipment_id = context.args[0].strip() if context.args else ""
    if not equipment_id:
        await _reply(update, "Usage : /history ID_EQUIPEMENT")
        return
    try:
        result = await _request(update, "GET", f"/api/v1/equipment/{equipment_id}/history")
        events = result.get("history", [])
        if not events:
            await _reply(update, f"Aucun événement MaintiDoc enregistré pour {equipment_id}.")
            return
        lines = [
            f"{event.get('created_at')} — {event.get('event_type')} : {event.get('summary')}"
            for event in events
        ]
        await _reply(update, f"Historique {equipment_id}\n" + "\n".join(lines))
    except Exception as exc:
        await _handle_error(update, exc)


async def tickets(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    equipment_id = context.args[0].strip() if context.args else ""
    if not equipment_id:
        await _reply(update, "Usage : /tickets ID_EQUIPEMENT")
        return
    try:
        result = await _request(update, "GET", f"/api/v1/equipment/{equipment_id}/tickets")
        entries = result.get("tickets", [])
        if not entries:
            await _reply(update, f"Aucun ticket ouvert pour {equipment_id}.")
            return
        lines = [
            f"#{ticket['id']} [{ticket['priorite']}] {ticket['title']}"
            for ticket in entries
        ]
        await _reply(update, f"Tickets ouverts {equipment_id}\n" + "\n".join(lines))
    except Exception as exc:
        await _handle_error(update, exc)


async def create_ticket(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    raw = " ".join(context.args)
    fields = [field.strip() for field in raw.split("|", maxsplit=5)]
    if len(fields) != 6 or not all(fields):
        await _reply(
            update,
            "Usage : /create_ticket ID | catégorie | priorité | bloquant oui/non | titre | description",
        )
        return
    equipment_id, category, priority, blocking, title, description = fields
    normalized_blocking = blocking.casefold()
    if normalized_blocking not in {"oui", "non", "true", "false"}:
        await _reply(update, "Le champ bloquant doit être oui ou non.")
        return
    payload = {
        "equipment_id": equipment_id,
        "category": category.casefold(),
        "priorite": priority.casefold(),
        "bloquant": normalized_blocking in {"oui", "true"},
        "title": title,
        "description": description,
    }
    try:
        draft = await _request(
            update, "POST", "/api/v1/tickets/drafts", json_body=payload
        )
        await _reply(
            update,
            f"Brouillon #{draft['draft_id']} préparé pour {equipment_id}.\n"
            f"Titre : {title}\nCatégorie : {category}\nPriorité : {priority}\n"
            f"Bloquant : {payload['bloquant']}\nDescription : {description}\n"
            f"Aucun ticket n'est créé avant /approve {draft['draft_id']}.",
        )
    except Exception as exc:
        await _handle_error(update, exc)


async def approve(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    draft_id = context.args[0].strip() if context.args else ""
    if not draft_id:
        await _reply(update, "Usage : /approve ID_BROUILLON")
        return
    try:
        result = await _request(
            update, "POST", f"/api/v1/tickets/drafts/{draft_id}/approve"
        )
        ticket = result.get("ticket", {})
        await _reply(update, f"Ticket #{ticket.get('id')} créé pour approbation par {ticket.get('approved_by')}.")
    except Exception as exc:
        await _handle_error(update, exc)


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    draft_id = context.args[0].strip() if context.args else ""
    if not draft_id:
        await _reply(update, "Usage : /cancel ID_BROUILLON")
        return
    try:
        await _request(update, "POST", f"/api/v1/tickets/drafts/{draft_id}/cancel")
        await _reply(update, f"Brouillon {draft_id} annulé.")
    except Exception as exc:
        await _handle_error(update, exc)


def build_application(token: str) -> Application:
    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("ask", ask))
    application.add_handler(CommandHandler("analyze", analyze_command))
    application.add_handler(MessageHandler(filters.PHOTO & ~filters.CaptionRegex(r"^/"), analyze_photo))
    application.add_handler(CommandHandler("history", history))
    application.add_handler(CommandHandler("tickets", tickets))
    application.add_handler(CommandHandler("create_ticket", create_ticket))
    application.add_handler(CommandHandler("approve", approve))
    application.add_handler(CommandHandler("cancel", cancel))
    return application


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN doit être configuré dans .env.")
    if not _telegram_tokens():
        raise SystemExit("TELEGRAM_USER_TOKENS doit autoriser au moins un compte Telegram.")
    build_application(token).run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()