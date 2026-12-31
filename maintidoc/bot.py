"""Bot Telegram de MaintiDoc. Il ne décide de rien : chaque commande est un appel à l'API.

Le bot transmet l'identifiant Telegram de l'expéditeur ; l'API choisit l'utilisateur et vérifie ses
droits. Le jeton vient de TELEGRAM_BOT_TOKEN, dans .env.

Usage : uv run python -m maintidoc.bot
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import MessageLimit
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
logger = logging.getLogger("maintidoc.bot")

HELP = """MaintiDoc répond à partir des manuels indexés et cite ses pages. Il ne remplace pas un technicien habilité.

/ask <question> : poser une question
/analyze : envoyer une photo avec cette légende, suivie de ta question
/history <équipement> : interventions passées, par exemple /history GH-03
/tickets <équipement> : tickets ouverts
/create_ticket <équipement> <problème> : préparer un brouillon
/approve : approuver le dernier brouillon
/cancel : annuler le dernier brouillon

Le service de maintenance contient des données fictives."""
TIMEOUT = 300.0  # le modèle local peut être lent


class ApiError(Exception):
    """Message lisible renvoyé par l'API."""


async def call_api(context: ContextTypes.DEFAULT_TYPE, user_id: int, method: str, path: str, **options: Any) -> dict[str, Any]:
    client: httpx.AsyncClient = context.bot_data["api"]
    try:
        response = await client.request(method, path, headers={"X-Telegram-User": str(user_id)}, **options)
    except httpx.HTTPError as exc:
        logger.warning("API injoignable : %s", type(exc).__name__)
        raise ApiError("MaintiDoc ne répond pas. Réessaie dans un moment.") from exc
    if response.is_success:
        return response.json()
    detail = response.json().get("detail") if "json" in response.headers.get("content-type", "") else None
    raise ApiError(detail if isinstance(detail, str) else "Demande invalide : vérifie la commande avec /start.")


async def reply(update: Update, text: str, **options: Any) -> None:
    """Texte brut, sans Markdown : le contenu des documents ne peut pas créer de lien ou de mise en forme."""
    text = text.replace("**", "")
    size = MessageLimit.MAX_TEXT_LENGTH
    parts = [text[i : i + size] for i in range(0, len(text), size)] or ["Réponse vide."]
    for index, part in enumerate(parts):
        extra = options if index == len(parts) - 1 else {}
        await update.effective_chat.send_message(part, disable_web_page_preview=True, **extra)


def format_answer(result: dict[str, Any]) -> str:
    text = result["reponse"] or "Aucune réponse."
    if result.get("incertitude"):
        text += f"\n\nIncertitude : {result['incertitude']}"
    return text


async def show(update: Update, context: ContextTypes.DEFAULT_TYPE, result: dict[str, Any]) -> None:
    """Affiche une réponse, ou un brouillon complet avec ses deux boutons."""
    if result["statut"] != "en_attente":
        await reply(update, format_answer(result))
        return
    context.user_data["brouillon"] = {"demande_id": result["demande_id"], "empreinte": result["empreinte"]}
    draft, mark = result["brouillon"], result["empreinte"][:16]
    buttons = InlineKeyboardMarkup(
        [[InlineKeyboardButton("Approuver", callback_data=f"approve:{mark}"), InlineKeyboardButton("Annuler", callback_data=f"cancel:{mark}")]]
    )
    text = f"Brouillon, rien n'est encore créé.\n\nÉquipement : {draft['equipement_id']}\nTitre : {draft['titre']}\n\n{draft['description']}"
    await reply(update, text, reply_markup=buttons)


async def start(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update, HELP)


async def _ask(update: Update, context: ContextTypes.DEFAULT_TYPE, question: str) -> None:
    await update.effective_chat.send_action("typing")
    body = {"question": question[:2000], "conversation": "telegram"}
    await show(update, context, await call_api(context, update.effective_user.id, "POST", "/ask", json=body))


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if context.args:
        await _ask(update, context, " ".join(context.args))
    else:
        await reply(update, "Écris ta question après la commande : /ask Combien de temps laisser refroidir le démarreur ?")


async def text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _ask(update, context, update.effective_message.text)


async def analyze_help(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update, "Envoie une photo avec la légende /analyze, suivie de ta question si tu en as une.")


async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_chat.send_action("typing")
    file = await update.effective_message.photo[-1].get_file()
    data = bytes(await file.download_as_bytearray())
    question = (update.effective_message.caption or "").removeprefix("/analyze").strip()
    result = await call_api(
        context, update.effective_user.id, "POST", "/analyze",
        files={"image": ("photo.jpg", data, "image/jpeg")},
        data={"question": question[:2000], "conversation": "telegram"},
    )  # fmt: skip
    await show(update, context, result)


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if len(context.args) != 1:
        await reply(update, "Exemple : /history GH-03")
        return
    result = await call_api(context, update.effective_user.id, "GET", f"/history/{quote(context.args[0], safe='')}")
    lines = [f"- {item['date']} : {item['description']} {item['resultat']}" for item in result["interventions"]]
    await reply(update, f"{result['equipement']['nom']} ({result['equipement']['id']})\n{result['avertissement']}\n\n" + ("\n".join(lines) or "Aucune intervention."))


async def tickets(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if len(context.args) != 1:
        await reply(update, "Exemple : /tickets GH-03")
        return
    result = await call_api(context, update.effective_user.id, "GET", f"/tickets/{quote(context.args[0], safe='')}")
    lines = [f"- n° {item['id']} : {item['titre']}" for item in result["tickets"]]
    await reply(update, f"{result['equipement']['nom']} ({result['equipement']['id']})\n{result['avertissement']}\n\n" + ("\n".join(lines) or "Aucun ticket ouvert."))


async def create_ticket(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if len(context.args) < 2:
        await reply(update, "Exemple : /create_ticket GH-03 le voyant orange reste allumé")
        return
    await update.effective_chat.send_action("typing")
    body = {"equipment_id": context.args[0], "probleme": " ".join(context.args[1:])}
    await show(update, context, await call_api(context, update.effective_user.id, "POST", "/tickets", json=body))


async def _decide(update: Update, context: ContextTypes.DEFAULT_TYPE, path: str, mark: str | None = None) -> None:
    """Un bouton ne vaut que pour le brouillon affiché avec lui, pas pour un brouillon plus récent."""
    pending = context.user_data.get("brouillon")
    if pending is None:
        await reply(update, "Aucun brouillon en attente.")
        return
    if mark is not None and not pending["empreinte"].startswith(mark):
        await reply(update, "Ce brouillon a été remplacé par un plus récent.")
        return
    result = await call_api(context, update.effective_user.id, "POST", path, json=pending)
    context.user_data.pop("brouillon", None)
    await reply(update, result["reponse"])


async def approve(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _decide(update, context, "/approve")


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _decide(update, context, "/cancel")


async def button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.callback_query.answer()
    action, mark = update.callback_query.data.split(":", 1)
    await _decide(update, context, f"/{action}", mark)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    if isinstance(context.error, ApiError):
        text = str(context.error)
    else:
        logger.error("Erreur du bot : %s", type(context.error).__name__)
        text = "Une erreur est survenue. Réessaie."
    if isinstance(update, Update) and update.effective_chat:
        await reply(update, text)


def add_handlers(application: Application) -> None:
    """Conversations privées seulement : dans un groupe, d'autres personnes liraient les réponses."""
    private = filters.ChatType.PRIVATE
    commands = {
        "start": start, "help": start, "ask": ask, "analyze": analyze_help, "history": history,
        "tickets": tickets, "create_ticket": create_ticket, "approve": approve, "cancel": cancel,
    }  # fmt: skip
    for name, handler in commands.items():
        application.add_handler(CommandHandler(name, handler, filters=private))
    application.add_handler(MessageHandler(private & filters.PHOTO, photo))
    application.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, text_message))
    application.add_handler(CallbackQueryHandler(button))
    application.add_error_handler(on_error)


def api_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8800"),
        headers={"Authorization": f"Bearer {os.getenv('BOT_SERVICE_KEY', '')}"},
        timeout=TIMEOUT,
    )


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN est vide : crée le bot avec @BotFather, puis mets le jeton dans .env.")
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # ses journaux contiennent l'URL, donc le jeton
    application = ApplicationBuilder().token(token).build()
    application.bot_data["api"] = api_client()
    add_handlers(application)
    application.run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY])


if __name__ == "__main__":
    main()
