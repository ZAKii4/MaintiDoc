"""API HTTP de MaintiDoc : identités, droits et approbation vérifiés côté serveur.

Deux façons de s'identifier :
- une clé personnelle (`API_USER_KEYS`), pour un client direct ;
- la clé du bot (`BOT_SERVICE_KEY`) avec l'en-tête X-Telegram-User. La correspondance entre un compte
  Telegram et un utilisateur est faite ici (`TELEGRAM_USERS`), jamais par le bot.

Usage : uv run uvicorn maintidoc.api:app --host 127.0.0.1 --port 8800
"""

from __future__ import annotations

import hmac
import logging
import os
from typing import Annotated, Any

import httpx
import ollama
import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from maintidoc import config, mcp_client, workflow
from maintidoc.uploads import MAX_IMAGE_BYTES, InvalidImage, save_query_image

load_dotenv(config.PROJECT_ROOT / ".env")
logger = logging.getLogger("maintidoc.api")

ROLE_LEVELS = {"lecteur": "public", "technicien": "technicien", "responsable": "responsable"}
MIN_KEY_LENGTH = 24
DEFAULT_IMAGE_QUESTION = "Que représente cette image ?"
app = FastAPI(title="MaintiDoc", version="4.0.0", docs_url="/docs", redoc_url=None)


class User(BaseModel):
    id: str
    nom: str
    role: str
    atelier: str

    @property
    def level(self) -> str:
        return ROLE_LEVELS[self.role]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation: str = Field(default="principale", pattern=r"^[\w-]{1,64}$")


class TicketRequest(BaseModel):
    equipment_id: str = Field(pattern=r"^[A-Za-z]{2}-\d{2}$")
    probleme: str = Field(min_length=5, max_length=1500)


class Decision(BaseModel):
    demande_id: str = Field(min_length=1, max_length=200)
    empreinte: str = Field(default="", max_length=64)


def _pairs(variable: str) -> dict[str, str]:
    """Lit « a:b,c:d » dans l'environnement."""
    entries = (entry.strip().split(":", 1) for entry in os.getenv(variable, "").split(",") if ":" in entry)
    return {left.strip(): right.strip() for left, right in entries}


def _same_key(received: str, expected: str) -> bool:
    """Comparaison à temps constant. Une clé absente ou trop courte n'ouvre jamais l'accès."""
    return len(expected) >= MIN_KEY_LENGTH and hmac.compare_digest(received.encode(), expected.encode())


def current_user(
    authorization: Annotated[str, Header()] = "",
    x_telegram_user: Annotated[str, Header()] = "",
) -> User:
    key = authorization.removeprefix("Bearer ").strip()
    user_id: str | None = None
    if _same_key(key, os.getenv("BOT_SERVICE_KEY", "")):
        user_id = _pairs("TELEGRAM_USERS").get(x_telegram_user)
        if user_id is None:
            raise HTTPException(403, "Ce compte Telegram n'est pas autorisé.")
    else:
        for name, expected in _pairs("API_USER_KEYS").items():
            if _same_key(key, expected):
                user_id = name
        if user_id is None:
            raise HTTPException(401, "Clé absente ou invalide.", {"WWW-Authenticate": "Bearer"})
    profile = mcp_client.profile(user_id)
    if profile is None:
        raise HTTPException(403, "Utilisateur inconnu du service de maintenance.")
    return User(**profile)


CurrentUser = Annotated[User, Depends(current_user)]


@app.exception_handler(Exception)
def _unexpected(_: Request, exc: Exception) -> JSONResponse:
    """Aucun détail interne dans la réponse : il est dans les journaux du serveur."""
    logger.error("Erreur inattendue", exc_info=exc)
    return JSONResponse({"detail": "Erreur interne."}, 500)


@app.exception_handler(mcp_client.MaintenanceUnavailable)
@app.exception_handler(psycopg.OperationalError)
@app.exception_handler(httpx.TransportError)
@app.exception_handler(ConnectionError)
@app.exception_handler(ollama.ResponseError)
def _unavailable(_: Request, exc: Exception) -> JSONResponse:
    logger.warning("Service indisponible : %s", type(exc).__name__)
    return JSONResponse({"detail": "Un service nécessaire ne répond pas. Réessaie plus tard."}, 503)


@app.exception_handler(workflow.ApprovalError)
def _approval(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, 409)


def _answer(result: dict[str, Any]) -> dict[str, Any]:
    """Forme publique d'une réponse : ni chemin de fichier, ni contenu interne."""
    body = {key: result[key] for key in ("demande_id", "statut", "reponse", "brouillon", "empreinte", "ticket_id")}
    detail = result.get("resultat")
    if detail:
        structure = detail["structure"]
        body |= {
            "citations": [citation.model_dump() for citation in structure.citations],
            "incertitude": structure.incertitude,
            "clarification_demandee": structure.clarification_demandee,
            "sources": [
                {key: source.get(key) for key in ("filename", "page", "kind", "score")}
                for source in detail["sources"]
            ],
            "duree": round(detail["duree"], 2),
        }
    return body


def _start(user: User, question: str, conversation: str, image_path: str | None = None) -> dict[str, Any]:
    # Le nom de l'utilisateur est dans l'identifiant : une conversation n'est jamais partagée
    return _answer(
        workflow.start(
            question, user.id, thread_id=f"{user.id}/{conversation}",
            image_path=image_path, user_level=user.level,
        )
    )  # fmt: skip


def _checked(result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("ok"):
        raise HTTPException(403, result.get("message", "Accès refusé."))
    return result


@app.get("/health")
def health() -> dict[str, str]:
    return {"statut": "ok"}


@app.post("/ask")
def ask(body: Question, user: CurrentUser) -> dict[str, Any]:
    return _start(user, body.question, body.conversation)


@app.post("/analyze")
def analyze(
    user: CurrentUser,
    image: Annotated[UploadFile, File()],
    question: Annotated[str, Form(max_length=2000)] = "",
    conversation: Annotated[str, Form(pattern=r"^[\w-]{1,64}$")] = "principale",
) -> dict[str, Any]:
    try:
        path = save_query_image(image.file.read(MAX_IMAGE_BYTES + 1))
    except InvalidImage as exc:
        raise HTTPException(422, str(exc)) from exc
    return _start(user, question.strip() or DEFAULT_IMAGE_QUESTION, conversation, str(path))


@app.get("/history/{equipment_id}")
def history(equipment_id: str, user: CurrentUser) -> dict[str, Any]:
    return _checked(mcp_client.call(user.id, "get_equipment_history", equipment_id=equipment_id.upper()))


@app.get("/tickets/{equipment_id}")
def tickets(equipment_id: str, user: CurrentUser) -> dict[str, Any]:
    return _checked(mcp_client.call(user.id, "get_open_tickets", equipment_id=equipment_id.upper()))


@app.post("/tickets")
def draft_ticket(body: TicketRequest, user: CurrentUser) -> dict[str, Any]:
    """Prépare un brouillon. Aucun ticket n'est créé avant un appel à /approve."""
    if user.role == "lecteur":
        raise HTTPException(403, "Ton rôle ne permet pas de créer un ticket.")
    result = _start(user, f"Prépare un ticket pour {body.equipment_id.upper()} : {body.probleme}", "tickets")
    if result["statut"] == "refuse":
        raise HTTPException(403, result["reponse"])
    return result


@app.post("/approve")
def approve(body: Decision, user: CurrentUser) -> dict[str, Any]:
    result = _answer(workflow.decide(body.demande_id, user.id, "approuver", body.empreinte))
    if result["statut"] == "refuse":
        raise HTTPException(403, result["reponse"])
    return result


@app.post("/cancel")
def cancel(body: Decision, user: CurrentUser) -> dict[str, Any]:
    return _answer(workflow.decide(body.demande_id, user.id, "annuler", body.empreinte))
