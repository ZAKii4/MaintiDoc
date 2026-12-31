"""Jetons signés : qui appelle (identité), et ce qui a été approuvé (approbation).

Les deux sont signés avec des clés différentes. Le LLM ne voit jamais ni les clés ni les jetons.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

IDENTITY_TTL = 300
APPROVAL_TTL = 300
MIN_SECRET_LENGTH = 32


class TokenError(Exception):
    """Jeton absent, mal formé, expiré ou mal signé."""


def _key(purpose: str) -> bytes:
    """Clé propre à un usage, dérivée du secret du fichier .env. Aucune valeur par défaut."""
    secret = os.getenv("MAINTIDOC_SECRET", "")
    if len(secret) < MIN_SECRET_LENGTH:
        raise RuntimeError(
            f"MAINTIDOC_SECRET doit être défini dans .env ({MIN_SECRET_LENGTH} caractères au moins)."
        )
    return hmac.new(secret.encode(), purpose.encode(), hashlib.sha256).digest()


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(purpose: str, payload: dict[str, Any]) -> str:
    body = _encode(json.dumps(payload, sort_keys=True).encode())
    return f"{body}.{_encode(hmac.new(_key(purpose), body.encode(), hashlib.sha256).digest())}"


def _verify(purpose: str, token: str) -> dict[str, Any]:
    key = _key(purpose)
    try:
        body, signature = token.split(".")
        expected = hmac.new(key, body.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _decode(signature)):
            raise TokenError("signature invalide")
        payload = json.loads(_decode(body))
    except (ValueError, AttributeError) as exc:
        raise TokenError("jeton mal formé") from exc
    if payload["exp"] < time.time():
        raise TokenError("jeton expiré")
    return payload


def content_hash(equipment_id: str, title: str, description: str) -> str:
    """Empreinte exacte du ticket : un seul caractère modifié change le résultat."""
    return hashlib.sha256(json.dumps([equipment_id, title, description]).encode()).hexdigest()


def issue_identity(user_id: str) -> str:
    """Le rôle n'est pas dans le jeton : le serveur le lit dans sa propre base."""
    return _sign("identite", {"sub": user_id, "exp": time.time() + IDENTITY_TTL})


def read_identity(token: str) -> str:
    return str(_verify("identite", token)["sub"])


def issue_approval(user_id: str, digest: str, *, ttl: int = APPROVAL_TTL) -> str:
    """À n'appeler qu'après la décision d'un humain sur ce contenu précis."""
    payload = {"sub": user_id, "hash": digest, "jti": secrets.token_urlsafe(16)}
    return _sign("approbation", {**payload, "exp": time.time() + ttl})


def read_approval(token: str) -> dict[str, Any]:
    return _verify("approbation", token)
