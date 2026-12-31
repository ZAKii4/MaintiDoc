"""Client MCP du service de maintenance fictif (langchain-mcp-adapters)."""

from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient

from maintenance import jetons

DEFAULT_URL = "http://127.0.0.1:8765/mcp"
READ_TOOLS = ("get_equipment_history", "get_open_tickets")
TIMEOUT = 15.0


class MaintenanceUnavailable(Exception):
    """Le service ne répond pas, ou sa réponse n'est pas lisible."""


def _client(user_id: str) -> MultiServerMCPClient:
    headers = {"Authorization": f"Bearer {jetons.issue_identity(user_id)}"}
    url = os.getenv("MAINTENANCE_MCP_URL", DEFAULT_URL)
    return MultiServerMCPClient(
        {"maintenance": {"transport": "streamable_http", "url": url, "headers": headers, "timeout": TIMEOUT}}
    )


def _payload(result: Any) -> dict[str, Any]:
    """L'adaptateur renvoie du texte, ou une liste de blocs de texte, qui contient le JSON."""
    if isinstance(result, list):
        result = "".join(block.get("text", "") for block in result if isinstance(block, dict))
    return json.loads(result)


async def _call(user_id: str, name: str, arguments: dict[str, str]) -> dict[str, Any]:
    tools = {tool.name: tool for tool in await _client(user_id).get_tools()}
    return _payload(await tools[name].ainvoke(arguments))


def profile(user_id: str) -> dict[str, Any] | None:
    """Rôle et atelier, lus dans la base du service. None si l'utilisateur est inconnu."""
    url = os.getenv("MAINTENANCE_MCP_URL", DEFAULT_URL).removesuffix("/mcp") + "/profil"
    headers = {"Authorization": f"Bearer {jetons.issue_identity(user_id)}"}
    try:
        response = httpx.get(url, headers=headers, timeout=TIMEOUT)
        return response.json()["utilisateur"] if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise MaintenanceUnavailable("Le service de maintenance ne répond pas.") from exc


def call(user_id: str, name: str, **arguments: str) -> dict[str, Any]:
    """Appelle un outil au nom d'un utilisateur. Fonctionne aussi depuis une boucle asyncio."""
    try:
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(lambda: asyncio.run(_call(user_id, name, arguments))).result(60)
    except RuntimeError:
        raise  # secret absent : erreur de configuration, à voir telle quelle
    except Exception as exc:
        raise MaintenanceUnavailable("Le service de maintenance ne répond pas.") from exc
