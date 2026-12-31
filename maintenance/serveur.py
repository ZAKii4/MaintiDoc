"""Serveur MCP du service de maintenance fictif (transport streamable-http).

L'utilisateur vient du jeton d'identité signé de la requête HTTP, jamais d'un argument d'outil : un
LLM ne peut donc pas se faire passer pour quelqu'un d'autre.

Usage : uv run python -m maintenance.serveur
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse

from maintenance import base, jetons

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class IdentityVerifier:
    """Accepte uniquement les jetons d'identité signés avec notre clé et encore valides."""

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            user_id = jetons.read_identity(token)
        except jetons.TokenError:
            return None
        return AccessToken(token=token, client_id=user_id, subject=user_id, scopes=[])


def _call(function: Callable[..., dict[str, Any]], *args: str) -> dict[str, Any]:
    access = get_access_token()
    if access is None:
        return base.ServiceError("non_authentifie", "Identité absente.").as_dict()
    try:
        return function(access.client_id, *args)
    except base.ServiceError as exc:
        return exc.as_dict()


def build_server(host: str = "127.0.0.1", port: int = 8765) -> FastMCP:
    url = os.getenv("MAINTENANCE_MCP_URL", f"http://{host}:{port}/mcp")
    public_host = url.split("/")[2]
    server = FastMCP(
        "maintenance-fictive",
        instructions="Service de maintenance fictif. " + base.NOTICE,
        host=host,
        port=port,
        stateless_http=True,
        json_response=True,
        token_verifier=IdentityVerifier(),
        auth=AuthSettings(issuer_url=url, resource_server_url=url, validate_token_resource=False),
        transport_security=TransportSecuritySettings(
            allowed_hosts=[public_host, f"127.0.0.1:{port}", f"localhost:{port}"]
        ),
    )

    @server.tool()
    def get_equipment_history(equipment_id: str) -> dict[str, Any]:
        """Past maintenance interventions of one equipment, most recent first (fictional data)."""
        return _call(base.equipment_history, equipment_id)

    @server.tool()
    def get_open_tickets(equipment_id: str) -> dict[str, Any]:
        """Open maintenance tickets of one equipment (fictional data)."""
        return _call(base.open_tickets, equipment_id)

    @server.tool()
    def create_ticket(
        equipment_id: str, title: str, description: str, approval_token: str
    ) -> dict[str, Any]:
        """Create a ticket. Requires a single-use token issued after a human approved this exact content."""
        return _call(base.create_ticket, equipment_id, title, description, approval_token)

    @server.custom_route("/profil", methods=["GET"])
    async def profile(request: Request) -> JSONResponse:
        """Rôle et atelier de l'appelant. Ce n'est pas un outil : le LLM n'en a pas besoin."""
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        try:
            user = base.get_user(jetons.read_identity(token))
        except (jetons.TokenError, base.ServiceError):
            return JSONResponse({"ok": False, "message": "Identité refusée."}, 401)
        return JSONResponse({"ok": True, "utilisateur": user})

    return server


def main() -> None:
    base.initialize()
    jetons.issue_identity("demarrage")  # échoue tout de suite si le secret manque
    build_server(
        os.getenv("MAINTENANCE_HOST", "127.0.0.1"), int(os.getenv("MAINTENANCE_PORT", "8765"))
    ).run(transport="streamable-http")


if __name__ == "__main__":
    main()
