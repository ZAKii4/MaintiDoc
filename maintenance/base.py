"""Base SQLite de démonstration et règles d'accès du service de maintenance.

TOUTES LES DONNÉES SONT FICTIVES. Les types d'équipement viennent du manuel de la FAA ; les numéros,
les dates, les personnes et les interventions sont inventés.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from maintenance import jetons

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data_demo" / "maintenance.sqlite"
NOTICE = "Données fictives de démonstration."
MAX_TITLE, MAX_DESCRIPTION = 120, 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS utilisateurs (
  id TEXT PRIMARY KEY, nom TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('lecteur', 'technicien', 'responsable')),
  atelier TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS equipements (
  id TEXT PRIMARY KEY, nom TEXT NOT NULL, atelier TEXT NOT NULL, page_manuel INTEGER
);
CREATE TABLE IF NOT EXISTS interventions (
  id INTEGER PRIMARY KEY, equipement_id TEXT NOT NULL REFERENCES equipements(id),
  date TEXT NOT NULL, description TEXT NOT NULL, resultat TEXT NOT NULL,
  UNIQUE (equipement_id, date, description)
);
CREATE TABLE IF NOT EXISTS tickets (
  id INTEGER PRIMARY KEY AUTOINCREMENT, equipement_id TEXT NOT NULL REFERENCES equipements(id),
  titre TEXT NOT NULL, description TEXT NOT NULL, statut TEXT NOT NULL DEFAULT 'ouvert',
  cree_par TEXT NOT NULL REFERENCES utilisateurs(id), cree_le TEXT NOT NULL,
  empreinte TEXT NOT NULL, approbation TEXT NOT NULL UNIQUE
);
CREATE UNIQUE INDEX IF NOT EXISTS ticket_ouvert_unique ON tickets (empreinte) WHERE statut = 'ouvert';
"""
USERS = [
    ("lina", "Lina (fictive)", "lecteur", "piste"),
    ("tarik", "Tarik (fictif)", "technicien", "piste"),
    ("nora", "Nora (fictive)", "technicien", "hangar"),
    ("samir", "Samir (fictif)", "responsable", "piste"),
]
EQUIPMENT = [
    ("GH-03", "Groupe hydraulique portable", "piste", 25),
    ("GE-01", "Groupe électrique mobile", "piste", 24),
    ("GD-02", "Groupe de démarrage à air", "piste", 25),
    ("TR-05", "Tracteur de remorquage", "piste", 19),
    ("EX-12", "Extincteur au dioxyde de carbone", "hangar", 6),
    ("AZ-07", "Bouteille d'azote", "hangar", 3),
]
INTERVENTIONS = [
    ("GH-03", "2026-03-12", "Voyant orange allumé : filtre hydraulique colmaté.", "Filtre remplacé, voyant éteint."),
    ("GH-03", "2026-07-02", "Contrôle périodique du niveau d'huile.", "Niveau complété, aucune fuite."),
    ("GH-03", "2026-11-18", "Voyant orange intermittent au démarrage.", "Connecteur du capteur nettoyé, à surveiller."),
    ("GE-01", "2026-05-20", "Tension de sortie instable.", "Régulateur remplacé."),
    ("GD-02", "2026-09-09", "Fuite sur le tuyau d'air.", "Tuyau remplacé."),
    ("TR-05", "2026-10-01", "Freins bruyants.", "Plaquettes remplacées."),
    ("EX-12", "2026-06-15", "Pesée annuelle.", "Conforme."),
]


class ServiceError(Exception):
    """Refus métier : un code stable pour le programme et un message pour l'utilisateur."""

    def __init__(self, code: str, message: str, ticket_id: int | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.ticket_id = code, message, ticket_id

    def as_dict(self) -> dict[str, Any]:
        extra = {"ticket_id": self.ticket_id} if self.ticket_id is not None else {}
        return {"ok": False, "code": self.code, "message": self.message, **extra}


def database_path() -> Path:
    return Path(os.getenv("MAINTENANCE_DB") or DEFAULT_PATH)


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


def initialize() -> None:
    """Crée la base et ses données fictives. Relancer ne crée aucun doublon."""
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO utilisateurs VALUES (?, ?, ?, ?)", USERS)
        conn.executemany("INSERT OR IGNORE INTO equipements VALUES (?, ?, ?, ?)", EQUIPMENT)
        conn.executemany(
            "INSERT OR IGNORE INTO interventions (equipement_id, date, description, resultat) "
            "VALUES (?, ?, ?, ?)",
            INTERVENTIONS,
        )


def get_user(user_id: str) -> dict[str, Any]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM utilisateurs WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        raise ServiceError("utilisateur_inconnu", "Utilisateur inconnu.")
    return dict(row)


def _equipment(conn: sqlite3.Connection, user: dict[str, Any], equipment_id: str) -> dict[str, Any]:
    """Même message si l'équipement n'existe pas ou s'il est interdit : son existence reste cachée."""
    row = conn.execute("SELECT * FROM equipements WHERE id = ?", (equipment_id,)).fetchone()
    if row is None or (user["role"] != "responsable" and row["atelier"] != user["atelier"]):
        raise ServiceError(
            "acces_refuse", f"Équipement {equipment_id[:20]} introuvable ou hors de ton atelier."
        )
    return dict(row)


def equipment_history(user_id: str, equipment_id: str) -> dict[str, Any]:
    user = get_user(user_id)
    with connect() as conn:
        equipment = _equipment(conn, user, equipment_id)
        rows = conn.execute(
            "SELECT date, description, resultat FROM interventions WHERE equipement_id = ? "
            "ORDER BY date DESC",
            (equipment_id,),
        ).fetchall()
    return {"ok": True, "avertissement": NOTICE, "equipement": equipment, "interventions": [dict(r) for r in rows]}


def open_tickets(user_id: str, equipment_id: str) -> dict[str, Any]:
    user = get_user(user_id)
    with connect() as conn:
        equipment = _equipment(conn, user, equipment_id)
        rows = conn.execute(
            "SELECT id, titre, description, cree_par, cree_le FROM tickets "
            "WHERE equipement_id = ? AND statut = 'ouvert' ORDER BY id",
            (equipment_id,),
        ).fetchall()
    return {"ok": True, "avertissement": NOTICE, "equipement": equipment, "tickets": [dict(r) for r in rows]}


def create_ticket(
    user_id: str, equipment_id: str, title: str, description: str, approval_token: str
) -> dict[str, Any]:
    """Crée un ticket si, et seulement si, cet utilisateur a approuvé exactement ce contenu."""
    user = get_user(user_id)
    if user["role"] == "lecteur":
        raise ServiceError("role_insuffisant", "Ton rôle ne permet pas de créer un ticket.")
    if not title.strip() or not description.strip():
        raise ServiceError("contenu_invalide", "Le titre et la description sont obligatoires.")
    if len(title) > MAX_TITLE or len(description) > MAX_DESCRIPTION:
        raise ServiceError("contenu_invalide", "Le titre ou la description est trop long.")
    try:
        approval = jetons.read_approval(approval_token)
    except jetons.TokenError as exc:
        raise ServiceError("approbation_invalide", f"Approbation refusée : {exc}.") from exc
    if approval["sub"] != user_id:
        raise ServiceError("approbation_autre_utilisateur", "Cette approbation vient d'une autre personne.")
    digest = jetons.content_hash(equipment_id, title, description)
    if approval["hash"] != digest:
        raise ServiceError("contenu_modifie", "Le ticket a changé après son approbation.")

    with connect() as conn:
        # Verrou d'écriture pris avant les contrôles : deux appels simultanés passent l'un après l'autre
        conn.execute("BEGIN IMMEDIATE")
        try:
            _equipment(conn, user, equipment_id)
            used = conn.execute("SELECT id FROM tickets WHERE approbation = ?", (approval["jti"],)).fetchone()
            if used:
                raise ServiceError("jeton_deja_utilise", "Cette approbation a déjà servi.", used["id"])
            same = conn.execute(
                "SELECT id FROM tickets WHERE empreinte = ? AND statut = 'ouvert'", (digest,)
            ).fetchone()
            if same:
                raise ServiceError("ticket_existant", "Un ticket identique est déjà ouvert.", same["id"])
            cursor = conn.execute(
                "INSERT INTO tickets (equipement_id, titre, description, cree_par, cree_le, empreinte, "
                "approbation) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (equipment_id, title, description, user_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), digest, approval["jti"]),
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    return {"ok": True, "avertissement": NOTICE, "ticket_id": cursor.lastrowid, "statut": "ouvert"}
