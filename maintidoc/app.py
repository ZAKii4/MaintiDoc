"""Interface Streamlit de MaintiDoc : indexation d'un PDF et questions-réponses sourcées.

Lancement : uv run streamlit run maintidoc/app.py
"""

from __future__ import annotations

import hashlib
import logging
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import ollama
import psycopg
import streamlit as st

# « streamlit run » ajoute maintidoc/ au chemin d'import, pas la racine du projet
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from maintidoc import config  # noqa: E402
from maintidoc.uploads import InvalidImage, save_query_image  # noqa: E402

logger = logging.getLogger("maintidoc.app")

MAINTENANCE_DOWN = (
    "**Le service de maintenance fictif ne répond pas.** Démarre-le dans un terminal, puis réessaie :\n"
    "```bash\nuv run python -m maintenance.serveur\n```"
)

KIND_LABELS = {
    "texte": "Texte",
    "tableau": "Tableau",
    "description_image": "Description de figure",
    "image": "Figure",
}
DEFAULT_IMAGE_QUESTION = "Que représente cette image ?"
EXCERPT_LENGTH = 500
# Identités de démonstration : l'interface est locale et sans mot de passe. L'API, elle, exige une clé.
DEMO_USERS = {
    "tarik": ("Tarik, technicien, piste", "technicien"),
    "samir": ("Samir, responsable, piste", "responsable"),
    "nora": ("Nora, technicienne, hangar", "technicien"),
    "lina": ("Lina, lectrice, piste", "public"),
}


@st.cache_resource(show_spinner="Chargement des modules et de l'agent…")
def load_backend() -> SimpleNamespace:
    """Importe une seule fois les modules lourds (torch, LlamaIndex) et compile l'agent."""
    from maintidoc import db, ingestion, mcp_client, workflow

    workflow.agent._get_default_agent()
    return SimpleNamespace(db=db, ingestion=ingestion, workflow=workflow, mcp=mcp_client)


# --- Erreurs lisibles -------------------------------------------------------------------------


def postgres_error(exc: BaseException) -> str:
    if "does not exist" in str(exc):
        return (
            "**La base de données MaintiDoc n'existe pas.**\n\n"
            "Crée-la dans un terminal, puis recharge la page :\n"
            "```bash\n/opt/homebrew/opt/postgresql@17/bin/createdb -p 5433 maintidoc\n```"
        )
    return (
        f"**PostgreSQL ne répond pas** (`{config.redact_dsn()}`).\n\n"
        "Démarre-le dans un terminal, puis recharge la page :\n"
        "```bash\nbrew services start postgresql@17\n```"
    )


def ollama_down_error() -> str:
    return (
        f"**Ollama ne répond pas** (`{config.OLLAMA_BASE_URL}`).\n\n"
        "Ouvre l'application Ollama, ou lance cette commande dans un terminal, "
        "puis recharge la page :\n"
        "```bash\nollama serve\n```"
    )


def missing_models_error(models: list[str]) -> str:
    title = "Modèle Ollama manquant" if len(models) == 1 else "Modèles Ollama manquants"
    names = ", ".join(f"`{name}`" for name in models)
    commands = "\n".join(f"ollama pull {name}" for name in models)
    return (
        f"**{title} : {names}.**\n\n"
        f"Installe ce qui manque dans un terminal, puis recharge la page :\n"
        f"```bash\n{commands}\n```"
    )


def readable_error(exc: BaseException, fallback: str) -> str:
    """Traduit une exception (ou sa cause) en message avec l'action à faire, sans trace brute."""
    logger.error("Erreur MaintiDoc", exc_info=exc)
    current: BaseException | None = exc
    while current is not None:
        # SQLAlchemy conserve l'erreur psycopg d'origine dans .orig
        if isinstance(getattr(current, "orig", current), psycopg.OperationalError):
            return postgres_error(current)
        if isinstance(current, ollama.ResponseError):
            if current.status_code == 404:
                return missing_models_error(
                    missing_models(config.LLM_MODEL, config.TEXT_EMBED_MODEL, config.VLM_MODEL)
                    or [config.LLM_MODEL]
                )
            return (
                "**Ollama a renvoyé une erreur.**\n\n"
                "Le Mac manque peut-être de mémoire : ferme quelques applications, puis réessaie."
            )
        if isinstance(current, (httpx.TransportError, ConnectionError)):
            return ollama_down_error()
        current = current.__cause__ or current.__context__
    return fallback


# --- État des services ------------------------------------------------------------------------


def read_stats(backend: SimpleNamespace) -> tuple[dict[str, Any] | None, str | None]:
    """Renvoie (statistiques, erreur). (None, None) signifie : base joignable mais encore vide."""
    try:
        return backend.db.get_database_stats(), None
    except psycopg.OperationalError as exc:
        return None, postgres_error(exc)
    except psycopg.ProgrammingError:
        return None, None  # tables ou extension absentes : créées à la première indexation


def missing_models(*required: str) -> list[str]:
    """Liste les modèles requis absents d'Ollama. Lève une erreur réseau si Ollama est arrêté."""
    client = ollama.Client(host=config.OLLAMA_BASE_URL, timeout=5)
    installed = {item.model for item in client.list().models}
    return [m for m in required if (m if ":" in m else f"{m}:latest") not in installed]


def ollama_problem(*required: str) -> str | None:
    try:
        missing = missing_models(*required)
    except (httpx.HTTPError, ConnectionError, ollama.ResponseError):
        return ollama_down_error()
    return missing_models_error(missing) if missing else None


def service_problem(backend: SimpleNamespace, *models: str) -> str | None:
    """Premier service indisponible. À vérifier avant l'agent : ses outils masquent ces pannes."""
    return read_stats(backend)[1] or ollama_problem(*models)


# --- Fichiers téléversés ----------------------------------------------------------------------


def save_pdf(name: str, data: bytes) -> Path:
    """Enregistre le PDF dans UPLOADS_DIR, un dossier par contenu : aucun fichier n'est écrasé."""
    folder = config.UPLOADS_DIR / hashlib.sha256(data).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (Path(name).name or "document.pdf")
    target.write_bytes(data)
    return target


# --- Affichage --------------------------------------------------------------------------------


def decimal_fr(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def make_excerpt(content: str) -> str:
    """Extrait court en texte brut : une ligne par rangée de tableau, le reste en un paragraphe."""
    excerpt = ""
    for line in (" ".join(raw.split()) for raw in content.splitlines()):
        if not line.strip("|-: "):
            continue  # ligne vide ou séparateur Markdown « | --- | »
        is_row = line.startswith("|")
        excerpt += ("\n" if is_row or excerpt.endswith("|") else " ") + line
    excerpt = excerpt.strip()
    if len(excerpt) > EXCERPT_LENGTH:
        excerpt = excerpt[:EXCERPT_LENGTH].rstrip() + "…"
    return excerpt


def render_stats(stats: dict[str, Any] | None, error: str | None) -> None:
    if error:
        st.warning("Base indisponible.")
        return
    if not stats or not stats["n_documents"]:
        st.info("Aucun document indexé. Choisis un PDF ci-dessous, puis clique sur « Indexer ».")
        return
    left, right = st.columns(2)
    left.metric("Documents", stats["n_documents"])
    right.metric("Fragments de texte", stats["n_texte"])
    left.metric("Tableaux", stats["n_tableau"])
    right.metric("Images", stats["n_images_clip"])
    with st.expander("Documents indexés"):
        for doc in stats["documents"]:
            st.text(f"{doc['filename']}\n{doc['n_pages']} pages, version {doc['version']}")


def render_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            kind = KIND_LABELS.get(source["kind"], source["kind"])
            st.markdown(
                f"**{source['filename']}**, p. {source['page']} · {kind} · "
                + ("page demandée" if source["score"] is None else f"score {decimal_fr(source['score'], 3)}")
            )
            st.text(make_excerpt(str(source.get("content") or "")))


def render_figures(figures: list[dict[str, Any]]) -> None:
    st.markdown("**Figures retrouvées**")
    columns = st.columns(max(3, len(figures)))
    for column, figure in zip(columns, figures):
        path = config.PROJECT_ROOT / figure["chemin"]
        caption = f"{figure['legende'] or 'Figure sans légende'} ({figure['filename']}, p. {figure['page']})"
        if path.is_file():
            column.image(str(path), caption=caption)
        else:
            column.caption(f"Image introuvable, réindexe le document. {caption}")


def decide(decision: str, request: dict[str, Any]) -> None:
    """Clic sur un bouton : transmet la décision, avec l'empreinte du texte affiché."""
    backend = load_backend()
    try:
        done = backend.workflow.decide(
            request["demande_id"], st.session_state.user_id, decision, request["empreinte"]
        )
        reply = {"role": "assistant", "text": done["reponse"], "sources": [], "figures": []}
    except backend.workflow.ApprovalError as exc:
        reply = {"role": "assistant", "error": str(exc)}
    except backend.mcp.MaintenanceUnavailable:
        reply = {"role": "assistant", "error": MAINTENANCE_DOWN}
    request["traite"] = True
    st.session_state.messages.append(reply)


def render_draft(request: dict[str, Any]) -> None:
    """Brouillon complet et boutons. Rien n'est créé avant le clic sur « Approuver »."""
    draft = request["brouillon"]
    with st.container(border=True):
        st.markdown("**Brouillon de ticket** (service de maintenance fictif)")
        st.text(f"Équipement : {draft['equipement_id']}\nTitre : {draft['titre']}\n\n{draft['description']}")
        if request.get("traite"):
            st.caption("Décision enregistrée.")
            return
        st.caption("Rien n'est encore créé. Relis le texte, puis décide.")
        left, right, _ = st.columns([1, 1, 3])
        key = request["demande_id"]
        left.button("Approuver", type="primary", key=f"ok-{key}", on_click=decide, args=("approuver", request))
        right.button("Annuler", key=f"non-{key}", on_click=decide, args=("annuler", request))


def render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            return
        if message.get("image"):
            st.image(message["image"], width=260)
        if message["role"] == "user":
            st.text(message["text"])
            return
        if message.get("clarification"):
            st.info("**Précision demandée** : la réponse dépend de ta précision.")
        st.markdown(message["text"])
        if message["sources"]:
            render_sources(message["sources"])
        if message["figures"]:
            render_figures(message["figures"])
        if message.get("demande"):
            render_draft(message["demande"])
        if "duree" not in message:
            return
        st.caption(
            f"Incertitude : {message['incertitude']} · Durée : {decimal_fr(message['duree'], 1)} s"
        )


# --- Actions ----------------------------------------------------------------------------------


def run_indexing(backend: SimpleNamespace, source: Path | tuple[str, bytes]) -> bool:
    """Indexe le PDF en affichant la progression. Renvoie True si l'indexation a réussi."""
    with st.status("Indexation en cours…", expanded=True) as status:
        problem = service_problem(backend, config.TEXT_EMBED_MODEL, config.VLM_MODEL)
        if problem:
            status.update(label="Indexation impossible", state="error", expanded=True)
            st.error(problem)
            return False
        bar = st.progress(0.0)
        try:
            path = source if isinstance(source, Path) else save_pdf(*source)
            result = backend.ingestion.ingest_pdf(
                path,
                access_level=config.default_access_level(path),
                progress_cb=lambda message, fraction: bar.progress(fraction, text=message),
            )
        except Exception as exc:  # noqa: BLE001 : tout échec devient un message lisible
            status.update(label="Échec de l'indexation", state="error", expanded=True)
            st.error(
                readable_error(
                    exc,
                    "**Ce PDF n'a pas pu être indexé.** Vérifie qu'il s'ouvre normalement et "
                    "qu'il n'est pas protégé par un mot de passe. Le détail est dans le terminal.",
                )
            )
            return False
        status.update(label="Indexation terminée", state="complete", expanded=True)
        st.markdown(
            f"Pages : {result['n_pages']}. Fragments de texte : {result['n_texte']}. "
            f"Tableaux : {result['n_tableau']}. Images : {result['n_images']}."
        )
        if not result["n_texte"]:
            st.warning("Aucun texte trouvé : ce PDF est sans doute un scan, qui n'est pas pris en charge.")
        return True


def answer(backend: SimpleNamespace, question: str, image_path: Path | None) -> dict[str, Any]:
    """Interroge l'agent et renvoie le message à afficher (réponse ou erreur lisible)."""
    models = (config.LLM_MODEL, config.TEXT_EMBED_MODEL)
    problem = service_problem(backend, *models)
    if problem:
        return {"role": "assistant", "error": problem}
    try:
        request = backend.workflow.start(
            question,
            st.session_state.user_id,
            thread_id=st.session_state.thread_id,
            image_path=str(image_path) if image_path else None,
            user_level=DEMO_USERS[st.session_state.user_id][1],
        )
    except backend.mcp.MaintenanceUnavailable:
        return {"role": "assistant", "error": MAINTENANCE_DOWN}
    except Exception as exc:  # noqa: BLE001 : tout échec devient un message lisible
        text = readable_error(
            exc,
            "**La réponse n'a pas pu être générée.** Reformule ta question ou commence une "
            "nouvelle conversation. Le détail est dans le terminal.",
        )
        return {"role": "assistant", "error": text}
    result = request["resultat"]
    if result is None:  # historique, précision ou brouillon : le graphe n'a pas appelé l'agent
        waiting = request["statut"] == "en_attente"
        return {
            "role": "assistant",
            "text": "" if waiting else request["reponse"],
            "sources": [],
            "figures": [],
            "demande": request if waiting else None,
            "clarification": request["statut"] == "precision",
        }
    # Une panne pendant la recherche est masquée par l'outil : sans source, on revérifie
    if result["appels"] and not result["sources"]:
        problem = service_problem(backend, *models)
        if problem:
            return {"role": "assistant", "error": problem}
    return {
        "role": "assistant",
        "text": result["reponse"]
        or "Aucune réponse générée. Reformule ta question.",
        "sources": result["sources"],
        "figures": result["figures"],
        "duree": result["duree"],
        "incertitude": result["structure"].incertitude,
        "clarification": result["structure"].clarification_demandee,
    }


def start_conversation() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = f"web-{uuid.uuid4().hex}"


def main() -> None:
    st.set_page_config(page_title="MaintiDoc", layout="wide")
    if "messages" not in st.session_state:
        start_conversation()
    backend = load_backend()
    stats, database_error = read_stats(backend)

    with st.sidebar:
        st.header("Base documentaire")
        stats_slot = st.empty()
        with stats_slot.container():
            render_stats(stats, database_error)

        st.subheader("Indexer un PDF")
        choice = st.radio("Document", ("PDF par défaut", "Téléverser un PDF"))
        source: Path | tuple[str, bytes] | None = config.DEFAULT_PDF_PATH
        if choice == "PDF par défaut":
            st.caption(config.DEFAULT_PDF_PATH.name)
        else:
            uploaded = st.file_uploader("Fichier PDF", type="pdf")
            source = (uploaded.name, uploaded.getvalue()) if uploaded else None
        index_clicked = st.button(
            "Indexer", type="primary", disabled=source is None, width="stretch"
        )
        indexing_slot = st.container()
        st.divider()
        st.selectbox(
            "Utilisateur (démonstration)",
            list(DEMO_USERS),
            format_func=lambda user: DEMO_USERS[user][0],
            key="user_id",
            on_change=start_conversation,
        )
        st.button("Nouvelle conversation", on_click=start_conversation, width="stretch")

    st.title("MaintiDoc")
    st.caption(
        "Réponses fondées sur les documents indexés, avec leurs sources. "
        "MaintiDoc ne remplace pas un technicien habilité."
    )
    if database_error:
        st.error(database_error)

    for message in st.session_state.messages:
        render_message(message)

    submitted = st.chat_input(
        "Pose une question, avec une image si besoin",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
    )

    if index_clicked and source is not None:
        with indexing_slot:
            indexed = run_indexing(backend, source)
        if indexed:
            with stats_slot.container():
                render_stats(*read_stats(backend))

    if submitted:
        image_path: Path | None = None
        question = submitted.text.strip() or DEFAULT_IMAGE_QUESTION
        user_message: dict[str, Any] = {"role": "user", "text": question}
        reply: dict[str, Any] | None = None
        if submitted.files:
            try:
                image_path = save_query_image(submitted.files[0].getvalue())
                user_message["image"] = str(image_path)
            except InvalidImage as exc:
                reply = {"role": "assistant", "error": str(exc)}
        st.session_state.messages.append(user_message)
        render_message(user_message)
        if reply is None:
            with st.spinner("Recherche dans les documents…"):
                reply = answer(backend, question, image_path)
        st.session_state.messages.append(reply)
        render_message(reply)


main()
