"""Réponse finale de l'agent (SPEC.md §8.7) : mise en forme, citations contrôlées, incertitude."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel


class Citation(BaseModel):
    document: str
    page: int
    verifiee: bool  # la page fait bien partie des sources récupérées


class ReponseStructuree(BaseModel):
    reponse: str
    citations: list[Citation]
    incertitude: Literal["faible", "moyenne", "élevée"]
    clarification_demandee: bool


def clean_answer(text: str) -> str:
    """Corrige les écarts de format du LLM : balises <source> recopiées et formules mal délimitées."""

    def cite(match: re.Match[str]) -> str:
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
        body = match.group(2).strip()
        if "document" not in attrs or f"p. {attrs.get('page')}" in body:
            return body
        return f"{body} ({attrs['document']}, p. {attrs.get('page', '?')})"

    def lone_tag(match: re.Match[str]) -> str:
        """Une balise seule sert de citation : on garde son document et sa page."""
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
        written = re.search(r"[^\"'()<>=]+\.pdf, p\. \d+", match.group(1))
        if written:
            return f"({written[0].strip()})"
        if "document" in attrs and "page" in attrs:
            return f"({attrs['document']}, p. {attrs['page']})"
        return ""

    def formula(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        if ".pdf" in body:  # citation écrite comme une formule
            return body.replace("\\ ", " ")
        return f"${body}$" if re.search(r"[=\\_^]", body) else match.group(0)

    text = re.sub(r"<source\b([^>]*)>(.*?)</source>", cite, text, flags=re.DOTALL)
    text = re.sub(r"\(?<source\b([^>]*)>\)?", lone_tag, text)
    text = text.replace("</source>", "")
    text = re.sub(r"\(\(([^()]*\.pdf, p\. \d+)\)\)", r"(\1)", text)
    text = re.sub(r"\bReference: (?=\()", "", text)
    # Une seule forme de citation : « (doc.pdf, page 9, tableau 3) » devient « (doc.pdf, p. 9, tableau 3) »
    text = re.sub(r"\([^()]*\)", lambda m: re.sub(r"\bpage (?=\d)", "p. ", m[0]), text)
    text = re.sub(r"(?<!\$)\$([^$\n]+)\$(?!\$)", formula, text)
    # Réponse issue de documents non fiables : aucune image distante ne doit être chargée
    return text.replace("![", "[").strip()


UNVERIFIED = "(référence non vérifiée)"
_NUMBERS = r"\d+(?:\s*[-–]\s*\d+)?"
_PAGES = (
    # « pages 13, 14 et 15 » ou « pp. 13-14 »
    rf"(?:\bpages|\bpp\.)\s*{_NUMBERS}(?:\s*(?:,|et|à)\s*{_NUMBERS})*"
    # « p. 13 », « page 13 », « p. 13 et 14) » ; dans « p. 17 et 3 minutes », 3 n'est pas une page
    rf"|(?:\bpage\s*|\bp(?:\.\s*|\s+)){_NUMBERS}(?:\s*et\s*\d+(?=\s*(?:[)\],;.:]|$)))?"
)


def _page_numbers(text: str) -> set[int]:
    pages: set[int] = set()
    for first, last in re.findall(r"(\d+)(?:\s*(?:[-–]|à)\s*(\d+))?", text):
        start, end = int(first), int(last or first)
        # Un intervalle inversé ou démesuré est contrôlé sur ses deux bornes
        pages |= set(range(start, end + 1)) if 0 <= end - start <= 50 else {start, end}
    return pages


def check_citations(answer: str, sources: list[dict[str, Any]]) -> tuple[str, list[Citation]]:
    """Retire toute page citée qui n'est pas celle d'une source reçue pendant ce tour.

    Le fichier et la page doivent correspondre. Une page citée sans fichier prend celui qui est
    nommé avant elle dans la même parenthèse ; sinon, il suffit qu'une source ait cette page.
    """
    known = {(str(s.get("filename") or ""), int(s.get("page") or 0)) for s in sources}
    names = sorted({name for name, _ in known if name}, key=len, reverse=True)
    listed = "".join(rf"{re.escape(name)}|" for name in names)
    file_name = rf"(?:(?<!\w)(?:{listed}(?<=[(\[;])[^()\[\];,\n]*?\.pdf|[^\s()\[\];,]+\.pdf))"
    reference = re.compile(
        rf"(?:(?P<file>{file_name})[\W_]{{0,6}}(?:v\d+\W{{1,3}})?)?"
        rf"(?:(?:(?:à|sur|en)\s+)?(?:la|les)\s+(?=page))?(?P<pages>{_PAGES})",
        flags=re.IGNORECASE,
    )

    def source_file(cited: str) -> str:
        """Nom exact du document reçu, ou le nom cité tel quel s'il est inconnu."""
        cited = cited.strip()
        for name in names:
            if re.search(rf"(?<![\w-]){re.escape(name)}$", cited, flags=re.IGNORECASE):
                return name
        return cited

    citations: list[Citation] = []

    def check(match: re.Match[str]) -> str:
        cited = match["file"]
        if not cited:
            group = re.split(r"[()\[\]]", answer[: match.start()])[-1]
            opened = re.search(r"[(\[][^()\[\]]*$", answer[: match.start()])
            before = re.findall(file_name, group, flags=re.IGNORECASE) if opened else []
            cited = before[-1] if before else ""
        verified = True
        for page in sorted(_page_numbers(match["pages"])):
            if cited:
                document = source_file(cited)
                found = (document, page) in known
            else:
                documents = sorted({name for name, p in known if p == page})
                document = documents[0] if len(documents) == 1 else ""
                found = bool(documents)
            citation = Citation(document=document, page=page, verifiee=found)
            if citation not in citations:
                citations.append(citation)
            verified = verified and found
        return match[0] if verified else "\0"

    text = reference.sub(check, answer)
    if "\0" not in text:
        return answer, citations

    def tidy(match: re.Match[str]) -> str:
        """Dans une parenthèse, garde les citations exactes et sort la mention."""
        opening, inside, closing = match.groups()
        if "\0" not in inside:
            return match[0]
        kept = re.sub(r"[\s,;]*(?:\bet\b\s*)?\0", "", inside).strip(" ,;")
        return f"{opening}{kept}{closing} \0" if kept else "\0"

    text = re.sub(r"([(\[])([^()\[\]]*)([)\]])", tidy, text)
    text = re.sub(r"\0(?:\s*(?:[,;]|et\b)?\s*\0)+", "\0", text)
    return text.replace("(\0)", "\0").replace("\0", UNVERIFIED), citations


def structure_answer(
    answer: str,
    sources: list[dict[str, Any]],
    *,
    absent: bool = False,
    greeting: bool = False,
    clarification: bool = False,
) -> ReponseStructuree:
    """Contrôle les pages citées, corrige la réponse et en déduit l'incertitude.

    Incertitude : faible si toutes les citations sont vérifiées, moyenne si une partie l'est,
    élevée si aucune ne l'est alors que des sources ont été lues, ou si l'information est absente.
    Une citation retirée du texte reste dans la liste, avec verifiee=False.
    """
    corrected, citations = check_citations(answer, sources)
    verified = sum(citation.verifiee for citation in citations)
    if absent or clarification or ((sources or citations) and not verified):
        uncertainty = "élevée"
    elif verified < len(citations):
        uncertainty = "moyenne"
    else:
        uncertainty = "faible"
    return ReponseStructuree(
        reponse=corrected,
        citations=citations,
        incertitude=uncertainty,
        # « Bonjour ! Comment puis-je vous aider ? » est une politesse, pas une demande de précision
        clarification_demandee=clarification
        or (not sources and not absent and not greeting and answer.rstrip().endswith("?")),
    )
