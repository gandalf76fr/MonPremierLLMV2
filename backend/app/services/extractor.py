from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import re

from bs4 import BeautifulSoup
from pypdf import PdfReader
from docx import Document as DocxDocument

from app.config import settings
from app.services.classifier import build_metadata, classify_file
from app.services.path_utils import normalize_path, safe_read_text


@dataclass
class ExtractedDocument:
    """
    Représente le résultat complet de l'extraction d'un fichier.

    On transporte ensemble :
    - le chemin source ;
    - le type métier détecté ;
    - le texte brut éventuel ;
    - le contenu final prêt à indexer ;
    - les métadonnées.
    """
    file_path: Path
    kind: str
    raw_text: str
    content: str
    metadata: dict


def normalize_newlines(text: str) -> str:
    """
    Uniformise les fins de ligne en '\n'.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def collapse_excessive_blank_lines(text: str, max_consecutive_blank_lines: int = 2) -> str:
    """
    Réduit les longues séquences de lignes vides.

    C'est utile pour :
    - alléger le texte ;
    - améliorer le chunking ;
    - réduire le bruit.
    """
    lines = normalize_newlines(text).split("\n")
    cleaned_lines: list[str] = []

    blank_count = 0

    for line in lines:
        if line.strip() == "":
            blank_count += 1
            if blank_count <= max_consecutive_blank_lines:
                cleaned_lines.append("")
        else:
            blank_count = 0
            cleaned_lines.append(line.rstrip())

    return "\n".join(cleaned_lines).strip()


def extract_pdf_text(file_path: Path) -> str:
    """
    Extrait le texte d'un PDF page par page.

    On ajoute un petit marqueur [Page X] pour conserver
    une structure utile au retrieval.
    """
    reader = PdfReader(str(file_path))
    pages_text: list[str] = []

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""

        page_text = page_text.strip()
        if not page_text:
            continue

        pages_text.append(f"[Page {page_index}]\n{page_text}")

    return collapse_excessive_blank_lines("\n\n".join(pages_text))


def extract_docx_text(file_path: Path) -> str:
    """
    Extrait un DOCX en conservant une structure logique.

    Idée :
    - si un paragraphe ressemble à un titre,
      on le convertit en :
        ## Titre

    Cela permettra au chunker de couper proprement par sections.
    """
    doc = DocxDocument(str(file_path))
    blocks: list[str] = []

    for paragraph in doc.paragraphs:
        text = " ".join(paragraph.text.split()).strip()
        if not text:
            continue

        style_name = ""
        try:
            style_name = (paragraph.style.name or "").lower()
        except Exception:
            style_name = ""

        is_heading_style = style_name.startswith("heading")
        looks_like_heading = (
            text.startswith("UE ")
            or bool(re.match(r"^\d+(\.\d+)*\s+\S+", text))
            or text.isupper()
        )

        if is_heading_style or looks_like_heading:
            blocks.append(f"## {text}")
        else:
            blocks.append(text)

    return collapse_excessive_blank_lines("\n\n".join(blocks))


def extract_plain_text(file_path: Path) -> str:
    """
    Lit un fichier texte en testant plusieurs encodages via safe_read_text().
    """
    raw_text = safe_read_text(file_path)
    return collapse_excessive_blank_lines(raw_text)


def clean_html_article(raw_html: str) -> str:
    """
    Nettoie un HTML de type article / SingleFile.

    Objectif :
    - supprimer les scripts/styles/médias ;
    - récupérer la zone principale du contenu ;
    - réduire le bruit de navigation.
    """
    soup = BeautifulSoup(raw_html, "lxml")

    # On privilégie une zone principale si elle existe.
    content_root = (
        soup.select_one("main")
        or soup.select_one('[role="main"]')
        or soup.select_one("article")
        or soup.body
        or soup
    )

    noisy_tags = [
        "script",
        "style",
        "noscript",
        "svg",
        "canvas",
        "template",
        "iframe",
        "img",
        "picture",
        "source",
        "audio",
        "video",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "button",
    ]

    for tag_name in noisy_tags:
        for tag in content_root.find_all(tag_name):
            tag.decompose()

    title = ""
    if soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(strip=True)

    text = content_root.get_text(separator="\n")

    ui_noise = {
        "dashboard",
        "learn",
        "practice",
        "compete",
        "save room",
        "options",
        "recommend",
        "share your achievement",
    }

    cleaned_lines: list[str] = []
    for line in normalize_newlines(text).split("\n"):
        stripped = " ".join(line.split())
        if not stripped:
            continue

        if stripped.lower() in ui_noise:
            continue

        cleaned_lines.append(stripped)

    body_text = "\n".join(cleaned_lines).strip()
    body_text = collapse_excessive_blank_lines(body_text)

    if title and not body_text.lower().startswith(title.lower()):
        return f"{title}\n\n{body_text}".strip()

    return body_text


def normalize_html_code(raw_html: str) -> str:
    """
    Prépare un HTML pédagogique / code à l'indexation,
    en conservant les balises.

    Ici on ne veut PAS parser agressivement le HTML,
    car le but est justement de garder le code source.
    """
    return collapse_excessive_blank_lines(normalize_newlines(raw_html))


def build_indexable_content(extracted_text: str, metadata: dict) -> str:
    """
    Construit le texte final envoyé à l'index.

    On ajoute un petit en-tête contextuel :
    - nom du fichier
    - type
    - cours/domaine
    - chemin relatif
    - langage si pertinent
    - URL source si HTML article

    Important :
    on colle l'en-tête avec UN seul saut de ligne,
    pour éviter qu'il parte dans un chunk séparé.
    """
    header_lines = [
        f"Fichier: {metadata.get('filename', '')}",
        f"Type: {metadata.get('kind', '')}",
        f"Cours: {metadata.get('course', '')}",
        f"Chemin: {metadata.get('relative_path', '')}",
    ]

    language = metadata.get("language", "")
    if language and language != "plain":
        header_lines.append(f"Langage: {language}")

    original_url = metadata.get("original_url")
    if original_url:
        header_lines.append(f"URL source: {original_url}")

    header = "\n".join(header_lines).strip()

    return f"{header}\n{extracted_text}".strip()


def extract_file_content(file_path: Path) -> Optional[ExtractedDocument]:
    """
    Fonction principale d'extraction.

    Pipeline :
    1. normalisation du chemin
    2. lecture / extraction selon le type
    3. classification métier
    4. filtrage des contenus trop courts
    5. construction des métadonnées
    6. assemblage du contenu final
    """
    file_path = normalize_path(file_path)
    suffix = file_path.suffix.lower()

    raw_text = ""
    extracted_text = ""

    # ------------------------------------------------------------------
    # 1) EXTRACTION PRIMAIRE
    # ------------------------------------------------------------------

    if suffix == ".pdf":
        extracted_text = extract_pdf_text(file_path)

    elif suffix == ".docx":
        extracted_text = extract_docx_text(file_path)

    else:
        raw_text = extract_plain_text(file_path)

        kind = classify_file(file_path, raw_text=raw_text)

        if kind in {"html_article", "html_doc"}:
            extracted_text = clean_html_article(raw_text)
        elif kind == "html_code":
            extracted_text = normalize_html_code(raw_text)
        else:
            extracted_text = raw_text

    # ------------------------------------------------------------------
    # 2) CLASSIFICATION FINALE
    # ------------------------------------------------------------------

    kind = classify_file(file_path, raw_text=raw_text)

    # ------------------------------------------------------------------
    # 3) FILTRAGE DES CONTENUS TROP COURTS
    # ------------------------------------------------------------------

    if not extracted_text or len(extracted_text.strip()) < settings.min_meaningful_text_length:
        return None

    # ------------------------------------------------------------------
    # 4) MÉTADONNÉES
    # ------------------------------------------------------------------

    metadata = build_metadata(file_path, raw_text=raw_text)

    # ------------------------------------------------------------------
    # 5) TEXTE FINAL POUR INDEXATION
    # ------------------------------------------------------------------

    content = build_indexable_content(extracted_text, metadata)

    return ExtractedDocument(
        file_path=file_path,
        kind=kind,
        raw_text=raw_text,
        content=content,
        metadata=metadata,
    )