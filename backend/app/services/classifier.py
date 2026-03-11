from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from app.config import settings
from app.services.path_utils import (
    find_source_root,
    normalize_path,
    path_to_posix_lower,
    relative_to_source_root,
)

# ------------------------------------------------------------------
# 1) TABLES DE CLASSIFICATION
# ------------------------------------------------------------------

# Association extension -> langage détecté pour les fichiers de code.
# Cette information sert plus tard pour :
# - l'affichage des sources,
# - d'éventuelles stratégies de chunking spécialisées,
# - la compréhension du contenu.
CODE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "react",
    ".ts": "typescript",
    ".tsx": "react-typescript",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".css": "css",
    ".xml": "xml",
    ".sql": "sql",
    ".sh": "shell",
    ".bat": "batch",
    ".html": "html",
    ".htm": "html",
}

# Extensions plutôt documentaires.
DOC_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "text",
    ".md": "markdown",
}

# Fichiers de configuration utiles au contexte projet.
CONFIG_FILENAMES = {
    "package.json",
    "vite.config.js",
    "vite.config.ts",
    "tsconfig.json",
    "tsconfig.app.json",
    "tsconfig.node.json",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
    "gradle.properties",
    "requirements.txt",
    ".env.example",
}

CONFIG_EXTENSIONS = {
    ".json",
    ".yaml",
    ".yml",
    ".properties",
    ".gradle",
}


def detect_language(file_path: Path) -> str:
    """
    Déduit le langage principal d'un fichier à partir de son extension.

    Cas spécial :
    AndroidManifest.xml est un XML particulier.
    """
    suffix = file_path.suffix.lower()

    if file_path.name.lower() == "androidmanifest.xml":
        return "android-xml"

    return CODE_EXTENSIONS.get(suffix, "plain")


def infer_course(file_path: Path) -> str:
    """
    Essaie de deviner le domaine / cours / matière à partir du chemin.

    L'ordre des motifs compte :
    les motifs spécifiques passent avant les motifs génériques.
    """
    raw = path_to_posix_lower(file_path)

    patterns = [
        "nsy103",
        "nfp121",
        "smb116",
        "tryhackme",
        "wireshark",
        "uml",
        "linux",
        "android",
        "react",
        "javascript",
        "java",
        "vae",
        "html-css",
        "html_css",
        "css",
        "html",
    ]

    for pattern in patterns:
        if pattern in raw:
            return pattern.upper() if pattern.startswith(("nsy", "nfp", "smb")) else pattern

    return "general"


def is_probably_singlefile_html(raw_text: str) -> bool:
    """
    Détermine si un HTML ressemble à une page sauvegardée via SingleFile
    ou à un article web enrichi à nettoyer.

    On utilise une logique de score simple sur le début du document.
    """
    preview = raw_text[:12000].lower()

    score = 0

    for marker in settings.html_article_signatures:
        if marker in preview:
            score += 1

    if "page saved with singlefile" in preview:
        score += 3

    if preview.count("data:image/") >= 2:
        score += 2

    if preview.count("<style") >= 5:
        score += 1

    return score >= 3


def is_probably_generated_doc_html(file_path: Path, raw_text: str = "") -> bool:
    """
    Détermine si un fichier HTML est en réalité un document pédagogique généré,
    qu'il faut traiter comme du texte et NON comme du code source HTML.

    Exemples typiques :
    - sujet_tp1.html
    - sujet_tp2.html
    - exports pandoc
    - consignes / énoncés HTML générés

    Signaux utilisés :
    - le fichier se trouve dans un dossier "sujet"
    - le nom ressemble à sujet_*.html
    - présence de meta generator=pandoc
    - présence de structure de document riche (beaucoup de <p>, <li>, <h1>, etc.)
    - présence d'un titre de consigne / TP
    """
    path_lower = path_to_posix_lower(file_path)
    preview = raw_text[:20000].lower()

    # 1) Indices de chemin / nom de fichier
    if "/sujet/" in path_lower or "\\sujet\\" in str(file_path).lower():
        return True

    if file_path.name.lower().startswith("sujet_"):
        return True

    # 2) Génération pandoc très fréquente pour les sujets / docs HTML
    if 'meta name="generator" content="pandoc"' in preview:
        return True

    # 3) Documents pédagogiques générés : beaucoup de texte structuré,
    # peu de logique "code source de site"
    structural_score = 0

    if preview.count("<p") >= 8:
        structural_score += 1
    if preview.count("<li") >= 6:
        structural_score += 1
    if preview.count("<h1") >= 1 or preview.count("<h2") >= 2:
        structural_score += 1
    if "tp1" in preview or "tp2" in preview or "mise en jambe" in preview:
        structural_score += 2
    if "programmation avancée" in preview:
        structural_score += 1
    if "conseils valables pour la suite du semestre" in preview:
        structural_score += 2

    return structural_score >= 3


def is_html_training_code(file_path: Path, raw_text: str = "") -> bool:
    """
    Détermine si un fichier HTML doit être traité comme du code pédagogique,
    donc en conservant les balises.

    Cas typiques :
    - formation HTML/CSS
    - index.html d'exercices/projets web
    """
    path_lower = path_to_posix_lower(file_path)

    # Si c'est clairement un document HTML généré, on ne le considère PAS comme du code.
    if is_probably_generated_doc_html(file_path, raw_text):
        return False

    # Cas 1 : chemin très évocateur d'une formation HTML/CSS
    if any(keyword in path_lower for keyword in settings.html_code_path_keywords):
        return True

    # Cas 2 : heuristique pour les index.html "classiques" de projet web
    if file_path.suffix.lower() in {".html", ".htm"}:
        if file_path.name.lower() == "index.html" and not is_probably_singlefile_html(raw_text):
            return True

    return False


def classify_file(file_path: Path, raw_text: Optional[str] = None) -> str:
    """
    Classe un fichier dans une catégorie métier.

    Catégories :
    - doc
    - config
    - html_code
    - html_article
    - html_doc
    - code
    - other

    IMPORTANT :
    le cas HTML doit être traité avant le cas générique "code".
    """
    file_path = normalize_path(file_path)
    suffix = file_path.suffix.lower()
    name_lower = file_path.name.lower()

    # 1) Documents textuels / pédagogiques
    if suffix in DOC_EXTENSIONS:
        return "doc"

    # 2) Fichiers de config
    if name_lower in CONFIG_FILENAMES or suffix in CONFIG_EXTENSIONS:
        return "config"

    # 3) Cas HTML : traitement spécialisé
    if suffix in {".html", ".htm"}:
        html_text = raw_text or ""

        # Page web sauvegardée / article SingleFile
        if is_probably_singlefile_html(html_text):
            return "html_article"

        # Document HTML généré / énoncé / consigne
        if is_probably_generated_doc_html(file_path, html_text):
            return "html_doc"

        # Vrai code HTML pédagogique / projet web
        if is_html_training_code(file_path, html_text):
            return "html_code"

        # Choix prudent par défaut :
        # un HTML non SingleFile mais inconnu est plus proche d'un document
        # que d'un vrai "code source HTML de formation".
        return "html_doc"

    # 4) Code source classique
    if suffix in CODE_EXTENSIONS:
        return "code"

    return "other"


def extract_singlefile_original_url(raw_html: str) -> Optional[str]:
    """
    Essaie d'extraire l'URL d'origine d'un fichier HTML sauvegardé.

    Très utile pour :
    - les citations finales
    - l'affichage des sources
    """
    patterns = [
        r"<!--\s*Page saved with SingleFile.*?url:\s*(https?://[^\s>]+)",
        r"<!--\s*saved from url=\((?:\d+)\)\s*(https?://[^ \n]+)",
        r'<meta[^>]+property=["\']og:url["\'][^>]+content=["\']([^"\']+)["\']',
        r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)["\']',
    ]

    for pattern in patterns:
        match = re.search(pattern, raw_html, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()

    return None


def build_metadata(file_path: Path, raw_text: Optional[str] = None) -> dict:
    """
    Construit le dictionnaire de métadonnées associé à un fichier.

    Ces métadonnées seront attachées à chaque chunk dans la base vectorielle.
    """
    file_path = normalize_path(file_path)

    source_root = find_source_root(file_path, settings.source_roots)
    kind = classify_file(file_path, raw_text=raw_text)
    course = infer_course(file_path)

    # Le langage n'est pertinent que pour le vrai code source
    # ou le HTML pédagogique conservé comme code.
    language = detect_language(file_path) if kind in {"code", "html_code"} else "plain"

    metadata = {
        "source": str(file_path),
        "filename": file_path.name,
        "ext": file_path.suffix.lower(),
        "kind": kind,
        "language": language,
        "course": course,
        "root": source_root.name if source_root else "",
        "relative_path": relative_to_source_root(file_path, settings.source_roots),
    }

    if kind == "html_article" and raw_text:
        original_url = extract_singlefile_original_url(raw_text)
        if original_url:
            metadata["original_url"] = original_url

    return metadata