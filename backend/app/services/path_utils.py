from __future__ import annotations

# os est utilisé pour os.walk(), pratique pour parcourir un dossier
# tout en pouvant exclure certains sous-dossiers avant d'y entrer.
import os

from pathlib import Path
from typing import Iterable, Iterator, Optional

from app.config import settings


def normalize_path(path: Path | str) -> Path:
    """
    Transforme un chemin en Path absolu et normalisé.

    Étapes :
    - Path(...) pour accepter str ou Path
    - expanduser() pour gérer un éventuel '~'
    - resolve() pour obtenir un chemin absolu propre
    """
    return Path(path).expanduser().resolve()


def path_to_posix_lower(path: Path | str) -> str:
    """
    Retourne un chemin :
    - avec des slashs '/' (style POSIX)
    - en minuscules

    Très utile pour faire des comparaisons robustes de fragments de chemins,
    surtout sous Windows où les séparateurs peuvent varier.
    """
    return normalize_path(path).as_posix().lower()


def is_relative_to(path: Path, parent: Path) -> bool:
    """
    Vérifie si 'path' est situé sous 'parent'.

    Exemple :
    path   = C:/data/projet/fichier.txt
    parent = C:/data
    -> True
    """
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def is_under_any(path: Path, parents: Iterable[Path]) -> bool:
    """
    Vérifie si un chemin appartient à au moins une racine donnée.
    """
    path = normalize_path(path)
    return any(is_relative_to(path, normalize_path(parent)) for parent in parents)


def has_excluded_fragment(path: Path) -> bool:
    """
    Vérifie si un chemin contient un fragment explicitement interdit.

    Exemple :
    .../app/build/...
    """
    raw = str(normalize_path(path)).lower()
    return any(fragment.lower() in raw for fragment in settings.excluded_dir_path_fragments)


def should_exclude_dir(dir_path: Path) -> bool:
    """
    Décide si un dossier doit être ignoré.

    Règles :
    1. s'il est sous un chemin explicitement exclu
    2. si son nom fait partie des dossiers exclus
    3. si son chemin contient un fragment interdit
    """
    dir_path = normalize_path(dir_path)

    if is_under_any(dir_path, settings.excluded_paths):
        return True

    if dir_path.name.lower() in {name.lower() for name in settings.excluded_dir_names}:
        return True

    if has_excluded_fragment(dir_path):
        return True

    return False


def should_exclude_file(file_path: Path) -> bool:
    """
    Décide si un fichier doit être ignoré.

    Ordre logique :
    1. chemin explicitement exclu
    2. présence d'un dossier exclu dans le chemin
    3. fragment de chemin interdit
    4. fichiers temporaires / parasites
    5. extension interdite
    6. extension non incluse
    """
    file_path = normalize_path(file_path)

    if is_under_any(file_path, settings.excluded_paths):
        return True

    if any(part.lower() in {name.lower() for name in settings.excluded_dir_names} for part in file_path.parts):
        return True

    if has_excluded_fragment(file_path):
        return True

    name_lower = file_path.name.lower()
    suffix_lower = file_path.suffix.lower()

    # Beaucoup de fichiers sans extension ou "dotfiles" sont du bruit
    # pour le RAG (wrappers, fichiers Eclipse, gitignore, etc.).
    # On ne garde les fichiers sans extension QUE s'ils sont explicitement utiles.
    important_names = {name.lower() for name in settings.important_filenames_to_keep}

    has_real_suffix = bool(suffix_lower)

    if not has_real_suffix:
        if name_lower not in important_names:
            return True
        
    # Fichiers temporaires Office : ~$
    # Ils provoquent souvent des erreurs PDF/DOCX.
    if name_lower.startswith("~$"):
        return True

    # Fichiers lock / dépendances figées :
    # utiles pour l'écosystème build, mais rarement utiles pour le RAG.
    if name_lower in {"package-lock.json", "yarn.lock", "pnpm-lock.yaml"}:
        return True

    # Fichiers minifiés front : très bruyants, peu pédagogiques.
    if name_lower.endswith(".min.js") or name_lower.endswith(".min.css"):
        return True

    if name_lower in {name.lower() for name in settings.excluded_file_names}:
        return True

    if suffix_lower in {ext.lower() for ext in settings.excluded_file_extensions}:
        return True

    if name_lower.endswith(".tmp.driveupload"):
        return True

    # Si le fichier a une extension, mais qu'elle n'est pas autorisée,
    # on l'ignore.
    if suffix_lower and suffix_lower not in {ext.lower() for ext in settings.included_extensions}:
        return True

    return False


def iter_source_files(source_roots: Iterable[Path]) -> Iterator[Path]:
    """
    Parcourt récursivement tous les fichiers autorisés du corpus.

    Pourquoi utiliser os.walk() plutôt que rglob("*") ?
    Parce qu'on peut retirer immédiatement les sous-dossiers exclus
    de la liste 'dirnames', ce qui évite d'y entrer.
    C'est plus rapide sur de gros corpus.
    """
    for root in source_roots:
        root = normalize_path(root)
        if not root.exists():
            continue

        for current_root, dirnames, filenames in os.walk(root):
            current_root_path = normalize_path(current_root)

            # On filtre les sous-dossiers AVANT descente.
            kept_dirnames = []
            for dirname in dirnames:
                dir_path = current_root_path / dirname
                if not should_exclude_dir(dir_path):
                    kept_dirnames.append(dirname)

            # Important :
            # en modifiant dirnames sur place, os.walk n'entre pas dans
            # les dossiers qu'on a retirés.
            dirnames[:] = kept_dirnames

            for filename in filenames:
                file_path = current_root_path / filename
                if should_exclude_file(file_path):
                    continue
                yield file_path


def find_source_root(file_path: Path, source_roots: Iterable[Path]) -> Optional[Path]:
    """
    Trouve la racine source à laquelle appartient un fichier.
    """
    file_path = normalize_path(file_path)

    matching_roots = []
    for root in source_roots:
        root = normalize_path(root)
        if is_relative_to(file_path, root):
            matching_roots.append(root)

    if not matching_roots:
        return None

    # Si plusieurs racines matchent, on garde la plus précise.
    return max(matching_roots, key=lambda p: len(str(p)))


def relative_to_source_root(file_path: Path, source_roots: Iterable[Path]) -> str:
    """
    Retourne le chemin relatif d'un fichier par rapport à sa racine source.
    """
    file_path = normalize_path(file_path)
    root = find_source_root(file_path, source_roots)
    if root is None:
        return file_path.name
    return file_path.relative_to(root).as_posix()


def safe_read_text(
    file_path: Path,
    encodings: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin-1"),
) -> str:
    """
    Lit un fichier texte en essayant plusieurs encodages.

    Pourquoi ?
    Parce que ton corpus mélange probablement plusieurs sources :
    - fichiers UTF-8
    - exports Windows en CP1252
    - vieux fichiers Latin-1
    """
    for encoding in encodings:
        try:
            return file_path.read_text(encoding=encoding, errors="strict")
        except UnicodeDecodeError:
            continue
        except Exception:
            continue

    # Dernier recours : on ignore les caractères problématiques.
    return file_path.read_text(encoding="utf-8", errors="ignore")