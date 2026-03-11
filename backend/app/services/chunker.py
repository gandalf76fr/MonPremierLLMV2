from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import List

from app.config import settings
from app.services.extractor import ExtractedDocument


@dataclass
class ChunkRecord:
    """
    Représente un chunk prêt à être envoyé dans la base vectorielle.

    Attributs :
    - chunk_id  : identifiant stable
    - text      : texte du chunk
    - metadata  : métadonnées enrichies
    """
    chunk_id: str
    text: str
    metadata: dict


def normalize_text_for_chunking(text: str) -> str:
    """
    Nettoie légèrement un texte avant découpage :
    - unifie les fins de ligne
    - supprime les espaces de fin de ligne
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def text_tail_with_overlap(text: str, overlap_size: int) -> str:
    """
    Retourne la fin d'un texte sur une longueur approximative donnée.

    Sert à créer le chevauchement entre deux chunks.
    """
    if overlap_size <= 0:
        return ""

    if len(text) <= overlap_size:
        return text

    return text[-overlap_size:]


def split_document_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Découpe un texte documentaire en chunks basés sur les paragraphes.
    """
    normalized = normalize_text_for_chunking(text)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    if not paragraphs:
        return [normalized]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = paragraph if not current else f"{current}\n\n{paragraph}"

        if len(candidate) <= chunk_size:
            current = candidate
            continue

        # Si le paragraphe seul est déjà trop grand,
        # on le recoupe brutalement.
        if not current:
            start = 0
            while start < len(paragraph):
                end = start + chunk_size
                piece = paragraph[start:end].strip()
                if piece:
                    chunks.append(piece)
                start = max(end - overlap, end)
            current = ""
            continue

        chunks.append(current.strip())

        carry = text_tail_with_overlap(current, overlap).strip()
        current = f"{carry}\n\n{paragraph}".strip() if carry else paragraph

        while len(current) > chunk_size:
            piece = current[:chunk_size].strip()
            if piece:
                chunks.append(piece)
            current = current[max(chunk_size - overlap, chunk_size):].strip()

    if current.strip():
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk.strip()]


def looks_like_code_anchor(line: str) -> bool:
    """
    Détecte une ligne qui ressemble à un point d'ancrage logique dans du code.
    """
    stripped = line.strip()
    if not stripped:
        return False

    prefixes = (
        "class ",
        "interface ",
        "enum ",
        "def ",
        "function ",
        "export ",
        "import ",
        "public ",
        "private ",
        "protected ",
        "const ",
        "let ",
        "var ",
        "async function ",
        "@",
        "<!doctype",
        "<html",
        "<head",
        "<body",
        "<script",
        "<style",
    )

    return stripped.lower().startswith(prefixes)


def split_code_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Découpe du code en essayant de respecter les lignes
    et quelques points d'ancrage logiques.
    """
    normalized = normalize_text_for_chunking(text)
    if not normalized:
        return []

    lines = normalized.split("\n")
    chunks: list[str] = []
    current_lines: list[str] = []

    for line in lines:
        current_candidate = "\n".join(current_lines + [line]).strip()

        if len(current_candidate) <= chunk_size:
            current_lines.append(line)
            continue

        current_chunk = "\n".join(current_lines).strip()
        if current_chunk:
            chunks.append(current_chunk)

        carry = text_tail_with_overlap(current_chunk, overlap)
        new_chunk = f"{carry}\n{line}".strip() if carry else line.strip()

        if len(new_chunk) > chunk_size:
            start = 0
            while start < len(new_chunk):
                end = start + chunk_size
                piece = new_chunk[start:end].strip()
                if piece:
                    chunks.append(piece)
                start = max(end - overlap, end)
            current_lines = []
            continue

        current_lines = new_chunk.split("\n")

        if current_lines and looks_like_code_anchor(line) and len("\n".join(current_lines)) > int(chunk_size * 0.7):
            chunk_text = "\n".join(current_lines).strip()
            if chunk_text:
                chunks.append(chunk_text)
            current_lines = []

    if current_lines:
        final_chunk = "\n".join(current_lines).strip()
        if final_chunk:
            chunks.append(final_chunk)

    return [chunk for chunk in chunks if chunk.strip()]


def merge_too_small_edge_chunks(chunks: List[str], min_size: int) -> List[str]:
    """
    Fusionne les chunks trop petits en début ou fin de document.

    Cela évite d'avoir un premier chunk composé presque uniquement
    de l'en-tête contextuel.
    """
    if len(chunks) < 2:
        return chunks

    merged = chunks[:]

    if len(merged[0]) < min_size:
        merged[1] = f"{merged[0]}\n\n{merged[1]}".strip()
        merged.pop(0)

    if len(merged) >= 2 and len(merged[-1]) < min_size:
        merged[-2] = f"{merged[-2]}\n\n{merged[-1]}".strip()
        merged.pop()

    return merged


def split_structured_document_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Découpe un document structuré à partir des marqueurs '## '.

    Si une section reste trop grande, on la repasse
    dans le splitter documentaire classique.
    """
    normalized = normalize_text_for_chunking(text)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    sections: list[str] = []
    current: list[str] = []

    for para in paragraphs:
        if para.startswith("## "):
            if current:
                sections.append("\n\n".join(current).strip())
            current = [para]
        else:
            current.append(para)

    if current:
        sections.append("\n\n".join(current).strip())

    chunks: list[str] = []
    for section in sections:
        if len(section) <= int(chunk_size * 1.4):
            chunks.append(section)
        else:
            chunks.extend(split_document_text(section, chunk_size, overlap))

    return merge_too_small_edge_chunks(chunks, min_size=int(chunk_size * 0.35))


def choose_chunking_strategy(kind: str) -> tuple[int, int]:
    """
    Choisit la stratégie de chunking selon le type de contenu.
    """
    if kind in {"doc", "html_article", "html_doc"}:
        return settings.doc_chunk_size, settings.doc_chunk_overlap

    return settings.code_chunk_size, settings.code_chunk_overlap


def build_chunk_id(file_path: Path, chunk_index: int, chunk_text: str) -> str:
    """
    Construit un identifiant stable pour un chunk.
    """
    raw = f"{file_path}|{chunk_index}|{chunk_text}".encode("utf-8", errors="ignore")
    digest = hashlib.sha1(raw).hexdigest()
    return f"chunk_{digest}"


def chunk_extracted_document(extracted: ExtractedDocument) -> List[ChunkRecord]:
    """
    Fonction principale de chunking.

    Étapes :
    1. choisir la stratégie docs/code
    2. utiliser le découpage structuré si le document contient des titres '##'
    3. fusionner les chunks trop petits de bord
    4. enrichir les métadonnées chunk par chunk
    """
    chunk_size, overlap = choose_chunking_strategy(extracted.kind)

    if extracted.kind in {"doc", "html_article", "html_doc"}:
        if "\n## " in extracted.content or extracted.content.startswith("## "):
            raw_chunks = split_structured_document_text(extracted.content, chunk_size, overlap)
        else:
            raw_chunks = split_document_text(extracted.content, chunk_size, overlap)
    else:
        raw_chunks = split_code_text(extracted.content, chunk_size, overlap)

    if extracted.kind in {"doc", "html_article", "html_doc"}:
        raw_chunks = merge_too_small_edge_chunks(
            raw_chunks,
            min_size=int(chunk_size * 0.35),
        )

    chunk_records: list[ChunkRecord] = []
    total_chunks = len(raw_chunks)

    for index, chunk_text in enumerate(raw_chunks):
        chunk_id = build_chunk_id(extracted.file_path, index, chunk_text)

        chunk_metadata = {
            **extracted.metadata,
            "chunk_index": index,
            "chunk_total": total_chunks,
            "chunk_size_chars": len(chunk_text),
        }

        chunk_records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                text=chunk_text,
                metadata=chunk_metadata,
            )
        )

    return chunk_records