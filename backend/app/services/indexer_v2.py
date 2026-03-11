from __future__ import annotations

# argparse permet de lancer le script en CLI avec des options.
import argparse

# hashlib sert à dédupliquer les chunks par hash du contenu.
import hashlib

# time sert à mesurer la durée totale d'indexation.
import time

# dataclass rend la structure de stats plus claire.
from dataclasses import dataclass

# Path pour typer les chemins.
from pathlib import Path

# Types utiles.
from typing import Iterable, Optional

# ChromaDB = base vectorielle persistante
import chromadb

try:
    # SentenceTransformer reste utilisé comme type et comme dépendance racine,
    # mais le chargement réel du modèle est maintenant factorisé
    # dans embedding_backend.py.
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise RuntimeError(
        "Le package 'sentence-transformers' est requis pour indexer.\n"
        "Installe-le avec : pip install sentence-transformers"
    ) from exc

from app.config import settings
from app.services.chunker import ChunkRecord, chunk_extracted_document
from app.services.extractor import ExtractedDocument, extract_file_content

# Nouveau backend embeddings partagé :
# - backend torch ou openvino
# - préparation documents E5
# - encodage commun indexation / retrieval
from app.services.embedding_backend import create_embedding_model, embed_texts

from app.services.path_utils import iter_source_files


# Noms des collections Chroma.
DOCS_COLLECTION_NAME = "llmv2_docs"
CODE_COLLECTION_NAME = "llmv2_code"


@dataclass
class IndexingStats:
    """
    Statistiques globales d'une session d'indexation.
    """
    files_seen: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    chunks_added_docs: int = 0
    chunks_added_code: int = 0
    duplicate_chunks_skipped: int = 0
    errors: int = 0


def sha1_text(text: str) -> str:
    """
    Calcule un hash SHA1 du texte.

    Sert à la déduplication des chunks.
    """
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def choose_collection_name(kind: str) -> str:
    """
    Choisit la collection cible selon la catégorie métier.

    - doc + html_article + html_doc -> docs
    - code + config + html_code     -> code
    """
    if kind in {"doc", "html_article", "html_doc"}:
        return DOCS_COLLECTION_NAME

    return CODE_COLLECTION_NAME


def create_chroma_client() -> chromadb.PersistentClient:
    """
    Crée le client Chroma persistant.

    Le stockage est centralisé dans backend/app/data.
    """
    return chromadb.PersistentClient(path=str(settings.data_dir))


def reset_collection_if_needed(client: chromadb.PersistentClient, name: str, reset: bool) -> None:
    """
    Supprime une collection si l'utilisateur a demandé --reset.

    Pourquoi ?
    Parce qu'après un changement de backend embeddings, de chunking
    ou de classification, on préfère repartir de zéro.
    """
    if not reset:
        return

    existing_names = {collection.name for collection in client.list_collections()}
    if name in existing_names:
        print(f"[INFO] Suppression de la collection existante : {name}")
        client.delete_collection(name=name)


def get_or_create_collection(client: chromadb.PersistentClient, name: str):
    """
    Retourne une collection Chroma existante ou en crée une nouvelle.
    """
    return client.get_or_create_collection(name=name)


def add_chunks_to_collection(collection, embedding_model: SentenceTransformer, chunks: list[ChunkRecord]) -> None:
    """
    Ajoute une liste de chunks à une collection Chroma.

    Étapes :
    - extraction des ids
    - extraction des documents
    - extraction des métadonnées
    - calcul des embeddings
    - insertion
    """
    if not chunks:
        return

    ids = [chunk.chunk_id for chunk in chunks]
    documents = [chunk.text for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]

    embeddings = embed_texts(embedding_model, documents)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )


def deduplicate_chunks(
    chunks: list[ChunkRecord],
    seen_chunk_hashes: set[str],
    stats: IndexingStats,
) -> list[ChunkRecord]:
    """
    Déduplique les chunks strictement identiques.

    C'est utile pour :
    - les doublons PDF / DOCX
    - les copies multiples de supports
    - certains contenus très répétitifs
    """
    unique_chunks: list[ChunkRecord] = []

    for chunk in chunks:
        chunk_hash = sha1_text(chunk.text)
        if chunk_hash in seen_chunk_hashes:
            stats.duplicate_chunks_skipped += 1
            continue

        seen_chunk_hashes.add(chunk_hash)
        unique_chunks.append(chunk)

    return unique_chunks


def choose_chunk_limit(kind: str) -> int:
    """
    Retourne la limite de chunks autorisée selon le type de contenu.

    Pourquoi distinguer docs et code ?
    - un gros DOCX utile peut légitimement produire beaucoup de chunks ;
    - un fichier de code ou généré avec des centaines de chunks
      est souvent du bruit ou un artefact.
    """
    if kind in {"doc", "html_article", "html_doc"}:
        return settings.max_chunks_per_file_docs

    return settings.max_chunks_per_file_code


def index_one_file(
    file_path: Path,
    docs_collection,
    code_collection,
    embedding_model: SentenceTransformer,
    seen_chunk_hashes: set[str],
    stats: IndexingStats,
) -> None:
    """
    Indexe un seul fichier de bout en bout.

    Pipeline :
    1. extraction
    2. chunking
    3. déduplication
    4. choix collection docs/code
    5. embeddings
    6. insertion Chroma
    """
    stats.files_seen += 1

    try:
        extracted: Optional[ExtractedDocument] = extract_file_content(file_path)

        if extracted is None:
            stats.files_skipped += 1
            return

        chunks = chunk_extracted_document(extracted)
        if not chunks:
            stats.files_skipped += 1
            return

        # Garde-fou :
        # - les gros documents utiles ont une limite haute ;
        # - le code / généré a une limite plus stricte.
        limit = choose_chunk_limit(extracted.kind)
        if len(chunks) > limit:
            print(f"[WARN] Fichier sauté (trop de chunks: {len(chunks)}) : {file_path}")
            stats.files_skipped += 1
            return

        chunks = deduplicate_chunks(chunks, seen_chunk_hashes, stats)
        if not chunks:
            stats.files_skipped += 1
            return

        collection_name = choose_collection_name(extracted.kind)

        if collection_name == DOCS_COLLECTION_NAME:
            add_chunks_to_collection(docs_collection, embedding_model, chunks)
            stats.chunks_added_docs += len(chunks)
        else:
            add_chunks_to_collection(code_collection, embedding_model, chunks)
            stats.chunks_added_code += len(chunks)

        stats.files_indexed += 1

    except Exception as exc:
        stats.errors += 1
        print(f"[ERROR] Échec sur le fichier : {file_path}")
        print(f"        {type(exc).__name__}: {exc}")


def iter_corpus_files(
    path_contains: str | None = None,
    max_files: int | None = None,
) -> Iterable[Path]:
    """
    Parcourt l'ensemble des fichiers autorisés du corpus.

    Paramètres utiles pour les tests :
    - path_contains : filtre simple sur le chemin
    - max_files     : limite du nombre de fichiers parcourus
    """
    count = 0
    needle = path_contains.lower() if path_contains else None

    for file_path in iter_source_files(settings.source_roots):
        raw = str(file_path).lower()

        if needle and needle not in raw:
            continue

        yield file_path
        count += 1

        if max_files is not None and count >= max_files:
            break


def print_progress(current: int, last_path: Path) -> None:
    """
    Affiche un message de progression.
    """
    print(f"[INFO] Fichiers parcourus : {current} | Dernier fichier : {last_path.name}")


def print_summary(stats: IndexingStats, elapsed_seconds: float) -> None:
    """
    Affiche le résumé final de l'indexation.
    """
    print("\n========== RÉSUMÉ INDEXATION V2 ==========")
    print(f"Fichiers vus                : {stats.files_seen}")
    print(f"Fichiers indexés            : {stats.files_indexed}")
    print(f"Fichiers sautés             : {stats.files_skipped}")
    print(f"Chunks ajoutés (docs)       : {stats.chunks_added_docs}")
    print(f"Chunks ajoutés (code)       : {stats.chunks_added_code}")
    print(f"Chunks dupliqués ignorés    : {stats.duplicate_chunks_skipped}")
    print(f"Erreurs                     : {stats.errors}")
    print(f"Temps total (s)             : {elapsed_seconds:.2f}")
    print("==========================================\n")


def run_indexation(
    reset: bool = False,
    path_contains: str | None = None,
    max_files: int | None = None,
) -> None:
    """
    Lance l'indexation complète ou partielle.

    En phase de dev, on l'utilise souvent avec :
    - --path-contains
    - --max-files
    """
    start_time = time.perf_counter()

    stats = IndexingStats()
    seen_chunk_hashes: set[str] = set()

    print("[INFO] Initialisation de Chroma...")
    client = create_chroma_client()

    reset_collection_if_needed(client, DOCS_COLLECTION_NAME, reset)
    reset_collection_if_needed(client, CODE_COLLECTION_NAME, reset)

    docs_collection = get_or_create_collection(client, DOCS_COLLECTION_NAME)
    code_collection = get_or_create_collection(client, CODE_COLLECTION_NAME)

    print("[INFO] Chargement du modèle d'embeddings...")
    embedding_model = create_embedding_model()

    print("[INFO] Début du scan du corpus...")
    for index, file_path in enumerate(
        iter_corpus_files(path_contains=path_contains, max_files=max_files),
        start=1,
    ):
        index_one_file(
            file_path=file_path,
            docs_collection=docs_collection,
            code_collection=code_collection,
            embedding_model=embedding_model,
            seen_chunk_hashes=seen_chunk_hashes,
            stats=stats,
        )

        if index % 10 == 0:
            print_progress(index, file_path)

    elapsed = time.perf_counter() - start_time
    print_summary(stats, elapsed)


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Construit le parseur CLI.
    """
    parser = argparse.ArgumentParser(description="Indexer le corpus local pour LLM V2.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Supprime les collections existantes avant de réindexer.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Nombre maximal de fichiers à parcourir.",
    )
    parser.add_argument(
        "--path-contains",
        type=str,
        default=None,
        help="Filtre les fichiers dont le chemin contient cette chaîne.",
    )
    return parser


def main() -> None:
    """
    Point d'entrée CLI.

    Exemples :
    python -m app.services.indexer_v2 --reset --max-files 20
    python -m app.services.indexer_v2 --path-contains Wireshark --max-files 10
    """
    parser = build_arg_parser()
    args = parser.parse_args()

    run_indexation(
        reset=args.reset,
        path_contains=args.path_contains,
        max_files=args.max_files,
    )


if __name__ == "__main__":
    main()