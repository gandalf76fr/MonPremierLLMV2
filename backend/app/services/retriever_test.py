from __future__ import annotations

# argparse permet de lancer le script avec des options CLI :
# --query
# --mode
# --top-k
# --filter-course
# etc.
import argparse

# pprint sert à afficher joliment les métadonnées complètes si demandé.
from pprint import pformat

# typing rend le code plus clair.
from typing import Any, Dict, List, Optional

# ChromaDB = base vectorielle persistante
import chromadb

# Nouveau backend embeddings partagé :
# - même backend que l'indexeur
# - même préparation query:
# - même modèle logique
from app.services.embedding_backend import create_embedding_model, embed_query

# Pas besoin ici d'importer settings :
# toute la logique embeddings est centralisée dans embedding_backend.py.


# ------------------------------------------------------------------
# NOMS DES COLLECTIONS
# ------------------------------------------------------------------
# On garde les mêmes noms que dans indexer_v2.py.
DOCS_COLLECTION_NAME = "llmv2_docs"
CODE_COLLECTION_NAME = "llmv2_code"


def create_chroma_client() -> chromadb.PersistentClient:
    """
    Crée le client Chroma persistant.

    Il pointe sur le même dossier que l'indexeur V2.
    """
    # On importe localement app.config.settings pour éviter les imports inutiles
    # au niveau module si ce script n'est pas utilisé.
    from app.config import settings

    return chromadb.PersistentClient(path=str(settings.data_dir))


def get_collection_if_exists(client: chromadb.PersistentClient, name: str):
    """
    Retourne une collection existante.

    Pourquoi ne pas utiliser get_or_create_collection ?
    Parce que pour un test de retrieval, si la collection n'existe pas,
    on préfère lever une erreur claire plutôt que créer une collection vide.
    """
    existing_names = {collection.name for collection in client.list_collections()}

    if name not in existing_names:
        raise RuntimeError(
            f"La collection '{name}' n'existe pas encore. "
            f"Indexe d'abord des documents avec indexer_v2.py."
        )

    return client.get_collection(name=name)


def build_where_filter(
    filter_course: Optional[str],
    filter_kind: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
    Construit un filtre Chroma 'where' sur les métadonnées exactes.

    Important :
    - ce filtre marche bien pour des égalités exactes ;
    - pour les recherches de type 'contient ...',
      on fera un filtrage post-traitement côté Python.

    Exemple :
    {
        "$and": [
            {"course": "vae"},
            {"kind": "doc"}
        ]
    }
    """
    clauses: List[Dict[str, Any]] = []

    if filter_course:
        clauses.append({"course": filter_course})

    if filter_kind:
        clauses.append({"kind": filter_kind})

    if not clauses:
        return None

    if len(clauses) == 1:
        return clauses[0]

    return {"$and": clauses}


def query_collection(
    collection,
    query_embedding: List[float],
    top_k: int,
    where_filter: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Interroge une collection Chroma avec un embedding de requête.

    Paramètres :
    - collection     : collection docs ou code
    - query_embedding: embedding de la question
    - top_k          : nombre de résultats à récupérer
    - where_filter   : filtre exact sur métadonnées (course/kind)

    Retour :
    une liste de dictionnaires plus simples à manipuler
    que la sortie brute de Chroma.
    """
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma retourne des listes imbriquées car il permet plusieurs requêtes
    # en une seule fois. Ici on n'en fait qu'une.
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    formatted_results: List[Dict[str, Any]] = []

    for item_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        formatted_results.append(
            {
                "id": item_id,
                "document": document,
                "metadata": metadata or {},
                "distance": distance,
            }
        )

    return formatted_results


def matches_substring_filters(
    metadata: Dict[str, Any],
    filter_source: Optional[str],
    filter_filename: Optional[str],
) -> bool:
    """
    Applique des filtres 'contient ...' côté Python.

    Pourquoi en post-traitement ?
    Parce que dans notre cas :
    - 'course' et 'kind' se prêtent bien à des filtres exacts Chroma ;
    - 'source' et 'filename' sont plus pratiques en substring libre.

    Exemples :
    --filter-source "Dossier VAE Livret 2"
    --filter-filename "Pile"
    """
    source = str(metadata.get("source", "")).lower()
    filename = str(metadata.get("filename", "")).lower()

    if filter_source and filter_source.lower() not in source:
        return False

    if filter_filename and filter_filename.lower() not in filename:
        return False

    return True


def post_filter_results(
    results: List[Dict[str, Any]],
    filter_source: Optional[str],
    filter_filename: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Filtre une liste de résultats après récupération depuis Chroma.
    """
    return [
        item
        for item in results
        if matches_substring_filters(
            metadata=item["metadata"],
            filter_source=filter_source,
            filter_filename=filter_filename,
        )
    ]


def deduplicate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Déduplique les résultats fusionnés.

    Pourquoi ?
    Parce qu'en mode 'all', on veut éviter d'afficher deux fois
    exactement le même chunk.

    Clé de déduplication :
    - source
    - chunk_index
    """
    seen = set()
    deduped: List[Dict[str, Any]] = []

    for item in results:
        metadata = item["metadata"]
        key = (
            metadata.get("source", ""),
            metadata.get("chunk_index", ""),
        )

        if key in seen:
            continue

        seen.add(key)
        deduped.append(item)

    return deduped


def merge_and_sort_results(results: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    """
    Fusionne les résultats de plusieurs collections et trie par distance croissante.

    Important :
    la distance n'est pas un 'score de vérité'.
    Plus la distance est faible, plus le chunk est proche de la requête
    dans l'espace vectoriel.
    """
    merged = sorted(results, key=lambda item: item["distance"])
    merged = deduplicate_results(merged)
    return merged[:top_k]


def shorten_text(text: str, max_chars: int = 500) -> str:
    """
    Tronque proprement un extrait pour l'affichage terminal.

    On remplace d'abord les retours à la ligne par des espaces
    pour éviter un rendu illisible.
    """
    flattened = " ".join(text.split())

    if len(flattened) <= max_chars:
        return flattened

    return flattened[: max_chars - 3].rstrip() + "..."


def text_indent(text: str, prefix: str) -> str:
    """
    Indente un texte multiligne.

    Sert uniquement à rendre l'affichage console plus lisible.
    """
    return "\n".join(prefix + line for line in text.splitlines())


def print_results(
    query: str,
    results: List[Dict[str, Any]],
    show_full_metadata: bool = False,
) -> None:
    """
    Affiche les résultats de manière lisible.

    Pour chaque résultat, on montre :
    - le rang
    - la distance
    - la collection (docs/code)
    - le type
    - le cours
    - le fichier
    - le chunk
    - un extrait

    Si demandé, on affiche aussi toutes les métadonnées.
    """
    print("\n" + "=" * 80)
    print(f"QUESTION : {query}")
    print("=" * 80)

    if not results:
        print("Aucun résultat trouvé.")
        return

    for index, item in enumerate(results, start=1):
        metadata = item["metadata"]

        source = metadata.get("source", "source inconnue")
        filename = metadata.get("filename", "fichier inconnu")
        kind = metadata.get("kind", "inconnu")
        course = metadata.get("course", "general")
        chunk_index = metadata.get("chunk_index", "?")
        chunk_total = metadata.get("chunk_total", "?")
        distance = item["distance"]
        collection_name = item.get("collection", "?")

        excerpt = shorten_text(item["document"], max_chars=500)

        print(f"\n[{index}] distance={distance:.4f} | collection={collection_name} | type={kind} | cours={course}")
        print(f"    fichier   : {filename}")
        print(f"    source    : {source}")
        print(f"    chunk     : {chunk_index}/{chunk_total}")
        print(f"    extrait   : {excerpt}")

        if show_full_metadata:
            print("    metadata  :")
            print(text_indent(pformat(metadata, sort_dicts=True), prefix="        "))


def run_retrieval_test(
    query: str,
    mode: str,
    top_k: int,
    fetch_k: int,
    filter_course: Optional[str],
    filter_kind: Optional[str],
    filter_source: Optional[str],
    filter_filename: Optional[str],
    show_full_metadata: bool,
) -> None:
    """
    Lance le test de retrieval.

    Pipeline :
    1. charger le modèle d'embeddings
    2. charger Chroma
    3. encoder la requête
    4. construire un filtre exact éventuel
    5. interroger docs et/ou code
    6. appliquer les filtres substring
    7. fusionner / trier / dédupliquer
    8. afficher
    """
    print("[INFO] Chargement du modèle d'embeddings...")
    model = create_embedding_model()

    print("[INFO] Connexion à Chroma...")
    client = create_chroma_client()

    print("[INFO] Encodage de la requête...")
    query_embedding = embed_query(model, query)

    where_filter = build_where_filter(
        filter_course=filter_course,
        filter_kind=filter_kind,
    )

    all_results: List[Dict[str, Any]] = []

    if mode in {"docs", "all"}:
        print("[INFO] Recherche dans la collection docs...")
        docs_collection = get_collection_if_exists(client, DOCS_COLLECTION_NAME)
        docs_results = query_collection(
            docs_collection,
            query_embedding=query_embedding,
            top_k=fetch_k,
            where_filter=where_filter,
        )

        docs_results = post_filter_results(
            docs_results,
            filter_source=filter_source,
            filter_filename=filter_filename,
        )

        for item in docs_results:
            item["collection"] = "docs"

        all_results.extend(docs_results)

    if mode in {"code", "all"}:
        print("[INFO] Recherche dans la collection code...")
        code_collection = get_collection_if_exists(client, CODE_COLLECTION_NAME)
        code_results = query_collection(
            code_collection,
            query_embedding=query_embedding,
            top_k=fetch_k,
            where_filter=where_filter,
        )

        code_results = post_filter_results(
            code_results,
            filter_source=filter_source,
            filter_filename=filter_filename,
        )

        for item in code_results:
            item["collection"] = "code"

        all_results.extend(code_results)

    if mode == "all":
        final_results = merge_and_sort_results(all_results, top_k=top_k)
    else:
        # Même en mode docs ou code, on retrie et on déduplique proprement.
        final_results = merge_and_sort_results(all_results, top_k=top_k)

    print_results(
        query=query,
        results=final_results,
        show_full_metadata=show_full_metadata,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Construit les arguments CLI du script.

    Exemples :
    python -m app.services.retriever_test --query "qu'est-ce qu'une pile en Java ?"
    python -m app.services.retriever_test --query "quelles UE sont mentionnées dans le dossier VAE ?" --mode docs --filter-course vae --filter-source "Dossier VAE Livret 2"
    """
    parser = argparse.ArgumentParser(description="Tester rapidement le retrieval local Chroma.")

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Question à poser au retriever.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["docs", "code", "all"],
        help="Collection à interroger : docs, code, ou all.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Nombre final de résultats à afficher.",
    )

    parser.add_argument(
        "--fetch-k",
        type=int,
        default=15,
        help=(
            "Nombre de résultats bruts à récupérer par collection avant "
            "filtrage/tri final. Doit être >= top-k."
        ),
    )

    parser.add_argument(
        "--filter-course",
        type=str,
        default=None,
        help="Filtre exact sur la métadonnée 'course' (ex: vae, NFP121, tryhackme).",
    )

    parser.add_argument(
        "--filter-kind",
        type=str,
        default=None,
        choices=["doc", "code", "html_code", "html_article", "html_doc", "config"],
        help="Filtre exact sur la métadonnée 'kind'.",
    )

    parser.add_argument(
        "--filter-source",
        type=str,
        default=None,
        help="Filtre substring sur le chemin source.",
    )

    parser.add_argument(
        "--filter-filename",
        type=str,
        default=None,
        help="Filtre substring sur le nom de fichier.",
    )

    parser.add_argument(
        "--show-full-metadata",
        action="store_true",
        help="Affiche toutes les métadonnées du chunk.",
    )

    return parser


def main() -> None:
    """
    Point d'entrée CLI du script.
    """
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.fetch_k < args.top_k:
        parser.error("--fetch-k doit être supérieur ou égal à --top-k")

    run_retrieval_test(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        fetch_k=args.fetch_k,
        filter_course=args.filter_course,
        filter_kind=args.filter_kind,
        filter_source=args.filter_source,
        filter_filename=args.filter_filename,
        show_full_metadata=args.show_full_metadata,
    )


if __name__ == "__main__":
    main()