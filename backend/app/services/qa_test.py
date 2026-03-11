from __future__ import annotations

# argparse pour les options CLI
import argparse

# re pour l'extraction déterministe des UE
import re

# textwrap pour formatter les réponses longues
import textwrap

# Path pour manipuler les chemins
from pathlib import Path

# typing pour rendre le code plus lisible
from typing import Any, Dict, List, Optional

# ChromaDB = base vectorielle persistante
import chromadb

# Backend embeddings partagé
from app.services.embedding_backend import create_embedding_model, embed_query

# Configuration centrale
from app.config import settings

from docx import Document as DocxDocument

# OpenVINO GenAI pour le LLM local
try:
    import openvino_genai as ov_genai
except ImportError:
    ov_genai = None


# ------------------------------------------------------------------
# CONSTANTES
# ------------------------------------------------------------------

DOCS_COLLECTION_NAME = "llmv2_docs"
CODE_COLLECTION_NAME = "llmv2_code"

# Regex de code UE :
# couvre des formats comme :
# - NSY115
# - GLG105
# - DNF001
# - SEC105
# - UAAL1D
UE_CODE_PATTERN = r"(?:[A-Z]{2,5}\d{3}[A-Z]?|[A-Z]{4}\d[A-Z])"

UE_CODE_RE = re.compile(rf"^{UE_CODE_PATTERN}$", flags=re.IGNORECASE)

# Cas de titres/sections :
# ## UE NSY115 - Conduite d'un projet informatique
UE_HEADER_RE = re.compile(
    rf"##\s*UE\s+({UE_CODE_PATTERN})\s*-\s*([^\n]+)",
    flags=re.IGNORECASE,
)


# ------------------------------------------------------------------
# CHROMA / RETRIEVAL
# ------------------------------------------------------------------


def create_chroma_client() -> chromadb.PersistentClient:
    """
    Retourne le client Chroma persistant.
    """
    return chromadb.PersistentClient(path=str(settings.data_dir))


def get_collection_if_exists(client: chromadb.PersistentClient, name: str):
    """
    Retourne une collection Chroma existante.
    """
    existing_names = {collection.name for collection in client.list_collections()}

    if name not in existing_names:
        raise RuntimeError(
            f"La collection '{name}' n'existe pas. "
            "Indexe d'abord le corpus avec indexer_v2.py."
        )

    return client.get_collection(name=name)


def build_where_filter(
    filter_course: Optional[str],
    filter_kind: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
    Construit un filtre exact Chroma sur les métadonnées.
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
    """
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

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
    Applique des filtres substring côté Python.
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
    Filtrage post-traitement sur source / filename.
    """
    return [
        item
        for item in results
        if matches_substring_filters(
            item["metadata"],
            filter_source=filter_source,
            filter_filename=filter_filename,
        )
    ]


def deduplicate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Déduplique les résultats fusionnés.

    Clé :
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
    Fusionne puis trie les résultats par distance croissante.
    """
    merged = sorted(results, key=lambda item: item["distance"])
    merged = deduplicate_results(merged)
    return merged[:top_k]


def retrieve_context(
    query: str,
    mode: str,
    top_k: int,
    fetch_k: int,
    filter_course: Optional[str],
    filter_kind: Optional[str],
    filter_source: Optional[str],
    filter_filename: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Lance le retrieval complet :
    - embeddings query
    - interrogation docs/code
    - filtres
    - fusion
    """
    print("[INFO] Chargement du modèle d'embeddings...")
    embedding_model = create_embedding_model()

    print("[INFO] Connexion à Chroma...")
    client = create_chroma_client()

    print("[INFO] Encodage de la requête...")
    query_embedding = embed_query(embedding_model, query)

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

    return merge_and_sort_results(all_results, top_k=top_k)


# ------------------------------------------------------------------
# CHARGEMENT EXHAUSTIF D'UN SEUL DOCUMENT
# ------------------------------------------------------------------


def fetch_all_chunks_for_exact_source(
    client: chromadb.PersistentClient,
    collection_label: str,
    exact_source: str,
) -> List[Dict[str, Any]]:
    """
    Récupère TOUS les chunks d'une source exacte dans une collection donnée.

    C'est très utile pour des questions de type :
    - "quelles UE sont mentionnées ..."
    - "liste les éléments ..."
    - "quelles sections ..."
    """
    collection_name = DOCS_COLLECTION_NAME if collection_label == "docs" else CODE_COLLECTION_NAME
    collection = get_collection_if_exists(client, collection_name)

    result = collection.get(
        where={"source": exact_source},
        include=["documents", "metadatas"],
    )

    ids = result.get("ids", [])
    documents = result.get("documents", [])
    metadatas = result.get("metadatas", [])

    formatted: List[Dict[str, Any]] = []

    for item_id, document, metadata in zip(ids, documents, metadatas):
        formatted.append(
            {
                "id": item_id,
                "document": document,
                "metadata": metadata or {},
                "distance": 0.0,
                "collection": collection_label,
            }
        )

    formatted.sort(key=lambda item: int(item["metadata"].get("chunk_index", 0)))
    return formatted


# ------------------------------------------------------------------
# CONTEXTE / SOURCES
# ------------------------------------------------------------------


def shorten_text(text: str, max_chars: int = 1200) -> str:
    """
    Tronque un chunk pour éviter d'envoyer un contexte trop gros au LLM.
    """
    flattened = " ".join(text.split())

    if len(flattened) <= max_chars:
        return flattened

    return flattened[: max_chars - 3].rstrip() + "..."


def build_context_blocks(results: List[Dict[str, Any]]) -> tuple[str, List[Dict[str, Any]]]:
    """
    Construit le contexte envoyé au LLM avec des identifiants [S1], [S2], etc.

    Retour :
    - texte de contexte
    - liste structurée des sources
    """
    blocks: List[str] = []
    sources: List[Dict[str, Any]] = []

    for index, item in enumerate(results, start=1):
        metadata = item["metadata"]
        source_id = f"S{index}"

        source_info = {
            "id": source_id,
            "distance": item["distance"],
            "collection": item.get("collection", "?"),
            "filename": metadata.get("filename", "fichier inconnu"),
            "source": metadata.get("source", "source inconnue"),
            "kind": metadata.get("kind", "inconnu"),
            "course": metadata.get("course", "general"),
            "chunk_index": metadata.get("chunk_index", "?"),
            "chunk_total": metadata.get("chunk_total", "?"),
        }
        sources.append(source_info)

        excerpt = shorten_text(item["document"], max_chars=1200)

        block = (
            f"[{source_id}]\n"
            f"Fichier: {source_info['filename']}\n"
            f"Type: {source_info['kind']}\n"
            f"Cours: {source_info['course']}\n"
            f"Source: {source_info['source']}\n"
            f"Chunk: {source_info['chunk_index']}/{source_info['chunk_total']}\n"
            f"Contenu:\n{excerpt}"
        )
        blocks.append(block)

    return "\n\n" + ("\n\n".join(blocks)), sources


# ------------------------------------------------------------------
# EXTRACTION DÉTERMINISTE DES UE
# ------------------------------------------------------------------


def looks_like_ue_list_question(query: str) -> bool:
    """
    Détecte une question de type "liste les UE".

    On cible volontairement un cas métier précis,
    car c'est exactement le type de question où une extraction déterministe
    est plus fiable qu'un LLM sur 3 ou 5 chunks.
    """
    q = query.lower()

    has_ue = " ue" in f" {q}" or "ue " in f"{q} "
    has_list_intent = any(
        token in q
        for token in [
            "quelles",
            "quelle",
            "liste",
            "mentionnées",
            "mentionnees",
            "mentionné",
            "mentionne",
        ]
    )

    return has_ue and has_list_intent

def normalize_text_for_ue_extraction(text: str) -> str:
    """
    Normalise un texte avant extraction des UE.

    Objectif :
    - réduire les espaces multiples,
    - garder une structure minimale,
    - permettre aux regex de fonctionner sur du texte
      reconstruit à partir de plusieurs chunks.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def find_first_chunk_for_code(results: List[Dict[str, Any]], code: str) -> int:
    """
    Retourne l'index du premier chunk contenant un code UE donné.

    Cela sert uniquement à rattacher l'UE à un chunk représentatif.
    """
    code_upper = code.upper()

    for item in results:
        text = item["document"].upper()
        if code_upper in text:
            chunk_index = item["metadata"].get("chunk_index", 0)
            try:
                return int(chunk_index)
            except Exception:
                return 0

    return 0


def build_document_level_source(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Construit une source unique représentant le document complet.

    Pourquoi ?
    Parce que pour une extraction déterministe sur tout un document,
    citer 14 chunks n'apporte pas grand-chose.
    Une seule source documentaire est plus lisible.
    """
    if not results:
        return []

    first = results[0]
    metadata = first["metadata"]

    return [
        {
            "id": "S1",
            "distance": 0.0,
            "collection": first.get("collection", "docs"),
            "filename": metadata.get("filename", "fichier inconnu"),
            "source": metadata.get("source", "source inconnue"),
            "kind": metadata.get("kind", "inconnu"),
            "course": metadata.get("course", "general"),
            "chunk_index": "document",
            "chunk_total": "complet",
        }
    ]

def clean_ue_title(title: str) -> str:
    """
    Nettoie un intitulé d'UE extrait par regex.
    """
    title = " ".join(title.split()).strip()
    title = re.sub(r"\s*[-–—]\s*$", "", title)
    return title

def normalize_cell_text(text: str) -> str:
    """
    Nettoie le texte d'une cellule de tableau Word.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(text.split())
    return text.strip()


def looks_like_status(text: str) -> bool:
    """
    Détecte si une cellule ressemble à un statut de type :
    - VAE
    - En cours de formation
    - Validée
    """
    lowered = text.lower()
    return lowered in {
        "vae",
        "en cours de formation",
        "validée",
        "validee",
    }


def extract_ue_entries_from_docx(source_path: str) -> List[Dict[str, Any]]:
    """
    Extrait les UE directement depuis le DOCX source.

    Stratégie :
    1. lecture des tableaux Word (prioritaire)
    2. lecture des paragraphes/titres (complément)
    3. déduplication par code UE

    Pourquoi cette approche ?
    Parce qu'un tableau Word devient souvent bruité une fois passé
    par l'extraction -> chunking -> vectorisation.
    Ici on relit la source brute, ce qui est beaucoup plus fiable.
    """
    doc = DocxDocument(source_path)

    entries: List[Dict[str, Any]] = []
    seen_codes = set()

    # --------------------------------------------------------------
    # 1) Extraction depuis les tableaux Word
    # --------------------------------------------------------------
    for table in doc.tables:
        for row in table.rows:
            cells = [normalize_cell_text(cell.text) for cell in row.cells]

            # On enlève les cellules vides de fin/début
            cells = [cell for cell in cells if cell]

            if len(cells) < 2:
                continue

            first_cell = cells[0].strip().upper()

            # Première cellule = code UE attendu
            if not UE_CODE_RE.match(first_cell):
                continue

            code = first_cell
            title = cells[1].strip()

            if not title or len(title) < 3:
                continue

            status = ""
            # On essaie de récupérer un statut s'il existe dans les cellules suivantes
            for cell in cells[2:]:
                if looks_like_status(cell):
                    status = cell
                    break

            if code not in seen_codes:
                seen_codes.add(code)
                entries.append(
                    {
                        "code": code,
                        "title": clean_ue_title(title),
                        "status": status,
                    }
                )

    # --------------------------------------------------------------
    # 2) Complément depuis les paragraphes / titres
    # --------------------------------------------------------------
    # Cela permet de récupérer les UE qui seraient présentes en dehors
    # des tableaux, sous forme de titres de section.
    for paragraph in doc.paragraphs:
        text = normalize_cell_text(paragraph.text)
        if not text:
            continue

        match = UE_HEADER_RE.search(text)
        if not match:
            continue

        code = match.group(1).strip().upper()
        title = clean_ue_title(match.group(2))

        if code not in seen_codes:
            seen_codes.add(code)
            entries.append(
                {
                    "code": code,
                    "title": title,
                    "status": "",
                }
            )

    return entries


def extract_ue_entries_from_results(
    results: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extrait les UE à partir d'une source documentaire.

    Nouvelle stratégie :
    - si la source est un DOCX réel, on lit directement le DOCX
      pour une extraction fiable ;
    - sinon, on retombe sur une extraction plus simple depuis le texte
      reconstruit à partir des chunks.

    Retour :
    - entries : liste des UE uniques
    - useful_results : résultats servant de source d'appui / citation
    """
    if not results:
        return [], []

    ordered_results = sorted(
        results,
        key=lambda item: int(item["metadata"].get("chunk_index", 0))
        if str(item["metadata"].get("chunk_index", 0)).isdigit()
        else 0,
    )

    source_path = str(ordered_results[0]["metadata"].get("source", ""))
    source_suffix = Path(source_path).suffix.lower()

    # --------------------------------------------------------------
    # 1) Cas idéal : DOCX source disponible
    # --------------------------------------------------------------
    if source_suffix == ".docx" and Path(source_path).exists():
        entries = extract_ue_entries_from_docx(source_path)
        return entries, ordered_results

    # --------------------------------------------------------------
    # 2) Fallback : extraction depuis le texte reconstruit
    # --------------------------------------------------------------
    full_text = "\n".join(item["document"] for item in ordered_results)

    entries: List[Dict[str, Any]] = []
    seen_codes = set()

    for code, title in UE_HEADER_RE.findall(full_text):
        code = code.strip().upper()
        title = clean_ue_title(title)

        if code not in seen_codes:
            seen_codes.add(code)
            entries.append(
                {
                    "code": code,
                    "title": title,
                    "status": "",
                }
            )

    return entries, ordered_results


def build_ue_list_answer(entries: List[Dict[str, Any]], sources: List[Dict[str, Any]]) -> str:
    """
    Construit une réponse déterministe listant les UE trouvées.

    Ici, on cite le document complet avec [S1].
    """
    if not entries:
        return "Je n’ai pas pu extraire de liste d’UE fiable à partir du document."

    lines: List[str] = []
    lines.append("Les UE mentionnées dans le dossier sont :")

    for entry in entries:
        status = entry.get("status", "").strip()
        if status:
            lines.append(f"- {entry['code']} — {entry['title']} ({status}) [S1]")
        else:
            lines.append(f"- {entry['code']} — {entry['title']} [S1]")

    lines.append(f"Total : {len(entries)} UE.")
    lines.append("Sources : [S1]")

    return "\n".join(lines)


# ------------------------------------------------------------------
# LLM LOCAL
# ------------------------------------------------------------------


def llm_model_available() -> bool:
    """
    Vérifie qu'un modèle local semble présent dans settings.llm_model_dir.
    """
    llm_dir = Path(settings.llm_model_dir)
    if not llm_dir.exists():
        return False

    return any(llm_dir.iterdir())


def build_prompt(question: str, context_text: str) -> str:
    """
    Prompt QA strict pour limiter les hallucinations
    et forcer une réponse courte et fidèle.
    """
    return f"""Tu es un assistant pédagogique francophone.

Tu dois répondre UNIQUEMENT à partir des sources fournies.
Règles impératives :
- Réponds en français.
- Réponse courte : 6 à 10 lignes maximum.
- Utilise uniquement les informations présentes dans les sources.
- N'invente aucun nom de méthode, classe, interface ou concept absent des sources.
- Si une information n'est pas certaine dans les sources, dis-le explicitement.
- Quand tu cites un élément précis, appuie-le avec une citation [S1], [S2], etc.
- Termine par une ligne : "Sources : [Sx], [Sy]"
- Ne recopie pas de longs extraits bruts.
- Si plusieurs sources se complètent, synthétise-les.

Question :
{question}

Sources :
{context_text}

Réponse :
"""


def generate_with_openvino_genai(prompt: str, max_new_tokens: int = 300) -> str:
    """
    Génère une réponse avec OpenVINO GenAI si un modèle local est disponible.
    """
    if ov_genai is None:
        raise RuntimeError(
            "openvino_genai n'est pas installé. "
            "Installe-le ou utilise le mode extractif."
        )

    llm_dir = str(settings.llm_model_dir)

    print(f"[INFO] Chargement du LLM local depuis : {llm_dir}")

    pipe = ov_genai.LLMPipeline(llm_dir, "GPU")

    config = ov_genai.GenerationConfig()
    config.max_new_tokens = max_new_tokens
    config.do_sample = False
    config.repetition_penalty = 1.08

    response = pipe.generate(prompt, config)
    return str(response).strip()


def build_extractive_fallback_answer(question: str, results: List[Dict[str, Any]]) -> str:
    """
    Construit une réponse de secours sans LLM.
    """
    if not results:
        return "Je n’ai trouvé aucune source pertinente pour répondre."

    lines: List[str] = []
    lines.append("Je n’ai pas encore utilisé le LLM local, donc voici une synthèse extractive des meilleures sources.")

    for index, item in enumerate(results[:3], start=1):
        metadata = item["metadata"]
        source_id = f"S{index}"
        excerpt = shorten_text(item["document"], max_chars=350)

        lines.append(
            f"- [{source_id}] {metadata.get('filename', 'fichier inconnu')} : {excerpt}"
        )

    lines.append("Cette sortie sert surtout à vérifier que les bons extraits remontent avant la vraie génération.")

    return "\n".join(lines)


# ------------------------------------------------------------------
# AFFICHAGE
# ------------------------------------------------------------------


def print_answer(
    question: str,
    answer: str,
    sources: List[Dict[str, Any]],
    show_context: bool = False,
    context_text: str = "",
) -> None:
    """
    Affiche la réponse finale et les sources.
    """
    print("\n" + "=" * 80)
    print(f"QUESTION : {question}")
    print("=" * 80)
    print("\nRÉPONSE\n")

    # Si la réponse contient déjà des retours à la ligne structurés (liste),
    # on les respecte.
    if "\n- " in answer or answer.count("\n") >= 2:
        print(answer)
    else:
        print(textwrap.fill(answer, width=100))

    print("\nSOURCES\n")
    for source in sources:
        print(
            f"- [{source['id']}] {source['filename']} "
            f"| type={source['kind']} "
            f"| cours={source['course']} "
            f"| chunk={source['chunk_index']}/{source['chunk_total']} "
            f"| source={source['source']}"
        )

    if show_context:
        print("\nCONTEXTE ENVOYÉ AU LLM\n")
        print(context_text)


# ------------------------------------------------------------------
# PIPELINE QA
# ------------------------------------------------------------------


def run_qa_test(
    query: str,
    mode: str,
    top_k: int,
    fetch_k: int,
    filter_course: Optional[str],
    filter_kind: Optional[str],
    filter_source: Optional[str],
    filter_filename: Optional[str],
    show_context: bool,
    force_extractive: bool,
) -> None:
    """
    Pipeline complet QA :
    1. retrieval
    2. cas spécial éventuel "liste des UE"
    3. construction du contexte
    4. génération LLM si possible
    5. fallback extractif sinon
    6. affichage
    """
    results = retrieve_context(
        query=query,
        mode=mode,
        top_k=top_k,
        fetch_k=fetch_k,
        filter_course=filter_course,
        filter_kind=filter_kind,
        filter_source=filter_source,
        filter_filename=filter_filename,
    )

    if not results:
        print_answer(
            question=query,
            answer="Je n’ai trouvé aucune source pertinente pour répondre.",
            sources=[],
            show_context=show_context,
            context_text="",
        )
        return

    # ------------------------------------------------------------------
    # CAS SPÉCIAL : extraction déterministe de la liste des UE
    # ------------------------------------------------------------------
    # Pourquoi cette branche existe ?
    # Parce que pour une question comme :
    # "quelles UE sont mentionnées dans le dossier VAE ?"
    # un LLM sur seulement 3-5 chunks répond souvent partiellement.
    #
    # Ici, si la question ressemble à une demande de liste d'UE ET
    # qu'on a un document cible bien identifié, on récupère tous ses chunks
    # puis on extrait les UE par regex.
    # ------------------------------------------------------------------
    if looks_like_ue_list_question(query) and filter_source:
        client = create_chroma_client()

        # On prend la source exacte du meilleur résultat.
        exact_source = str(results[0]["metadata"].get("source", ""))
        collection_label = str(results[0].get("collection", "docs"))

        print(f"[INFO] Chargement exhaustif de la source pour extraction UE : {exact_source}")

        source_results = fetch_all_chunks_for_exact_source(
            client=client,
            collection_label=collection_label,
            exact_source=exact_source,
        )

        ue_entries, useful_results = extract_ue_entries_from_results(source_results)

        # Si on a trouvé plusieurs UE, on privilégie la réponse déterministe.
        if ue_entries:
            context_text, _ = build_context_blocks(useful_results)

            # Pour une extraction UE déterministe, on préfère une seule source
            # représentant le document complet.
            sources = build_document_level_source(useful_results)

            answer = build_ue_list_answer(ue_entries, sources)

            print_answer(
                question=query,
                answer=answer,
                sources=sources,
                show_context=show_context,
                context_text=context_text,
            )
            return

    # ------------------------------------------------------------------
    # CAS GÉNÉRAL : QA par LLM ou fallback extractif
    # ------------------------------------------------------------------

    context_text, sources = build_context_blocks(results)

    if force_extractive or not llm_model_available():
        answer = build_extractive_fallback_answer(query, results)
    else:
        prompt = build_prompt(query, context_text)
        answer = generate_with_openvino_genai(prompt)

    print_answer(
        question=query,
        answer=answer,
        sources=sources,
        show_context=show_context,
        context_text=context_text,
    )


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Construit les arguments CLI du script.
    """
    parser = argparse.ArgumentParser(description="Tester le pipeline QA local (retrieval + réponse).")

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Question à poser.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["docs", "code", "all"],
        help="Collection à interroger : docs, code ou all.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Nombre final de chunks retenus.",
    )

    parser.add_argument(
        "--fetch-k",
        type=int,
        default=15,
        help="Nombre de chunks bruts à récupérer avant filtrage.",
    )

    parser.add_argument(
        "--filter-course",
        type=str,
        default=None,
        help="Filtre exact sur la métadonnée course.",
    )

    parser.add_argument(
        "--filter-kind",
        type=str,
        default=None,
        choices=["doc", "code", "html_code", "html_article", "html_doc", "config"],
        help="Filtre exact sur la métadonnée kind.",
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
        "--show-context",
        action="store_true",
        help="Affiche le contexte exact envoyé au LLM.",
    )

    parser.add_argument(
        "--force-extractive",
        action="store_true",
        help="Force le mode sans LLM pour tester uniquement retrieval + contexte.",
    )

    return parser


def main() -> None:
    """
    Point d'entrée CLI.
    """
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.fetch_k < args.top_k:
        parser.error("--fetch-k doit être supérieur ou égal à --top-k")

    run_qa_test(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        fetch_k=args.fetch_k,
        filter_course=args.filter_course,
        filter_kind=args.filter_kind,
        filter_source=args.filter_source,
        filter_filename=args.filter_filename,
        show_context=args.show_context,
        force_extractive=args.force_extractive,
    )


if __name__ == "__main__":
    main()