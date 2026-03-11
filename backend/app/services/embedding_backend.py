from __future__ import annotations

# os sert ici à fixer quelques variables d'environnement utiles
# au runtime (ex: désactivation du parallélisme tokenizer trop bavard).
import os

# Path sert à manipuler proprement les chemins locaux de modèles.
from pathlib import Path

# List rend les signatures plus explicites.
from typing import List

# Torch reste utile si on veut garder un fallback backend="torch".
import torch

# SentenceTransformer supporte plusieurs backends :
# - torch
# - onnx
# - openvino
from sentence_transformers import SentenceTransformer

# Configuration centrale du projet.
from app.config import settings


# ------------------------------------------------------------------
# HELPERS DE CONFIG
# ------------------------------------------------------------------
# Pourquoi ces helpers ?
# Parce qu'ils permettent :
# - de rester compatibles si ton config.py n'a pas encore tous les champs
#   du patch OpenVINO ;
# - d'avoir des valeurs par défaut sûres ;
# - d'éviter des AttributeError si un champ manque encore.
# ------------------------------------------------------------------


def get_embedding_backend() -> str:
    """
    Retourne le backend embeddings configuré.

    Valeurs possibles :
    - "torch"
    - "openvino"

    Si le champ n'existe pas encore dans settings,
    on choisit par défaut "openvino" puisque c'est le but du patch.
    """
    return str(getattr(settings, "embedding_backend", "openvino")).lower()


def get_torch_device() -> str:
    """
    Retourne le device à utiliser si on reste en backend torch.

    Valeur typique :
    - "cpu"
    """
    return str(getattr(settings, "embedding_device", "cpu"))


def get_openvino_device() -> str:
    """
    Retourne le device OpenVINO ciblé.

    OpenVINO attend classiquement :
    - "CPU"
    - "GPU"
    - "NPU"

    On met "GPU" par défaut pour viser ton Intel Arc.
    """
    return str(getattr(settings, "embedding_openvino_device", "GPU")).upper()


def get_embedding_model_name() -> str:
    """
    Retourne le nom logique du modèle d'embeddings.

    Exemple :
    - intfloat/multilingual-e5-small
    """
    return str(getattr(settings, "embedding_model_name", "intfloat/multilingual-e5-small"))


def get_embedding_batch_size() -> int:
    """
    Retourne la taille de batch embeddings.

    Valeur petite et prudente par défaut pour limiter la pression mémoire.
    """
    return int(getattr(settings, "embedding_batch_size", 4))


def get_torch_num_threads() -> int:
    """
    Retourne le nombre de threads CPU PyTorch.
    """
    return int(getattr(settings, "torch_num_threads", 8))


def get_openvino_export_enabled() -> bool:
    """
    Indique si l'on autorise l'export automatique vers OpenVINO
    au premier lancement.
    """
    return bool(getattr(settings, "embedding_openvino_export", True))


def get_openvino_model_dir() -> Path:
    """
    Retourne le dossier local où l'on veut stocker le modèle OpenVINO exporté.

    Si le champ n'existe pas dans settings,
    on construit un chemin par défaut sous app/data/models/embeddings.
    """
    configured = getattr(settings, "embedding_ov_model_dir", None)
    if configured is not None:
        return Path(configured)

    return settings.data_dir / "models" / "embeddings" / "multilingual-e5-small-openvino"


def get_openvino_cache_dir() -> Path:
    """
    Retourne le dossier de cache OpenVINO.

    Le cache accélère les chargements/compilations suivants.
    """
    configured = getattr(settings, "ov_cache_dir", None)
    if configured is not None:
        return Path(configured)

    return settings.data_dir / "ov_cache"


def ensure_embedding_directories() -> None:
    """
    Crée les dossiers liés au backend embeddings si nécessaire.
    """
    get_openvino_model_dir().mkdir(parents=True, exist_ok=True)
    get_openvino_cache_dir().mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# CHARGEMENT DU MODÈLE
# ------------------------------------------------------------------


def _prepare_openvino_model_source() -> tuple[str, bool]:
    """
    Détermine la source de chargement pour OpenVINO.

    Retour :
    - model_source : soit le dossier local OpenVINO déjà exporté,
                     soit le nom Hugging Face du modèle d'origine
    - needs_export : booléen indiquant s'il faut exporter le modèle
                     vers OpenVINO au premier chargement

    Logique :
    1. si on détecte déjà un modèle OpenVINO local (présence de .xml),
       on recharge directement depuis ce dossier ;
    2. sinon, on repart du modèle Hugging Face et on autorise l'export.

    Pourquoi ?
    - éviter de réexporter à chaque lancement ;
    - accélérer les démarrages suivants ;
    - garder un comportement robuste.
    """
    ov_dir = get_openvino_model_dir()

    # Un modèle OpenVINO exporté contient typiquement des .xml / .bin.
    has_ov_xml = any(ov_dir.glob("*.xml")) or any((ov_dir / "openvino").glob("*.xml"))

    if has_ov_xml:
        return str(ov_dir), False

    return get_embedding_model_name(), get_openvino_export_enabled()


def create_embedding_model() -> SentenceTransformer:
    """
    Charge le modèle d'embeddings avec le backend configuré.

    Modes supportés :
    - torch
    - openvino

    Pourquoi centraliser cette logique ?
    - éviter de la dupliquer dans indexer_v2.py et retriever_test.py ;
    - garantir que l'indexation et les requêtes utilisent exactement
      le même backend ;
    - faciliter la bascule CPU -> GPU Arc sans réécrire 10 fichiers.
    """
    ensure_embedding_directories()

    backend = get_embedding_backend()

    # Réduit le bruit des logs tokenizer.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if backend == "torch":
        model_name = get_embedding_model_name()
        device = get_torch_device()

        print(
            f"[INFO] Chargement embeddings backend=torch | "
            f"model={model_name} | device={device}"
        )

        # Limite le nombre de threads CPU PyTorch.
        torch.set_num_threads(get_torch_num_threads())

        model = SentenceTransformer(
            model_name,
            device=device,
        )

        # Petit log pratique si disponible.
        try:
            print(f"[INFO] Backend embeddings actif : {model.get_backend()}")
        except Exception:
            pass

        return model

    if backend == "openvino":
        model_source, needs_export = _prepare_openvino_model_source()
        target_device = get_openvino_device()
        cache_dir = get_openvino_cache_dir()

        print(
            "[INFO] Chargement embeddings backend=openvino | "
            f"source={model_source} | target_device={target_device} | export={needs_export}"
        )

        # La doc Sentence Transformers prévoit l'usage :
        # SentenceTransformer(..., backend="openvino", model_kwargs={...})
        #
        # - export=True si le modèle n'est pas encore converti
        # - device="GPU" pour cibler Intel Arc
        # - ov_config["CACHE_DIR"] pour accélérer les chargements suivants
        model = SentenceTransformer(
            model_source,
            backend="openvino",
            model_kwargs={
                "device": target_device,
                "export": needs_export,
                "ov_config": {
                    "CACHE_DIR": str(cache_dir),
                },
            },
        )

        # Si l'on vient de partir du modèle HF + export OpenVINO,
        # on persiste localement le résultat pour éviter une nouvelle conversion
        # au prochain lancement.
        if needs_export:
            local_dir = get_openvino_model_dir()
            print(f"[INFO] Sauvegarde du modèle OpenVINO exporté dans : {local_dir}")
            model.save_pretrained(str(local_dir))

        # Log pratique pour confirmer le backend.
        try:
            print(f"[INFO] Backend embeddings actif : {model.get_backend()}")
        except Exception:
            pass

        return model

    raise ValueError(
        f"embedding_backend invalide : {backend!r}. "
        "Valeurs attendues : 'torch' ou 'openvino'."
    )


# ------------------------------------------------------------------
# PRÉPARATION DES TEXTES / REQUÊTES
# ------------------------------------------------------------------


def prepare_texts_for_embedding(texts: list[str]) -> list[str]:
    """
    Prépare les documents avant encodage.

    Cas particulier :
    les modèles de la famille E5 attendent généralement :
    - 'passage: ...' pour les documents indexés
    """
    model_name = get_embedding_model_name().lower()

    if "e5" in model_name:
        return [f"passage: {text}" for text in texts]

    return texts


def prepare_query_for_embedding(query: str) -> str:
    """
    Prépare la question utilisateur avant encodage.

    Pour la famille E5, on utilise :
    - 'query: ...' pour les requêtes
    """
    model_name = get_embedding_model_name().lower()

    if "e5" in model_name:
        return f"query: {query}"

    return query


# ------------------------------------------------------------------
# ENCODAGE
# ------------------------------------------------------------------


def embed_texts(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """
    Encode une liste de documents en embeddings.

    Étapes :
    1. préparation des textes (ex: préfixe passage:)
    2. encodage
    3. normalisation
    4. conversion NumPy -> liste Python

    Pourquoi retourner une liste ?
    Parce que Chroma accepte très bien ce format pour les vecteurs.
    """
    prepared_texts = prepare_texts_for_embedding(texts)

    embeddings = model.encode(
        prepared_texts,
        batch_size=get_embedding_batch_size(),
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return embeddings.tolist()


def embed_query(model: SentenceTransformer, query: str) -> list[float]:
    """
    Encode une question utilisateur en embedding.
    """
    prepared_query = prepare_query_for_embedding(query)

    embedding = model.encode(
        prepared_query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return embedding.tolist()