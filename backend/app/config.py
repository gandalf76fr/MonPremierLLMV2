from __future__ import annotations

# Path permet de manipuler les chemins Windows/Linux proprement
# sans concaténer des chaînes à la main.
from pathlib import Path

# Types utilisés uniquement pour rendre la configuration plus lisible.
from typing import List, Set

# Field permet de définir des valeurs par défaut dynamiques
# (par exemple via default_factory).
from pydantic import Field

# BaseSettings permet de centraliser la configuration du projet
# et, si besoin plus tard, de la surcharger via variables d'environnement.
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Configuration centrale du backend.

    Pourquoi centraliser toute la config ici ?
    - éviter d'avoir des constantes dispersées partout ;
    - simplifier les futurs changements ;
    - rendre le comportement du pipeline lisible.

    Cette classe contient :
    - les chemins du projet ;
    - les dossiers sources à indexer ;
    - les exclusions ;
    - les paramètres de chunking ;
    - les paramètres d'indexation ;
    - les paramètres des modèles.
    """

    # ------------------------------------------------------------------
    # CONFIG Pydantic Settings
    # ------------------------------------------------------------------

    # Ce bloc dit à Pydantic comment lire la configuration.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # 1) CHEMINS INTERNES DU PROJET
    # ------------------------------------------------------------------

    # backend_dir = .../MonPremierLLMV2/backend
    backend_dir: Path = Path(__file__).resolve().parents[1]

    # app_dir = .../backend/app
    app_dir: Path = Path(__file__).resolve().parent

    # data_dir = dossier interne où l'on stockera :
    # - les bases Chroma
    # - les logs
    # - les feedbacks
    # - les futurs modèles locaux si besoin
    data_dir: Path = app_dir / "data"

    # Bases vectorielles séparées docs / code
    chroma_docs_dir: Path = data_dir / "chroma_docs"
    chroma_code_dir: Path = data_dir / "chroma_code"

    # Logs et feedbacks
    logs_dir: Path = data_dir / "logs"
    feedback_dir: Path = data_dir / "feedback"

    # ------------------------------------------------------------------
    # 2) DOSSIERS SOURCES À INDEXER
    # ------------------------------------------------------------------

    # Les deux racines documentaires principales de ton projet.
    source_roots: List[Path] = Field(
        default_factory=lambda: [
            Path(r"C:\Users\ganda\Documents\CNAM"),
            Path(r"C:\Users\ganda\Documents\formation"),
        ]
    )

    # Dossiers explicitement exclus du scan.
    # Ici on exclut ton dossier administratif/personnel demandé.
    excluded_paths: List[Path] = Field(
        default_factory=lambda: [
            Path(r"C:\Users\ganda\Documents\CNAM\documents demandés"),
        ]
    )

    # ------------------------------------------------------------------
    # 3) EXCLUSION DES DOSSIERS
    # ------------------------------------------------------------------

    # Noms de dossiers qu'on ne veut jamais indexer.
    # On y met :
    # - caches Python
    # - métadonnées IDE
    # - builds React/Node
    # - builds Android/Gradle
    # - dossiers de sortie/compilation
    excluded_dir_names: Set[str] = Field(
        default_factory=lambda: {
            ".git",
            ".idea",
            ".vs",
            ".vscode",
            ".metadata",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".cache",
            "node_modules",
            "dist",
            "build",
            ".next",
            ".nuxt",
            ".parcel-cache",
            ".turbo",
            "coverage",
            ".gradle",
            ".cxx",
            ".externalNativeBuild",
            "captures",
            "out",
            "target",
            "bin",
            "obj",
            ".tmp.driveupload",
        }
    )

    # Certains dossiers générés sont plus faciles à repérer
    # via un fragment de chemin complet que via leur seul nom.
    excluded_dir_path_fragments: Set[str] = Field(
        default_factory=lambda: {
            r"\app\build",
            r"/app/build",
            r"\android\app\build",
            r"/android/app/build",
        }
    )

    # ------------------------------------------------------------------
    # 4) EXCLUSION DES FICHIERS
    # ------------------------------------------------------------------

    # Fichiers parasites Windows/macOS/autre...
    excluded_file_names: Set[str] = Field(
    default_factory=lambda: {
        "thumbs.db",
        "desktop.ini",
        ".ds_store",
        ".project",
        ".classpath",
        ".settings",
        ".gitignore",
        "gradlew",
        "gradlew.bat",
        "mvnw",
        "mvnw.cmd",
    }
)

    # Extensions qu'on ne veut pas indexer.
    # Ici on enlève :
    # - médias
    # - archives
    # - binaires
    # - polices
    # - fichiers temporaires / DB / logs
    excluded_file_extensions: Set[str] = Field(
        default_factory=lambda: {
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".bmp",
            ".webp",
            ".ico",
            ".mp3",
            ".wav",
            ".ogg",
            ".mp4",
            ".avi",
            ".mov",
            ".zip",
            ".rar",
            ".7z",
            ".tar",
            ".gz",
            ".jar",
            ".class",
            ".dll",
            ".exe",
            ".msi",
            ".so",
            ".o",
            ".obj",
            ".a",
            ".lib",
            ".ttf",
            ".otf",
            ".woff",
            ".woff2",
            ".pdf~",
            ".tmp",
            ".log",
            ".lock",
            ".iml",
            ".db",
            ".sqlite",
            ".sqlite3",
            ".apk",
            ".aab",
        }
    )

    # Extensions autorisées.
    # Si un fichier a une extension non listée ici,
    # on préfère l'ignorer.
    included_extensions: Set[str] = Field(
        default_factory=lambda: {
            ".pdf",
            ".docx",
            ".txt",
            ".md",
            ".html",
            ".htm",
            ".xml",
            ".css",
            ".js",
            ".jsx",
            ".ts",
            ".tsx",
            ".java",
            ".kt",
            ".kts",
            ".py",
            ".json",
            ".yaml",
            ".yml",
            ".properties",
            ".gradle",
            ".sql",
            ".sh",
            ".bat",
        }
    )

    # Fichiers particulièrement utiles pour comprendre un projet.
    # Ici on garde les configs réellement utiles,
    # mais on ne garde PAS les lockfiles lourds/peu utiles.
    important_filenames_to_keep: Set[str] = Field(
        default_factory=lambda: {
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
            "androidmanifest.xml",
            "requirements.txt",
            ".env.example",
        }
    )

    # ------------------------------------------------------------------
    # 5) RÈGLES SPÉCIFIQUES AU HTML
    # ------------------------------------------------------------------

    # Mots-clés de chemin indiquant qu'un HTML doit être traité
    # comme du code pédagogique à conserver avec ses balises.
    html_code_path_keywords: Set[str] = Field(
        default_factory=lambda: {
            "html-css",
            "html_css",
            "cours html",
            "formation/html",
            "formation\\html",
            "css",
        }
    )

    # Signatures fréquentes des HTML SingleFile / pages web sauvegardées
    # qu'il faut nettoyer pour n'en garder que le texte utile.
    html_article_signatures: Set[str] = Field(
        default_factory=lambda: {
            "page saved with singlefile",
            "singlefile",
            "saved from url=",
            "og:url",
            "canonical",
            "data:image/",
            "data:font/",
        }
    )

    # ------------------------------------------------------------------
    # 6) CHUNKING
    # ------------------------------------------------------------------

    # Taille des chunks pour les documents textuels.
    # On l'a augmentée par rapport à une version trop courte,
    # pour mieux gérer les gros documents structurés comme le livret VAE.
    doc_chunk_size: int = 1600
    doc_chunk_overlap: int = 180

    # Taille des chunks pour le code.
    # Le code a besoin d'un contexte local cohérent,
    # mais on évite de faire des chunks trop gros.
    code_chunk_size: int = 1200
    code_chunk_overlap: int = 120

    # Seuil qui nous indique qu'on a affaire à un gros document,
    # potentiellement très structuré.
    large_doc_char_threshold: int = 120_000

    # Longueur minimale d'un texte pour mériter l'indexation.
    min_meaningful_text_length: int = 40

    # Limites distinctes docs / code.
    # C'est important :
    # - un gros DOCX de 80 pages peut être légitime ;
    # - un fichier de code généré avec 800 chunks, non.
    max_chunks_per_file_docs: int = 1200
    max_chunks_per_file_code: int = 200

    # Tag éventuel pour les documents sensibles / internes
    # si on veut l'utiliser plus tard.
    mark_sensitive_docs: bool = True

    # Taille max brute d'un texte extrait avant éventuelle stratégie spéciale.
    max_text_chars_per_file: int = 300_000

    # ------------------------------------------------------------------
    # 7) RETRIEVAL / RÉPONSES
    # ------------------------------------------------------------------

    # Nombre de résultats remontés avant reranking.
    initial_top_k: int = 12

    # Nombre de résultats finaux retenus.
    final_top_k: int = 5

    # Nombre de sources à exposer dans la réponse finale.
    max_sources_in_answer: int = 5
    min_sources_in_answer: int = 3

    # ------------------------------------------------------------------
    # 8) STYLE DE RÉPONSE
    # ------------------------------------------------------------------

    answer_min_lines: int = 10
    answer_max_lines: int = 20

    # ------------------------------------------------------------------
    # 9) MODÈLES / PERFORMANCE INDEXATION
    # ------------------------------------------------------------------

    # Dossier local du futur LLM principal.
    llm_model_dir: Path = data_dir / "models" / "llm" / "qwen2.5-7b-instruct-int4-ov"

    # Pour l'instant on reste sur un modèle d'embeddings léger et multilingue
    # pour développer le pipeline sereinement.
    embedding_model_name: str = "intfloat/multilingual-e5-small"

    # Reranker prévu pour la suite côté API.
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"

    # Device utilisé par sentence-transformers actuellement.
    # Pour cette version, on garde volontairement CPU.
    # On fera un patch séparé pour OpenVINO + GPU Arc.
    embedding_device: str = "cpu"

    # Taille de batch pour les embeddings.
    embedding_batch_size: int = 4

    # Nombre de threads CPU PyTorch.
    torch_num_threads: int = 8

    # Taille indicative de flush si plus tard on batch l'insertion.
    flush_batch_size: int = 48

    def ensure_directories(self) -> None:
        """
        Crée les dossiers internes nécessaires au backend.

        Pourquoi faire ça ici ?
        Parce qu'on veut que le projet soit immédiatement prêt
        dès le premier import de settings.
        """
        for path in [
            self.data_dir,
            self.chroma_docs_dir,
            self.chroma_code_dir,
            self.logs_dir,
            self.feedback_dir,
            self.llm_model_dir.parent,
        ]:
            path.mkdir(parents=True, exist_ok=True)


# Instance globale importable partout dans le projet.
settings = Settings()

# Création automatique de l'arborescence minimale.
settings.ensure_directories()