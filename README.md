# MonPremierLLMV2

LLM + RAG local orienté **cours, TP et documents CNAM**, avec :

- **indexation locale** de documents et de code ;
- **embeddings OpenVINO sur GPU Intel Arc** ;
- **recherche vectorielle** via ChromaDB ;
- **QA locale** avec un LLM OpenVINO ;
- **traitements déterministes** pour certaines questions structurées.

## Objectif du projet

Cette V2 remplace une première version jugée trop lente et pas assez pertinente.

Le but est de construire un assistant local capable de :

- interroger des contenus de formation hétérogènes ;
- répondre en français de façon synthétique ;
- citer les sources utilisées ;
- distinguer correctement les documents, le code, les pages HTML pédagogiques et les pages web sauvegardées ;
- rester exploitable sur une machine personnelle équipée d'un **Intel Arc GPU**.

## État actuel de la base

La base actuelle est considérée comme **figée et stable** sur les points suivants :

- indexation **docs / code** séparée dans Chroma ;
- classification HTML améliorée :
  - `html_code` : vrai code HTML pédagogique ;
  - `html_article` : page web sauvegardée / SingleFile ;
  - `html_doc` : sujet / consigne / document HTML généré ;
- extraction DOCX structurée avec détection de titres ;
- chunking adapté aux documents et au code ;
- exclusion des fichiers parasites (`~$`, `.metadata`, `.log`, lockfiles, artefacts de build, etc.) ;
- embeddings via **OpenVINO** sur **GPU Arc** ;
- retrieval de debug via `retriever_test.py` ;
- QA locale via `qa_test.py` ;
- gestion déterministe de certaines questions structurées, par exemple la liste des UE dans le dossier VAE.

## Arborescence utile

```text
backend/
  app/
    config.py
    data/
      chroma_docs/
      chroma_code/
      logs/
      feedback/
      models/
        embeddings/
          multilingual-e5-small-openvino/
        llm/
          qwen2.5-7b-instruct-int4-ov/
      ov_cache/
    services/
      classifier.py
      extractor.py
      chunker.py
      path_utils.py
      embedding_backend.py
      indexer_v2.py
      retriever_test.py
      qa_test.py
frontend/

```

## Corpus indexé

### Racines documentaires

- `C:\Users\ganda\Documents\CNAM`
- `C:\Users\ganda\Documents\formation`

### Exclusions importantes

- `C:\Users\ganda\Documents\CNAM\documents demandés`
- dossiers de build/cache/IDE : `.git`, `.idea`, `.metadata`, `node_modules`, `dist`, `build`, `.gradle`, etc.
- fichiers parasites : `~$...`, `.log`, `.tmp.driveupload`, lockfiles inutiles, fichiers minifiés peu utiles au RAG

## Stack technique

### Embeddings

- Modèle logique : `intfloat/multilingual-e5-small`
- Backend : **OpenVINO**
- Device : **GPU**
- Dossier local : `backend/app/data/models/embeddings/multilingual-e5-small-openvino`

### LLM local

- Modèle : `OpenVINO/Qwen2.5-7B-Instruct-int4-ov`
- Dossier local : `backend/app/data/models/llm/qwen2.5-7b-instruct-int4-ov`
- Runtime : **OpenVINO GenAI**
- Device : **GPU**

### Base vectorielle

- **ChromaDB**
- Collections :
  - `llmv2_docs`
  - `llmv2_code`

## Installation

### 1\. Créer et activer l'environnement virtuel

Sous Git Bash :

Bash

python \-m venv .venv  
source .venv/Scripts/activate  
python \-m pip install \--upgrade pip

### 2\. Installer les dépendances principales

Bash

pip install sentence-transformers chromadb pydantic pydantic-settings beautifulsoup4 lxml pypdf python-docx  
pip install \-U "sentence-transformers\[openvino\]"  
pip install \-U openvino-genai

### 3\. Vérifier les devices OpenVINO

Bash

python \-c "import openvino as ov; print(ov.Core().available_devices)"

Résultat attendu sur la machine cible :

Plain text

\['CPU', 'GPU', 'NPU'\]

## Téléchargement des modèles

### Embeddings OpenVINO

Le modèle d'embeddings peut être exporté automatiquement au premier lancement via `embedding_backend.py`.

### LLM local

Téléchargement recommandé :

Bash

python \-c "import huggingface_hub as hf; hf.snapshot_download(repo_id='OpenVINO/Qwen2.5-7B-Instruct-int4-ov', local_dir=r'C:\\Users\\ganda\\Documents\\MonPremierLLMV2\\backend\\app\\data\\models\\llm\\qwen2.5-7b-instruct-int4-ov')"

## Commandes principales

### Indexation de test

Bash

python \-m app.services.indexer_v2 \--reset \--max-files 100

### Indexation ciblée

Bash

python \-m app.services.indexer_v2 \--reset \--path-contains Wireshark \--max-files 10  
python \-m app.services.indexer_v2 \--reset \--path-contains html-css \--max-files 20

### Test de retrieval

Bash

python \-m app.services.retriever_test \--query "qu'est-ce qu'une pile en Java ?" \--mode code \--top-k 5  
python \-m app.services.retriever_test \--query "explique les patterns fondamentaux" \--mode docs \--top-k 5  
python \-m app.services.retriever_test \--query "que contient le sujet tp1 ?" \--mode all \--top-k 5 \--fetch-k 20 \--filter-filename "sujet_tp1"

### Test QA sans LLM

Bash

python \-m app.services.qa_test \--query "qu'est-ce qu'une pile en Java ?" \--mode code \--top-k 5 \--force-extractive

### Test QA avec LLM

Bash

python \-m app.services.qa_test \--query "qu'est-ce qu'une pile en Java ?" \--mode code \--top-k 5  
python \-m app.services.qa_test \--query "que contient le sujet tp1 ?" \--mode docs \--top-k 4 \--filter-filename "sujet_tp1"  
python \-m app.services.qa_test \--query "quelles UE sont mentionnées dans le dossier VAE ?" \--mode docs \--top-k 5 \--fetch-k 20 \--filter-course vae \--filter-source "Dossier VAE Livret 2"

## Exemples de capacités validées

### Technique / code

- définition d'une pile en Java ;
- remontée des interfaces et implémentations `PileI`, `Pile3`, `Pile.java` ;
- réponses synthétiques avec sources.

### Cours / documents pédagogiques

- explication des patterns fondamentaux ;
- extraction de contenu d'un sujet TP HTML généré ;
- distinction entre code HTML et document HTML.

### Documents structurés

- extraction déterministe de la liste des UE dans le `Dossier VAE Livret 2.docx`.

## Points forts de la V2

- passage d'une indexation CPU lente à une indexation **OpenVINO GPU Arc** beaucoup plus rapide ;
- meilleure qualité de classification HTML ;
- base plus propre grâce à l'exclusion des artefacts inutiles ;
- architecture plus modulaire ;
- support des questions mixtes docs + code ;
- capacité à combiner retrieval sémantique et extraction déterministe.

## Limites connues

- le warning tokenizer OpenVINO / regex apparaît encore au chargement des embeddings ;
- certaines questions très structurées nécessitent encore des traitements dédiés ;
- l'API finale et l'IHM React V2 restent à finaliser ;
- le reranking n'est pas encore en place.

## Prochaines étapes

1.  figer cette base dans Git ;
2.  créer `api_v2.py` ;
3.  exposer :
    - réponse synthétique,
    - sources,
    - mode QA,
    - éventuellement mode déterministe ;

4.  reconstruire l'IHM React V2 ;
5.  ajouter un reranker si nécessaire ;
6.  enrichir les extracteurs déterministes (questions, méthodes, sections, etc.).

## Commandes Git utiles

### Initialiser le dépôt local

Bash

git init  
git branch \-M main  
git add .  
git commit \-m "Initial freeze of LLM V2 stable base"

### Ajouter un `.gitignore` minimal conseillé

À la racine du projet, prévoir au minimum :

gitignore

.venv/  
\_\_pycache\_\_/  
.pytest_cache/  
.mypy_cache/  
.ruff_cache/  
backend/app/data/chroma_docs/  
backend/app/data/chroma_code/  
backend/app/data/logs/  
backend/app/data/feedback/  
backend/app/data/ov_cache/  
node_modules/  
dist/  
build/  
.gradle/  
.idea/  
.metadata/

### Ajouter les modèles selon ta stratégie

Deux approches possibles :

- **ne pas versionner les modèles** (recommandé) ;
- versionner seulement le code et retélécharger les modèles sur chaque machine.

Dans la plupart des cas, il vaut mieux **ignorer** aussi :

gitignore

backend/app/data/models/

### Pousser vers GitHub avec l'interface web

1.  Créer un nouveau dépôt vide sur GitHub
2.  Copier l'URL du dépôt
3.  Puis lancer :

Bash

git remote add origin https://github.com/TON-USER/TON-REPO.git  
git push \-u origin main

### Pousser vers GitHub avec GitHub CLI (`gh`)

Si `gh` est installé et que tu es déjà connecté :

Bash

gh repo create MonPremierLLMV2 \--private \--source\=. \--remote\=origin \--push

### Vérifications utiles

Bash

git status  
git remote \-v  
git log \--oneline \--decorate \-n 5

## Auteur

Projet personnel de RAG / LLM local orienté formation CNAM, VAE, TP, documents pédagogiques et code source.
