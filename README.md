# 🕸️ Agent Autonome GraphRAG

![GraphRAG Demo](https://img.shields.io/badge/Status-Actif-brightgreen)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-cyan)
![Gemini](https://img.shields.io/badge/IA-Google_Gemini-orange)

Une application locale complète de **RAG (Retrieval-Augmented Generation)** propulsée par l'architecture des **Knowledge Graphs (Graphes de Connaissances)**. Conçue pour résoudre les problèmes critiques liés à la perte du contexte global ("lost in the middle") que rencontrent les architectures de Vector RAG traditionnelles.

Plutôt que de simplement découper des textes et faire correspondre des embeddings textuels, cette application agit comme un véritable analyste de données : elle lit des documents complexes, extrait des entités et des relations de sa propre initiative, et cartographie un graphe interactif. Il interroge ensuite ce graphe en parallèle d'une recherche vectorielle pour offrir une réponse globale, structurée et exhaustive.

## 🚀 Fonctionnalités Clés

- **Génération Automatique de Graphes :** Importez un PDF, le système extrait automatiquement le réseau d'entités avec le LLM Google Gemini Flash.
- **Interface Interactive Web :** Frontend en Vanilla JS proposant une vue en temps réel du réseau relationnel via NetworkX et PyVis.
- **Mode Comparateur (RAG Classique vs GraphRAG) :** Une fonctionnalité d'écran scindé démontrant de manière implacable pourquoi l'approche GraphRAG surpasse la recherche vectorielle classique.
- **Gestion de la Mémoire :** Basculez entre vos différents documents importés sans jamais perdre votre historique de conversation en cours.
- **0 Base de Données Externe (Autonome) :** Utilise un système vectoriel natif codé en pure magie `numpy`, qui stocke les données discrètement sur votre disque dur local.

## 🛠️ Architecture & Stack Technique

**Backend**
- **Framework :** FastAPI (Python)
- **Ingénierie des Graphes :** NetworkX, PyVis
- **IA / LLM :** Google GenAI SDK (`gemini-flash-latest` & `gemini-embedding-001`)
- **Stockage Vectoriel :** Index `numpy` de similarité cosinus développé sur-mesure.
- **Concurrence & Performance :** Event loop (`asyncio`) intégralement asynchrone empêchant tout freeze du backend causés par l'API Gemini.

**Frontend**
- Vanilla JavaScript & CSS3 (Aucun framework lourd type React/Angular nécessaire).
- Gestion d'état (State Management) avancée pour le cache asynchrone.
- Injection dynamique d'iframe pour PyVis.

## 💻 Installation & Démarrage

1. **Cloner le répertoire**
```bash
git clone https://github.com/votre_nom/graphrag-agent.git
cd graphrag-agent
```

2. **Créer l'environnement virtuel**
```bash
python -m venv env
# L'activer sous Windows :
env\Scripts\activate
# L'activer sous Mac/Linux :
source env/bin/activate
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

4. **Variables d'environnement**
Renommez un fichier `.env.example` en `.env` (ou créez-le) et ajoutez-y votre clé d'API Google Gemini :
```env
GEMINI_API_KEY=votre_cle_api_gemini_ici
```

5. **Démarrez le Moteur**
```bash
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

6. **Lancer l'Application**
Ouvrez votre navigateur et rendez-vous sur `http://localhost:8000`.

## 🤝 Contribution
N'hésitez pas à ouvrir des *Issues* ou à proposer des *Pull Requests*. Ce projet a été construit comme un Proof of Concept pour démontrer la puissance des approches Graphes par rapport au RAG. Bien qu'il utilise actuellement l'API locale Gemini, l'architecture a été pensée pour être facilement migrée sur des LLM purement locaux comme Ollama.

---
*Si vous êtes un CTO, recruteur ou Lead Dev à la recherche d'un profil capable de dépasser les tutoriels basiques LangChain pour architecturer de véritables agents IA 100% sur-mesure, mes DM LinkedIn sont grands ouverts.*
