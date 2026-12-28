# Code Architecture & Anomaly Analysis System

## Overview
An end-to-end AI system that analyzes software codebases, detects architectural anomalies using unsupervised ML, and generates refactoring recommendations using RAG and agent workflows via FastMCP.

## Project Architecture
1. **Feature Engineering Module**: Extracting code metrics (Cyclomatic Complexity, LOC, Comment Ratio) using `radon` and processing with `pandas`.
2. **ML Anomaly Detection Module**: Unsupervised analysis using Isolation Forest, PCA, and K-Means.
3. **RAG Pipeline**: Code chunking, embedding generation (`sentence-transformers`), and vector storage (`chromadb`).
4. **FastMCP Integration**: Exposing ML outputs and vector search tools to Claude agent workflows.
5. **Dashboard**: Interactive Streamlit UI for visualization and recommendations.

## Tech Stack
- **Python**: 3.10+
- **Metrics & Data**: Radon, Pandas, NumPy
- **Machine Learning**: Scikit-learn (Isolation Forest, PCA, KMeans)
- **Embeddings & Vector Store**: Sentence-Transformers, ChromaDB
- **Agent Integration**: FastMCP, Anthropic SDK
- **Frontend**: Streamlit

## Common Commands
- **Install dependencies**: `pip install -r requirements.txt`
- **Run Whole Pipeline (steps 1-3)**: `python src/pipeline.py --path <repo_path>` (Windows: drag a folder onto `analyze.bat`)
- **Run Feature Extraction**: `python src/extract_metrics.py --path <repo_path>`
- **Train & Run ML Model**: `python src/detect_anomalies.py`
- **Build Vector Store**: `python src/build_rag.py --source <repo_path>`
- **Start FastMCP Server**: `python src/mcp_server.py`
- **Run Streamlit Dashboard**: `streamlit run app.py`
- **Run Tests**: `pytest`

## Development Workflow & Progress Tracking
- **Progress Tracking (`PROGRESS.md`)**:
  - Always consult `PROGRESS.md` at the start of a task to understand current state.
  - Update `PROGRESS.md` after completing significant milestones, refactoring, or new features.
  - Keep a chronological record of changes, completed features, active work-in-progress, and pending decisions.
  - This is the file to update *during* a session.
- **Session Summary (`SESSION.md`)**:
  - Plain-language recap of a session, written so someone who doesn't know code can understand it (simple words, analogies, no jargon).
  - Write it **only when the user explicitly asks**, at the end of a session. Never update it on your own initiative.
  - Add a new dated section per session; keep earlier sessions' sections.
- **Task Management**:
  - Maintain upcoming tasks and pending items in `PROGRESS.md` (or `TODO.md`).

## Code Style & Guidelines
- Follow PEP 8 standards.
- Use explicit type hinting for all function parameters and return values.
- Keep ML feature extraction, RAG retrieval, and FastMCP tools decoupled in separate modules inside `src/`.
- Handle vector store index loading errors gracefully.
- Ensure FastMCP tool descriptions are clear and structured for accurate agent function calling.