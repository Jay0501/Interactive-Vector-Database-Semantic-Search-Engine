# VectorDB-PyReact

VectorDB-PyReact is a modern, lightweight, and interactive Vector Database built with a Python (FastAPI) backend and a React (Vite) frontend. It serves as a visual and educational platform to understand how dense vector embeddings, semantic search, and similarity distance metrics work.

## Features
- **In-Memory Storage**: Fast, transient storage for experimental vector data.
- **Multiple Indexing Algorithms**: Compare search performance across:
  - **Brute Force**: Exact nearest neighbors (O(N)).
  - **KD-Tree**: Spatial partitioning for faster low-dimensional searches.
  - **HNSW (Hierarchical Navigable Small World)**: State-of-the-art approximate nearest neighbors (ANN) for high-dimensional efficiency.
- **Distance Metrics**: Toggle between Cosine Similarity, Euclidean Distance, and Manhattan Distance.
- **2D PCA Projection**: An interactive canvas that dynamically projects 16-dimensional vectors down to 2D space for real-time visualization of semantic clusters.
- **Benchmarking Tools**: Run automated tests to compare the execution time of different indexing algorithms.

## Tech Stack
- **Backend**: Python 3, FastAPI, Uvicorn
- **Frontend**: React, Vite, Canvas API (Vanilla CSS)

## Getting Started

### 1. Start the Backend
Navigate to the `backend` directory and run the FastAPI server:
```bash
cd backend
pip install fastapi uvicorn pydantic
python -m uvicorn main:app --port 8000 --reload
```
The backend runs on `http://localhost:8000` and automatically populates the database with 28 demonstration vectors across 4 categories (CS, Math, Food, Sports).

### 2. Start the Frontend
Navigate to the `frontend` directory and start the Vite dev server:
```bash
cd frontend
npm install
npm run dev
```
Open the provided `localhost` URL in your browser to interact with the database.
# Interactive-Vector-Database-Semantic-Search-Engine
# Interactive-Vector-Database-Semantic-Search-Engine
