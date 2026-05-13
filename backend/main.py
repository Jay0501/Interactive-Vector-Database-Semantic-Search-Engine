import contextlib
from typing import List, Optional
from fastapi import FastAPI, Request, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from distance import get_dist_fn
from databases import VectorDB, DocumentDB
from ollama_client import OllamaClient

DIMS = 16
db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()

def load_demo():
    dist = get_dist_fn("cosine")
    # Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
    demos = [
        ("Linked List: nodes connected by pointers", "cs", [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]),
        ("Binary Search Tree: O(log n) search and insert", "cs", [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]),
        ("Dynamic Programming: memoization overlapping subproblems", "cs", [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]),
        ("Graph BFS and DFS: breadth and depth first traversal", "cs", [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]),
        ("Hash Table: O(1) lookup with collision chaining", "cs", [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]),
        ("Calculus: derivatives integrals and limits", "math", [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]),
        ("Linear Algebra: matrices eigenvalues eigenvectors", "math", [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]),
        ("Probability: distributions random variables Bayes theorem", "math", [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]),
        ("Number Theory: primes modular arithmetic RSA cryptography", "math", [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]),
        ("Combinatorics: permutations combinations generating functions", "math", [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]),
        ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]),
        ("Sushi: vinegared rice raw fish and nori rolls", "food", [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]),
        ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food", [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]),
        ("Tacos: corn tortillas with carnitas salsa and cilantro", "food", [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]),
        ("Croissant: laminated pastry with buttery flaky layers", "food", [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]),
        ("Basketball: fast-paced shooting dribbling slam dunks", "sports", [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]),
        ("Football: tackles touchdowns field goals and strategy", "sports", [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]),
        ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]),
        ("Chess: openings endgames tactics strategic board game", "sports", [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]),
        ("Swimming: butterfly freestyle backstroke Olympic competition", "sports", [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]),
        ("Machine Learning: neural networks gradient descent backpropagation", "cs", [0.92,0.86,0.78,0.70,0.15,0.20,0.18,0.12,0.05,0.08,0.06,0.09,0.08,0.07,0.09,0.06]),
        ("Sorting Algorithms: quicksort mergesort bubble sort efficiency", "cs", [0.85,0.88,0.80,0.74,0.12,0.10,0.09,0.15,0.07,0.06,0.08,0.05,0.09,0.08,0.07,0.10]),
        ("Topology: spaces continuity compact manifolds", "math", [0.18,0.15,0.12,0.20,0.88,0.82,0.90,0.76,0.08,0.07,0.09,0.06,0.06,0.10,0.08,0.07]),
        ("Statistics: standard deviation variance hypothesis testing", "math", [0.20,0.14,0.18,0.16,0.85,0.88,0.78,0.82,0.09,0.08,0.06,0.07,0.07,0.08,0.10,0.06]),
        ("Burgers: beef patty cheddar cheese brioche bun", "food", [0.08,0.07,0.09,0.06,0.06,0.08,0.07,0.09,0.88,0.84,0.80,0.78,0.07,0.09,0.06,0.08]),
        ("Pasta: spaghetti carbonara with pancetta and pecorino", "food", [0.07,0.09,0.06,0.08,0.08,0.07,0.09,0.06,0.86,0.91,0.82,0.75,0.08,0.06,0.09,0.07]),
        ("Volleyball: spikes blocks sets and beach tournaments", "sports", [0.06,0.08,0.07,0.09,0.07,0.09,0.08,0.06,0.08,0.07,0.06,0.09,0.82,0.86,0.89,0.80]),
        ("Golf: putting driving iron clubs and fairways", "sports", [0.08,0.07,0.09,0.06,0.09,0.06,0.07,0.08,0.07,0.06,0.09,0.08,0.86,0.82,0.80,0.88]),
    ]
    for m, c, e in demos:
        db.insert(m, c, e, dist)

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    load_demo()
    print("=== VectorDB Engine ===")
    print("http://localhost:8000")
    print(f"{len(db)} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    up = await ollama.is_available()
    print("Ollama:", "ONLINE" if up else "OFFLINE")
    if up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def chunk_text(text: str, chunk_words: int = 250, overlap_words: int = 30) -> List[str]:
    words = text.split()
    if not words: return []
    if len(words) <= chunk_words: return [text]
    
    chunks = []
    step = chunk_words - overlap_words
    for i in range(0, len(words), step):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words): break
    return chunks

@app.get("/search")
async def search(v: str, k: int = 5, metric: str = "cosine", algo: str = "hnsw"):
    try:
        q = [float(x) for x in v.split(",")]
    except ValueError:
        return {"error": "invalid vector"}
    if len(q) != DIMS:
        return {"error": f"need {DIMS}D vector"}
        
    out = db.search(q, k, metric, algo)
    return {
        "results": [
            {
                "id": h.id,
                "metadata": h.meta,
                "category": h.cat,
                "distance": h.dist,
                "embedding": h.emb
            } for h in out.hits
        ],
        "latencyUs": out.us,
        "algo": out.algo,
        "metric": out.metric
    }

class InsertRequest(BaseModel):
    metadata: str
    category: str
    embedding: List[float]

@app.post("/insert")
async def insert(req: InsertRequest):
    if len(req.embedding) != DIMS:
        return {"error": "invalid body"}
    vid = db.insert(req.metadata, req.category, req.embedding, get_dist_fn("cosine"))
    return {"id": vid}

@app.delete("/delete/{vid}")
async def delete_item(vid: int):
    ok = db.remove(vid)
    return {"ok": ok}

@app.get("/items")
async def get_items():
    items = db.all()
    return [
        {
            "id": v.id,
            "metadata": v.metadata,
            "category": v.category,
            "embedding": v.emb
        } for v in items
    ]

@app.get("/benchmark")
async def benchmark(v: str, k: int = 5, metric: str = "cosine"):
    try:
        q = [float(x) for x in v.split(",")]
    except ValueError:
        return {"error": "invalid vector"}
    if len(q) != DIMS:
        return {"error": f"need {DIMS}D vector"}
        
    res = db.benchmark(q, k, metric)
    return res

@app.get("/hnsw-info")
async def hnsw_info():
    return db.hnsw_info()

class DocInsertRequest(BaseModel):
    title: str
    text: str

@app.post("/doc/insert")
async def doc_insert(req: DocInsertRequest):
    if not req.title or not req.text:
        return {"error": "need title and text"}
        
    chunks = chunk_text(req.text, 250, 30)
    ids = []
    
    for i, chunk in enumerate(chunks):
        emb = await ollama.embed(chunk)
        if not emb:
            return {"error": "Ollama unavailable"}
        
        chunk_title = f"{req.title} [{i+1}/{len(chunks)}]" if len(chunks) > 1 else req.title
        ids.append(doc_db.insert(chunk_title, chunk, emb))
        
    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.get_dims()}

@app.delete("/doc/delete/{vid}")
async def doc_delete(vid: int):
    ok = doc_db.remove(vid)
    return {"ok": ok}

@app.get("/doc/list")
async def doc_list():
    docs = doc_db.all()
    res = []
    for d in docs:
        preview = d.text[:120] + ("…" if len(d.text) > 120 else "")
        res.append({
            "id": d.id,
            "title": d.title,
            "preview": preview,
            "words": len(d.text.split())
        })
    return res

class DocAskRequest(BaseModel):
    question: str
    k: int = 3

@app.post("/doc/search")
async def doc_search(req: DocAskRequest):
    if not req.question:
        return {"error": "need question"}
        
    q_emb = await ollama.embed(req.question)
    if not q_emb:
        return {"error": "Ollama unavailable"}
        
    hits = doc_db.search(q_emb, req.k)
    return {
        "contexts": [
            {
                "id": hit.id,
                "title": hit.title,
                "distance": dist
            } for dist, hit in hits
        ]
    }

@app.post("/doc/ask")
async def doc_ask(req: DocAskRequest):
    if not req.question:
        return {"error": "need question"}
        
    q_emb = await ollama.embed(req.question)
    if not q_emb:
        return {"error": "Ollama unavailable"}
        
    hits = doc_db.search(q_emb, req.k)
    
    ctx_text = ""
    for i, (dist, hit) in enumerate(hits):
        ctx_text += f"[{i+1}] {hit.title}:\n{hit.text}\n\n"
        
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
        "Just answer the question naturally.\n\n"
        f"Context:\n{ctx_text}"
        f"Question: {req.question}\n\n"
        "Answer:"
    )
    
    answer = await ollama.generate(prompt)
    
    return {
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [
            {
                "id": hit.id,
                "title": hit.title,
                "text": hit.text,
                "distance": dist
            } for dist, hit in hits
        ],
        "docCount": len(doc_db)
    }

@app.get("/status")
async def status():
    up = await ollama.is_available()
    return {
        "ollamaAvailable": up,
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": len(doc_db),
        "docDims": doc_db.get_dims(),
        "demoDims": DIMS,
        "demoCount": len(db)
    }

@app.get("/stats")
async def stats():
    return {
        "count": len(db),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"]
    }
