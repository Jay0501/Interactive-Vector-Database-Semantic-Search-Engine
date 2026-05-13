import time
from typing import List, Tuple, Dict, Any
from distance import get_dist_fn
from algorithms import BruteForce, KDTree, HNSW, VectorItem
from dataclasses import dataclass

@dataclass
class Hit:
    id: int
    meta: str
    cat: str
    emb: List[float]
    dist: float

@dataclass
class SearchOut:
    hits: List[Hit]
    us: int
    algo: str
    metric: str

class VectorDB:
    def __init__(self, dims: int):
        self.dims = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.next_id = 1

    def insert(self, meta: str, cat: str, emb: List[float], dist_fn) -> int:
        vid = self.next_id
        self.next_id += 1
        v = VectorItem(id=vid, metadata=meta, category=cat, emb=emb)
        self.store[vid] = v
        self.bf.insert(v)
        self.kdt.insert(v)
        self.hnsw.insert(v, dist_fn)
        return vid

    def remove(self, vid: int) -> bool:
        if vid not in self.store:
            return False
        del self.store[vid]
        self.bf.remove(vid)
        self.hnsw.remove(vid)
        self.kdt.rebuild(list(self.store.values()))
        return True

    def search(self, q: List[float], k: int, metric: str, algo: str) -> SearchOut:
        dist_fn = get_dist_fn(metric)
        t0 = time.perf_counter_ns()
        
        if algo == "bruteforce":
            raw = self.bf.knn(q, k, dist_fn)
        elif algo == "kdtree":
            raw = self.kdt.knn(q, k, dist_fn)
        else:
            raw = self.hnsw.knn(q, k, 50, dist_fn)
            
        us = (time.perf_counter_ns() - t0) // 1000
        hits = []
        for d, vid in raw:
            if vid in self.store:
                v = self.store[vid]
                hits.append(Hit(id=vid, meta=v.metadata, cat=v.category, emb=v.emb, dist=d))
                
        return SearchOut(hits=hits, us=us, algo=algo, metric=metric)

    def benchmark(self, q: List[float], k: int, metric: str) -> Dict[str, Any]:
        dist_fn = get_dist_fn(metric)
        
        def run_time(fn):
            t = time.perf_counter_ns()
            fn()
            return (time.perf_counter_ns() - t) // 1000

        bf_us = run_time(lambda: self.bf.knn(q, k, dist_fn))
        kd_us = run_time(lambda: self.kdt.knn(q, k, dist_fn))
        hnsw_us = run_time(lambda: self.hnsw.knn(q, k, 50, dist_fn))
        
        return {
            "bruteforceUs": bf_us,
            "kdtreeUs": kd_us,
            "hnswUs": hnsw_us,
            "itemCount": len(self.store)
        }

    def all(self) -> List[VectorItem]:
        return list(self.store.values())

    def hnsw_info(self) -> Dict[str, Any]:
        return self.hnsw.get_info()

    def __len__(self):
        return len(self.store)


@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: List[float]

class DocumentDB:
    def __init__(self):
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self.next_id = 1
        self.dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        if self.dims == 0:
            self.dims = len(emb)
        vid = self.next_id
        self.next_id += 1
        
        item = DocItem(id=vid, title=title, text=text, emb=emb)
        self.store[vid] = item
        
        v = VectorItem(id=vid, metadata=title, category="doc", emb=emb)
        self.hnsw.insert(v, get_dist_fn("cosine"))
        self.bf.insert(v)
        return vid

    def search(self, q: List[float], k: int, max_dist: float = 0.7) -> List[Tuple[float, DocItem]]:
        if not self.store:
            return []
            
        dist_fn = get_dist_fn("cosine")
        if len(self.store) < 10:
            raw = self.bf.knn(q, k, dist_fn)
        else:
            raw = self.hnsw.knn(q, k, 50, dist_fn)
            
        out = []
        for d, vid in raw:
            if vid in self.store and d <= max_dist:
                out.append((d, self.store[vid]))
        return out

    def remove(self, vid: int) -> bool:
        if vid not in self.store:
            return False
        del self.store[vid]
        self.hnsw.remove(vid)
        self.bf.remove(vid)
        return True

    def all(self) -> List[DocItem]:
        return list(self.store.values())

    def __len__(self):
        return len(self.store)

    def get_dims(self) -> int:
        return self.dims
