import math
import random
import heapq
from typing import List, Tuple, Callable, Dict, Any
from dataclasses import dataclass

@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: List[float]

DistFn = Callable[[List[float], List[float]], float]

# =====================================================================
#  BRUTE FORCE
# =====================================================================

class BruteForce:
    def __init__(self):
        self.items: List[VectorItem] = []

    def insert(self, v: VectorItem):
        self.items.append(v)

    def knn(self, q: List[float], k: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        results = []
        for v in self.items:
            d = dist_fn(q, v.emb)
            results.append((d, v.id))
        results.sort(key=lambda x: x[0])
        return results[:k]

    def remove(self, vid: int):
        self.items = [v for v in self.items if v.id != vid]


# =====================================================================
#  KD-TREE
# =====================================================================

class KDNode:
    def __init__(self, item: VectorItem):
        self.item = item
        self.left: 'KDNode' = None
        self.right: 'KDNode' = None

class KDTree:
    def __init__(self, dims: int):
        self.dims = dims
        self.root: KDNode = None

    def _ins(self, node: KDNode, v: VectorItem, d: int) -> KDNode:
        if node is None:
            return KDNode(v)
        ax = d % self.dims
        if v.emb[ax] < node.item.emb[ax]:
            node.left = self._ins(node.left, v, d + 1)
        else:
            node.right = self._ins(node.right, v, d + 1)
        return node

    def insert(self, v: VectorItem):
        self.root = self._ins(self.root, v, 0)

    def _knn(self, node: KDNode, q: List[float], k: int, d: int, dist_fn: DistFn, heap: List[Tuple[float, int]]):
        if node is None:
            return
        
        dn = dist_fn(q, node.item.emb)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, node.item.id))
            if len(heap) > k:
                heapq.heappop(heap)
                
        ax = d % self.dims
        diff = q[ax] - node.item.emb[ax]
        
        closer = node.left if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left
        
        self._knn(closer, q, k, d + 1, dist_fn, heap)
        
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, d + 1, dist_fn, heap)

    def knn(self, q: List[float], k: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        heap = []
        self._knn(self.root, q, k, 0, dist_fn, heap)
        results = [(-dist, vid) for dist, vid in heap]
        results.sort(key=lambda x: x[0])
        return results

    def rebuild(self, items: List[VectorItem]):
        self.root = None
        for v in items:
            self.insert(v)


# =====================================================================
#  HNSW
# =====================================================================

@dataclass
class HNSWNode:
    item: VectorItem
    max_lyr: int
    nbrs: List[List[int]]

class HNSW:
    def __init__(self, m: int = 16, ef_build: int = 200):
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.G: Dict[int, HNSWNode] = {}
        self.top_layer = -1
        self.entry_pt = -1
        random.seed(42)

    def _rand_level(self) -> int:
        u = random.uniform(0.0, 1.0)
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(self, q: List[float], ep: int, ef: int, lyr: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        vis = {ep: True}
        d0 = dist_fn(q, self.G[ep].item.emb)
        cands = [(d0, ep)]
        found = [(-d0, ep)] # max heap
        
        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            
            if lyr >= len(self.G[cid].nbrs):
                continue
                
            for nid in self.G[cid].nbrs[lyr]:
                if nid in vis or nid not in self.G:
                    continue
                vis[nid] = True
                nd = dist_fn(q, self.G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)
                        
        res = [(-dist, vid) for dist, vid in found]
        res.sort(key=lambda x: x[0])
        return res

    def _select_nbrs(self, cands: List[Tuple[float, int]], max_m: int) -> List[int]:
        return [vid for _, vid in cands[:max_m]]

    def insert(self, item: VectorItem, dist_fn: DistFn):
        vid = item.id
        lvl = self._rand_level()
        self.G[vid] = HNSWNode(item=item, max_lyr=lvl, nbrs=[[] for _ in range(lvl + 1)])

        if self.entry_pt == -1:
            self.entry_pt = vid
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.G[ep].nbrs):
                W = self._search_layer(item.emb, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            W = self._search_layer(item.emb, ep, self.ef_build, lc, dist_fn)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(W, max_m)
            self.G[vid].nbrs[lc] = sel

            for nid in sel:
                if nid not in self.G:
                    continue
                if len(self.G[nid].nbrs) <= lc:
                    self.G[nid].nbrs.extend([[] for _ in range(lc + 1 - len(self.G[nid].nbrs))])
                conn = self.G[nid].nbrs[lc]
                conn.append(vid)
                if len(conn) > max_m:
                    ds = []
                    for c in conn:
                        if c in self.G:
                            ds.append((dist_fn(self.G[nid].item.emb, self.G[c].item.emb), c))
                    ds.sort(key=lambda x: x[0])
                    conn.clear()
                    for d, c in ds[:max_m]:
                        conn.append(c)
            if W:
                ep = W[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = vid

    def knn(self, q: List[float], k: int, ef: int, dist_fn: DistFn) -> List[Tuple[float, int]]:
        if self.entry_pt == -1:
            return []
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.G[ep].nbrs):
                W = self._search_layer(q, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]
        W = self._search_layer(q, ep, max(ef, k), 0, dist_fn)
        return W[:k]

    def remove(self, vid: int):
        if vid not in self.G:
            return
        for nid, nd in self.G.items():
            for layer in nd.nbrs:
                if vid in layer:
                    layer.remove(vid)
        if self.entry_pt == vid:
            self.entry_pt = -1
            for nid in self.G:
                if nid != vid:
                    self.entry_pt = nid
                    break
        del self.G[vid]

    def get_info(self) -> Dict[str, Any]:
        gi = {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": [],
            "edgesPerLayer": [],
            "nodes": [],
            "edges": []
        }
        max_l = max(self.top_layer + 1, 1)
        gi["nodesPerLayer"] = [0] * max_l
        gi["edgesPerLayer"] = [0] * max_l
        
        for vid, nd in self.G.items():
            gi["nodes"].append({"id": vid, "metadata": nd.item.metadata, "category": nd.item.category, "maxLyr": nd.max_lyr})
            for lc in range(min(nd.max_lyr + 1, max_l)):
                gi["nodesPerLayer"][lc] += 1
                if lc < len(nd.nbrs):
                    for nid in nd.nbrs[lc]:
                        if vid < nid:
                            gi["edgesPerLayer"][lc] += 1
                            gi["edges"].append({"src": vid, "dst": nid, "lyr": lc})
                            
        return gi

    def __len__(self):
        return len(self.G)
