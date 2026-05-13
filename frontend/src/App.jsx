import React, { useState, useEffect, useRef } from 'react';
import './index.css';

const API = 'http://localhost:8000';
const DIMS = 16;

// Premium Palette for Canvas
const COL = { cs:'#0ea5e9', math:'#8b5cf6', food:'#f59e0b', sports:'#10b981', doc:'#10b981', default:'#64748b' };
const DIM_COL = ['#0ea5e9','#0ea5e9','#0ea5e9','#0ea5e9','#8b5cf6','#8b5cf6','#8b5cf6','#8b5cf6',
                 '#f59e0b','#f59e0b','#f59e0b','#f59e0b','#10b981','#10b981','#10b981','#10b981'];

const KW = {
  cs:     ['algorithm','data','tree','graph','array','linked','hash','stack','queue','sort','binary','dynamic','programming','recursion','complexity','pointer','node','search','insert','bfs','dfs','heap','trie'],
  math:   ['calculus','matrix','probability','theorem','integral','derivative','linear','algebra','equation','function','prime','modular','combinatorics','permutation','eigenvalue','statistics','proof'],
  food:   ['food','pizza','sushi','ramen','pasta','recipe','cook','eat','restaurant','dish','ingredient','flavor','spice','noodle','bread','croissant','taco','fish','rice','soup'],
  sports: ['sport','basketball','football','tennis','chess','swim','game','play','score','team','athlete','competition','match','tournament','olympic','dribble','tackle','serve']
};

function textToEmbedding(text) {
  const t = text.toLowerCase(), ws = t.split(/\s+/);
  const s = {cs:0,math:0,food:0,sports:0};
  for (const w of ws)
    for (const [cat, kws] of Object.entries(KW))
      for (const kw of kws) if (w.includes(kw)||kw.startsWith(w)) { s[cat]+=0.35; break; }
  const mx = Math.max(...Object.values(s), 0.01);
  const n = v => Math.min(v/mx*0.88, 0.94);
  const jitter = () => (Math.random()-.5)*.04;
  const emb = new Array(16).fill(0.08);
  const fill = (i,score) => {
    if (score<.01) return;
    const b = n(score);
    emb[i]=Math.max(.05,b+jitter()); emb[i+1]=Math.max(.05,b+jitter());
    emb[i+2]=Math.max(.05,b*.92+jitter()); emb[i+3]=Math.max(.05,b*.87+jitter());
  };
  fill(0,s.cs); fill(4,s.math); fill(8,s.food); fill(12,s.sports);
  return emb;
}

function pca2D(embs) {
  const n = embs.length, d = embs[0].length;
  if (n < 2) return embs.map(() => [0,0]);
  const mean = new Array(d).fill(0);
  for (const e of embs) for (let i=0;i<d;i++) mean[i]+=e[i]/n;
  const X = embs.map(e => e.map((v,i)=>v-mean[i]));
  function powerIter(X,excl) {
    let v = new Array(d).fill(0).map(()=>Math.random()-.5);
    if (excl) { let dot=v.reduce((s,vi,i)=>s+vi*excl[i],0); v=v.map((vi,i)=>vi-dot*excl[i]); }
    let nrm = Math.sqrt(v.reduce((s,vi)=>s+vi*vi,0));
    v = v.map(vi=>vi/nrm);
    for (let it=0;it<200;it++) {
      const Xv=X.map(xi=>xi.reduce((s,xij,j)=>s+xij*v[j],0));
      const nv=new Array(d).fill(0);
      for (let k=0;k<n;k++) for (let j=0;j<d;j++) nv[j]+=X[k][j]*Xv[k];
      if (excl) { let dot=nv.reduce((s,vi,i)=>s+vi*excl[i],0); for (let i=0;i<d;i++) nv[i]-=dot*excl[i]; }
      nrm=Math.sqrt(nv.reduce((s,vi)=>s+vi*vi,0));
      if (nrm<1e-10) break;
      const prev=v.slice(); v=nv.map(vi=>vi/nrm);
      if (v.reduce((s,vi,i)=>s+(vi-prev[i])**2,0)<1e-12) break;
    }
    return v;
  }
  const pc1=powerIter(X,null), pc2=powerIter(X,pc1);
  return X.map(x=>[x.reduce((s,v,i)=>s+v*pc1[i],0),x.reduce((s,v,i)=>s+v*pc2[i],0)]);
}

function App() {
  const [activeTab, setActiveTab] = useState('search');
  const [stats, setStats] = useState(null);
  const [allItems, setAllItems] = useState([]);
  const [pcaPoints, setPcaPoints] = useState([]);
  const [bounds, setBounds] = useState({minX:-1,maxX:1,minY:-1,maxY:1});
  const [hitIds, setHitIds] = useState(new Set());
  const [queryPt, setQueryPt] = useState(null);
  const [hoverItem, setHoverItem] = useState(null);
  
  // Search state
  const [qInput, setQInput] = useState('');
  const [selAlgo, setSelAlgo] = useState('hnsw');
  const [metric, setMetric] = useState('cosine');
  const [k, setK] = useState(5);
  const [searchResults, setSearchResults] = useState([]);
  const [searchMeta, setSearchMeta] = useState(null);
  const [benchData, setBenchData] = useState(null);
  const [hnswInfo, setHnswInfo] = useState(null);
  
  // Document / RAG state
  const [ollamaStatus, setOllamaStatus] = useState(null);
  const [docs, setDocs] = useState([]);
  const [docTitle, setDocTitle] = useState('');
  const [docText, setDocText] = useState('');
  const [insertStatus, setInsertStatus] = useState('');
  const [inserting, setInserting] = useState(false);
  
  const [ragQuestion, setRagQuestion] = useState('');
  const [ragK, setRagK] = useState(3);
  const [chatHistory, setChatHistory] = useState([]);
  const [asking, setAsking] = useState(false);

  // Refs
  const scatterRef = useRef(null);
  const vecCvsRef = useRef(null);
  const pulseRef = useRef(0);
  const animationRef = useRef(null);
  const hoverPosRef = useRef({x: 0, y: 0});

  useEffect(() => {
    loadItems();
    loadHNSW();
    checkOllamaStatus();
    loadDocList();
  }, []);

  const loadItems = async () => {
    try {
      const r = await fetch(`${API}/items`);
      const items = await r.json();
      setAllItems(items);
      if (items.length >= 2) {
        const coords = pca2D(items.map(v=>v.embedding));
        const pts = items.map((item,i)=>({x:coords[i][0],y:coords[i][1],item}));
        setPcaPoints(pts);
        let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
        for (const p of pts){x0=Math.min(x0,p.x);x1=Math.max(x1,p.x);y0=Math.min(y0,p.y);y1=Math.max(y1,p.y);}
        const px=(x1-x0)*.18||.1,py=(y1-y0)*.18||.1;
        setBounds({minX:x0-px,maxX:x1+px,minY:y0-py,maxY:y1+py});
      }
      setStats(`${items.length} vectors · ${DIMS} dims`);
    } catch (e) {
      console.error(e);
    }
  };

  const loadHNSW = async () => {
    try {
      const r = await fetch(`${API}/hnsw-info`);
      const d = await r.json();
      setHnswInfo(d);
    } catch(e) {}
  };

  const checkOllamaStatus = async () => {
    try {
      const r = await fetch(`${API}/status`);
      const d = await r.json();
      setOllamaStatus(d);
    } catch(e) {}
  };

  const loadDocList = async () => {
    try {
      const r = await fetch(`${API}/doc/list`);
      const d = await r.json();
      setDocs(d);
    } catch(e) {}
  };

  const drawFrame = () => {
    const sc = scatterRef.current;
    if (!sc) return;
    const ctx = sc.getContext('2d');
    
    // Resize handling
    const r = sc.parentElement.getBoundingClientRect(); 
    if (sc.width !== r.width || sc.height !== r.height) {
      sc.width = r.width; sc.height = r.height;
    }

    ctx.clearRect(0,0,sc.width,sc.height);
    
    // Gradient mesh background for canvas
    const bgGrd = ctx.createLinearGradient(0,0,sc.width,sc.height);
    bgGrd.addColorStop(0, '#f8fafc');
    bgGrd.addColorStop(1, '#f1f5f9');
    ctx.fillStyle = bgGrd; 
    ctx.fillRect(0,0,sc.width,sc.height);
    
    ctx.strokeStyle = 'rgba(0,0,0,0.04)'; ctx.lineWidth = 1;
    
    for (let i=0;i<=8;i++) {
      const tx=70+(i/8)*(sc.width-140),ty=70+(i/8)*(sc.height-140);
      ctx.beginPath();ctx.moveTo(tx,70);ctx.lineTo(tx,sc.height-70);ctx.stroke();
      ctx.beginPath();ctx.moveTo(70,ty);ctx.lineTo(sc.width-70,ty);ctx.stroke();
    }
    
    ctx.fillStyle = '#94a3b8'; ctx.font = '500 11px Outfit,sans-serif';
    ctx.fillText('PC₁ →',sc.width/2-20,sc.height-22);
    ctx.save();ctx.translate(22,sc.height/2+30);ctx.rotate(-Math.PI/2);ctx.fillText('PC₂ →',0,0);ctx.restore();
    
    ctx.fillStyle = '#334155'; ctx.font = '600 13px Outfit,sans-serif';
    ctx.fillText('2D PCA Projection  ·  Semantic Space',80,35);

    const w2c = (wx,wy) => {
      const P=70,W=sc.width,H=sc.height,rx=bounds.maxX-bounds.minX||1,ry=bounds.maxY-bounds.minY||1;
      return [P+((wx-bounds.minX)/rx)*(W-2*P), H-P-((wy-bounds.minY)/ry)*(H-2*P)];
    };

    if (queryPt && hitIds.size>0) {
      const [qx,qy] = w2c(queryPt.x,queryPt.y);
      for (const pt of pcaPoints) {
        if (!hitIds.has(pt.item.id)) continue;
        const [px,py]=w2c(pt.x,pt.y);
        ctx.strokeStyle = 'rgba(99, 102, 241, 0.4)'; ctx.lineWidth = 1.5; ctx.setLineDash([4,4]);
        ctx.beginPath();ctx.moveTo(qx,qy);ctx.lineTo(px,py);ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    
    for (const pt of pcaPoints) {
      const [cx,cy] = w2c(pt.x,pt.y);
      const col = COL[pt.item.category]||COL.default;
      const isHit = hitIds.has(pt.item.id), rad = isHit?11:8;
      
      if (isHit) {
        const pr = rad+9+Math.sin(pulseRef.current)*4;
        ctx.beginPath();ctx.arc(cx,cy,pr,0,2*Math.PI);
        ctx.strokeStyle = col+'66';ctx.lineWidth = 1.5;ctx.stroke();
      }
      
      // Shadow
      ctx.shadowColor = col; ctx.shadowBlur = isHit ? 15 : 6;
      ctx.beginPath();ctx.arc(cx,cy,rad,0,2*Math.PI);ctx.fillStyle=col;ctx.fill();
      ctx.shadowBlur = 0; // reset
      
      if (hoverItem && hoverItem.id === pt.item.id) {
        ctx.beginPath();ctx.arc(cx,cy,rad+4,0,2*Math.PI);ctx.strokeStyle=col;ctx.lineWidth=2.5;ctx.stroke();
      }
    }
    
    if (queryPt) {
      const [qx,qy] = w2c(queryPt.x,queryPt.y);
      ctx.save();ctx.translate(qx,qy);
      ctx.shadowColor = 'rgba(0,0,0,0.2)';ctx.shadowBlur = 10;
      ctx.beginPath();
      for (let i=0;i<10;i++){const a=(i*Math.PI/5)-Math.PI/2,rr=i%2===0?15:6;if(i===0)ctx.moveTo(Math.cos(a)*rr,Math.sin(a)*rr);else ctx.lineTo(Math.cos(a)*rr,Math.sin(a)*rr);}
      ctx.closePath();ctx.fillStyle='#6366f1';ctx.fill();
      ctx.shadowBlur=0;ctx.restore();
      ctx.fillStyle='#6366f1';ctx.font='600 11px Outfit,sans-serif';ctx.fillText('query',qx+16,qy+4);
    }
    
    if (!pcaPoints.length) {
      ctx.fillStyle='#64748b';ctx.font='14px Outfit,sans-serif';ctx.textAlign='center';
      ctx.fillText('Connecting to VectorDB…',sc.width/2,sc.height/2);ctx.textAlign='left';
    }
    
    pulseRef.current += 0.05;
    animationRef.current = requestAnimationFrame(drawFrame);
  };

  useEffect(() => {
    animationRef.current = requestAnimationFrame(drawFrame);
    return () => cancelAnimationFrame(animationRef.current);
  });

  const handleMouseMove = (e) => {
    const sc = scatterRef.current;
    if (!sc) return;
    const rect = sc.getBoundingClientRect(), mx = e.clientX-rect.left, my = e.clientY-rect.top;
    
    const w2c = (wx,wy) => {
      const P=70,W=sc.width,H=sc.height,rx=bounds.maxX-bounds.minX||1,ry=bounds.maxY-bounds.minY||1;
      return [P+((wx-bounds.minX)/rx)*(W-2*P), H-P-((wy-bounds.minY)/ry)*(H-2*P)];
    };

    let best = 22;
    let hovered = null;
    for (const pt of pcaPoints) {
      const [cx,cy]=w2c(pt.x,pt.y), d=Math.hypot(mx-cx,my-cy);
      if (d<best){best=d;hovered=pt.item;}
    }
    setHoverItem(hovered);
    hoverPosRef.current = { x: e.clientX, y: e.clientY };
  };

  const drawVecChart = (emb) => {
    const vc = vecCvsRef.current;
    if (!vc) return;
    const W = vc.parentElement.clientWidth;
    vc.width = W; const vx = vc.getContext('2d');
    vx.clearRect(0,0,W,76);
    vx.fillStyle='transparent';vx.fillRect(0,0,W,76);
    const bw = (W-4)/DIMS;
    for (let i=0;i<DIMS;i++){
      const h = emb[i]*58, x = 2+i*bw, col = DIM_COL[i];
      vx.fillStyle = col; 
      // round top corners
      vx.beginPath();
      vx.roundRect(x+1, 63-h, bw-2, h, [4, 4, 0, 0]);
      vx.fill();
    }
    vx.font = '600 9px Outfit,sans-serif'; vx.textAlign = 'center';
    [['CS',0],['MATH',4],['FOOD',8],['SPORT',12]].forEach(([lbl,gi],i)=>{
      vx.fillStyle = Object.values(COL)[i]; vx.fillText(lbl,2+(gi+1.5)*bw,74);
    });
    vx.textAlign = 'left';
  };

  const runSearch = async () => {
    if(!qInput.trim()) return;
    const emb = textToEmbedding(qInput);
    try {
      const r = await fetch(`${API}/search?v=${emb.join(',')}&k=${k}&metric=${metric}&algo=${selAlgo}`);
      const data = await r.json();
      const res = data.results||[];
      setSearchResults(res);
      setHitIds(new Set(res.map(r=>r.id)));
      setSearchMeta({ us: data.latencyUs || 0, algo: selAlgo, metric: metric, k: k });
      
      if (res.length > 0) {
        let sx=0,sy=0,sw=0;
        for (let i=0;i<Math.min(3,res.length);i++){
          const pt = pcaPoints.find(p=>p.item.id===res[i].id);
          if(pt){const w=1/(i+1);sx+=pt.x*w;sy+=pt.y*w;sw+=w;}
        }
        if(sw>0) setQueryPt({x:sx/sw+(Math.random()-.5)*.015,y:sy/sw+(Math.random()-.5)*.015});
      }
      setTimeout(() => drawVecChart(emb), 0);
    } catch(e) {
      alert('Cannot reach server — is it running on :8000?');
    }
  };

  const runBenchmark = async () => {
    const text = qInput.trim() || 'binary tree algorithm';
    const emb = textToEmbedding(text);
    try {
      const r = await fetch(`${API}/benchmark?v=${emb.join(',')}&k=5&metric=${metric}`);
      const d = await r.json();
      setBenchData(d);
    } catch(e) {}
  };

  const addVector = async (meta, cat) => {
    if(!meta) return;
    const emb = textToEmbedding(meta+' '+cat);
    try {
      await fetch(`${API}/insert`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({metadata:meta,category:cat,embedding:emb})});
      document.getElementById('addMeta').value = '';
      await loadItems();
      await loadHNSW();
    } catch(e) {}
  };

  const deleteItem = async (id) => {
    try {
      await fetch(`${API}/delete/${id}`,{method:'DELETE'});
      setSearchResults(prev => prev.filter(r => r.id !== id));
      setHitIds(prev => { const n = new Set(prev); n.delete(id); return n; });
      await loadItems();
      await loadHNSW();
    } catch(e) {}
  };

  const insertDocument = async () => {
    if (!docTitle || !docText) {
      setInsertStatus(<span style={{color: 'var(--red)'}}>⚠ Need both a title and text.</span>);
      return;
    }
    setInserting(true);
    setInsertStatus(<span style={{color: 'var(--text-secondary)'}}>Calling Ollama nomic-embed-text…</span>);
    try {
      const r = await fetch(`${API}/doc/insert`,{
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({title: docTitle, text: docText})
      });
      const d = await r.json();
      if (d.error) {
        setInsertStatus(<span style={{color: 'var(--red)'}}>✗ {d.error}</span>);
      } else {
        setInsertStatus(<span style={{color: 'var(--green)'}}>✓ Inserted {d.chunks} chunk(s) · {d.dims}D embeddings</span>);
        setDocTitle(''); setDocText('');
        
        const emb16 = textToEmbedding(docTitle + ' ' + docText);
        await fetch(`${API}/insert`, {
          method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({metadata: docTitle, category: 'doc', embedding: emb16})
        });
        await loadItems(); await loadHNSW(); await loadDocList(); await checkOllamaStatus();
      }
    } catch(e) {
      setInsertStatus(<span style={{color: 'var(--red)'}}>✗ Server error</span>);
    }
    setInserting(false);
  };

  const deleteDoc = async (id) => {
    try {
      await fetch(`${API}/doc/delete/${id}`,{method:'DELETE'});
      await loadDocList(); await checkOllamaStatus();
    } catch(e) {}
  };

  const askAI = async () => {
    if (!ragQuestion.trim()) return;
    setAsking(true);
    setChatHistory(prev => [
      ...prev,
      { type: 'q', text: ragQuestion },
      { type: 'loading' }
    ]);

    try {
      const s = await fetch(`${API}/doc/search`, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: ragQuestion, k: ragK})
      });
      const sData = await s.json();
      
      if (sData.contexts && sData.contexts.length > 0) {
        const newHits = new Set();
        let sx=0, sy=0, sw=0;
        sData.contexts.forEach((ctx, i) => {
          const pt = pcaPoints.find(p => p.item.category === 'doc' && ctx.title.startsWith(p.item.metadata));
          if (pt) {
            newHits.add(pt.item.id);
            const w = 1/(i+1); sx += pt.x*w; sy += pt.y*w; sw += w;
          }
        });
        setHitIds(newHits);
        if (sw > 0) setQueryPt({x: sx/sw + (Math.random()-.5)*.015, y: sy/sw + (Math.random()-.5)*.015});
      } else {
        setHitIds(new Set());
      }

      const r = await fetch(`${API}/doc/ask`, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: ragQuestion, k: ragK})
      });
      const data = await r.json();
      
      setChatHistory(prev => {
        const np = [...prev];
        np.pop(); // remove loading
        np.push({ type: 'a', text: data.answer, contexts: data.contexts || [] });
        return np;
      });
    } catch(e) {
      setChatHistory(prev => {
        const np = [...prev];
        np.pop();
        np.push({ type: 'a', text: 'Error connecting to server.' });
        return np;
      });
    }
    setAsking(false);
    setRagQuestion('');
  };

  return (
    <>
      <header>
        <h1>VectorDB</h1>
        <span className={`badge ${ollamaStatus?.ollamaAvailable ? 'ok' : 'err'}`}>
          {ollamaStatus?.ollamaAvailable ? 'OLLAMA ✓' : 'OLLAMA ✗'}
        </span>
        <span className="statsLabel">{stats || 'loading...'}</span>
      </header>

      <div className="layout">
        <div className="left-panel glass-panel">
          <div>
            <div className="sec">Query (Demo Vectors)</div>
            <div style={{display:'flex',flexDirection:'column',gap:8}}>
              <input type="text" value={qInput} onChange={e=>setQInput(e.target.value)} onKeyDown={e=>{if(e.key==='Enter') runSearch();}} placeholder="binary tree, sushi, basketball…" />
              <button className="btn-p" onClick={runSearch}>⚡ SEARCH</button>
            </div>
          </div>
          <div>
            <div className="sec">Algorithm</div>
            <div className="algo-row">
              <div className={`algo-btn ${selAlgo==='hnsw'?'on':''}`} onClick={()=>setSelAlgo('hnsw')}>HNSW</div>
              <div className={`algo-btn ${selAlgo==='kdtree'?'on':''}`} onClick={()=>setSelAlgo('kdtree')}>KD-TREE</div>
              <div className={`algo-btn ${selAlgo==='bruteforce'?'on':''}`} onClick={()=>setSelAlgo('bruteforce')}>BRUTE</div>
            </div>
          </div>
          <div>
            <div className="sec">Distance Metric</div>
            <select value={metric} onChange={e=>setMetric(e.target.value)}>
              <option value="cosine">Cosine Similarity</option>
              <option value="euclidean">Euclidean Distance</option>
              <option value="manhattan">Manhattan Distance</option>
            </select>
          </div>
          <div>
            <div className="sec">Top-K: <span style={{color:'var(--accent)', fontWeight: 600}}>{k}</span></div>
            <input type="range" min="1" max="10" value={k} onChange={e=>setK(parseInt(e.target.value))} />
          </div>
          <div>
            <div className="sec">Category Legend</div>
            <div className="legend">
              <div className="leg-row"><div className="dot" style={{color:COL.cs}}></div>CS / Algorithms</div>
              <div className="leg-row"><div className="dot" style={{color:COL.math}}></div>Mathematics</div>
              <div className="leg-row"><div className="dot" style={{color:COL.food}}></div>Food &amp; Cooking</div>
              <div className="leg-row"><div className="dot" style={{color:COL.sports}}></div>Sports &amp; Games</div>
              <div className="leg-row"><div className="dot" style={{color:COL.doc}}></div>Documents (RAG)</div>
            </div>
          </div>
          <div>
            <div className="sec">Insert Demo Vector</div>
            <div style={{display:'flex',flexDirection:'column',gap:8}}>
              <input type="text" id="addMeta" placeholder="Description…" />
              <select id="addCat">
                <option value="cs">CS / Algorithms</option>
                <option value="math">Mathematics</option>
                <option value="food">Food &amp; Cooking</option>
                <option value="sports">Sports &amp; Games</option>
              </select>
              <button className="btn-s" onClick={() => {
                const meta = document.getElementById('addMeta').value;
                const cat = document.getElementById('addCat').value;
                addVector(meta, cat);
              }}>+ INSERT</button>
            </div>
          </div>
          <div>
            <div className="sec">Benchmark</div>
            <button className="btn-s" onClick={runBenchmark}>▶ COMPARE ALL ALGOS</button>
          </div>
        </div>

        <div className="center-panel glass-panel" style={{padding: 0}}>
          <canvas id="scatter" ref={scatterRef} onMouseMove={handleMouseMove} onMouseLeave={() => setHoverItem(null)}></canvas>
        </div>

        <div className="right-panel glass-panel">
          <div className="tabs">
            <div className={`tab ${activeTab==='search'?'on':''}`} onClick={()=>setActiveTab('search')}>SEARCH</div>
            <div className={`tab ${activeTab==='docs'?'on':''}`} onClick={()=>setActiveTab('docs')}>DOCUMENTS</div>
            <div className={`tab ${activeTab==='rag'?'on':''}`} onClick={()=>setActiveTab('rag')}>ASK AI</div>
          </div>

          {activeTab === 'search' && (
            <div className="tab-content">
              <div>
                <div className="sec">Search Latency</div>
                <div className="lat-big">{searchMeta ? (searchMeta.us < 1000 ? `${searchMeta.us} μs` : `${(searchMeta.us/1000).toFixed(2)} ms`) : '—'}</div>
                <div className="lat-sub">{searchMeta ? `${searchMeta.algo.toUpperCase()} · ${searchMeta.metric} · k=${searchMeta.k}` : 'No query yet'}</div>
              </div>
              <div>
                <div className="sec">Top Matches</div>
                <div className="results">
                  {searchResults.length === 0 && <div style={{color:'var(--text-secondary)',fontSize:12}}>Run a search to see results…</div>}
                  {searchResults.map((r, i) => {
                    const col = COL[r.category] || COL.default;
                    return (
                      <div key={r.id} className="rcard" onMouseEnter={() => setHoverItem({id: r.id})} onMouseLeave={() => setHoverItem(null)}>
                        <div className="rrank">#{i+1} NEAREST</div>
                        <div className="rmeta">{r.metadata}</div>
                        <div className="rfoot">
                          <span className="rcat" style={{background:`${col}18`, color:col, border:`1px solid ${col}44`}}>{r.category.toUpperCase()}</span>
                          <span className="rdist">dist: {r.distance.toFixed(5)}</span>
                          <button className="del" onClick={() => deleteItem(r.id)}>✕</button>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
              <div>
                <div className="sec">Query Embedding (16D)</div>
                <canvas id="vecCvs" ref={vecCvsRef} height="76"></canvas>
              </div>
              
              {benchData && (
                <div>
                  <div className="sec">Algorithm Comparison</div>
                  <div className="bench">
                    {[
                      {lbl:'Brute Force', us:benchData.bruteforceUs, col:'var(--red)'},
                      {lbl:'KD-Tree', us:benchData.kdtreeUs, col:'var(--cs)'},
                      {lbl:'HNSW', us:benchData.hnswUs, col:'var(--math)'},
                    ].map(b => {
                      const mx = Math.max(benchData.bruteforceUs, benchData.kdtreeUs, benchData.hnswUs, 1);
                      const pct = Math.max((b.us/mx)*100, 2);
                      const disp = b.us < 1000 ? `${b.us} μs` : `${(b.us/1000).toFixed(2)} ms`;
                      return (
                        <div className="brow" key={b.lbl}>
                          <div className="blabel"><span style={{color:b.col}}>{b.lbl}</span><span style={{color:'var(--text-secondary)'}}>{disp}</span></div>
                          <div className="btrack"><div className="bfill" style={{width:`${pct}%`, background:b.col}}></div></div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              <div>
                <div className="sec">HNSW Graph Layers</div>
                <div className="layers">
                  {!hnswInfo && <div style={{color:'var(--text-secondary)',fontSize:12}}>Loading…</div>}
                  {hnswInfo && hnswInfo.nodesPerLayer.map((cnt, lyr) => {
                    const maxN = hnswInfo.nodesPerLayer[0] || 1;
                    const pct = Math.max((cnt/maxN)*100, 2);
                    const edg = hnswInfo.edgesPerLayer[lyr] || 0;
                    return (
                      <div className="lrow" key={lyr}>
                        <div className="lnum">L{lyr}</div>
                        <div className="ltrack"><div className="lfill" style={{width:`${pct}%`}}></div></div>
                        <div className="lcount">{cnt}n · {edg}e</div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>
          )}

          {activeTab === 'docs' && (
            <div className="tab-content">
              <div>
                <div className="sec">Ollama Status</div>
                <div className={`ollama-status ${ollamaStatus?.ollamaAvailable ? 'ok' : 'err'}`}>
                  {ollamaStatus?.ollamaAvailable ? (
                    <>
                      <span style={{color:'var(--green)', fontWeight:600}}>● Online</span><br/>
                      <div style={{marginTop: 6}}>Embed: <span style={{color:'var(--accent)', fontWeight:500}}>{ollamaStatus.embedModel}</span></div>
                      <div>Generate: <span style={{color:'var(--accent)', fontWeight:500}}>{ollamaStatus.genModel}</span></div>
                      <div>Dims: <span className="mono">{ollamaStatus.docDims || '(first insert sets this)'}</span></div>
                      <div>Documents: <span className="mono">{ollamaStatus.docCount}</span></div>
                    </>
                  ) : (
                    <>
                      <span style={{color:'var(--red)', fontWeight: 600}}>● Offline</span><br/>
                      <div style={{marginTop: 8}}>To enable RAG features:</div>
                      <span style={{color:'var(--text-secondary)', fontSize: 12}}>
                        1. Install from ollama.com<br/>
                        2. ollama pull nomic-embed-text<br/>
                        3. ollama pull llama3.2
                      </span>
                    </>
                  )}
                </div>
              </div>
              <div>
                <div className="sec">Insert Document</div>
                <div style={{display:'flex',flexDirection:'column',gap:10}}>
                  <input type="text" value={docTitle} onChange={e=>setDocTitle(e.target.value)} placeholder="Document title / topic…" />
                  <textarea value={docText} onChange={e=>setDocText(e.target.value)} placeholder="Paste your notes, textbook excerpt, lecture content…"></textarea>
                  <button className="btn-g" onClick={insertDocument} disabled={inserting}>
                    {inserting ? 'Embedding…' : '⚡ EMBED & INSERT'}
                  </button>
                  <div style={{fontSize:12, color:'var(--text-secondary)'}}>{insertStatus}</div>
                </div>
              </div>
              <div>
                <div className="sec">Stored Documents ({docs.length})</div>
                <div className="doc-list">
                  {docs.length === 0 && <div style={{color:'var(--text-secondary)',fontSize:12}}>No documents yet. Insert some above.</div>}
                  {docs.map(d => (
                    <div className="dcard" key={d.id}>
                      <div className="dcard-title">{d.title}</div>
                      <div className="dcard-preview">{d.preview}</div>
                      <div className="dcard-foot">
                        <span className="dcard-words">{d.words} words</span>
                        <button className="del" onClick={() => deleteDoc(d.id)}>✕</button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {activeTab === 'rag' && (
            <div className="tab-content">
              <div>
                <div className="sec">Ask a Question</div>
                <div style={{display:'flex',flexDirection:'column',gap:10}}>
                  <textarea rows="3" value={ragQuestion} onChange={e=>setRagQuestion(e.target.value)} placeholder="What is dynamic programming?" onKeyDown={e=>{if(e.key==='Enter'&&e.ctrlKey)askAI()}}></textarea>
                  <div style={{display:'flex',gap:10}}>
                    <select value={ragK} onChange={e=>setRagK(parseInt(e.target.value))} style={{width:'auto',flexShrink:0}}>
                      <option value="2">Top 2</option>
                      <option value="3">Top 3</option>
                      <option value="5">Top 5</option>
                    </select>
                    <button className="btn-g" onClick={askAI} disabled={asking} style={{flex:1}}>
                      {asking ? 'Thinking…' : '🤖 ASK AI'}
                    </button>
                  </div>
                  <div style={{fontSize:11,color:'var(--text-secondary)'}}>Uses your inserted documents as context. Answers come from the local LLM.</div>
                </div>
              </div>
              <div>
                <div className="sec">Conversation</div>
                <div className="chat-history">
                  {chatHistory.length === 0 && <div style={{color:'var(--text-secondary)',fontSize:12}}>Ask a question about your inserted documents…</div>}
                  {chatHistory.map((m, idx) => {
                    if (m.type === 'q') return <div key={idx} className="chat-q">{m.text}</div>;
                    if (m.type === 'loading') return <div key={idx} className="thinking"><div className="spinner"></div>Retrieving context &amp; generating answer…</div>;
                    if (m.type === 'a') return (
                      <div key={idx} className="chat-a">
                        <div className="chat-a-label">AI ANSWER</div>
                        <div className="chat-a-text">{m.text}</div>
                        {m.contexts && m.contexts.length > 0 && (
                          <div className="chat-ctx">
                            <div className="chat-ctx-label">CONTEXT USED</div>
                            {m.contexts.map(c => <span key={c.id} className="ctx-chip" title={c.text}>{c.title} ({c.distance.toFixed(3)})</span>)}
                          </div>
                        )}
                      </div>
                    );
                    return null;
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      <div id="tip" style={{
        display: hoverItem ? 'block' : 'none',
        left: hoverPosRef.current.x + 14 + 'px',
        top: hoverPosRef.current.y - 8 + 'px'
      }}>
        {hoverItem && (
          <>
            <span style={{color: COL[hoverItem.category] || COL.default, fontWeight: 700, fontSize: '10px', textTransform: 'uppercase'}}>[{hoverItem.category}]</span><br/>
            <div style={{marginTop: 4, fontWeight: 500}}>{hoverItem.metadata}</div>
          </>
        )}
      </div>
    </>
  );
}

export default App;
