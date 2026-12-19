import sys, random
sys.path.insert(0, ".")
import numpy as np
from corpus import store
from retrieval.embedder import MultimodalEmbedder
from config.settings import PipelineConfig

mat = np.load(store.EMB_PATH)
with store._conn() as c:
    rows = c.execute("SELECT id, emb_row, content, modality, lang FROM docs ORDER BY id").fetchall()
n, nm = len(rows), len(mat)
er = [r[1] for r in rows]
bad_range = sum(1 for e in er if e < 0 or e >= nm)
dups = n - len(set(er))
orphans = nm - len(set(er))
print(f"docs={n} vectors={nm} out_of_range={bad_range} duplicate_rows={dups} orphan_vectors={orphans}", flush=True)
if bad_range or dups:
    print("NOT compacting: emb_row mapping is damaged -> run fix_gap1_reindex.ps1 style full re-embed."); sys.exit(2)

# spot-check that each doc's stored vector really is the embedding of its text
emb = MultimodalEmbedder(PipelineConfig())
texts = [r for r in rows if r[3] == "text"]
hi = [r for r in texts if r[4] == "hi"]
sample = random.Random(0).sample(hi, min(40, len(hi))) + random.Random(1).sample(texts, 120)
worst = 1.0
for r in sample:
    v = emb._normalise(emb._encode_text(r[2]))
    worst = min(worst, float(np.dot(v, mat[r[1]]) / (np.linalg.norm(v) * np.linalg.norm(mat[r[1]]))))
print(f"spot-check {len(sample)} docs: worst cosine(stored, re-embedded) = {worst:.4f}", flush=True)
if worst < 0.98:
    print("NOT compacting: stored vectors do not match their text -> full re-embed needed."); sys.exit(2)

if orphans:
    new = mat[np.array(er)]
    store._save_matrix(new)
    with store._conn() as c:
        c.executemany("UPDATE docs SET emb_row=? WHERE id=?", [(i, r[0]) for i, r in enumerate(rows)])
        c.commit()
    print(f"compacted matrix {nm} -> {len(new)} rows")
store.rebuild_index_from_matrix()
m2 = np.load(store.EMB_PATH)
print(f"FINAL docs={n} vectors={len(m2)} consistent={n == len(m2)}")
