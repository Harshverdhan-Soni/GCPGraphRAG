import sys
sys.path.insert(0, ".")
from pathlib import Path
from corpus import store
from corpus.ingest import ingest_files_bulk
from retrieval.embedder import MultimodalEmbedder
from config.settings import PipelineConfig

with store._conn() as c:
    srcs = [r[0] for r in c.execute("SELECT DISTINCT source FROM docs WHERE filepath LIKE '%indicqa_hi%'")]
print(f"removing garbled Hindi rows from {len(srcs)} sources...", flush=True)
removed = sum(store.delete_by_source(s) for s in srcs)
print(f"removed {removed} rows", flush=True)

files = sorted(Path("corpus/files/research_eval/indicqa_hi").rglob("*.txt"))
print(f"re-ingesting {len(files)} files as lang=hi (utf-8)...", flush=True)
res = ingest_files_bulk([str(p) for p in files], MultimodalEmbedder(PipelineConfig()),
                        lang="hi", provenance_score=0.75, batch_flush=500)
print("done:", res, flush=True)

import numpy as np
m = np.load(store.EMB_PATH)
with store._conn() as c:
    n = c.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    sample = c.execute("SELECT substr(content,1,60), lang FROM docs WHERE filepath LIKE '%indicqa_hi%' LIMIT 2").fetchall()
print(f"docs={n} vectors={len(m)} consistent={n == len(m)}")
print("sample:", sample)
