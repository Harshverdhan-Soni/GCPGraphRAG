# fix_gap3b_bulk_ingest.ps1
# Gap 3 (redo): bulk-ingest HotpotQA + IndicQA-hi contexts using ingest_files_bulk()
# (the earlier ingest_folder() path rewrote embeddings.npy once per chunk -> O(N^2) and
#  corrupted it). Also repairs any half-written state left by that interrupted run.
# STOP the server first (Ctrl+C in its terminal). Run from gcp_graphrag\

$GCP_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $GCP_DIR
$env:TOKENIZERS_PARALLELISM = "false"

Write-Host ""
Write-Host "  GCP-GraphRAG -- Gap 3b: bulk ingest of eval contexts" -ForegroundColor Cyan
Write-Host ""

# Step 1: server must be stopped
try {
    Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 3 | Out-Null
    Write-Host "  Server is still running. Stop it (Ctrl+C in its window) and rerun." -ForegroundColor Red
    exit 1
} catch { Write-Host "  [1/4] Server is stopped - OK" -ForegroundColor Green }

# Step 2: repair SQLite <-> embeddings.npy consistency
Write-Host "  [2/4] Checking corpus integrity..." -ForegroundColor Yellow
$py2 = @'
import sys
sys.path.insert(0, ".")
import numpy as np
from corpus import store

try:
    mat = np.load(store.EMB_PATH)
except Exception as e:
    print(f"  embeddings.npy unreadable ({e}); full re-embed needed.")
    sys.exit(2)

n = len(mat)
with store._conn() as c:
    total = c.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    over  = c.execute("SELECT COUNT(*) FROM docs WHERE emb_row >= ?", (n,)).fetchone()[0]
    mx    = c.execute("SELECT MAX(emb_row) FROM docs").fetchone()[0]
print(f"  docs in SQLite: {total}   vectors in npy: {n}   max emb_row: {mx}")
if over:
    with store._conn() as c:
        c.execute("DELETE FROM docs WHERE emb_row >= ?", (n,))
        c.commit()
    print(f"  removed {over} DB rows that had no vector")
with store._conn() as c:
    mx = c.execute("SELECT MAX(emb_row) FROM docs").fetchone()[0]
    cnt = c.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
if mx is not None and mx + 1 != cnt:
    print("  emb_row values are not contiguous; full re-embed needed.")
    sys.exit(2)
if mx is not None and n > mx + 1:
    store._save_matrix(mat[: mx + 1])
    print(f"  truncated npy from {n} to {mx + 1} vectors")
print("  integrity OK")
'@
$py2 | Out-File -FilePath "_g3b_step2.py" -Encoding utf8
python _g3b_step2.py
$code = $LASTEXITCODE
Remove-Item "_g3b_step2.py" -ErrorAction SilentlyContinue
if ($code -eq 2) {
    Write-Host "  Matrix is corrupt -> re-embedding every doc already in SQLite (BGE-M3)." -ForegroundColor Yellow
    Write-Host "  This takes ~20-40 min; it is a one-time repair." -ForegroundColor DarkGray
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    if (Test-Path "corpus/data/embeddings.npy") { Move-Item "corpus/data/embeddings.npy" "corpus/data/embeddings_corrupt_$ts.npy" -Force }
    if (Test-Path "corpus/data/faiss.index") { Move-Item "corpus/data/faiss.index" "corpus/data/faiss_corrupt_$ts.index" -Force }
    $pyr = @'
import sys, time
sys.path.insert(0, ".")
from corpus.reindex import reindex_corpus
last = [-1]
def prog(done, total, msg):
    pct = int(done * 100 / total)
    if pct % 5 == 0 and pct != last[0]:
        last[0] = pct
        print(f"  re-embed {pct:3d}%  ({done}/{total})", flush=True)
t0 = time.time()
r = reindex_corpus("bge-m3", progress_cb=prog)
print(f"  re-embedded {r['vectors_reindexed']} vectors, dim={r['embedding_dim']}, {time.time()-t0:.0f}s")
'@
    $pyr | Out-File -FilePath "_g3b_reindex.py" -Encoding utf8
    python _g3b_reindex.py
    $rc = $LASTEXITCODE
    Remove-Item "_g3b_reindex.py" -ErrorAction SilentlyContinue
    if ($rc -ne 0) { Write-Host "  Re-embed failed - see error above." -ForegroundColor Red; exit 1 }
} elseif ($code -ne 0) { Write-Host "  Integrity check failed." -ForegroundColor Red; exit 1 }

# Step 3: bulk ingest (resumable: already-ingested chunks are skipped by SHA-256)
Write-Host "  [3/4] Bulk ingesting (resumable - safe to Ctrl+C and rerun)..." -ForegroundColor Yellow
$py3 = @'
import sys, time
sys.path.insert(0, ".")
from pathlib import Path
from retrieval.embedder import MultimodalEmbedder
from corpus.ingest import ingest_files_bulk
from config.settings import PipelineConfig

root = Path("corpus/files/research_eval")
jobs = [("hotpotqa", "en"), ("indicqa_hi", "hi")]
embedder = MultimodalEmbedder(PipelineConfig())
t0 = time.time()

def prog(i, total, msg):
    if i % 500 == 0 or i == total:
        el = time.time() - t0
        print(f"  {i}/{total} files  ({el/60:.1f} min elapsed)", flush=True)

for name, lang in jobs:
    d = root / name
    files = sorted(d.rglob("*.txt")) if d.exists() else []
    print(f"  {name}: {len(files)} files (lang={lang})", flush=True)
    if not files:
        continue
    res = ingest_files_bulk([str(p) for p in files], embedder, lang=lang,
                            provenance_score=0.75, batch_flush=500, progress_cb=prog)
    print(f"  {name} done: added={res['chunks_added']} dupes={res['duplicates']} errors={res['errors']}", flush=True)
'@
$py3 | Out-File -FilePath "_g3b_step3.py" -Encoding utf8
python _g3b_step3.py
$code = $LASTEXITCODE
Remove-Item "_g3b_step3.py" -ErrorAction SilentlyContinue
if ($code -ne 0) { Write-Host "  Bulk ingest failed - see error above." -ForegroundColor Red; exit 1 }

# Step 4: final stats
Write-Host "  [4/4] Final check..." -ForegroundColor Yellow
$py4 = @'
import sys
sys.path.insert(0, ".")
import numpy as np
from corpus import store
m = np.load(store.EMB_PATH)
with store._conn() as c:
    n = c.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
print(f"  SQLite docs: {n}   npy vectors: {len(m)} x {m.shape[1]}   consistent: {n == len(m)}")
'@
$py4 | Out-File -FilePath "_g3b_step4.py" -Encoding utf8
python _g3b_step4.py
Remove-Item "_g3b_step4.py" -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "  GAP 3 COMPLETE. Now: .\start_server.ps1, then .\fix_gap4_runner_config.ps1" -ForegroundColor Green
Write-Host ""
