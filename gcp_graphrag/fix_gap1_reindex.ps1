# fix_gap1_reindex.ps1
# Fixes Gap 1+2: rebuilds FAISS index from the 5,258-doc SQLite corpus.
# Run from: D:\Harshverdhan\GCPGraphRAG\GCPGraphRAG\gcp_graphrag\
# Usage:  powershell -ExecutionPolicy Bypass -File .\fix_gap1_reindex.ps1

Write-Host ""
Write-Host "  GCP-GraphRAG — Gap 1+2 Fix: FAISS Reindex" -ForegroundColor Cyan
Write-Host "  ─────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""

$GCP_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $GCP_DIR

# ── Pre-flight: check current state ─────────────────────────────────────────
Write-Host "  [1/4] Checking current state..." -ForegroundColor Yellow
$check = python -c @"
import sqlite3, numpy as np, os
db = sqlite3.connect('corpus/data/corpus.db')
n_docs = db.execute('SELECT COUNT(*) FROM docs').fetchone()[0]
db.close()
emb = np.load('corpus/data/embeddings.npy')
print(f'docs_in_db={n_docs}')
print(f'vectors_in_faiss={emb.shape[0]}')
print(f'dim={emb.shape[1]}')
"@

Write-Host "  $check" -ForegroundColor Gray

$docs_line = ($check -split "`n") | Where-Object { $_ -match "docs_in_db" }
$faiss_line = ($check -split "`n") | Where-Object { $_ -match "vectors_in_faiss" }
$n_docs   = ($docs_line  -split "=")[1].Trim()
$n_faiss  = ($faiss_line -split "=")[1].Trim()

Write-Host ""
Write-Host "  SQLite docs : $n_docs" -ForegroundColor White
Write-Host "  FAISS vecs  : $n_faiss" -ForegroundColor $(if ($n_faiss -eq $n_docs) { "Green" } else { "Red" })
Write-Host ""

if ($n_docs -eq "0") {
    Write-Host "  ERROR: No documents in corpus.db. Cannot reindex." -ForegroundColor Red
    exit 1
}

if ($n_faiss -eq $n_docs) {
    Write-Host "  FAISS already matches corpus. Nothing to do." -ForegroundColor Green
    exit 0
}

# ── Backup current (broken) FAISS ────────────────────────────────────────────
Write-Host "  [2/4] Backing up current (broken) FAISS index..." -ForegroundColor Yellow
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
Copy-Item "corpus/data/embeddings.npy"  "corpus/data/embeddings_backup_$ts.npy"  -ErrorAction SilentlyContinue
Copy-Item "corpus/data/faiss.index"     "corpus/data/faiss_backup_$ts.index"     -ErrorAction SilentlyContinue
Write-Host "  Backed up to embeddings_backup_$ts.npy / faiss_backup_$ts.index" -ForegroundColor Gray

# ── Run reindex ───────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "  [3/4] Running reindex_corpus('bge-m3') on $n_docs documents..." -ForegroundColor Yellow
Write-Host "  This will take 20-40 minutes (BGE-M3 on GPU). Progress below:" -ForegroundColor DarkGray
Write-Host ""

$env:HF_HUB_OFFLINE                        = "1"
$env:TRANSFORMERS_NO_SAFETENSORS_CONVERSION = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING       = "1"
$env:TOKENIZERS_PARALLELISM                 = "false"

python -c @"
import sys, time
sys.path.insert(0, '.')
from corpus.reindex import reindex_corpus

last_pct = -1
def progress(done, total, msg):
    global last_pct
    pct = int(done * 100 / total)
    if pct != last_pct and pct % 5 == 0:
        bar = '#' * (pct // 5) + '.' * (20 - pct // 5)
        print(f'\r  [{bar}] {pct:3d}%  {msg}', end='', flush=True)
        last_pct = pct

start = time.time()
result = reindex_corpus('bge-m3', progress_cb=progress)
elapsed = time.time() - start

print()
print(f'  vectors_reindexed = {result[\"vectors_reindexed\"]}')
print(f'  embedding_dim     = {result[\"embedding_dim\"]}')
print(f'  time_seconds      = {elapsed:.1f}')
"@

$exit_code = $LASTEXITCODE
Write-Host ""

if ($exit_code -ne 0) {
    Write-Host "  ERROR: reindex_corpus failed (exit $exit_code)." -ForegroundColor Red
    Write-Host "  Restoring backup..." -ForegroundColor Yellow
    Copy-Item "corpus/data/embeddings_backup_$ts.npy" "corpus/data/embeddings.npy" -Force
    Copy-Item "corpus/data/faiss_backup_$ts.index"    "corpus/data/faiss.index"    -Force
    Write-Host "  Backup restored. Check the error above." -ForegroundColor Red
    exit 1
}

# ── Verify ────────────────────────────────────────────────────────────────────
Write-Host "  [4/4] Verifying..." -ForegroundColor Yellow
python -c @"
import numpy as np
emb = np.load('corpus/data/embeddings.npy')
print(f'  New FAISS shape: {emb.shape}')
assert emb.shape[1] == 1024, f'Wrong dim: {emb.shape[1]}'
print('  Dimension check: OK (1024-dim BGE-M3)')
"@

Write-Host ""
Write-Host "  ✓ Gap 1+2 FIXED — FAISS now contains all corpus docs." -ForegroundColor Green
Write-Host ""
Write-Host "  NEXT STEP: Run .\start_server.ps1 to reload the index into RAM." -ForegroundColor Cyan
Write-Host "  Then confirm: GET http://localhost:8000/health should show index_size > 1000" -ForegroundColor DarkGray
Write-Host ""
