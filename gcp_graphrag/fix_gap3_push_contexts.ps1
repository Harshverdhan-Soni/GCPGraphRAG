# fix_gap3_push_contexts.ps1  (v4 — correct retrieval.embedder import for step 5)
# Run from: D:\Harshverdhan\GCPGraphRAG\GCPGraphRAG\gcp_graphrag\

Write-Host ""
Write-Host "  GCP-GraphRAG -- Gap 3 Fix: Prepare + Push Eval Contexts" -ForegroundColor Cyan
Write-Host "  ---------------------------------------------------------" -ForegroundColor DarkGray
Write-Host ""

$GCP_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $GCP_DIR

$env:TRANSFORMERS_NO_SAFETENSORS_CONVERSION = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING       = "1"
$env:TOKENIZERS_PARALLELISM                 = "false"

# Step 1: Server check
Write-Host "  [1/5] Checking server health..." -ForegroundColor Yellow
try {
    $health = Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 5
    $sz = if ($health.index_size) { $health.index_size } else { $health.embedding_vectors }
    Write-Host "  Server: running (corpus_size=$($health.corpus_size), index=$sz)" -ForegroundColor Green
} catch {
    Write-Host "  ERROR: Server not responding. Start with .\start_server.ps1 first." -ForegroundColor Red
    exit 1
}

# Step 2: Prepare HotpotQA
Write-Host ""
Write-Host "  [2/5] Preparing HotpotQA dataset (may download ~50MB on first run)..." -ForegroundColor Yellow

$py2 = @'
import sys
sys.path.insert(0, ".")
from research import datasets as ds
print("  Running prepare('hotpotqa', limit=2000)...", flush=True)
try:
    info = ds.prepare("hotpotqa", limit=2000)
    nq = info["num_queries"]
    nc = info["num_contexts"]
    print(f"  hotpotqa prepared: {nq} queries, {nc} contexts")
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)
'@
$py2 | Out-File -FilePath "_gap3_step2.py" -Encoding utf8
python _gap3_step2.py
if ($LASTEXITCODE -ne 0) {
    Remove-Item "_gap3_step2.py" -ErrorAction SilentlyContinue
    Write-Host "  HotpotQA prepare failed. Check network connection." -ForegroundColor Red
    exit 1
}
Remove-Item "_gap3_step2.py" -ErrorAction SilentlyContinue

# Step 3: Prepare IndicQA-hi (non-fatal)
Write-Host ""
Write-Host "  [3/5] Preparing IndicQA-hi dataset..." -ForegroundColor Yellow

$py3 = @'
import sys
sys.path.insert(0, ".")
from research import datasets as ds
print("  Running prepare('indicqa', lang='hi', limit=500)...", flush=True)
try:
    info = ds.prepare("indicqa", lang="hi", limit=500)
    nq = info["num_queries"]
    nc = info["num_contexts"]
    print(f"  indicqa_hi prepared: {nq} queries, {nc} contexts")
except Exception as e:
    print(f"  WARNING: {e}")
    print("  indicqa_hi skipped -- continuing without it.")
'@
$py3 | Out-File -FilePath "_gap3_step3.py" -Encoding utf8
python _gap3_step3.py
Remove-Item "_gap3_step3.py" -ErrorAction SilentlyContinue

# Step 4: Push contexts
Write-Host ""
Write-Host "  [4/5] Copying contexts into corpus/files/research_eval/..." -ForegroundColor Yellow

$py4 = @'
import sys
sys.path.insert(0, ".")
from research import datasets as ds
for name, lang in [("hotpotqa", None), ("indicqa", "hi")]:
    try:
        copied = ds.push_contexts(name, lang)
        n = len(copied)
        print(f"  {name}: {n} files ready in corpus/files/research_eval/")
    except FileNotFoundError as e:
        print(f"  SKIP {name}: {e}")
    except Exception as e:
        print(f"  WARNING {name}: {e}")
'@
$py4 | Out-File -FilePath "_gap3_step4.py" -Encoding utf8
python _gap3_step4.py
if ($LASTEXITCODE -ne 0) {
    Remove-Item "_gap3_step4.py" -ErrorAction SilentlyContinue
    Write-Host "  Push failed. See error above." -ForegroundColor Red
    exit 1
}
Remove-Item "_gap3_step4.py" -ErrorAction SilentlyContinue

# Step 5: Ingest -- try server API first, then direct Python with correct imports
Write-Host ""
Write-Host "  [5/5] Ingesting contexts into FAISS (BGE-M3 embedding)..." -ForegroundColor Yellow
Write-Host "  This may take several minutes..." -ForegroundColor DarkGray

$ingested = $false
try {
    $body = @{ path = "corpus/files/research_eval" } | ConvertTo-Json
    $result = Invoke-RestMethod -Uri "http://localhost:8000/corpus/ingest-folder" `
                                -Method POST -Body $body -ContentType "application/json" -TimeoutSec 600
    Write-Host "  Ingested via server: $($result.chunks_added) new chunks" -ForegroundColor Green
    $ingested = $true
} catch {
    Write-Host "  /corpus/ingest-folder not available, falling back to direct Python..." -ForegroundColor Yellow
}

if (-not $ingested) {
    $py5 = @'
import sys
sys.path.insert(0, ".")
from pathlib import Path

# Correct imports matching corpus/ingest.py structure
from retrieval.embedder import MultimodalEmbedder
from corpus.ingest import ingest_folder
from config.settings import PipelineConfig

target = Path("corpus/files/research_eval")
if not target.exists():
    print("  No files found in corpus/files/research_eval/ -- push step may have been skipped")
    sys.exit(0)

files = list(target.rglob("*.txt")) + list(target.rglob("*.md"))
nf = len(files)
print(f"  Found {nf} context files to ingest", flush=True)

cfg = PipelineConfig()
embedder = MultimodalEmbedder(cfg)

print("  Calling ingest_folder('corpus/files/research_eval')...", flush=True)
results = ingest_folder(
    folder=str(target),
    embedder=embedder,
    lang="en",
    provenance_score=0.75,
    chunk_size=400,
    chunk_overlap=50,
)
print(f"  Done: text={results['text']}, image={results['image']}, errors={results['errors']}")
'@
    $py5 | Out-File -FilePath "_gap3_step5.py" -Encoding utf8
    python _gap3_step5.py
    if ($LASTEXITCODE -ne 0) {
        Remove-Item "_gap3_step5.py" -ErrorAction SilentlyContinue
        Write-Host "  Direct ingest failed. Check error above." -ForegroundColor Red
        exit 1
    }
    Remove-Item "_gap3_step5.py" -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "  GAP 3 COMPLETE -- eval contexts prepared and ingested." -ForegroundColor Green
Write-Host ""
Write-Host "  NEXT: Restart server (.\start_server.ps1) to reload the updated FAISS," -ForegroundColor Cyan
Write-Host "        then run fix_gap4_runner_config.ps1 to verify budget adherence." -ForegroundColor Cyan
Write-Host ""
