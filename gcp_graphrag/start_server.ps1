# start_server.ps1 — 64GB RAM + 8GB GPU Configuration
# Run: powershell -ExecutionPolicy Bypass -File .\start_server.ps1

Write-Host ""
Write-Host "  GCP-GraphRAG — High Performance Configuration" -ForegroundColor Cyan
Write-Host "  ─────────────────────────────────────────────" -ForegroundColor DarkGray

# ── HuggingFace offline mode (use cached models) ─────────────────────────────
$env:HF_HUB_OFFLINE                        = "1"
$env:TRANSFORMERS_NO_SAFETENSORS_CONVERSION = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING       = "1"
$env:TOKENIZERS_PARALLELISM                 = "false"

# ── Generation ────────────────────────────────────────────────────────────────
# Options (all run well on 8GB GPU):
#   mistral        — 7B, excellent quality, fast on GPU  ← DEFAULT
#   llama3         — 8B, highest quality
#   phi3:medium    — 14B (needs >8GB VRAM) — use if you have 12GB+
#   phi3:mini      — 3.8B, faster
#   deepseek-r1    — reasoning model (experimental)
$env:USE_REAL_GENERATOR = "1"
$env:GENERATOR_BACKEND  = "ollama"
$env:OLLAMA_MODEL       = "mistral"
$env:OLLAMA_NUM_GPU     = "1"        # Use GPU for generation

Write-Host ""
Write-Host "  Embedding  : BAAI/bge-m3  (SOTA multilingual, 1024-dim, GPU)" -ForegroundColor Green
Write-Host "  Generation : $($env:OLLAMA_MODEL) via Ollama (GPU-accelerated)" -ForegroundColor Green
Write-Host "  Device     : CUDA (8GB GPU)" -ForegroundColor Green
Write-Host ""

# ── Start Ollama if not running ────────────────────────────────────────────────
$ollamaRunning = $false
try {
    Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 | Out-Null
    $ollamaRunning = $true
} catch { $ollamaRunning = $false }

if ($ollamaRunning) {
    Write-Host "  Ollama     : running ✓" -ForegroundColor Green
} else {
    Write-Host "  Ollama     : starting..." -ForegroundColor Yellow
    Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 4
    Write-Host "  Ollama     : started ✓" -ForegroundColor Green
}

Write-Host ""
Write-Host "  API  : http://localhost:8000" -ForegroundColor Cyan
Write-Host "  UI   : http://localhost:3000" -ForegroundColor Cyan
Write-Host "  Docs : http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host ""

python -m uvicorn server:app --reload --port 8000
