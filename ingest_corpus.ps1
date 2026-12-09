# ============================================================
# GCP-GraphRAG++ — Knowledge Base Ingest Script
# Run this ONCE after starting the server to populate the KB
# with all benchmark corpus files and selected PDFs.
#
# Usage (from PowerShell in the GCPGraphRAG\GCPGraphRAG folder):
#   .\ingest_corpus.ps1
# Or with a custom server URL:
#   .\ingest_corpus.ps1 -ServerUrl http://localhost:8080
# ============================================================

param(
  [string]$ServerUrl = "http://localhost:8000"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$corpusRoot = Join-Path $repoRoot "gcp_graphrag\corpus\files"

Write-Host "`n=== GCP-GraphRAG++ Knowledge Base Ingest ===" -ForegroundColor Cyan
Write-Host "Server  : $ServerUrl"
Write-Host "Corpus  : $corpusRoot`n"

# ── 1. Trigger ingest for the benchmark_corpus subfolder ──────────────────
$benchmarkFolder = Join-Path $corpusRoot "benchmark_corpus"
Write-Host "[1/3] Ingesting benchmark_corpus folder..." -ForegroundColor Yellow

$body = @{ folder = $benchmarkFolder; lang = "en"; provenance_score = 0.90 } | ConvertTo-Json
try {
  $resp = Invoke-RestMethod -Uri "$ServerUrl/ingest/folder" -Method Post `
    -ContentType "application/json" -Body $body
  $r = $resp.results
  Write-Host "  ✓ benchmark_corpus: text=$($r.text) image=$($r.image) audio=$($r.audio) skipped=$($r.skipped) errors=$($r.errors)" -ForegroundColor Green
} catch {
  Write-Warning "  ✗ benchmark_corpus ingest failed: $_"
  Write-Host "  Trying individual txt files as fallback..." -ForegroundColor Yellow
  $txtFiles = Get-ChildItem -Path $benchmarkFolder -Filter "*.txt"
  foreach ($f in $txtFiles) {
    try {
      $fb = @{ folder = $f.DirectoryName; lang = "en" } | ConvertTo-Json
      # Upload each txt directly
      $form2 = @{ file = $f; lang = "en"; provenance_score = "0.90" }
      $r2 = Invoke-RestMethod -Uri "$ServerUrl/corpus/upload" -Method Post -Form $form2
      Write-Host "    ✓ $($f.Name) → $($r2.chunks_added) chunks" -ForegroundColor Green
    } catch { Write-Warning "    ✗ $($f.Name): $_" }
  }
}

# ── 2. Upload individual PDFs via /corpus/upload ──────────────────────────
$pdfs = @(
  @{ path = "Concept Notes on AI Modelling, Big Data Analytics & Biometrics for MCTE.pdf"; lang = "en" },
  @{ path = "methodology (1).pdf"; lang = "en" },
  @{ path = "uploads\Practical Intelligence_ Generative AI Toolkit for Nurse Education.pdf"; lang = "en" },
  @{ path = "SAHAYAK_Roadmap_Summary.docx"; lang = "en" }
)

Write-Host "`n[2/3] Uploading individual documents..." -ForegroundColor Yellow
foreach ($item in $pdfs) {
  $filePath = Join-Path $corpusRoot $item.path
  if (-not (Test-Path $filePath)) {
    Write-Warning "  - Skipping (not found): $($item.path)"
    continue
  }
  try {
    $form = @{
      file              = Get-Item $filePath
      lang              = $item.lang
      provenance_score  = "0.88"
    }
    $resp = Invoke-RestMethod -Uri "$ServerUrl/corpus/upload" -Method Post -Form $form
    Write-Host "  ✓ $($item.path) → $($resp.chunks_added) chunks" -ForegroundColor Green
  } catch {
    Write-Warning "  ✗ $($item.path): $_"
  }
}

# ── 3. Check corpus health ────────────────────────────────────────────────
Write-Host "`n[3/3] Corpus health check..." -ForegroundColor Yellow
try {
  $health = Invoke-RestMethod -Uri "$ServerUrl/health" -Method Get
  Write-Host "  Status     : $($health.status)" -ForegroundColor Green
  Write-Host "  Documents  : $($health.corpus_docs)"
  Write-Host "  Chunks     : $($health.corpus_chunks)"
  Write-Host "  Index dim  : $($health.index_dim)"
  Write-Host "  Embedder   : $($health.embedder)"
} catch {
  Write-Warning "  Could not reach /health: $_"
}

Write-Host "`n=== Ingest complete! Reload the Knowledge Base tab in Sutradhar. ===" -ForegroundColor Cyan
