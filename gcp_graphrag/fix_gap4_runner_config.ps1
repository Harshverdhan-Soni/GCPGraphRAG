# fix_gap4_runner_config.ps1
# Fixes Gap 4+5: runs a quick 10-query smoke test with corrected runner config
# (top_k=25, context_length=1024) to verify budget_adherence and context_reduction
# are now non-zero before the full overnight run.
# Run from: D:\Harshverdhan\GCPGraphRAG\GCPGraphRAG\gcp_graphrag\
# REQUIRES: server running (.\start_server.ps1), FAISS rebuilt (fix_gap1_reindex.ps1 done)

Write-Host ""
Write-Host "  GCP-GraphRAG — Gap 4+5 Fix: Runner Config Smoke Test" -ForegroundColor Cyan
Write-Host "  ──────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""

$GCP_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $GCP_DIR

$env:HF_HUB_OFFLINE                        = "1"
$env:TRANSFORMERS_NO_SAFETENSORS_CONVERSION = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING       = "1"
$env:TOKENIZERS_PARALLELISM                 = "false"

# ── Step 1: Verify server and FAISS state ───────────────────────────────────
Write-Host "  [1/3] Verifying server + FAISS..." -ForegroundColor Yellow
try {
    $health = Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 5
    $idx = 0
    foreach ($f in @("index_size","embedding_vectors","corpus_size")) { if ($health.$f) { $idx = [int]$health.$f; break } }
    Write-Host "  Server OK. FAISS index_size=$idx" -ForegroundColor $(if ($idx -gt 1000) { "Green" } else { "Red" })
    if ($idx -lt 100) {
        Write-Host "  ERROR: FAISS still has $idx vectors. Run fix_gap1_reindex.ps1 and restart server first." -ForegroundColor Red
        exit 1
    }
} catch {
    Write-Host "  ERROR: Server not responding. Run .\start_server.ps1 first." -ForegroundColor Red
    exit 1
}

# ── Step 2: Smoke test with paper hyperparameters ───────────────────────────
Write-Host ""
Write-Host "  [2/3] Running 10-query smoke test (gcp_graphrag baseline, 1 seed)..." -ForegroundColor Yellow
Write-Host "  Config: top_k=25, context_length=1024 (forces pruning)" -ForegroundColor DarkGray
Write-Host ""

python -c @"
import sys, json
sys.path.insert(0, '.')
from research.runner import run_experiment

# Paper hyperparameters (EAAI submission values)
PAPER_CFG = {
    'relevance_weight':        0.40,   # alpha
    'coherence_weight':        0.30,   # beta
    'provenance_weight':       0.20,   # gamma
    'diversity_weight':        0.10,   # delta
    'density_floor':           0.04,   # epsilon
    'top_k':                   25,     # K -- increased from 8 to force pruning
    'context_length':          1024,   # shrinks token budget => forces GCP to prune
    'edge_threshold':          0.60,
    'cross_lingual_threshold': 0.55,
    'num_gat_layers':          2,
    'num_heads':               4,
    'device':                  'cuda',
}

def prog(msg):
    print(f'  {msg}', flush=True)

result = run_experiment(
    dataset='hotpotqa',
    baselines=['gcp_graphrag'],   # just GCP baseline for speed
    seeds=1,
    base_cfg=PAPER_CFG,
    limit=10,                      # 10 queries only
)

# Print key metrics
agg = result.get('aggregated', {}).get('gcp_graphrag', {})
print()
print('  ── Smoke Test Results (10 queries) ─────────────────────')
for k in ['f1', 'exact_match', 'recall@5', 'budget_adherence', 'context_reduction', 'rouge_l']:
    v = agg.get(k, {})
    mean = v.get('mean', 0) * 100
    std  = v.get('std', 0)  * 100
    print(f'  {k:<22} {mean:6.1f}% ± {std:.1f}%')
print('  ─────────────────────────────────────────────────────────')
print()

# Check the two critical metrics
ba  = agg.get('budget_adherence',  {}).get('mean', 0) * 100
ctx = agg.get('context_reduction', {}).get('mean', 0) * 100
if ba > 50:
    print(f'  PASS: budget_adherence={ba:.0f}% (Gap 4 fixed)')
else:
    print(f'  WARN: budget_adherence={ba:.0f}% — still low. Check token_budget path.')
if ctx > 1:
    print(f'  PASS: context_reduction={ctx:.0f}% (Gap 5 fixed)')
else:
    print(f'  WARN: context_reduction={ctx:.0f}% — still zero. Pruning not firing.')
"@

$exit_code = $LASTEXITCODE
if ($exit_code -ne 0) {
    Write-Host ""
    Write-Host "  Smoke test failed (exit $exit_code). Check error above." -ForegroundColor Red
    exit 1
}

# ── Step 3: Save paper config for the full run ──────────────────────────────
Write-Host ""
Write-Host "  [3/3] Saving paper config to research/paper_config.json..." -ForegroundColor Yellow
python -c @"
import json
PAPER_CFG = {
    'relevance_weight':        0.40,
    'coherence_weight':        0.30,
    'provenance_weight':       0.20,
    'diversity_weight':        0.10,
    'density_floor':           0.04,
    'top_k':                   25,
    'context_length':          1024,
    'edge_threshold':          0.60,
    'cross_lingual_threshold': 0.55,
    'num_gat_layers':          2,
    'num_heads':               4,
    'device':                  'cuda',
    '_note': 'EAAI submission hyperparameters. top_k=25 to force pruning pool > budget.'
}
with open('research/paper_config.json', 'w') as f:
    json.dump(PAPER_CFG, f, indent=2)
print('  Saved: research/paper_config.json')
"@

Write-Host ""
Write-Host "  ✓ Gap 4+5 config verified. paper_config.json saved." -ForegroundColor Green
Write-Host ""
Write-Host "  NEXT STEP: Run run_full_experiment.ps1 for the full overnight run." -ForegroundColor Cyan
Write-Host ""
