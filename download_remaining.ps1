# GCPGraphRAG++ -- Download remaining eval datasets
# Run from: D:\Harshverdhan\GCPGraphRAG\GCPGraphRAG

Set-Location "D:\Harshverdhan\GCPGraphRAG\GCPGraphRAG"

# == 0. HotpotQA: copy from _raw ==
Write-Host "=== 0. HotpotQA ===" -ForegroundColor Cyan
$src = "eval\hotpotqa\_raw\hotpot_dev_distractor_v1.json"
$dst = "eval\hotpotqa\hotpot_dev_distractor_v1.json"
if (Test-Path $src) {
    Copy-Item $src $dst -Force
    Write-Host "  OK: copied $src -> $dst"
} else {
    Write-Host "  SKIP: _raw not found at $src"
}

# == 1. MuSiQue ==
Write-Host "`n=== 1. MuSiQue ===" -ForegroundColor Cyan
pip install gdown --quiet
python scripts\dl_musique.py

# == 2. IndicQA (bn, ta, te, as) ==
Write-Host "`n=== 2. IndicQA ===" -ForegroundColor Cyan
python scripts\dl_indicqa.py

# == 3. Spoken-IndicQA ==
Write-Host "`n=== 3. Spoken-IndicQA ===" -ForegroundColor Cyan
python scripts\dl_spoken.py

Write-Host "`n=== All done ===" -ForegroundColor Green
Write-Host "Still manual:"
Write-Host "  DocVQA val_v1.0.json -> register at https://www.docvqa.org/datasets"
Write-Host "  eval\heldout\held_out_test.jsonl -> add 420 real Q-A pairs from your corpus"
