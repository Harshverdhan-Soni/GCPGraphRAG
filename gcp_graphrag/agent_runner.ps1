# Watcher: runs *.ps1 files that Claude drops into agent\queue, one at a time, inside this folder
# with the project venv active. Output goes to agent\logs\<name>.log; agent\logs\<name>.status holds
# RUNNING, then DONE:<exit code>. Stop it any time with Ctrl+C. It only ever runs files from agent\queue.
$root  = $PSScriptRoot
$queue = Join-Path $root "agent\queue"
$logs  = Join-Path $root "agent\logs"
$done  = Join-Path $root "agent\done"
New-Item -ItemType Directory -Force -Path $queue, $logs, $done | Out-Null
Set-Location $root
& (Join-Path $root "venv\Scripts\Activate.ps1")
Write-Host "Watcher running. Queue: $queue   (Ctrl+C to stop)" -ForegroundColor Green
while ($true) {
    $job = Get-ChildItem -Path $queue -Filter *.ps1 -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
    if ($job) {
        $name = $job.BaseName
        $log  = Join-Path $logs "$name.log"
        $stat = Join-Path $logs "$name.status"
        Set-Content -Path $stat -Value "RUNNING"
        Write-Host "[$(Get-Date -Format HH:mm:ss)] running $name" -ForegroundColor Cyan
        try {
            & powershell -NoProfile -ExecutionPolicy Bypass -Command "& { . '$($root)\venv\Scripts\Activate.ps1'; Set-Location '$root'; & '$($job.FullName)' }" *>&1 | Tee-Object -FilePath $log
            $code = $LASTEXITCODE
        } catch { $_ | Out-File -Append $log; $code = 1 }
        Set-Content -Path $stat -Value "DONE:$code"
        Move-Item -Force $job.FullName (Join-Path $done $job.Name)
        Write-Host "[$(Get-Date -Format HH:mm:ss)] finished $name (exit $code)" -ForegroundColor Cyan
    } else { Start-Sleep -Seconds 3 }
}
