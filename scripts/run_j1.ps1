# Milestone 1 campaign: DS-CNN, seeds 0-2, float + int8 QAT.
# Skips a seed whose result file already exists, so it can be restarted after
# an interruption without redoing finished seeds.
#   powershell -NoProfile -File scripts\run_j1.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force results\j1\logs | Out-Null
foreach ($seed in 0, 1, 2) {
    if (Test-Path "results\j1\dscnn_seed$seed.json") {
        "seed $seed already done, skipped" | Add-Content results\j1\logs\campaign.log
        continue
    }
    "seed $seed started $(Get-Date -Format s)" | Add-Content results\j1\logs\campaign.log
    # cmd does the redirection: PowerShell 5.1 would write the log as UTF-16
    # and wrap every stderr line in an error record.
    cmd /c ".venv\Scripts\python.exe -u scripts\train_dscnn.py --seed $seed > results\j1\logs\seed$seed.log 2>&1"
    if ($LASTEXITCODE -ne 0) {
        "seed $seed FAILED (exit $LASTEXITCODE) $(Get-Date -Format s)" | Add-Content results\j1\logs\campaign.log
        exit 1
    }
    "seed $seed finished $(Get-Date -Format s)" | Add-Content results\j1\logs\campaign.log
}
"campaign done $(Get-Date -Format s)" | Add-Content results\j1\logs\campaign.log
