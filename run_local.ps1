# One command, local: tests, then the suite on a local Ollama model, then judge calibration.
#   powershell -ExecutionPolicy Bypass -File run_local.ps1 -Model qwen3:14b
# Without a model: powershell -File run_local.ps1 -Scripted
param([string]$Model = "qwen3:14b", [switch]$Scripted)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -m unittest discover -s tests
if ($LASTEXITCODE -ne 0) { exit 1 }
if ($Scripted) {
  python -m harness run --agent scripted:reference --judge scripted:judge_strict --out runs/reference
  python -m harness run --agent scripted:sloppy --judge scripted:judge_lenient --out runs/sloppy
  python -m harness compare baselines/reference runs/sloppy
  exit 0
}
$tag = $Model -replace ':', '_'
python -m harness run --agent "ollama:$Model" --judge "ollama:$Model" --live --out "runs/$tag" --max-episodes 200
python -m harness calibrate --judge "ollama:$Model" --live
python -m harness compare baselines/reference "runs/$tag"
