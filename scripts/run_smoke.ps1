# Quick mock-LLM smoke test verifying the end-to-end orchestration pipeline
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot
python -m pytest -q
