[CmdletBinding()]
param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$args = @(
    ".\prepare_portfolio_assets.py",
    "--training-run", ".\training_runs\sh17_pseudo_500_resume",
    "--dataset-dir", ".\datasets\sh17_pseudo_helmet_500"
)

if ($Clean) {
    $args += "--clean"
}

Write-Host ""
Write-Host "=== Refresh Portfolio Assets ===" -ForegroundColor Cyan
Write-Host "Project root: $projectRoot"
Write-Host "Training run: .\training_runs\sh17_pseudo_500_resume"
Write-Host "Dataset dir: .\datasets\sh17_pseudo_helmet_500"
Write-Host ""

& python @args
if ($LASTEXITCODE -ne 0) {
    throw "prepare_portfolio_assets.py failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Portfolio assets updated at .\portfolio_assets" -ForegroundColor Green
