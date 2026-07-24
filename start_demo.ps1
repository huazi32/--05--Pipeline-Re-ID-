[CmdletBinding()]
param(
    [ValidateSet("mock", "real")]
    [string]$Mode = "real",

    [int]$Port = 8767,

    [string]$Output = "",

    [switch]$DashboardOnly,

    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if (-not $Output) {
    if ($Mode -eq "real") {
        $Output = ".\output_real"
    } else {
        $Output = ".\output"
    }
}

$modelPath = ".\models\iam-tsr-yolov8n-helmet-detection\best.pt"
$dashboardUrl = "http://127.0.0.1:$Port"

Write-Host ""
Write-Host "=== Security Agent Demo Launcher ===" -ForegroundColor Cyan
Write-Host "Project root: $projectRoot"
Write-Host "Mode: $Mode"
Write-Host "Output: $Output"
Write-Host "Dashboard: $dashboardUrl"
Write-Host ""

if (-not $DashboardOnly) {
    if ($Mode -eq "real") {
        $runArgs = @(
            ".\run_demo.py",
            "--stream", ".\sample_media\real_demo\tiles",
            "--source-type", "image_dir",
            "--detector-backend", "ultralytics",
            "--model-path", $modelPath,
            "--output", $Output
        )
    } else {
        $runArgs = @(
            ".\run_demo.py",
            "--output", $Output
        )
    }

    Write-Host "Generating demo data..." -ForegroundColor Yellow
    & python @runArgs
    if ($LASTEXITCODE -ne 0) {
        throw "run_demo.py failed with exit code $LASTEXITCODE"
    }
    Write-Host ""
}

if ($OpenBrowser) {
    Start-Process $dashboardUrl
}

Write-Host "Starting dashboard server. Press Ctrl+C to stop." -ForegroundColor Green
& python .\serve_dashboard.py --port $Port --output $Output
exit $LASTEXITCODE
