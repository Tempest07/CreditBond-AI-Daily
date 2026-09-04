param(
    [string]$StartDate = "",
    [string]$EndDate = "",
    [switch]$FullRefresh,
    [switch]$SkipFetch,
    [string]$OutDir = 'data\dm_daily',
    [string]$ProductionModels = 'configs\production_models.json',
    [string]$Device = 'cuda',
    [string]$ModelReadyMaxMissingRatio = '0.2',
    [int]$Timeout = 60
)

$ErrorActionPreference = 'Stop'

$Root = Resolve-Path (Join-Path $PSScriptRoot '..')
Set-Location $Root

$ProductionManifest = Get-Content -LiteralPath $ProductionModels -Raw -Encoding UTF8 | ConvertFrom-Json
$ProductionEditions = @($ProductionManifest.editions)
if ($ProductionEditions.Count -ne 2) {
    throw "Production model manifest must contain two parallel editions."
}

$CredentialScript = Join-Path $PSScriptRoot 'set_dm_credentials.local.ps1'
if (Test-Path $CredentialScript) {
    . $CredentialScript
} else {
    Write-Warning 'Missing scripts\set_dm_credentials.local.ps1. Please set INNO_APP_KEY and INNO_APP_SECRET first.'
}

for ($EditionIndex = 0; $EditionIndex -lt $ProductionEditions.Count; $EditionIndex++) {
    $Edition = $ProductionEditions[$EditionIndex]
    $ProductionModelDirs = @($Edition.models)
    if ($ProductionModelDirs.Count -ne 12) {
        throw "$($Edition.display_name) must contain 12 models."
    }
    $ArgsList = @(
        '-m', 'creditbond_ai.cli', 'daily-dm-update',
        '--config', 'configs\dm_master_indicators.csv',
        '--out-dir', $OutDir,
        '--report-dir', (Join-Path $OutDir ([string]$Edition.report_dir)),
        '--model-ready-max-missing-ratio', $ModelReadyMaxMissingRatio,
        '--fallback-release-lag-days', '20',
        '--release-ledger', 'configs\dm_checkpoint_release_ledger.csv',
        '--device', $Device,
        '--timeout', $Timeout
    )
    foreach ($ModelDir in $ProductionModelDirs) {
        $ArgsList += @('--model-dir', [string]$ModelDir)
    }
    if ($StartDate) { $ArgsList += @('--start-date', $StartDate) }
    if ($EndDate) { $ArgsList += @('--end-date', $EndDate) }
    if ($FullRefresh) { $ArgsList += '--full-refresh' }
    if ($SkipFetch -or $EditionIndex -gt 0) { $ArgsList += '--skip-fetch' }
    python @ArgsList
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
