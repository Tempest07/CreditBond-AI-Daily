param(
    [string]$To = "yuweiqian@cib.com.cn",
    [string]$Report = "",
    [string]$JsonReport = "",
    [string[]]$Pdf = @(),
    [string]$Subject = "",
    [switch]$DryRun,
    [string]$DataDir = "data\dm_daily_master_curve_2020",
    [string]$PdfDir = "output\daily_reports",
    [string[]]$EditionJson = @(),
    [string]$ReceiptOut = ""
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$manifest = Get-Content -LiteralPath "configs\production_models.json" -Encoding UTF8 -Raw | ConvertFrom-Json
$editions = @($manifest.editions)
$primary = @($editions | Where-Object { $_.key -eq $manifest.email_primary })
if ($editions.Count -ne 2 -or $primary.Count -ne 1) { throw "Expected exactly two configured report editions." }
if (-not $JsonReport) {
    $JsonReport = Join-Path (Join-Path $DataDir $primary[0].report_dir) "daily_dm_update_report.json"
}
if (-not $Report) { $Report = [System.IO.Path]::ChangeExtension($JsonReport, ".html") }
if (-not (Test-Path -LiteralPath $JsonReport -PathType Leaf)) { throw "Missing primary report: $JsonReport" }
$issue = (Get-Content -LiteralPath $JsonReport -Encoding UTF8 -Raw | ConvertFrom-Json).signal_date
if (-not $issue) { throw "The selected report has no previous-close issue date." }
if (-not $EditionJson.Count) {
    $EditionJson = @($editions | ForEach-Object {
        Join-Path (Join-Path $DataDir $_.report_dir) "daily_dm_update_report.json"
    })
}
if (-not $Pdf.Count) {
    $Pdf = @($editions | ForEach-Object { Join-Path $PdfDir "creditbond_ai_daily_${issue}_$($_.key).pdf" })
}
if ($EditionJson.Count -ne 2 -or $Pdf.Count -ne 2) {
    throw "One email requires both accepted edition JSONs and both accepted PDFs."
}
foreach ($path in (@($Report) + $EditionJson + $Pdf)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing accepted report artifact: $path" }
}

$CredentialScript = Join-Path $PSScriptRoot "set_resend_credentials.local.ps1"
if (Test-Path -LiteralPath $CredentialScript) { . $CredentialScript }
if (-not $DryRun -and (-not $env:RESEND_API_KEY -or $env:RESEND_API_KEY -like "*xxxxxxxx*")) {
    throw "Set RESEND_API_KEY in the environment or scripts\set_resend_credentials.local.ps1."
}
$sender = $env:RESEND_FROM
if (-not $sender -or $sender -like "*your-verified-domain*") {
    if ($DryRun) { $sender = "preview@example.invalid" }
    else { throw "Set RESEND_FROM in the environment or scripts\set_resend_credentials.local.ps1." }
}

$ArgsList = @("scripts\send_daily_report_resend.py", "--to", $To, "--from-email", $sender,
              "--json-report", $JsonReport, "--report", $Report)
foreach ($json in $EditionJson) { $ArgsList += @("--edition-json", $json) }
foreach ($file in $Pdf) { $ArgsList += @("--pdf", $file) }
if ($Subject) { $ArgsList += @("--subject", $Subject) }
if ($ReceiptOut) { $ArgsList += @("--receipt-out", $ReceiptOut) }
if ($DryRun) { $ArgsList += "--dry-run" }

python @ArgsList
exit $LASTEXITCODE
