# Restore the authenticated production model bundle on a fresh runner.
[CmdletBinding()]
param(
    [string] $Bundle = (Join-Path $PSScriptRoot '../models/period_fit_v1.sealed'),
    [string] $Destination = (Join-Path $PSScriptRoot '../models/period_fit'),
    [string] $KeyVariable = 'CREDITBOND_PERIOD_FIT_KEY_V1'
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Destination) {
    throw "Model destination already exists: $Destination"
}
$encodedKey = [Environment]::GetEnvironmentVariable($KeyVariable)
if (-not $encodedKey) {
    throw "Missing the production model key: $KeyVariable"
}
$payload = [IO.File]::ReadAllBytes($Bundle)
$magic = [Text.Encoding]::ASCII.GetBytes('CBPF1')
if ($payload.Length -le 33 -or [Text.Encoding]::ASCII.GetString($payload,0,5) -ne 'CBPF1') {
    throw 'Invalid production model bundle.'
}
$keyBytes = [Convert]::FromBase64String($encodedKey)
$nonce = [byte[]]::new(12)
$tag = [byte[]]::new(16)
$ciphertext = [byte[]]::new($payload.Length-33)
$zip = [byte[]]::new($ciphertext.Length)
[Array]::Copy($payload,5,$nonce,0,12)
[Array]::Copy($payload,17,$tag,0,16)
[Array]::Copy($payload,33,$ciphertext,0,$ciphertext.Length)
$aes = [Security.Cryptography.AesGcm]::new($keyBytes,16)
try {
    $aes.Decrypt($nonce,$ciphertext,$tag,$zip,$magic)
    $stream = [IO.MemoryStream]::new($zip,$false)
    try {
        $archive = [IO.Compression.ZipArchive]::new($stream,[IO.Compression.ZipArchiveMode]::Read)
        try {
            [IO.Compression.ZipFileExtensions]::ExtractToDirectory($archive,$Destination)
        } finally { $archive.Dispose() }
    } finally { $stream.Dispose() }
} finally {
    $aes.Dispose()
    [Array]::Clear($keyBytes,0,$keyBytes.Length)
    [Array]::Clear($zip,0,$zip.Length)
}
