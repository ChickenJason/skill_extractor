param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$SourcesConfig,
    [string]$Model,
    [Nullable[double]]$Temperature,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$MaxTokens,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Limit,
    [switch]$Preview,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    # Validate the original text before PowerShell can round a fractional value.
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers
)

$ErrorActionPreference = "Stop"
if ($Preview -and $Resume) { throw "-Preview cannot be combined with -Resume" }
if (-not $Resume -and -not $SourcesConfig) { throw "New runs require -SourcesConfig" }
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Entry = if ($Preview) { "preview.py" } else { "runner.py" }
$Runner = Join-Path $ProjectRoot "code\fusion_agent\$Entry"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
if ($SourcesConfig) { $Cli += @("--sources-config", $SourcesConfig) }
if ($Model) { $Cli += @("--model", $Model) }
if ($null -ne $Temperature) {
    $Cli += @("--temperature", ([double]$Temperature).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($PSBoundParameters.ContainsKey("MaxTokens")) { $Cli += @("--max-tokens", $MaxTokens) }
if ($PSBoundParameters.ContainsKey("Limit")) { $Cli += @("--limit", $Limit) }
if ($PSBoundParameters.ContainsKey("Workers")) { $Cli += @("--workers", $Workers) }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Fusion failed (exit code $LASTEXITCODE)" }
