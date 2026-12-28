param(
    [Parameter(Mandatory = $true)] [string]$RunId,
    [string]$InputPath,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -ge 0 })][string]$Limit,
    [switch]$Resume,
    [switch]$FailFast,
    [string]$ReaggregateFrom,
    [switch]$RepairDerived,
    [string]$ConfigPath,
    [string]$PythonExecutable = "python",
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Config = if ($ConfigPath) { $ConfigPath } else { Join-Path $ProjectRoot "config\self_annotator_qwen.json" }

if ($RepairDerived) {
    if ($ReaggregateFrom -or $Resume -or $FailFast -or $InputPath -or $Limit -or $Workers) {
        throw "-RepairDerived only accepts -RunId, -ConfigPath and -PythonExecutable."
    }
    $Arguments = @(
        (Join-Path $ProjectRoot "code\self_annotator\reaggregate.py"),
        "--config", $Config, "--repair-derived", "--run-id", $RunId
    )
} elseif ($ReaggregateFrom) {
    $Arguments = @(
        (Join-Path $ProjectRoot "code\self_annotator\reaggregate.py"),
        "--config", $Config, "--source-run-root", $ReaggregateFrom, "--run-id", $RunId
    )
} else {
    if ([string]::IsNullOrWhiteSpace($InputPath)) {
        throw "Specify -InputPath <sentence-file.json> for self-annotation, including -Resume."
    }
    $Arguments = @(
        (Join-Path $ProjectRoot "code\self_annotator\runner.py"),
        "--config", $Config, "--run-id", $RunId, "--input", $InputPath
    )
    if ($PSBoundParameters.ContainsKey("Limit")) { $Arguments += @("--limit", $Limit) }
    if ($PSBoundParameters.ContainsKey("Workers")) { $Arguments += @("--workers", $Workers) }
    if ($Resume) { $Arguments += "--resume" }
    if ($FailFast) { $Arguments += "--fail-fast" }
}

& $PythonExecutable @Arguments
if ($LASTEXITCODE -ne 0) { throw "Self annotator failed (exit code $LASTEXITCODE)" }
