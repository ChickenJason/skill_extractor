param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$TrfRun,
    [string]$HelpfulnessRun,
    [ValidateRange(1, 2147483647)][Nullable[int]]$InteractionRounds,
    [ValidateRange(1, 2147483647)][Nullable[int]]$Limit,
    [switch]$Resume,
    [switch]$Preview,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"
if ($Preview -and $Resume) { throw "-Preview cannot be combined with -Resume" }
if (-not $Resume -and (-not $TrfRun -or -not $HelpfulnessRun)) {
    throw "New runs require both -TrfRun and -HelpfulnessRun"
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Entry = if ($Preview) { "preview.py" } else { "runner.py" }
$Runner = Join-Path $ProjectRoot "code\bidirectional_interaction\$Entry"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
if ($TrfRun) { $Cli += @("--trf-run", $TrfRun) }
if ($HelpfulnessRun) { $Cli += @("--helpfulness-run", $HelpfulnessRun) }
if ($null -ne $InteractionRounds) { $Cli += @("--interaction-rounds", "$InteractionRounds") }
if ($null -ne $Limit) { $Cli += @("--limit", "$Limit") }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Bidirectional interaction failed (exit code $LASTEXITCODE)" }
