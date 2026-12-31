param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$TrfRun,
    [string]$HelpfulnessRun,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$InteractionRounds,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Limit,
    [switch]$Resume,
    [switch]$Preview,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    # Validate before integer conversion so PowerShell cannot round fractional limits.
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers,
    [ValidateSet("latest", "revision_focus")][string]$InteractionWorkspace
)

$ErrorActionPreference = "Stop"
if ($Preview -and $Resume) { throw "-Preview cannot be combined with -Resume" }
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Entry = if ($Preview) { "preview.py" } else { "runner.py" }
$Runner = Join-Path $ProjectRoot "code\bidirectional_interaction\$Entry"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
if ($TrfRun) { $Cli += @("--trf-run", $TrfRun) }
if ($HelpfulnessRun) { $Cli += @("--helpfulness-run", $HelpfulnessRun) }
if ($PSBoundParameters.ContainsKey("InteractionRounds")) { $Cli += @("--interaction-rounds", $InteractionRounds) }
if ($InteractionWorkspace) { $Cli += @("--interaction-workspace", $InteractionWorkspace) }
if ($PSBoundParameters.ContainsKey("Limit")) { $Cli += @("--limit", $Limit) }
if ($PSBoundParameters.ContainsKey("Workers")) { $Cli += @("--workers", $Workers) }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Bidirectional interaction failed (exit code $LASTEXITCODE)" }
