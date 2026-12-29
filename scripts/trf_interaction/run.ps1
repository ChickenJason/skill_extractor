param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$TrfRun,
    [string]$HelpfulnessRun,
    [ValidateSet("all", "evidence", "evidence_answer", "self_reflection", "multi_sample")][string]$Variant,
    [ValidateSet("both", "all", "disagree")][string]$Scope,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Limit,
    [string]$Model,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$MaxTokens,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -ge 0 })][string]$ReflectionRounds,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Samples,
    [Nullable[double]]$Temperature,
    [string]$ReaggregateFrom,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers,
    [ValidateSet("latest", "revision_focus")][string]$ReflectionWorkspace
)

$ErrorActionPreference = "Stop"
if ($ReflectionWorkspace -and ($ReaggregateFrom -or ($Variant -and $Variant -notin @("all", "self_reflection")))) {
    throw "-ReflectionWorkspace requires a self_reflection group"
}
if (-not $Resume -and -not $ReaggregateFrom) {
    if (-not $TrfRun) { throw "New runs require -TrfRun" }
    $OnlyTrf = $Variant -in @("self_reflection", "multi_sample") -and (-not $Scope -or $Scope -eq "all")
    if (-not $OnlyTrf -and -not $HelpfulnessRun) {
        throw "Evidence modes and disagree/both scopes require -HelpfulnessRun"
    }
    if ($PSBoundParameters.ContainsKey("ReflectionRounds") -and $Variant -and $Variant -notin @("all", "self_reflection")) {
        throw "-ReflectionRounds requires a self_reflection group"
    }
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\trf_interaction\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
$Optional = @{ "trf-run" = $TrfRun; "helpfulness-run" = $HelpfulnessRun;
    "variant" = $Variant; "scope" = $Scope; "model" = $Model; "reaggregate-from" = $ReaggregateFrom;
    "reflection-workspace" = $ReflectionWorkspace }
foreach ($Entry in $Optional.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($PSBoundParameters.ContainsKey("Limit")) { $Cli += @("--limit", $Limit) }
if ($PSBoundParameters.ContainsKey("Workers")) { $Cli += @("--workers", $Workers) }
if ($PSBoundParameters.ContainsKey("MaxTokens")) { $Cli += @("--max-tokens", $MaxTokens) }
if ($PSBoundParameters.ContainsKey("ReflectionRounds")) { $Cli += @("--reflection-rounds", $ReflectionRounds) }
if ($PSBoundParameters.ContainsKey("Samples")) { $Cli += @("--samples", $Samples) }
if ($null -ne $Temperature) {
    $Cli += @("--temperature", ([double]$Temperature).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "TRF interaction failed (exit code $LASTEXITCODE)" }
