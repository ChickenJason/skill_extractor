param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$TrfRun,
    [string]$HelpfulnessRun,
    [ValidateSet("all", "evidence", "evidence_answer", "self_reflection", "multi_sample")][string]$Variant,
    [ValidateSet("both", "all", "disagree")][string]$Scope,
    [Nullable[int]]$Limit,
    [string]$Model,
    [Nullable[int]]$MaxTokens,
    [ValidateRange(0, 2147483647)][Nullable[int]]$ReflectionRounds,
    [ValidateRange(1, 2147483647)][Nullable[int]]$Samples,
    [Nullable[double]]$Temperature,
    [Nullable[double]]$IouThreshold,
    [string]$ReaggregateFrom,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateRange(1, 2147483647)][Nullable[int]]$Workers
)

$ErrorActionPreference = "Stop"
if (-not $Resume -and -not $ReaggregateFrom) {
    if (-not $TrfRun) { throw "New runs require -TrfRun" }
    $OnlyTrf = $Variant -in @("self_reflection", "multi_sample") -and (-not $Scope -or $Scope -eq "all")
    if (-not $OnlyTrf -and -not $HelpfulnessRun) {
        throw "Evidence modes and disagree/both scopes require -HelpfulnessRun"
    }
    if ($null -ne $ReflectionRounds -and $Variant -and $Variant -notin @("all", "self_reflection")) {
        throw "-ReflectionRounds requires a self_reflection group"
    }
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\trf_interaction\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
$Optional = @{ "trf-run" = $TrfRun; "helpfulness-run" = $HelpfulnessRun;
    "variant" = $Variant; "scope" = $Scope; "model" = $Model; "reaggregate-from" = $ReaggregateFrom }
foreach ($Entry in $Optional.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($null -ne $Limit) { $Cli += @("--limit", "$Limit") }
if ($null -ne $Workers) { $Cli += @("--workers", "$Workers") }
if ($null -ne $MaxTokens) { $Cli += @("--max-tokens", "$MaxTokens") }
if ($null -ne $ReflectionRounds) { $Cli += @("--reflection-rounds", "$ReflectionRounds") }
if ($null -ne $Samples) { $Cli += @("--samples", "$Samples") }
if ($null -ne $Temperature) {
    $Cli += @("--temperature", ([double]$Temperature).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($null -ne $IouThreshold) {
    $Cli += @("--iou-threshold", ([double]$IouThreshold).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "TRF interaction failed (exit code $LASTEXITCODE)" }
