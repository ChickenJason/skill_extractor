param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$HelpfulnessRun,
    [ValidateSet("multi_sample", "self_reflection")][string]$Variant,
    [ValidateSet("all")][string]$Scope,
    [ValidateRange(1, 2147483647)][Nullable[int]]$Samples,
    [ValidateRange(0, 2147483647)][Nullable[int]]$ReflectionRounds,
    [Nullable[double]]$Temperature,
    [Nullable[double]]$IouThreshold,
    [ValidateRange(1, 2147483647)][Nullable[int]]$Limit,
    [string]$Model,
    [ValidateRange(1, 2147483647)][Nullable[int]]$MaxTokens,
    [switch]$Resume,
    [string]$ReaggregateFrom,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateRange(1, 2147483647)][Nullable[int]]$Workers
)

$ErrorActionPreference = "Stop"
if (-not $Resume -and -not $ReaggregateFrom -and -not $HelpfulnessRun) {
    throw "New runs require -HelpfulnessRun"
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\helpfulness_interaction\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
$Optional = @{ "helpfulness-run" = $HelpfulnessRun; "variant" = $Variant;
    "scope" = $Scope; "model" = $Model; "reaggregate-from" = $ReaggregateFrom }
foreach ($Entry in $Optional.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($null -ne $Samples) { $Cli += @("--samples", "$Samples") }
if ($null -ne $Workers) { $Cli += @("--workers", "$Workers") }
if ($null -ne $ReflectionRounds) { $Cli += @("--reflection-rounds", "$ReflectionRounds") }
if ($null -ne $Limit) { $Cli += @("--limit", "$Limit") }
if ($null -ne $MaxTokens) { $Cli += @("--max-tokens", "$MaxTokens") }
if ($null -ne $Temperature) {
    $Cli += @("--temperature", ([double]$Temperature).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($null -ne $IouThreshold) {
    $Cli += @("--iou-threshold", ([double]$IouThreshold).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Helpfulness interaction failed (exit code $LASTEXITCODE)" }
