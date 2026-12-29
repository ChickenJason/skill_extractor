param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$HelpfulnessRun,
    [ValidateSet("multi_sample", "self_reflection")][string]$Variant,
    [ValidateSet("all")][string]$Scope,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Samples,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -ge 0 })][string]$ReflectionRounds,
    [Nullable[double]]$Temperature,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Limit,
    [string]$Model,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$MaxTokens,
    [switch]$Resume,
    [string]$ReaggregateFrom,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers,
    [ValidateSet("latest", "revision_focus")][string]$ReflectionWorkspace
)

$ErrorActionPreference = "Stop"
if ($ReflectionWorkspace -and ($ReaggregateFrom -or $Variant -eq "multi_sample" -or
    (-not $Resume -and $Variant -ne "self_reflection"))) {
    throw "-ReflectionWorkspace requires -Variant self_reflection"
}
if (-not $Resume -and -not $ReaggregateFrom -and -not $HelpfulnessRun) {
    throw "New runs require -HelpfulnessRun"
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\helpfulness_interaction\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
$Optional = @{ "helpfulness-run" = $HelpfulnessRun; "variant" = $Variant;
    "scope" = $Scope; "model" = $Model; "reaggregate-from" = $ReaggregateFrom;
    "reflection-workspace" = $ReflectionWorkspace }
foreach ($Entry in $Optional.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($PSBoundParameters.ContainsKey("Samples")) { $Cli += @("--samples", $Samples) }
if ($PSBoundParameters.ContainsKey("Workers")) { $Cli += @("--workers", $Workers) }
if ($PSBoundParameters.ContainsKey("ReflectionRounds")) { $Cli += @("--reflection-rounds", $ReflectionRounds) }
if ($PSBoundParameters.ContainsKey("Limit")) { $Cli += @("--limit", $Limit) }
if ($PSBoundParameters.ContainsKey("MaxTokens")) { $Cli += @("--max-tokens", $MaxTokens) }
if ($null -ne $Temperature) {
    $Cli += @("--temperature", ([double]$Temperature).ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }
& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Helpfulness interaction failed (exit code $LASTEXITCODE)" }
