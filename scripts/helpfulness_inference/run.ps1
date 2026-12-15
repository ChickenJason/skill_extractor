param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$ExampleSet,
    [Parameter(Mandatory = $true)][string]$TestSet,
    [string]$Decisions,
    [string]$RetrievalInput,
    [string]$DemoEmbeddings,
    [string]$QueryEmbeddings,
    [Nullable[int]]$Neighbors,
    [Nullable[int]]$Examples,
    [ValidateSet("exact_votes", "span_f1", "span_jaccard")][string]$RankingRule,
    [string]$UncertaintyAudit,
    [Nullable[int]]$Limit,
    [string]$Model,
    [Nullable[int]]$MaxTokens,
    [string]$Config,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateRange(1, 2147483647)][Nullable[int]]$Workers
)

$ErrorActionPreference = "Stop"
if (-not $RetrievalInput -and -not $ExampleSet) {
    throw "Raw retrieval requires -ExampleSet"
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\helpfulness_inference\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId, "--test-set", $TestSet)
$OptionalPaths = @{
    "example-set" = $ExampleSet
    "decisions" = $Decisions
    "retrieval-input" = $RetrievalInput
    "demo-embeddings" = $DemoEmbeddings
    "query-embeddings" = $QueryEmbeddings
    "config" = $Config
    "model" = $Model
    "uncertainty-audit" = $UncertaintyAudit
}
foreach ($Entry in $OptionalPaths.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($null -ne $Neighbors) { $Cli += @("--neighbors", "$Neighbors") }
if ($null -ne $Examples) { $Cli += @("--examples", "$Examples") }
if ($RankingRule) { $Cli += @("--ranking-rule", $RankingRule) }
if ($null -ne $Limit) { $Cli += @("--limit", "$Limit") }
if ($null -ne $Workers) { $Cli += @("--workers", "$Workers") }
if ($null -ne $MaxTokens) { $Cli += @("--max-tokens", "$MaxTokens") }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }

& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Helpfulness inference failed (exit code $LASTEXITCODE)" }
