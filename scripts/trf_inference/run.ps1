param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$ExampleSet,
    [Parameter(Mandatory = $true)][string]$TestSet,
    [string]$Decisions,
    [Parameter(Mandatory = $true)][string]$TrfInput,
    [Parameter(Mandatory = $true)][string]$TrfEmbeddings,
    [string]$DemoEmbeddings,
    [string]$QueryEmbeddings,
    [Nullable[int]]$Neighbors,
    [Nullable[int]]$Examples,
    [int]$TrfTopK = 5,
    [ValidateSet("exact_votes", "span_f1", "span_jaccard")][string]$RankingRule,
    [string]$RetrievalInput,
    [string]$UncertaintyAudit,
    [Nullable[int]]$Limit,
    [string]$Model,
    [string]$Config,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateRange(1, 2147483647)][Nullable[int]]$Workers
)

$ErrorActionPreference = "Stop"
if (-not $RetrievalInput -and (-not $ExampleSet -or -not $Decisions)) {
    throw "Raw retrieval requires -ExampleSet and -Decisions"
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\trf_inference\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @(
    "--run-id", $RunId,
    "--test-set", $TestSet,
    "--trf-input", $TrfInput,
    "--trf-embeddings", $TrfEmbeddings,
    "--trf-top-k", "$TrfTopK"
)
if ($ExampleSet) { $Cli += @("--example-set", $ExampleSet) }
if ($Decisions) { $Cli += @("--decisions", $Decisions) }
if ($null -ne $Neighbors) { $Cli += @("--neighbors", "$Neighbors") }
if ($null -ne $Examples) { $Cli += @("--examples", "$Examples") }
if ($RankingRule) { $Cli += @("--ranking-rule", $RankingRule) }
if ($RetrievalInput) { $Cli += @("--retrieval-input", $RetrievalInput) }
$OptionalPaths = @{
    "demo-embeddings" = $DemoEmbeddings
    "query-embeddings" = $QueryEmbeddings
    "config" = $Config
    "model" = $Model
    "uncertainty-audit" = $UncertaintyAudit
}
foreach ($Entry in $OptionalPaths.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($null -ne $Limit) { $Cli += @("--limit", "$Limit") }
if ($null -ne $Workers) { $Cli += @("--workers", "$Workers") }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }

& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "TRF inference failed (exit code $LASTEXITCODE)" }
