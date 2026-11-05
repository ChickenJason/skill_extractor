param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [Parameter(Mandatory = $true)][Alias("DemoInput")][string]$ExampleSet,
    [Parameter(Mandatory = $true)][Alias("QueryInput")][string]$TestSet,
    [Parameter(Mandatory = $true)][string]$Decisions,
    [Parameter(Mandatory = $true)][string]$TrfInput,
    [Parameter(Mandatory = $true)][string]$TrfEmbeddings,
    [string]$DemoEmbeddings,
    [string]$QueryEmbeddings,
    [int]$Neighbors = 50,
    [int]$Examples = 16,
    [int]$TrfTopK = 5,
    [ValidateSet("exact_votes", "span_f1", "span_jaccard")][string]$RankingRule = "exact_votes",
    [string]$UncertaintyAudit,
    [Nullable[int]]$Limit,
    [string]$Model,
    [string]$Config,
    [switch]$DryRun,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\trf_inference\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @(
    "--run-id", $RunId,
    "--example-set", $ExampleSet,
    "--test-set", $TestSet,
    "--decisions", $Decisions,
    "--trf-input", $TrfInput,
    "--trf-embeddings", $TrfEmbeddings,
    "--neighbors", "$Neighbors",
    "--examples", "$Examples",
    "--trf-top-k", "$TrfTopK",
    "--ranking-rule", $RankingRule
)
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
if ($DryRun) { $Cli += "--dry-run" }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }

& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "TRF inference failed (exit code $LASTEXITCODE)" }
