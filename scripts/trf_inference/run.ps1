param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$ExampleSet,
    [string]$TestSet,
    [string]$Decisions,
    [string]$QueryDecisions,
    [string]$TrfInput,
    [string]$TrfEmbeddings,
    [string]$DemoEmbeddings,
    [string]$QueryEmbeddings,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Neighbors,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Examples,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$TrfTopK,
    [ValidateSet("exact_votes", "span_f1", "span_jaccard")][string]$RankingRule,
    [string]$RetrievalInput,
    [string]$UncertaintyAudit,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Limit,
    [string]$Model,
    [string]$Config,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers
)

$ErrorActionPreference = "Stop"
if (-not $Resume) {
    if (-not $TestSet -or -not $TrfInput -or -not $TrfEmbeddings) {
        throw "New runs require -TestSet, -TrfInput, and -TrfEmbeddings"
    }
    if (-not $RetrievalInput -and (-not $ExampleSet -or -not $Decisions)) {
        throw "Raw retrieval requires -ExampleSet and -Decisions"
    }
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\trf_inference\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
if ($TestSet) { $Cli += @("--test-set", $TestSet) }
if ($TrfInput) { $Cli += @("--trf-input", $TrfInput) }
if ($TrfEmbeddings) { $Cli += @("--trf-embeddings", $TrfEmbeddings) }
if ($PSBoundParameters.ContainsKey("TrfTopK")) { $Cli += @("--trf-top-k", $TrfTopK) }
if ($ExampleSet) { $Cli += @("--example-set", $ExampleSet) }
if ($Decisions) { $Cli += @("--decisions", $Decisions) }
if ($PSBoundParameters.ContainsKey("Neighbors")) { $Cli += @("--neighbors", $Neighbors) }
if ($PSBoundParameters.ContainsKey("Examples")) { $Cli += @("--examples", $Examples) }
if ($RankingRule) { $Cli += @("--ranking-rule", $RankingRule) }
if ($RetrievalInput) { $Cli += @("--retrieval-input", $RetrievalInput) }
$OptionalPaths = @{
    "query-decisions" = $QueryDecisions
    "demo-embeddings" = $DemoEmbeddings
    "query-embeddings" = $QueryEmbeddings
    "config" = $Config
    "model" = $Model
    "uncertainty-audit" = $UncertaintyAudit
}
foreach ($Entry in $OptionalPaths.GetEnumerator()) {
    if ($Entry.Value) { $Cli += @("--$($Entry.Key)", $Entry.Value) }
}
if ($PSBoundParameters.ContainsKey("Limit")) { $Cli += @("--limit", $Limit) }
if ($PSBoundParameters.ContainsKey("Workers")) { $Cli += @("--workers", $Workers) }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }

& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "TRF inference failed (exit code $LASTEXITCODE)" }
