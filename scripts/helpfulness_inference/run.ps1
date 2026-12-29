param(
    [Parameter(Mandatory = $true)][string]$RunId,
    [string]$ExampleSet,
    [string]$TestSet,
    [string]$Decisions,
    [string]$QueryDecisions,
    [string]$RetrievalInput,
    [string]$DemoEmbeddings,
    [string]$QueryEmbeddings,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Neighbors,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Examples,
    [ValidateSet("exact_votes", "span_f1", "span_jaccard")][string]$RankingRule,
    [string]$UncertaintyAudit,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Limit,
    [string]$Model,
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$MaxTokens,
    [string]$Config,
    [switch]$Resume,
    [switch]$NoProgress,
    [string]$PythonExecutable = "python",
    [ValidateScript({ $_ -match '^[0-9]+$' -and [int]$_ -gt 0 })][string]$Workers
)

$ErrorActionPreference = "Stop"
if (-not $Resume) {
    if (-not $TestSet) {
        throw "New runs require -TestSet"
    }
    if (-not $RetrievalInput -and (-not $ExampleSet -or -not $Decisions)) {
        throw "Raw retrieval requires -ExampleSet and -Decisions"
    }
}
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$Runner = Join-Path $ProjectRoot "code\helpfulness_inference\runner.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$Cli = @("--run-id", $RunId)
if ($TestSet) { $Cli += @("--test-set", $TestSet) }
$OptionalPaths = @{
    "query-decisions" = $QueryDecisions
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
if ($PSBoundParameters.ContainsKey("Neighbors")) { $Cli += @("--neighbors", $Neighbors) }
if ($PSBoundParameters.ContainsKey("Examples")) { $Cli += @("--examples", $Examples) }
if ($RankingRule) { $Cli += @("--ranking-rule", $RankingRule) }
if ($PSBoundParameters.ContainsKey("Limit")) { $Cli += @("--limit", $Limit) }
if ($PSBoundParameters.ContainsKey("Workers")) { $Cli += @("--workers", $Workers) }
if ($PSBoundParameters.ContainsKey("MaxTokens")) { $Cli += @("--max-tokens", $MaxTokens) }
if ($Resume) { $Cli += "--resume" }
if ($NoProgress) { $Cli += "--no-progress" }

& $PythonExecutable $Runner @Cli
if ($LASTEXITCODE -ne 0) { throw "Helpfulness inference failed (exit code $LASTEXITCODE)" }
