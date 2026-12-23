param(
    [string]$PythonExecutable
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$Config = Join-Path $ProjectRoot "config\self_annotator_qwen.json"
$Runner = Join-Path $ProjectRoot "code\self_annotator\runner.py"
$Python = if ($PythonExecutable) { $PythonExecutable } else { "python" }
$env:PYTHONDONTWRITEBYTECODE = "1"

$TestDataset = Join-Path $ProjectRoot "data\raw\skill_sentences.json"
& $Python $Runner --config $Config --run-id validation-only --input $TestDataset --validate-only
if ($LASTEXITCODE -ne 0) { throw "Dataset or prompt validation failed (exit code $LASTEXITCODE)" }

& $Python -m pytest -p no:cacheprovider -q (Join-Path $ProjectRoot "tests")
if ($LASTEXITCODE -ne 0) { throw "Offline tests failed (exit code $LASTEXITCODE)" }
