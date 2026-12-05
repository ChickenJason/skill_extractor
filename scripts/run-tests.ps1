param(
    [string]$PythonExecutable
)

$ErrorActionPreference = "Stop"
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$Config = Join-Path $ProjectRoot "config\self_annotator_qwen.json"
$Runner = Join-Path $ProjectRoot "code\self_annotator\runner.py"
$Validator = Join-Path $ProjectRoot "code\self_annotator\validator.py"
$Python = if ($PythonExecutable) { $PythonExecutable } else { "python" }
$env:PYTHONDONTWRITEBYTECODE = "1"

& $Python $Runner --config $Config --run-id validation-only --validate-only
if ($LASTEXITCODE -ne 0) { throw "Dataset or prompt validation failed (exit code $LASTEXITCODE)" }

& $Python -m unittest discover -s (Join-Path $ProjectRoot "tests") -t $ProjectRoot -v
if ($LASTEXITCODE -ne 0) { throw "Offline tests failed (exit code $LASTEXITCODE)" }

& $Python $Validator --config $Config --run-id self-annotator-0921
if ($LASTEXITCODE -ne 0) { throw "Historical run validation failed (exit code $LASTEXITCODE)" }
