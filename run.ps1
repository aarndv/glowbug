# Compile the project before every launch. Works from any working directory.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create the environment first: python -m venv .venv; .venv\Scripts\python -m pip install -e .'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -m compileall -f -q src
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    & $python -m glowbug
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
