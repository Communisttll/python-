param([string]$Python = 'D:\Program Files (x86)\PostgreSQL\pgAdmin 4\python\python.exe')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
& (Join-Path $PSScriptRoot 'start-database.ps1')
& $Python -B (Join-Path $projectRoot 'tests\test_app.py')
if ($LASTEXITCODE -ne 0) { throw 'Application tests failed' }
