param([string]$Python = 'D:\Program Files (x86)\PostgreSQL\pgAdmin 4\python\python.exe')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& (Join-Path $PSScriptRoot 'start-database.ps1')
Write-Output 'Research Compass: http://127.0.0.1:8008'
& $Python -B (Join-Path $projectRoot 'app\server.py')
