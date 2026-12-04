param([string]$PgAdminHome = 'D:\Program Files (x86)\PostgreSQL\pgAdmin 4')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:APPDATA = Join-Path $projectRoot '.runtime\pgadmin\roaming'
$env:LOCALAPPDATA = Join-Path $projectRoot '.runtime\pgadmin\local'
$env:PYTHONDONTWRITEBYTECODE = '1'
$logDirectory = Join-Path $projectRoot '.runtime\logs'
New-Item -ItemType Directory -Path $env:TEMP,$env:APPDATA,$env:LOCALAPPDATA,$logDirectory -Force | Out-Null
$passFile = Join-Path $projectRoot '.runtime\pgadmin\project.pgpass'
if (-not (Test-Path -LiteralPath $passFile)) {
    Set-Content -LiteralPath $passFile -Value '127.0.0.1:55433:*:compass_owner:' -Encoding ascii
}

$desktopProfile = Join-Path $projectRoot '.runtime\pgadmin\desktop'
Start-Process -FilePath (Join-Path $PgAdminHome 'runtime\pgAdmin4.exe') -ArgumentList ('--user-data-dir=' + $desktopProfile) -WorkingDirectory $projectRoot -WindowStyle Normal -RedirectStandardOutput (Join-Path $logDirectory 'pgadmin-runtime.log') -RedirectStandardError (Join-Path $logDirectory 'pgadmin-runtime-error.log')
Write-Output 'pgAdmin 4 started with its profile, storage and caches inside the project.'
Write-Output 'Server definition: database\pgadmin-servers.json'
