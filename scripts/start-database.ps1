param([string]$PgBin = 'D:\Program Files (x86)\PostgreSQL\bin')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$dataDirectory = Join-Path $projectRoot '.runtime\pgdata'
$logDirectory = Join-Path $projectRoot '.runtime\logs'
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP,$logDirectory -Force | Out-Null

if (-not (Test-Path -LiteralPath (Join-Path $dataDirectory 'PG_VERSION'))) {
    & (Join-Path $PgBin 'initdb.exe') -D $dataDirectory -U compass_owner --encoding=UTF8 --locale=C --auth=trust
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL initialization failed.' }
}

& (Join-Path $PgBin 'pg_ctl.exe') -D $dataDirectory status
if ($LASTEXITCODE -ne 0) {
    & (Join-Path $PgBin 'pg_ctl.exe') -D $dataDirectory -l (Join-Path $logDirectory 'postgresql.log') -o '-p 55433 -h 127.0.0.1' -w start
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL startup failed. Check the project log.' }
}

$databaseExists = & (Join-Path $PgBin 'psql.exe') -X -h 127.0.0.1 -p 55433 -U compass_owner -d postgres -Atc "SELECT 1 FROM pg_database WHERE datname = 'research_compass'"
if ($databaseExists -ne '1') {
    & (Join-Path $PgBin 'createdb.exe') -h 127.0.0.1 -p 55433 -U compass_owner -E UTF8 research_compass
    if ($LASTEXITCODE -ne 0) { throw 'Project database creation failed.' }
}

Write-Output 'Project PostgreSQL: 127.0.0.1:55433 / research_compass / compass_owner'
Write-Output "All database files: $dataDirectory"
