param([string]$PowerDesignerHome = 'D:\Program Files (x86)')

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:APPDATA = Join-Path $projectRoot '.runtime\powerdesigner\roaming'
$env:LOCALAPPDATA = Join-Path $projectRoot '.runtime\powerdesigner\local'
New-Item -ItemType Directory -Path $env:TEMP,$env:APPDATA,$env:LOCALAPPDATA -Force | Out-Null
$sourceModel = Get-Content -LiteralPath (Join-Path $projectRoot 'models\conceptual-model.json') -Raw -Encoding utf8 | ConvertFrom-Json
$relationalModel = Get-Content -LiteralPath (Join-Path $projectRoot 'models\relational-model.json') -Raw -Encoding utf8 | ConvertFrom-Json

function Get-ConceptualType($attribute) {
    $sqlType = $attribute.sql_type
    if ($sqlType -match '^varchar\((\d+)\)$') { return 'VA' + $Matches[1] }
    if ($sqlType -match '^numeric\((\d+),(\d+)\)$') { return 'DC' + $Matches[1] + ',' + $Matches[2] }
    switch ($attribute.type) {
        'identifier' { return 'LI' }
        'integer' { return 'I' }
        'decimal' { return 'DC8,2' }
        'date' { return 'D' }
        'datetime' { return 'TS' }
        'boolean' { return 'BL' }
        default { return 'TXT' }
    }
}

function Save-And-Check($nativeModel, [string]$extension) {
    $nativeModel.DefaultDiagram.AttachAllObjects() | Out-Null
    $nativeModel.DefaultDiagram.AutoLayout() | Out-Null
    $filePath = Join-Path $projectRoot ("models\research-compass." + $extension)
    $nativeModel.Save($filePath, $true, '')
    $controller = $nativeModel.GetPackageOptions().GetCheckModelControler()
    $nativeModel.CheckModel()
    $messages = @($controller.Messages | ForEach-Object {
        [pscustomobject]@{severity=$_.Severity; check=$_.CheckName; object=$_.ObjectDescription; message=$_.AdditionalMessages}
    })
    Write-Output ([pscustomobject]@{model=$extension; file=$filePath; messages=$messages})
}

$pdExisting = @(Get-Process -Name PdShell16 -ErrorAction SilentlyContinue)
if ($pdExisting.Count -eq 0) {
    Start-Process -FilePath (Join-Path $PowerDesignerHome 'PdShell16.exe') -WorkingDirectory $projectRoot -WindowStyle Hidden | Out-Null
}
$pdApplication = New-Object -ComObject PowerDesigner.Application
$pdApplication.InteractiveMode = 0
$cdmFile = Join-Path $projectRoot 'models\research-compass.cdm'
if (Test-Path -LiteralPath $cdmFile) {
    $cdm = $pdApplication.OpenModel($cdmFile, 9)
} else {
$cdm = $pdApplication.CreateModel(509178224, '|Diagram=ConceptualDiagram', 9)
$cdm.SetNameAndCode('学生画像与科研推荐系统 CDM', 'research_compass_cdm') | Out-Null
$entities = @{}
foreach ($entitySpec in $sourceModel.entities) {
    $entity = $cdm.Entities.CreateNew()
    $entity.SetNameAndCode($entitySpec.name, $entitySpec.code) | Out-Null
    $entity.Comment = $entitySpec.description
    $entities[$entitySpec.code] = $entity
    foreach ($attributeSpec in $entitySpec.attributes) {
        $attribute = $entity.Attributes.CreateNew()
        $attribute.SetNameAndCode($attributeSpec.name, $attributeSpec.code) | Out-Null
        $attribute.DataType = Get-ConceptualType $attributeSpec
        $attribute.Mandatory = $attributeSpec.required
        if ($attributeSpec.primary) {
            $identifier = $entity.Identifiers.CreateNew()
            $identifier.SetNameAndCode('主标识', 'pk_' + $entitySpec.code) | Out-Null
            $identifier.Attributes.Add($attribute) | Out-Null
            $entity.PrimaryIdentifier = $identifier
        }
    }
}
foreach ($relationSpec in $sourceModel.relationships) {
    $relation = $cdm.Relationships.CreateNew()
    $relation.SetNameAndCode($relationSpec.label, $relationSpec.id) | Out-Null
    $relation.Entity1 = $entities[$relationSpec.parent]
    $relation.Entity2 = $entities[$relationSpec.child]
    $relation.Entity1ToEntity2RoleMinimumCardinality = '0'
    $relation.Entity1ToEntity2RoleMaximumCardinality = $(if ($relationSpec.child_unique) {'1'} else {'n'})
    $relation.Entity2ToEntity1RoleMinimumCardinality = $(if ($relationSpec.parent_optional) {'0'} else {'1'})
    $relation.Entity2ToEntity1RoleMaximumCardinality = '1'
    if ($relationSpec.child_unique) { $relation.DominantRole = 'A' }
}
}
$checks = @()
$checks += Save-And-Check $cdm 'cdm'
$cdm.Close($false)
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'models\research-compass.ldm'))) {
& cscript.exe //nologo (Join-Path $PSScriptRoot 'convert-powerdesigner.vbs') $projectRoot
if ($LASTEXITCODE -ne 0) { throw 'Native model conversion failed.' }
}
$ldm = $pdApplication.OpenModel((Join-Path $projectRoot 'models\research-compass.ldm'), 9)
$ldm.SetNameAndCode('学生画像与科研推荐系统 LDM', 'research_compass_ldm') | Out-Null
$checks += Save-And-Check $ldm 'ldm'
$ldm.Close($false)
# Refine the derived relational model in the native PDM API. The installed legacy
# PostgreSQL resource supplies diagram/export conventions; PostgreSQL 18 DDL is
# generated separately from the same relational model and verified on the server.
$pdm = $pdApplication.CreateModel(-840675807, '|DBMS=PostgreSQL 9.x|Diagram=PhysicalDiagram', 9)
$pdm.SetNameAndCode('学生画像与科研推荐系统 PostgreSQL PDM', 'research_compass_pdm') | Out-Null
$tables = @{}
foreach ($entitySpec in $sourceModel.entities) {
    $table = $pdm.Tables.CreateNew()
    $table.SetNameAndCode($entitySpec.name,$entitySpec.code) | Out-Null
    $table.Comment = $entitySpec.description
    $tables[$entitySpec.code] = $table
    foreach ($attributeSpec in $entitySpec.attributes) {
        $column = $table.Columns.CreateNew()
        $column.SetNameAndCode($attributeSpec.name,$attributeSpec.code) | Out-Null
        $column.DataType = $attributeSpec.sql_type
        $column.Mandatory = $attributeSpec.required
        if ($attributeSpec.primary) { $column.Primary = $true }
    }
}
foreach ($relationSpec in $sourceModel.relationships) {
    $reference = $pdm.References.CreateNew()
    $reference.SetNameAndCode($relationSpec.label,$relationSpec.id) | Out-Null
    $reference.ChildTable = $tables[$relationSpec.child]
    $reference.ParentTable = $tables[$relationSpec.parent]
    $reference.Joins.Item(0).ChildTableColumn.Code = $relationSpec.foreign_key
}
foreach ($tableSpec in $relationalModel.tables) {
    $table = $tables[$tableSpec.code]
    $columns = @{}
    foreach ($column in $table.Columns) { $columns[$column.Code] = $column }
    foreach ($columnSpec in $tableSpec.columns) {
        $column = $columns[$columnSpec.code]
        if ($null -eq $column) { throw "Missing migrated column: $($tableSpec.code).$($columnSpec.code)" }
        $column.DataType = $columnSpec.sql_type
        $column.Mandatory = $columnSpec.required
        # The installed legacy resource maps Identity to 32-bit SERIAL.
        # Keep BIGINT in the native model; PostgreSQL 18 identity is in 01-schema.sql.
        if ($columnSpec.primary) { $column.Identity = $false; $column.DataType = 'bigint' }
        elseif ($columnSpec.sql_default) { $column.DefaultValue = $columnSpec.sql_default }
    }
    $table.PrimaryKey.ConstraintName = 'pk_' + $tableSpec.code
    $uniqueNumber = 0
    foreach ($keySpec in $tableSpec.unique_constraints) {
        $uniqueNumber++
        $key = $table.Keys.CreateNew()
        $key.SetNameAndCode(('候选键 ' + $uniqueNumber),('uq_' + $tableSpec.code + '_' + $uniqueNumber)) | Out-Null
        $key.ConstraintName = $key.Code
        foreach ($columnCode in $keySpec) { $key.Columns.Add($columns[$columnCode]) | Out-Null }
    }
    if ($tableSpec.check_constraints.Count -gt 0) {
        $table.ServerCheckExpression = ($tableSpec.check_constraints | ForEach-Object {'(' + $_ + ')'}) -join ' AND '
    }
}
$targetIndex = $tables['recommendation_target'].Indexes.CreateNew()
$targetIndex.SetNameAndCode('推荐目标筛选索引','idx_target_status_kind_deadline') | Out-Null
foreach ($columnCode in 'status','target_kind','deadline') {
    $indexColumn = $targetIndex.IndexColumns.CreateNew()
    foreach ($column in $tables['recommendation_target'].Columns) {
        if ($column.Code -eq $columnCode) { $indexColumn.Column = $column }
    }
}
$checks += Save-And-Check $pdm 'pdm'
$checks | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $projectRoot 'models\powerdesigner-checks.json') -Encoding utf8
$pdm.Close($false)
& cscript.exe //nologo (Join-Path $PSScriptRoot 'convert-powerdesigner.vbs') $projectRoot 'export'
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'database\powerdesigner-export.sql'))) {
    throw 'PowerDesigner did not create the export script.'
}
foreach ($backupName in 'research-compass.cdb','research-compass.ldb','research-compass.pdb') {
    $backupPath = Join-Path $projectRoot ('models\' + $backupName)
    if (Test-Path -LiteralPath $backupPath) { Remove-Item -LiteralPath $backupPath }
}
Write-Output 'Native CDM -> LDM -> PDM and check results saved in models.'
