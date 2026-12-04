' PowerDesigner native COM generation. Called by build-powerdesigner.ps1.
Option Explicit
Dim projectRoot, pd, cdm, ldm, pdm, opts
projectRoot = WScript.Arguments(0)
Set pd = CreateObject("PowerDesigner.Application")
pd.InteractiveMode = 0
If WScript.Arguments.Count > 1 Then
    If WScript.Arguments(1) = "export" Then
        Set pdm = pd.OpenModel(projectRoot & "\models\research-compass.pdm", 9)
        pdm.PackageOptionsText = Replace(pdm.PackageOptionsText, "GenerationCheckModel=Yes", "GenerationCheckModel=No")
        Set opts = pdm.GetPackageOptions()
        opts.GenerateODBC = False
        opts.GenerationPathName = projectRoot & "\database\"
        opts.GenerationScriptName = "powerdesigner-export.sql"
        pdm.GenerateDatabase
        pdm.Close False
        WScript.Quit 0
    End If
End If
Set cdm = pd.OpenModel(projectRoot & "\models\research-compass.cdm", 9)
Set ldm = cdm.GenerateModel(Nothing, 1598421368, "", True)
If ldm Is Nothing Then
    WScript.Echo "LDM generation returned no model."
    WScript.Quit 1
End If
ldm.Code = "research_compass_ldm"
ldm.Name = "Research Compass LDM"
ldm.Save projectRoot & "\models\research-compass.ldm", True, ""
WScript.Echo "LDM generated: " & ldm.Entities.Count & " entities."
ldm.Close False
cdm.Close False
