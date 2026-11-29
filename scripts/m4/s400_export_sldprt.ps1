param(
    [string]$OutDir = "dualtac_twin\assets\cad",
    [string]$JsonOut = "dualtac_twin\reports\m4\s400_cad_export.json"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $JsonOut) | Out-Null

$files = @(
    @{ Name = "Bottom_v3"; Path = "C:\Users\21327\.gemini\antigravity\brain\b8b66e91-4c2f-4698-ace3-46003bb63834\.user_uploaded\media_1795685291666_00ada144.sldprt" },
    @{ Name = "Sensor_Shell_v3_modified"; Path = "C:\Users\21327\.gemini\antigravity\brain\b8b66e91-4c2f-4698-ace3-46003bb63834\.user_uploaded\media_1795685291666_11fc4b98.sldprt" }
)

$result = [ordered]@{
    status = "fallback_parametric"
    error = $null
    exports = @()
}

$sw = $null
try {
    $absOut = (Resolve-Path $OutDir).Path
    foreach ($f in $files) {
        if (-not (Test-Path $f.Path)) { throw "Missing SLDPRT: $($f.Path)" }
        Copy-Item -Path $f.Path -Destination "$absOut\$($f.Name).SLDPRT" -Force
    }
    $sw = New-Object -ComObject SldWorks.Application
    $sw.Visible = $false
    # swExportSTLUnits = 161 -> 2 = meters
    try {
        $sw.SetUserPreferenceToggle(60, $true) | Out-Null
        $sw.SetUserPreferenceIntegerValue(161, 2) | Out-Null
    } catch {}

    foreach ($f in $files) {
        $localPart = "$absOut\$($f.Name).SLDPRT"
        $err = [int]0
        $warn = [int]0
        $doc = $sw.OpenDoc6($localPart, 1, 1, "", [ref]$err, [ref]$warn)
        if ($null -eq $doc) {
            throw "OpenDoc6 failed for $($f.Name) (err=$err, warn=$warn)"
        }
        $stlPath = "$absOut\$($f.Name).stl"
        $stepPath = "$absOut\$($f.Name).step"
        $saveErr = [int]0
        $saveWarn = [int]0
        $okStl = $doc.SaveAs3($stlPath, 0, 2)
        $okStep = $doc.SaveAs3($stepPath, 0, 2)
        $sw.CloseDoc($localPart)
        $result.exports += [ordered]@{
            name = $f.Name
            source = $localPart
            stl = $stlPath
            stl_ok = ($okStl -eq 0)
            stl_code = [int]$okStl
            step = $stepPath
            step_ok = ($okStep -eq 0)
            step_code = [int]$okStep
        }
    }
    $result.status = "exported"
} catch {
    $result.status = "fallback_parametric"
    $result.error = "line $($_.InvocationInfo.ScriptLineNumber): $($_.Exception.Message)"
} finally {
    if ($null -ne $sw) {
        try { $sw.ExitApp() } catch {}
    }
}

$result | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $JsonOut
Write-Output ($result | ConvertTo-Json -Compress -Depth 5)
if ($result.status -ne "exported") { exit 1 } else { exit 0 }
