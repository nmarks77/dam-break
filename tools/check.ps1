# Run the application's own tests. Reports stay under the ignored build directory.
[CmdletBinding()]
param([switch]$Dlss)
$ErrorActionPreference = 'Stop'
$Build = Join-Path $PSScriptRoot '..\src\build'
$Reports = Join-Path $Build 'checks'
New-Item -ItemType Directory -Force -Path $Reports | Out-Null

function Invoke-DamCheck {
    param([string]$Name, [string]$Flags, [string]$Expected, [switch]$OptionalBuild, [switch]$ExpectFailure)
    $Variant = if ($OptionalBuild) { 'dlss' } else { 'native' }
    $App = Join-Path $Build "$Variant\DamBreak.exe"
    if (!(Test-Path -LiteralPath $App)) { throw "Build the $Variant executable first." }
    $Report = Join-Path $Reports "$Name.txt"
    # Some error paths append, so discard any previous result for this test.
    [System.IO.File]::WriteAllText($Report, '')
    $Launch = $Flags + ' --report "' + $Report + '"'
    $Process = Start-Process -FilePath $App -ArgumentList $Launch -WindowStyle Hidden -Wait -PassThru
    $Result = [System.IO.File]::ReadAllText($Report)
    $Failed = $Process.ExitCode -ne 0
    if (($Failed -ne [bool]$ExpectFailure) -or !$Result.Contains($Expected)) {
        throw "Failed $Name (exit $($Process.ExitCode)). See $Report"
    }
    Write-Output "Passed $Name"
}

$Scene = '--tier 3 --collision --fill 56 --width 1920 --height 1080'
Invoke-DamCheck 'lighting' "--light-test $Scene" 'Paused relight, 25-sample refinement'
Invoke-DamCheck 'tracing' "--pt-test --rtx $Scene" 'DXR and OpenGL transitions'
foreach ($Option in @('--dlss quality', '--dlaa', '--rr', '--dlss-test')) {
    $Name = 'native-reject-' + $Option.Split(' ')[0].TrimStart('-')
    Invoke-DamCheck $Name "$Option --bench" 'build.cmd dlss' -ExpectFailure
}
if ($Dlss) {
    Invoke-DamCheck 'reconstruction' "--dlss-test --dlaa --rr $Scene" 'PASS    Native DLAA' -OptionalBuild
}
Write-Output "Reports in $Reports"
