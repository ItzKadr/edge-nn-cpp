# One-command build on Windows: engine + CLI + tests + Qt demo.
#   .\build.ps1                 # Release build, run tests, copy Qt DLLs next to enn_gui.exe
#   .\build.ps1 -QtDir C:\Qt\6.8.3\mingw_64 -MinGW C:\Qt\Tools\mingw1310_64
param(
    [string]$QtDir = "D:\Qt\6.8.3\mingw_64",
    [string]$MinGW = "D:\Qt\Tools\mingw1310_64"
)
$env:PATH = "$MinGW\bin;$QtDir\bin;$env:APPDATA\Python\Python312\Scripts;$env:PATH"
$cpp = Join-Path $PSScriptRoot "cpp"

function Invoke-Step([string]$name, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name" -ForegroundColor Red; exit $LASTEXITCODE }
}

Invoke-Step "configure" { cmake -S $cpp -B "$cpp\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$QtDir" }
Invoke-Step "build" { cmake --build "$cpp\build" }
Invoke-Step "tests" { ctest --test-dir "$cpp\build" --output-on-failure }
if (Test-Path "$cpp\build\enn_gui.exe") {
    # windeployqt prints harmless warnings to stderr (DirectX shader compiler not found)
    $null = cmd /c "windeployqt --no-translations --no-system-d3d-compiler --no-opengl-sw `"$cpp\build\enn_gui.exe`" 2>&1"
    Write-Host "GUI ready: $cpp\build\enn_gui.exe" -ForegroundColor Green
}
