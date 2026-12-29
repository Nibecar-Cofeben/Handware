$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$AndroidDir = Join-Path $Root "android"
$BuildsDir = Join-Path $Root "builds"
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio1\jbr"

if (-not (Test-Path $BuildsDir)) {
    New-Item -ItemType Directory -Force -Path $BuildsDir | Out-Null
}

# Sincronizar assets web antes de compilar
$AppSrc = Join-Path $Root "app"
$AssetsDst = Join-Path $AndroidDir "app\src\main\assets\handware"
if (Test-Path $AssetsDst) { Remove-Item -Recurse -Force $AssetsDst }
New-Item -ItemType Directory -Force -Path $AssetsDst | Out-Null
Copy-Item -Path "$AppSrc\*" -Destination $AssetsDst -Recurse -Force -Exclude "build_lexicon.py","server.py"
Remove-Item -Path "$AssetsDst\build_lexicon.py","$AssetsDst\server.py" -Force -ErrorAction SilentlyContinue

Push-Location $AndroidDir
try {
    Write-Host "Compilando Handware (assembleDebug)..." -ForegroundColor Cyan
    & .\gradlew.bat assembleDebug
    if ($LASTEXITCODE -ne 0) {
        throw "Gradle fallo con codigo $LASTEXITCODE"
    }
    $apkSrc = Join-Path $AndroidDir "app\build\outputs\apk\debug\app-debug.apk"
    if (-not (Test-Path $apkSrc)) {
        throw "No se encontro el APK en $apkSrc"
    }
    $apkDst = Join-Path $BuildsDir "Handware.apk"
    Copy-Item -LiteralPath $apkSrc -Destination $apkDst -Force
    $info = Get-Item $apkDst
    Write-Host "APK listo: $($info.FullName) ($([math]::Round($info.Length / 1MB, 2)) MB)" -ForegroundColor Green
    $zipDst = Join-Path $BuildsDir "Handware-apk.zip"
    if (Test-Path $zipDst) { Remove-Item -LiteralPath $zipDst -Force }
    Compress-Archive -LiteralPath $apkDst -DestinationPath $zipDst -CompressionLevel Optimal -Force
    $zipInfo = Get-Item $zipDst
    Write-Host "ZIP listo: $($zipInfo.FullName) ($([math]::Round($zipInfo.Length / 1MB, 2)) MB)" -ForegroundColor Green
}
finally {
    Pop-Location
}
