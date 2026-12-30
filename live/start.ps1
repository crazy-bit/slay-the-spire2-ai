param(
    [ValidatePattern('^[A-Z0-9]{1,13}$')][string]$Seed='V14LIVE01',
    [switch]$StopAfterShop,
    [switch]$NoVideo
)
$ErrorActionPreference='Stop'
$root = Split-Path -Parent $PSScriptRoot
$bin = (Get-Content -LiteralPath "$root\local.json" -Raw -Encoding UTF8 | ConvertFrom-Json).bin
$game = Split-Path -Parent $bin
$mod = Join-Path $game 'mods\LivePilot14'
$python = Join-Path $root '.venv\Scripts\python.exe'
if (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue) { throw 'Close the game before starting a new run' }
if (Test-Path -LiteralPath $mod) { throw "Existing mod directory: $mod" }
$flags = @()
if ($StopAfterShop) { $flags += '--stop-after-shop' }
if ($NoVideo) { $flags += '--no-video' }
else {
    & $python -B -c "import windows_capture, cv2, imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()"
    if ($LASTEXITCODE -ne 0) { throw 'Install live/requirements.txt first' }
}
$id = [guid]::NewGuid().ToString('N')
$run = Join-Path $root "runs\live-$id"
Write-Output "Run directory: $run"
dotnet build "$PSScriptRoot\bridge\LivePilot14.csproj" "-p:BinDir=$bin" -c Release -o "$run\build"
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
# Keep the optional advisor out of the game process for the entire test.
$advisor = Join-Path $game 'mods\AlphaDefectAdvisor'
$inactive = Join-Path $game 'disabled_mods'
$parked = Join-Path $inactive "AlphaDefectAdvisor-$id"
$isolated = $false
try {
    if (Test-Path -LiteralPath $advisor) {
        New-Item -ItemType Directory -Path $inactive -Force | Out-Null
        if ((Resolve-Path -LiteralPath $advisor).Path -ne [IO.Path]::GetFullPath($advisor) -or
            (Get-Item -LiteralPath $advisor).LinkType -or (Get-Item -LiteralPath $inactive).LinkType -or
            (Test-Path -LiteralPath $parked)) { throw 'Unsafe advisor location' }
        Move-Item -LiteralPath $advisor -Destination $parked
        $isolated = $true
        Write-Output "Advisor isolated: $parked"
    }
    if (Get-ChildItem -LiteralPath "$game\mods" -Recurse -File -Force |
            Where-Object { $_.Name -match 'AlphaDefectAdvisor|SpireNet' }) {
        throw 'Another advisor installation detected. Aborting before launch.'
    }
    New-Item -ItemType Directory -Path $mod | Out-Null
    try {
        Copy-Item "$run\build\LivePilot14.dll","$run\build\LivePilot14.json" -Destination $mod
        @(([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()+240),$run,$Seed.ToUpperInvariant()) | Set-Content "$mod\run.once" -Encoding UTF8
        Start-Process 'steam://rungameid/2868840'
        & $python -B -u "$PSScriptRoot\control.py" $run @flags
        if ($LASTEXITCODE -ne 0) { throw 'Live controller exited with an error' }
    }
    finally {
        # Only move this invocation's temporary mod. Never overwrite a previous installation.
        $expected = [IO.Path]::GetFullPath((Join-Path $game 'mods\LivePilot14'))
        # A loaded DLL cannot be deleted as part of a cross-volume copy.
        New-Item -ItemType Directory -Path $inactive -Force | Out-Null
        $target = Join-Path $inactive "LivePilot14-$id"
        if ((Resolve-Path -LiteralPath $mod).Path -eq $expected -and
            !(Test-Path -LiteralPath $target) -and
            (Get-FileHash "$mod\LivePilot14.dll").Hash -eq (Get-FileHash "$run\build\LivePilot14.dll").Hash) {
            Move-Item -LiteralPath $mod -Destination $target
        }
    }
}
finally {
    if ($isolated) {
        if (Test-Path -LiteralPath $advisor) { throw "Advisor path occupied. Restore from $parked" }
        Move-Item -LiteralPath $parked -Destination $advisor
        Write-Output 'Restored advisor for normal play.'
    }
}
