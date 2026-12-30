param(
  [Parameter(Mandatory = $false)]
  [string]$TucoopJsRoot = "",

  [Parameter(Mandatory = $false)]
  [switch]$Build
)

$ErrorActionPreference = "Stop"

# $PSScriptRoot is empty in parameter defaults under Windows PowerShell 5.1.
if (-not $TucoopJsRoot) {
  $TucoopJsRoot = Join-Path $PSScriptRoot "..\\..\\tucoopjs"
}

if (-not (Test-Path -LiteralPath $TucoopJsRoot)) {
  throw "TucoopJsRoot not found: $TucoopJsRoot"
}

if ($Build) {
  Push-Location $TucoopJsRoot
  try {
    npm install | Out-Null
    npm run build:umd | Out-Null
  } finally {
    Pop-Location
  }
}

$src = Join-Path $TucoopJsRoot "dist\\umd\\index.global.js"
if (-not (Test-Path -LiteralPath $src)) {
  throw "Bundle not found: $src (run: cd $TucoopJsRoot; npm install; npm run build:umd)"
}

$dsts = @(
  "docs\\pt\\javascripts\\tucoopcore.global.js",
  "docs\\en\\javascripts\\tucoopcore.global.js"
)

foreach ($dst in $dsts) {
  $full = Resolve-Path (Join-Path $PSScriptRoot "..\\$dst") -ErrorAction SilentlyContinue
  if ($null -eq $full) {
    # Parent might not exist in some setups (keep it explicit).
    $full = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..")).Path $dst
  } else {
    $full = $full.Path
  }
  Copy-Item -Force $src $full
  Write-Output "Synced: $full"
}

