param(
  [Parameter(Mandatory = $false)]
  [string]$TucoopJsRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\\..\\tucoopjs")).Path
)

$ErrorActionPreference = "Stop"

function Write-Utf8NoBom([string]$Path, [string]$Text) {
  $enc = [System.Text.UTF8Encoding]::new($false)
  $dir = Split-Path -Parent $Path
  if ($dir -and -not (Test-Path -LiteralPath $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
  }
  [System.IO.File]::WriteAllText($Path, $Text, $enc)
}

if (-not (Test-Path -LiteralPath $TucoopJsRoot)) {
  throw "TucoopJsRoot not found: $TucoopJsRoot"
}

# --- docs/ ---
$docsDir = Join-Path $TucoopJsRoot "docs"
New-Item -ItemType Directory -Path $docsDir -Force | Out-Null

Write-Utf8NoBom (Join-Path $docsDir "index.md") @'
# tucoopjs

`@tucoopjs/core` is a small, dependency-free visualization/player for cooperative TU games.

This package is **contract-first**:
- The canonical JSON Schema files ship in `schema/`.
- TypeScript types in `src/types.ts` mirror the schema.
- `parseAnimationSpec(raw)` does fast runtime validation with readable errors.

## Install

```bash
npm i @tucoopjs/core
```

## Quickstart (browser)

```js
import { CanvasVizPlayer, parseAnimationSpec } from "@tucoopjs/core";

const raw = await fetch("/spec.json").then((r) => r.json());
const spec = parseAnimationSpec(raw);

const canvas = document.querySelector("canvas");
const viz = new CanvasVizPlayer(canvas, spec, { loop: true });
viz.play();
```

## The JSON contract

- Animation spec schema: `schema/tucoop-animation.schema.json`
- Game-only schema: `schema/tucoop-game.schema.json`

Notes:
- `analysis` is optional. If missing, the demo/JS can compute lightweight derived fields for small `n`.
- `analysis.sets.kernel_set` / `analysis.sets.prekernel_set` are represented as sampled `points`.

## API docs

Generate local API docs with TypeDoc:

```bash
npm run docs
```

This creates `docs/api/` (static HTML).
'@

Write-Utf8NoBom (Join-Path $docsDir "contract.md") @'
# Contract (JSON)

The JS renderer consumes an `AnimationSpec` JSON document.

## Where to look

- JSON Schema:
  - `schema/tucoop-animation.schema.json`
  - `schema/tucoop-game.schema.json`
- TypeScript types:
  - `src/types.ts`
- Runtime validation:
  - `src/index.ts` (`parseAnimationSpec`)

## `analysis` conventions

`analysis` is meant to be produced by Python (`tucoopy`) or computed client-side for small games.

- `analysis.solutions` is a map of named point solutions:
  - `{ [solutionId]: { allocation: number[], meta?: object } }`
- `analysis.sets` is a map of named sets used for visualization:
  - vertex sets: `{ vertices: number[][] }`
  - point clouds: `{ points: number[][] }`

Kernel / pre-kernel are not polyhedral in general, so they are represented as sampled points:
- `analysis.sets.prekernel_set.points`
- `analysis.sets.kernel_set.points`
'@

# --- typedoc.json ---
Write-Utf8NoBom (Join-Path $TucoopJsRoot "typedoc.json") @'
{
  "$schema": "https://typedoc.org/schema.json",
  "entryPoints": ["src/index.ts"],
  "tsconfig": "tsconfig.json",
  "out": "docs/api",
  "readme": "docs/index.md",
  "excludePrivate": true,
  "excludeInternal": true,
  "excludeProtected": true,
  "sort": ["source-order"]
}
'@

# --- package.json update ---
$pkgPath = Join-Path $TucoopJsRoot "package.json"
$pkg = Get-Content -Raw -Encoding UTF8 $pkgPath | ConvertFrom-Json

if (-not $pkg.scripts) { $pkg | Add-Member -NotePropertyName scripts -NotePropertyValue (@{}) }
$pkg.scripts | Add-Member -NotePropertyName "docs:api" -NotePropertyValue "typedoc" -Force
$pkg.scripts | Add-Member -NotePropertyName "docs" -NotePropertyValue "npm run docs:api" -Force

if (-not $pkg.devDependencies) { $pkg | Add-Member -NotePropertyName devDependencies -NotePropertyValue (@{}) }
if (-not $pkg.devDependencies.typedoc) { $pkg.devDependencies | Add-Member -NotePropertyName typedoc -NotePropertyValue "^0.25.13" -Force }

$json = $pkg | ConvertTo-Json -Depth 20
Write-Utf8NoBom $pkgPath ($json + "`r`n")

Write-Output "tucoopjs_docs_typedoc_patched"

