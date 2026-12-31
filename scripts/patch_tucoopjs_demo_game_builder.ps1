param(
  [Parameter(Mandatory = $false)]
  [string]$TucoopJsRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\\..\\tucoopjs")).Path
)

$ErrorActionPreference = "Stop"

function Read-Utf8NoBom([string]$Path) {
  return [System.IO.File]::ReadAllText($Path, [System.Text.UTF8Encoding]::new($false))
}

function Write-Utf8NoBomAtomic([string]$Path, [string]$Text) {
  $enc = [System.Text.UTF8Encoding]::new($false)
  $tmp = "$Path.tmp.$PID.$([System.Guid]::NewGuid().ToString('N'))"
  try {
    [System.IO.File]::WriteAllText($tmp, $Text, $enc)
    Move-Item -LiteralPath $tmp -Destination $Path -Force
  } finally {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
  }
}

function Assert-Contains([string]$Text, [string]$Needle, [string]$Label) {
  if ($Text -notlike "*$Needle*") {
    throw "Expected marker not found ($Label): $Needle"
  }
}

if (-not (Test-Path -LiteralPath $TucoopJsRoot)) {
  throw "TucoopJsRoot not found: $TucoopJsRoot"
}

$demoDir = Join-Path $TucoopJsRoot "demo"
$indexPath = Join-Path $demoDir "index.html"
$cssPath = Join-Path $demoDir "style.css"
$jsPath = Join-Path $demoDir "main.js"

# -----------------------
# demo/index.html
# -----------------------
$index = Read-Utf8NoBom $indexPath
Assert-Contains $index "<main>" "index.html has <main>"
Assert-Contains $index "<div id=""stage"">" "index.html has stage"

if ($index -notmatch 'id="sidebar"') {
  $mainOld = @'
    <main>
      <div id="stage">
        <canvas id="canvas"></canvas>
        <div id="tooltip" class="tooltip hidden"></div>
      </div>
      <div id="legend" class="row"></div>
      <pre id="summary" class="summary"></pre>
      <div class="muted" id="status"></div>
    </main>
'@

  $mainNew = @'
    <main id="app">
      <aside id="sidebar">
        <div class="panel">
          <div class="panel-title">Game</div>
          <div class="muted">Build a TU game and load it into the demo.</div>

          <div class="row">
            <label>
              n_players
              <select id="builderN">
                <option value="2">2</option>
                <option value="3" selected>3</option>
                <option value="4">4</option>
              </select>
            </label>
            <button id="builderFromCurrent" title="Populate from the currently loaded spec">From current</button>
          </div>

          <div class="col">
            <div class="muted small">Player labels</div>
            <div id="builderLabels" class="label-grid"></div>
          </div>

          <div class="col">
            <div class="muted small">Characteristic function v(S)</div>
            <div class="muted small">Missing coalitions default to 0.0.</div>
            <div class="table-wrap">
              <table id="builderCFTable" class="cf-table"></table>
            </div>
          </div>

          <div class="row">
            <button id="builderApply">Load game</button>
            <button id="builderCopyJson" class="secondary">Copy JSON</button>
            <button id="builderReset" class="secondary">Reset</button>
          </div>

          <div id="builderStatus" class="muted small"></div>
        </div>
      </aside>

      <div id="content">
        <div id="stage">
          <canvas id="canvas"></canvas>
          <div id="tooltip" class="tooltip hidden"></div>
        </div>
        <div id="legend" class="row"></div>
        <pre id="summary" class="summary"></pre>
        <div class="muted" id="status"></div>
      </div>
    </main>
'@

  $index = $index.Replace($mainOld, $mainNew)
  if ($index -eq $index.Replace($mainOld, $mainNew)) {
    # If exact block changed upstream, do a simpler targeted replacement around <main>..</main>.
    $index = [System.Text.RegularExpressions.Regex]::Replace(
      $index,
      '(?s)\\s*<main>.*?</main>\\s*',
      "`r`n$mainNew`r`n",
      [System.Text.RegularExpressions.RegexOptions]::None
    )
  }
}

Write-Utf8NoBomAtomic $indexPath $index

# -----------------------
# demo/style.css
# -----------------------
$css = Read-Utf8NoBom $cssPath
if ($css -notmatch '#app') {
  $css += @'

/* --- Sidebar layout (game builder) --- */

#app {
  padding: 16px;
  display: grid;
  grid-template-columns: 340px 1fr;
  gap: 16px;
  align-items: start;
}

#content {
  display: grid;
  gap: 8px;
  align-content: start;
}

#sidebar {
  position: sticky;
  top: 12px;
  align-self: start;
}

.panel {
  background: #0b0b0b;
  border: 1px solid #2a2a2a;
  border-radius: 10px;
  padding: 12px;
  display: grid;
  gap: 10px;
}

.panel-title {
  font-weight: 600;
}

.small {
  font-size: 11px;
}

.secondary {
  background: #141414;
  border-color: #2a2a2a;
}

.label-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.table-wrap {
  max-height: 340px;
  overflow: auto;
  border: 1px solid #2a2a2a;
  border-radius: 8px;
}

.cf-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}

.cf-table th,
.cf-table td {
  padding: 6px 8px;
  border-bottom: 1px solid #1f1f1f;
  vertical-align: middle;
}

.cf-table th {
  position: sticky;
  top: 0;
  background: #0f0f0f;
  z-index: 1;
  text-align: left;
  font-weight: 600;
}

.cf-table input[type="text"] {
  width: 100%;
  box-sizing: border-box;
}

@media (max-width: 980px) {
  #app {
    grid-template-columns: 1fr;
  }
  #sidebar {
    position: static;
  }
  #stage {
    width: 100%;
  }
}
'@
}
Write-Utf8NoBomAtomic $cssPath $css

# -----------------------
# demo/main.js
# -----------------------
$js = Read-Utf8NoBom $jsPath
Assert-Contains $js "applyLoadedSpec" "main.js has applyLoadedSpec"

if ($js -notmatch 'builderApply') {
  # Insert builder DOM bindings after existing ones.
  $marker = 'const specJsonEl = document.getElementById("specJson");'
  Assert-Contains $js $marker "main.js has specJsonEl marker"
  $insertBindings = @'
const builderNEl = document.getElementById("builderN");
const builderLabelsEl = document.getElementById("builderLabels");
const builderCFTableEl = document.getElementById("builderCFTable");
const builderApplyBtn = document.getElementById("builderApply");
const builderResetBtn = document.getElementById("builderReset");
const builderCopyJsonBtn = document.getElementById("builderCopyJson");
const builderFromCurrentBtn = document.getElementById("builderFromCurrent");
const builderStatusEl = document.getElementById("builderStatus");
'@
  $js = $js.Replace(
    $marker,
    "$marker`r`n$insertBindings"
  )

  # Append builder helpers near the bottom, before initial load.
  $appendMarker = 'demoSelect.innerHTML = "";'
  Assert-Contains $js $appendMarker "main.js has demoSelect init marker"

  $builderCode = @'

// ----------------------------
// Game builder (left sidebar)
// ----------------------------

function setBuilderStatus(msg) {
  if (!builderStatusEl) return;
  builderStatusEl.textContent = msg;
}

function defaultPlayerLabels(n) {
  return Array.from({ length: n }, (_, i) => `P${i + 1}`);
}

function coalitionLabel(mask, labels) {
  if (mask === 0) return "∅";
  const parts = [];
  for (let i = 0; i < labels.length; i++) {
    if (mask & (1 << i)) parts.push(labels[i]);
  }
  return `{${parts.join(", ")}}`;
}

function getBuilderN() {
  const n = builderNEl ? parseInt(builderNEl.value, 10) : 3;
  return Number.isFinite(n) ? n : 3;
}

function readBuilderLabels(n) {
  if (!builderLabelsEl) return defaultPlayerLabels(n);
  const inputs = Array.from(builderLabelsEl.querySelectorAll("input"));
  const out = [];
  for (let i = 0; i < n; i++) {
    const v = inputs[i] ? String(inputs[i].value ?? "").trim() : "";
    out.push(v.length ? v : `P${i + 1}`);
  }
  return out;
}

function writeBuilderLabels(labels) {
  if (!builderLabelsEl) return;
  builderLabelsEl.innerHTML = "";
  for (let i = 0; i < labels.length; i++) {
    const lab = document.createElement("label");
    lab.className = "col";
    const span = document.createElement("span");
    span.className = "muted small";
    span.textContent = `Player ${i + 1}`;
    const inp = document.createElement("input");
    inp.type = "text";
    inp.value = labels[i] ?? `P${i + 1}`;
    inp.addEventListener("input", () => {
      // Update coalition labels in the table as the user types.
      renderBuilderCFTable();
    });
    lab.appendChild(span);
    lab.appendChild(inp);
    builderLabelsEl.appendChild(lab);
  }
}

function readBuilderCharacteristicFunction(n) {
  // Reads current inputs; returns entries for masks 0..N.
  if (!builderCFTableEl) return [];
  const inputs = Array.from(builderCFTableEl.querySelectorAll("input[data-mask]"));
  const byMask = new Map();
  for (const inp of inputs) {
    const m = parseInt(inp.getAttribute("data-mask") ?? "", 10);
    if (!Number.isFinite(m)) continue;
    const x = parseFloat(String(inp.value ?? "0"));
    byMask.set(m, Number.isFinite(x) ? x : 0.0);
  }

  const N = (1 << n) - 1;
  const out = [];
  for (let mask = 0; mask <= N; mask++) {
    const v = byMask.get(mask) ?? 0.0;
    out.push({ coalition_mask: mask, value: v });
  }
  return out;
}

function writeBuilderCharacteristicFunction(n, entries) {
  // Persist values in the table. If the table is not yet rendered, it will be picked up on render.
  if (!builderCFTableEl) return;
  const map = new Map();
  for (const e of entries ?? []) {
    if (!e || typeof e.coalition_mask !== "number") continue;
    map.set(e.coalition_mask, typeof e.value === "number" && Number.isFinite(e.value) ? e.value : 0.0);
  }
  for (const inp of Array.from(builderCFTableEl.querySelectorAll("input[data-mask]"))) {
    const m = parseInt(inp.getAttribute("data-mask") ?? "", 10);
    if (!Number.isFinite(m)) continue;
    if (map.has(m)) inp.value = String(map.get(m));
  }
}

function renderBuilderCFTable() {
  if (!builderCFTableEl) return;
  const n = getBuilderN();
  const labels = readBuilderLabels(n);
  const existing = readBuilderCharacteristicFunction(n);
  const map = new Map(existing.map((e) => [e.coalition_mask, e.value]));

  const N = (1 << n) - 1;
  builderCFTableEl.innerHTML = "";

  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const h of ["mask", "S", "v(S)"]) {
    const th = document.createElement("th");
    th.textContent = h;
    hr.appendChild(th);
  }
  thead.appendChild(hr);
  builderCFTableEl.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (let mask = 0; mask <= N; mask++) {
    const tr = document.createElement("tr");

    const tdMask = document.createElement("td");
    tdMask.textContent = String(mask);
    tr.appendChild(tdMask);

    const tdS = document.createElement("td");
    tdS.textContent = coalitionLabel(mask, labels);
    tr.appendChild(tdS);

    const tdV = document.createElement("td");
    const inp = document.createElement("input");
    inp.type = "text";
    inp.inputMode = "decimal";
    inp.spellcheck = false;
    inp.setAttribute("data-mask", String(mask));
    inp.value = String(map.get(mask) ?? 0.0);
    if (mask === 0) {
      inp.disabled = true;
      inp.value = "0.0";
    }
    tdV.appendChild(inp);
    tr.appendChild(tdV);

    tbody.appendChild(tr);
  }
  builderCFTableEl.appendChild(tbody);
}

function buildRawSpecFromBuilder() {
  const n = getBuilderN();
  const labels = readBuilderLabels(n);
  const cf = readBuilderCharacteristicFunction(n);

  // Keep the JSON minimal: series is optional (parseAnimationSpec will synthesize one).
  return {
    schema_version: "0.1.0",
    game: {
      n_players: n,
      player_labels: labels,
      characteristic_function: cf,
    },
    series: [],
  };
}

function applyBuilderSpec() {
  try {
    const raw = buildRawSpecFromBuilder();
    const parsed = parseAnimationSpec(raw);
    playing = false;
    playPauseBtn.textContent = "Play";
    applyLoadedSpec(parsed);
    setBuilderStatus("Loaded into the player.");
  } catch (e) {
    setBuilderStatus(`Error: ${e?.message ?? String(e)}`);
    setStatus(`Erro: ${e?.message ?? String(e)}`);
  }
}

async function copyBuilderJson() {
  const raw = buildRawSpecFromBuilder();
  const text = JSON.stringify(raw, null, 2);
  try {
    await navigator.clipboard.writeText(text);
    setBuilderStatus("Copied JSON to clipboard.");
  } catch {
    // Fallback: put into the paste textarea and focus it.
    if (specJsonEl) {
      specJsonEl.value = text;
      specJsonEl.focus();
      setBuilderStatus("Clipboard blocked; JSON was placed in the Paste box.");
    }
  }
}

function resetBuilder(n) {
  const nn = n ?? getBuilderN();
  writeBuilderLabels(defaultPlayerLabels(nn));
  renderBuilderCFTable();
  setBuilderStatus("Ready.");
}

function populateBuilderFromSpec(s) {
  if (!s || !s.game) return;
  const n = s.game.n_players;
  if (builderNEl) builderNEl.value = String(n);
  writeBuilderLabels(Array.isArray(s.game.player_labels) ? s.game.player_labels : defaultPlayerLabels(n));
  renderBuilderCFTable();
  writeBuilderCharacteristicFunction(n, s.game.characteristic_function);
  setBuilderStatus("Populated from current spec.");
}

if (builderNEl) {
  builderNEl.addEventListener("change", () => {
    const n = getBuilderN();
    writeBuilderLabels(defaultPlayerLabels(n));
    renderBuilderCFTable();
  });
}
if (builderApplyBtn) builderApplyBtn.addEventListener("click", applyBuilderSpec);
if (builderResetBtn) builderResetBtn.addEventListener("click", () => resetBuilder());
if (builderCopyJsonBtn) builderCopyJsonBtn.addEventListener("click", () => copyBuilderJson());
if (builderFromCurrentBtn) builderFromCurrentBtn.addEventListener("click", () => populateBuilderFromSpec(spec));

// Initial builder render (defaults to n=3).
resetBuilder(getBuilderN());
'@

  $js = $js.Replace($appendMarker, "$builderCode`r`n$appendMarker")
}

Write-Utf8NoBomAtomic $jsPath $js

Write-Output "demo_game_builder_patched"
