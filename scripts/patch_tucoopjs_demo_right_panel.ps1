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

function Replace-RegexOnce([string]$Text, [string]$Pattern, [string]$Replacement, [string]$Label) {
  $re = [System.Text.RegularExpressions.Regex]::new($Pattern)
  if (-not $re.IsMatch($Text)) {
    throw "Expected pattern not found ($Label)."
  }
  return $re.Replace($Text, $Replacement, 1)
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

if ($index -notmatch 'id="rightbar"') {
  # Replace the existing content block that contains stage + legend + summary + status
  # with a center content column (stage only) plus a right sidebar holding legend/summary/status.
  $pattern = '(?s)<div id="content">\s*<div id="stage">.*?<div class="muted" id="status"></div>\s*</div>'
  $replacement = @'
<div id="content">
        <div id="stage">
          <canvas id="canvas"></canvas>
          <div id="tooltip" class="tooltip hidden"></div>
        </div>
      </div>

      <aside id="rightbar">
        <div class="panel">
          <div class="panel-title">View</div>
          <div class="row">
            <label class="row small">
              <input type="checkbox" id="optShowImputation" checked />
              Imputation
            </label>
            <label class="row small">
              <input type="checkbox" id="optShowCore" checked />
              Core
            </label>
          </div>
          <div class="row">
            <label class="row small">
              <input type="checkbox" id="optShowSolutions" checked />
              Solutions
            </label>
            <label class="row small">
              <input type="checkbox" id="optShowSeriesPoint" checked />
              Series point
            </label>
          </div>
          <label class="row small">
            <input type="checkbox" id="optDepthCue" checked />
            Depth cue (n=4)
          </label>
          <div class="muted small">These toggles affect only drawing (not the underlying spec).</div>
        </div>

        <div class="panel">
          <div class="panel-title">Hover</div>
          <pre id="hoverBox" class="summary hover-box"></pre>
        </div>

        <div class="panel">
          <div class="panel-title">Legend</div>
          <div id="legend" class="row"></div>
        </div>

        <div class="panel">
          <div class="panel-title">Summary</div>
          <pre id="summary" class="summary"></pre>
        </div>

        <div class="muted" id="status"></div>
      </aside>
'@
  $index = Replace-RegexOnce $index $pattern $replacement "index.html content block"
}

Write-Utf8NoBomAtomic $indexPath $index

# -----------------------
# demo/style.css
# -----------------------
$css = Read-Utf8NoBom $cssPath

# Update app grid to three columns if still two (simple replace).
$css = $css.Replace("grid-template-columns: 340px 1fr;", "grid-template-columns: 340px 1fr 360px;")

if ($css -notmatch '#rightbar') {
  $css += @'

#rightbar {
  position: sticky;
  top: 12px;
  align-self: start;
  display: grid;
  gap: 10px;
}

.hover-box.summary {
  max-height: 140px;
}
'@
}

# Mobile layout is already handled by the existing @media rule added by the left panel patch.

Write-Utf8NoBomAtomic $cssPath $css

# -----------------------
# demo/main.js
# -----------------------
$js = Read-Utf8NoBom $jsPath

if ($js -notmatch 'hoverBox') {
  $marker = 'const legendEl = document.getElementById("legend");'
  if ($js -notlike "*$marker*") { throw "Expected marker not found in main.js: legendEl binding" }

  $insert = @'
const hoverBoxEl = document.getElementById("hoverBox");
const optShowImputationEl = document.getElementById("optShowImputation");
const optShowCoreEl = document.getElementById("optShowCore");
const optShowSolutionsEl = document.getElementById("optShowSolutions");
const optShowSeriesPointEl = document.getElementById("optShowSeriesPoint");
const optDepthCueEl = document.getElementById("optDepthCue");
'@
  $js = $js.Replace($marker, "$marker`r`n$insert")

  # In destroyViz, also clear hoverBox.
  $destroyMarker = '  if (tooltipEl) tooltipEl.classList.add("hidden");'
  if ($js -like "*$destroyMarker*") {
    $js = $js.Replace(
      $destroyMarker,
      ($destroyMarker + "`r`n" + '  if (hoverBoxEl) hoverBoxEl.textContent = "";')
    )
  }

  # In applyLoadedSpec onHover callback, mirror into hoverBox.
  $onHoverNeedle = '      tooltipEl.textContent = formatHoverInfo(info);'
  if ($js -like "*$onHoverNeedle*") {
    $js = $js.Replace(
      $onHoverNeedle,
      "$onHoverNeedle`r`n      if (hoverBoxEl) hoverBoxEl.textContent = formatHoverInfo(info);"
    )
  }
  $onHoverClearNeedle = '        tooltipEl.classList.add("hidden");'
  if ($js -like "*$onHoverClearNeedle*") {
    $js = $js.Replace(
      $onHoverClearNeedle,
      ($onHoverClearNeedle + "`r`n" + '        if (hoverBoxEl) hoverBoxEl.textContent = "";')
    )
  }

  # After viz is constructed, wire view toggles (best-effort).
  $afterCtor = '  renderLegend();'
  $toggleCode = @'

  const syncDraw = () => {
    if (!viz) return;
    viz.setDrawOptions({
      showImputation: optShowImputationEl ? optShowImputationEl.checked : true,
      showCore: optShowCoreEl ? optShowCoreEl.checked : true,
      showSolutions: optShowSolutionsEl ? optShowSolutionsEl.checked : true,
      showSeriesPoint: optShowSeriesPointEl ? optShowSeriesPointEl.checked : true,
      depthCue: optDepthCueEl ? optDepthCueEl.checked : true,
    });
  };
  const bind = (el) => {
    if (!el) return;
    el.addEventListener("change", syncDraw);
  };
  bind(optShowImputationEl);
  bind(optShowCoreEl);
  bind(optShowSolutionsEl);
  bind(optShowSeriesPointEl);
  bind(optDepthCueEl);

  // Apply once to ensure explicit values (instead of relying on defaults).
  syncDraw();
'@
  if ($js -like "*$afterCtor*") {
    $js = $js.Replace($afterCtor, "$afterCtor`r`n$toggleCode")
  }
}

Write-Utf8NoBomAtomic $jsPath $js

Write-Output "demo_right_panel_patched"
