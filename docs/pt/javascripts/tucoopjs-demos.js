(function () {
  const players = new WeakMap();

  function safeJsonParse(text) {
    try {
      return JSON.parse(text);
    } catch (_err) {
      return null;
    }
  }

  function parseBoolAttr(el, name, fallback = null) {
    const raw = el.getAttribute(name);
    if (raw === null) return fallback;
    if (raw === "") return true;
    const v = String(raw).trim().toLowerCase();
    if (["1", "true", "yes", "y", "on"].includes(v)) return true;
    if (["0", "false", "no", "n", "off"].includes(v)) return false;
    return fallback;
  }

  function parseNumberAttr(el, name, fallback = null) {
    const raw = el.getAttribute(name);
    if (raw === null) return fallback;
    const x = Number(raw);
    return Number.isFinite(x) ? x : fallback;
  }

  function parseIntAttr(el, name, fallback = null) {
    const raw = el.getAttribute(name);
    if (raw === null) return fallback;
    const x = Number.parseInt(raw, 10);
    return Number.isFinite(x) ? x : fallback;
  }

  function getJsonAttr(el, name) {
    const raw = el.getAttribute(name);
    if (!raw) return null;
    return safeJsonParse(raw);
  }

  function getSpec(el) {
    const raw = el.getAttribute("data-tucoopjs-spec");
    if (!raw) return null;
    const parsed = safeJsonParse(raw);
    if (!parsed || typeof parsed !== "object") return null;

    const hasSeries = Array.isArray(parsed.series) && parsed.series.length > 0;
    return { spec: parsed, hasSeries };
  }

  function ensureReadout(el) {
    let readout = el.querySelector(".tucoopjs-readout");
    if (!readout) {
      readout = document.createElement("pre");
      readout.className = "tucoopjs-readout";
      el.appendChild(readout);
    }
    return readout;
  }

  function ensureCanvas(el) {
    let canvas = el.querySelector("canvas");
    if (!canvas) {
      canvas = document.createElement("canvas");
      canvas.className = "tucoopjs-canvas";
      el.appendChild(canvas);
    }
    return canvas;
  }

  function cssVar(name) {
    const host = document.body || document.documentElement;
    const v = getComputedStyle(host).getPropertyValue(name);
    const s = (v || "").trim();
    return s.length ? s : null;
  }

  function cssVarFirst(names, fallback) {
    for (const n of names) {
      const v = cssVar(n);
      if (v) return v;
    }
    return fallback;
  }

  function withAlpha(color, alpha) {
    const c = (color || "").trim();
    if (!c) return c;
    const mRgb = c.match(/^rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)$/i);
    if (mRgb) return `rgba(${mRgb[1]}, ${mRgb[2]}, ${mRgb[3]}, ${alpha})`;
    const mRgba = c.match(/^rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.]+)\s*\)$/i);
    if (mRgba) return `rgba(${mRgba[1]}, ${mRgba[2]}, ${mRgba[3]}, ${alpha})`;
    const mHex = c.match(/^#([0-9a-f]{6})$/i);
    if (mHex) {
      const hex = mHex[1];
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    return c;
  }

  function themeDrawOptions() {
    const bg = cssVarFirst(["--md-default-bg-color"], "#121212");
    const fg = cssVarFirst(["--md-default-fg-color", "--md-typeset-color"], "#dcdcdc");
    const accent = cssVarFirst(["--md-accent-fg-color", "--md-typeset-a-color"], "#00ffaa");
    const primary = cssVarFirst(["--md-primary-fg-color"], accent);

    // Using `primary` for fills can become white in light themes; prefer `accent` for translucent set fills.
    const accentTransparent = cssVarFirst(["--md-accent-fg-color--transparent"], withAlpha(accent, 0.12));

    return {
      bg,
      fg,
      // Used by the low-level fallback renderers (drawTwoPlayerTU/drawThreePlayerSimplex).
      fallbackPointColor: accent,
      // CanvasVizPlayer (tucoopjs core) draw options.
      seriesPointColor: accent,
      corePointColor: primary,
      coreStroke: accent,
      coreFill: accentTransparent,
      // Imputation simplex (separate from other sets)
      imputationStroke: withAlpha(accent, 0.55),
      imputationFill: accentTransparent,
    };
  }

  function setCanvasCssSize(canvas, cssWidth, cssHeight) {
    canvas.style.width = cssWidth + "px";
    canvas.style.height = cssHeight + "px";
  }

  function formatHover(info) {
    const f = (x) => (Number.isFinite(x) ? x.toFixed(2) : "NaN");
    const alloc = Array.isArray(info.allocation) ? info.allocation.map(f).join(", ") : "";
    const excess = f(info.maxExcess);
    const blocker = info.blockingCoalitionLabel || "";
    const kind = info.kind || "";
    return `${kind}  x=[${alloc}]\nmaxExcess=${excess}  blocker=${blocker}`;
  }

  function renderInto(el) {
    const core = window.TUCoopCore;
    if (!core) return;

    const specInfo = getSpec(el);
    if (!specInfo) return;
    const rawSpec = specInfo.spec;

    const drawOverrides = getJsonAttr(el, "data-tucoopjs-draw");
    const playerOverrides = getJsonAttr(el, "data-tucoopjs-player");
    const deriveOverrides = getJsonAttr(el, "data-tucoopjs-derive");

    let spec = rawSpec;
    if (typeof core.parseAnimationSpec === "function") {
      try {
        spec = core.parseAnimationSpec(rawSpec);
      } catch (_err) {
        return;
      }
    }

    if (typeof core.deriveAnalysis === "function") {
      try {
        const deriveOpts = {
          maxPlayers: 4,
          computeSolutions: false,
          computeSets: true,
          ...(deriveOverrides && typeof deriveOverrides === "object" ? deriveOverrides : {}),
        };
        spec = core.deriveAnalysis(spec, deriveOpts);
      } catch (_err) {
        // Non-fatal: visualization can still render without analysis.
      }
    }

    const seriesId =
      el.getAttribute("data-tucoopjs-series") ||
      el.getAttribute("data-tucoopjs-series-id") ||
      (playerOverrides && typeof playerOverrides.seriesId === "string" ? playerOverrides.seriesId : null);

    let desiredT = parseNumberAttr(el, "data-tucoopjs-t", null);
    const desiredFrameIndex = parseIntAttr(el, "data-tucoopjs-frame", null);

    let frame = null;
    if (typeof core.AnimationPlayer === "function") {
      try {
        const ap = new core.AnimationPlayer(spec, { seriesId: seriesId ?? undefined, loop: false });
        if (desiredFrameIndex !== null) {
          const seriesObj = ap.series;
          const frames = Array.isArray(seriesObj?.frames) ? seriesObj.frames : [];
          if (frames.length > 0) {
            const idx = Math.max(0, Math.min(frames.length - 1, desiredFrameIndex));
            frame = frames[idx];
            if (desiredT === null && typeof frame?.t === "number") desiredT = frame.t;
          }
        }
        if (!frame && desiredT !== null) frame = ap.frameAt(desiredT);
        if (!frame) frame = ap.frameAt(0);
      } catch (_err) {
        frame = null;
      }
    }

    if (desiredT === null) desiredT = typeof frame?.t === "number" ? frame.t : 0;

    const canvas = ensureCanvas(el);
    const width = Math.max(320, Math.min(820, el.clientWidth || 640));
    const heightAttr = el.getAttribute("data-tucoopjs-height");
    const height = heightAttr ? Math.max(180, Number(heightAttr) || 0) : 420;
    setCanvasCssSize(canvas, width, height);

    const colors = themeDrawOptions();
    const readoutEnabled = parseBoolAttr(el, "data-tucoopjs-readout", true);
    const readout = readoutEnabled ? ensureReadout(el) : null;
    if (readout) readout.textContent = "";

    if (typeof core.CanvasVizPlayer === "function") {
      const draw = {
        padding: 44,
        ...colors,
        showPlayerLabels: true,
        showSeriesPoint: specInfo.hasSeries,
        playerLabelColor: colors.fg,
        playerLabelBg: withAlpha(colors.bg, 0.55),
        playerLabelBorder: withAlpha(colors.fg, 0.18),
        ...(drawOverrides && typeof drawOverrides === "object" ? drawOverrides : {}),
      };

      const desiredBlockingOverlay =
        typeof playerOverrides?.enableBlockingRegionOverlay === "boolean"
          ? playerOverrides.enableBlockingRegionOverlay
          : typeof playerOverrides?.blockingOverlayEnabled === "boolean"
            ? playerOverrides.blockingOverlayEnabled
            : null;

      const hoverTooltip = playerOverrides?.hoverTooltip ?? { enabled: true, followCursor: true };

      const existing = players.get(el);
      if (existing && typeof existing.setDrawOptions === "function") {
        existing.setDrawOptions(draw);
        if (typeof existing.setSeries === "function" && typeof seriesId === "string" && seriesId.length) {
          try {
            existing.setSeries(seriesId);
          } catch (_err) {
            // Ignore: unknown series id
          }
        }
        if (desiredBlockingOverlay !== null && typeof existing.setBlockingRegionOverlayEnabled === "function") {
          existing.setBlockingRegionOverlayEnabled(desiredBlockingOverlay);
        }
        existing.renderFrame?.(desiredT);
        return;
      }

      const opts = {
        ...(playerOverrides && typeof playerOverrides === "object" ? playerOverrides : {}),
        loop: playerOverrides?.loop ?? false,
        seriesId: seriesId ?? playerOverrides?.seriesId ?? undefined,
        enableBlockingRegionOverlay: desiredBlockingOverlay ?? undefined,
        onHover: readout
          ? (info) => {
              readout.textContent = info ? formatHover(info) : "";
            }
          : playerOverrides?.onHover,
      };

      // Avoid clobbering our computed defaults when a page passes playerOverrides.draw.
      opts.draw = draw;
      opts.hoverTooltip = hoverTooltip;

      const player = new core.CanvasVizPlayer(canvas, spec, opts);

      player.renderFrame(desiredT);
      players.set(el, player);
      return;
    }

    // Fallback: low-level single-frame render (no tooltip/labels).
    if (!frame) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = Math.max(1, Math.round(width));
    canvas.height = Math.max(1, Math.round(height));
    const n = spec?.game?.n_players;
    if (n === 3 && typeof core.drawThreePlayerSimplex === "function") {
      core.drawThreePlayerSimplex(ctx, spec, frame, { padding: 44, bg: colors.bg, fg: colors.fg, pointColor: colors.fallbackPointColor });
    } else if (n === 2 && typeof core.drawTwoPlayerTU === "function") {
      core.drawTwoPlayerTU(ctx, spec, frame, { padding: 44, bg: colors.bg, fg: colors.fg, pointColor: colors.fallbackPointColor });
    }
  }

  function boot() {
    document.querySelectorAll("[data-tucoopjs-demo]").forEach((el) => {
      try {
        renderInto(el);
      } catch (_err) {
        // Best-effort: never break navigation/rendering.
      }
    });
  }

  // MkDocs Material SPA support
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(() => setTimeout(boot, 0));
  } else {
    document.addEventListener("DOMContentLoaded", boot);
  }

  // Re-theme without navigation (palette toggle).
  const mo = new MutationObserver(() => setTimeout(boot, 0));
  mo.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-md-color-scheme", "data-md-color-primary", "data-md-color-accent"],
  });
  document.addEventListener("DOMContentLoaded", () => {
    if (document.body) {
      mo.observe(document.body, {
        attributes: true,
        attributeFilter: ["data-md-color-scheme", "data-md-color-primary", "data-md-color-accent"],
      });
    }
  });
})();
