(() => {
  const engine = new HandwareEngine();

  // DOM refs
  const statusDot = document.getElementById("statusDot");
  const emptyStatus = document.getElementById("emptyStatus");
  const statusMeta = document.getElementById("statusMeta");
  const errorBanner = document.getElementById("errorBanner");

  const brandHome = document.getElementById("brandHome");
  const btnToggleSettings = document.getElementById("btnToggleSettings");
  const settingsDrawer = document.getElementById("settingsDrawer");
  const selLang = document.getElementById("selLang");
  const selPolarity = document.getElementById("selPolarity");
  const photoRangeC = document.getElementById("photoRangeC");
  const photoCVal = document.getElementById("photoCVal");
  const rangeBigram = document.getElementById("rangeBigram");
  const bigramVal = document.getElementById("bigramVal");
  const rangeTopK = document.getElementById("rangeTopK");
  const topKVal = document.getElementById("topKVal");
  const photoChkLines = document.getElementById("photoChkLines");
  const chkAutoOrient = document.getElementById("chkAutoOrient");
  const siglasBox = document.getElementById("siglasBox");

  const photoInput = document.getElementById("photoInput");
  const emptyState = document.getElementById("emptyState");
  const dropZone = document.getElementById("dropZone");
  const readerView = document.getElementById("readerView");

  const btnRotatePhoto = document.getElementById("btnRotatePhoto");
  const btnZoneToggle = document.getElementById("btnZoneToggle");
  const btnReadAll = document.getElementById("btnReadAll");
  const btnCopyAll = document.getElementById("btnCopyAll");
  const btnJumpProcess = document.getElementById("btnJumpProcess");
  const btnZoomIn = document.getElementById("btnZoomIn");
  const btnZoomOut = document.getElementById("btnZoomOut");
  const btnFitPhoto = document.getElementById("btnFitPhoto");
  const btnLayerOrig = document.getElementById("btnLayerOrig");
  const btnLayerBin = document.getElementById("btnLayerBin");

  const tabRead = document.getElementById("tabRead");
  const tabProcess = document.getElementById("tabProcess");

  const textSummary = document.getElementById("textSummary");
  const liveTextBlock = document.getElementById("liveTextBlock");
  const tokensStrip = document.getElementById("tokensStrip");
  const wordInspector = document.getElementById("wordInspector");
  const inspectorTitle = document.getElementById("inspectorTitle");
  const inspectorList = document.getElementById("inspectorList");
  const btnAddInspectorSigla = document.getElementById("btnAddInspectorSigla");

  // Process inspector refs (5 etapas v2)
  const pipelineStats = document.getElementById("pipelineStats");
  const procStage1Badge = document.getElementById("procStage1Badge");
  const procStage1 = document.getElementById("procStage1");
  const procStage2Meta = document.getElementById("procStage2Meta");
  const procStage2Img = document.getElementById("procStage2Img");
  const procStage3Meta = document.getElementById("procStage3Meta");
  const procStage3Img = document.getElementById("procStage3Img");
  const procWordBadge = document.getElementById("procWordBadge");
  const procWordPicker = document.getElementById("procWordPicker");
  const procGlyphTitle = document.getElementById("procGlyphTitle");
  const procGlyphs = document.getElementById("procGlyphs");
  const procHypSection = document.getElementById("procHypSection");
  const procHyps = document.getElementById("procHyps");
  const beamTreeSvg = document.getElementById("beamTreeSvg");
  const procBeamTable = document.getElementById("procBeamTable");
  const procBinaryImg = document.getElementById("procBinaryImg");

  const photoStageWrap = document.getElementById("photoStageWrap");
  const photoStage = document.getElementById("photoStage");
  const photoCtx = photoStage.getContext("2d");

  // State
  let photoImg = null;
  let currentObjectUrl = null;
  let photoRot = 0;
  let manualRotLock = false;
  let rotatedCanvas = null;
  let displayCanvas = null; // workCanvas (ya auto-rotado/enderezado) o rotatedCanvas
  let binaryImgEl = null;
  let showBinaryLayer = false;

  let zoom = 1, panX = 0, panY = 0;
  let zoneMode = false;
  let dragMode = null, spaceDown = false, dragStart = null, draftBox = null;
  const activePointers = new Map();
  let pinchState = null;

  let pendingRead = false;
  let isReading = false;
  let queuedReadRoi = undefined;
  let readSeq = 0;
  let currentRoi = null;
  let photoResult = null;
  let selectedWordId = null;
  let heicLoaderPromise = null;
  let currentTab = "read";
  let handlingPopState = false;

  function formatLangLabel(code) {
    if (code === "en") return "EN";
    if (code === "both") return "ES + EN";
    return "ES";
  }

  function pushNavState(view) {
    if (handlingPopState) return;
    try {
      if (history.state?.view !== view) {
        history.pushState({ view }, "");
      }
    } catch {}
  }

  function setZoneMode(on) {
    zoneMode = Boolean(on);
    btnZoneToggle.classList.toggle("btn-toggle-active", zoneMode);
    btnZoneToggle.setAttribute("aria-pressed", String(zoneMode));
    btnZoneToggle.textContent = zoneMode ? "Marcando zona" : "Acotar zona";
    photoStage.style.cursor = zoneMode ? "crosshair" : "grab";
    if (!zoneMode) draftBox = null;
  }

  function setSettingsOpen(open) {
    settingsDrawer.classList.toggle("hidden", !open);
    btnToggleSettings.setAttribute("aria-expanded", String(open));
  }

  function goHome() {
    setSettingsOpen(false);
    setZoneMode(false);
    clearError();
    photoImg = null;
    rotatedCanvas = null;
    displayCanvas = null;
    binaryImgEl = null;
    photoResult = null;
    currentRoi = null;
    selectedWordId = null;
    pendingRead = false;
    queuedReadRoi = undefined;
    readSeq++;
    showBinaryLayer = false;
    btnLayerOrig.classList.add("active");
    btnLayerBin.classList.remove("active");
    if (currentObjectUrl) {
      try { URL.revokeObjectURL(currentObjectUrl); } catch {}
      currentObjectUrl = null;
    }
    readerView.classList.add("hidden");
    emptyState.classList.remove("hidden");
    currentTab = "read";
    setStatus(engine.ready ? "ready" : "loading", engine.ready ? "Listo · 100 % offline" : "Cargando motor offline…");
  }

  // Manejo unificado del botón Atrás (Android APK + Web/PWA)
  function handleBackNavigation() {
    if (!settingsDrawer.classList.contains("hidden")) {
      setSettingsOpen(false);
      return true;
    }
    if (zoneMode) {
      setZoneMode(false);
      drawPhoto();
      return true;
    }
    if (!readerView.classList.contains("hidden")) {
      if (!tabProcess.classList.contains("hidden")) {
        switchTab("read", { skipHistory: true });
        return true;
      }
      goHome();
      return true;
    }
    return false;
  }
  window.handwareHandleBack = handleBackNavigation;

  window.addEventListener("popstate", () => {
    handlingPopState = true;
    try {
      handleBackNavigation();
    } finally {
      handlingPopState = false;
    }
  });

  function ensureHeicDecoder() {
    if (typeof window.heic2any === "function") return Promise.resolve(window.heic2any);
    if (heicLoaderPromise) return heicLoaderPromise;
    heicLoaderPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "vendor/heic2any/heic2any.min.js";
      s.onload = () => {
        if (typeof window.heic2any === "function") resolve(window.heic2any);
        else reject(new Error("Decodificador HEIC no disponible"));
      };
      s.onerror = () => reject(new Error("No se pudo cargar el decodificador HEIC offline"));
      document.head.appendChild(s);
    });
    return heicLoaderPromise;
  }

  async function isHeicLikeFile(file) {
    const name = (file.name || "").toLowerCase();
    const type = (file.type || "").toLowerCase();
    if (/\.(heic|heif|hif)$/.test(name) || type.includes("heic") || type.includes("heif")) return true;
    try {
      const buf = await file.slice(0, 16).arrayBuffer();
      const b = new Uint8Array(buf);
      if (b.length >= 12 && b[4] === 0x66 && b[5] === 0x74 && b[6] === 0x79 && b[7] === 0x70) {
        const brand = String.fromCharCode(b[8], b[9], b[10], b[11]).toLowerCase();
        if (["heic", "heix", "hevc", "hevx", "mif1", "msf1", "heim", "heis"].includes(brand)) return true;
      }
    } catch {}
    return false;
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }
  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }
  function setStatus(kind, msg) {
    statusDot.classList.remove("loading", "ready", "error");
    statusDot.classList.add(kind);
    statusDot.title = msg;
    emptyStatus.textContent = msg;
    statusMeta.textContent = msg;
  }

  function switchTab(tabName, opts = {}) {
    currentTab = tabName;
    document.querySelectorAll(".vtab").forEach((b) => {
      const on = b.dataset.tab === tabName;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    tabRead.classList.toggle("hidden", tabName !== "read");
    tabProcess.classList.toggle("hidden", tabName !== "process");
    if (tabName === "process" && !opts.skipHistory) {
      pushNavState("process");
    }
    if (tabName === "read") {
      requestAnimationFrame(() => { resizePhotoStage(); fitPhoto(); });
    } else {
      renderProcessPanel();
    }
  }

  function copyText(text, btn) {
    if (!text) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).catch(() => {});
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); } catch {}
      ta.remove();
    }
    if (btn) {
      const prev = btn.textContent;
      btn.textContent = "Copiado";
      setTimeout(() => { btn.textContent = prev; }, 1200);
    }
  }

  function renderSiglas() {
    siglasBox.innerHTML = "";
    for (const s of [...engine.userSiglas].sort()) {
      const pill = document.createElement("span");
      pill.className = "sigla-pill";
      pill.textContent = s;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = "×";
      btn.setAttribute("aria-label", `Quitar sigla ${s}`);
      btn.addEventListener("click", () => {
        engine.removeSigla(s);
        renderSiglas();
        if (rotatedCanvas && engine.ready) runAutoRead(currentRoi);
      });
      pill.appendChild(btn);
      siglasBox.appendChild(pill);
    }
  }

  function rebuildPhotoText() {
    if (!photoResult || !photoResult.words.length) return "";
    const linesMap = new Map();
    for (const w of photoResult.words) {
      if (!linesMap.has(w.lineIndex)) linesMap.set(w.lineIndex, []);
      linesMap.get(w.lineIndex).push(w.text);
    }
    return [...linesMap.keys()]
      .sort((a, b) => a - b)
      .map((li) => linesMap.get(li).join(" "))
      .join("\n");
  }

  function renderBeamTreeSvg(wordObj) {
    const svg = beamTreeSvg;
    svg.innerHTML = "";
    const tree = wordObj?.tree;
    if (!tree || !tree.columns || tree.columns.length === 0) return;

    const cols = tree.columns;
    const colGap = 116;
    const rowGap = 52;
    const padX = 50;
    const padY = 44;
    const maxRows = Math.max(...cols.map((c) => c.nodes.length), 1);
    const width = Math.max(320, padX * 2 + (cols.length - 1) * colGap + 40);
    const height = Math.max(220, padY * 2 + (maxRows - 1) * rowGap + 44);

    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(height));
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const NS = "http://www.w3.org/2000/svg";
    const el = (tag, attrs = {}, txt = null) => {
      const n = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
      if (txt !== null) n.textContent = txt;
      return n;
    };

    const nodeXY = (pos, idx) => ({
      x: padX + pos * colGap,
      y: padY + idx * rowGap,
    });

    const winPath = tree.winningPath || [];

    // 1. Dibujar aristas (vínculos / pesos de bigramas)
    for (const edge of tree.edges) {
      const p1 = nodeXY(edge.fromPos, edge.fromIdx);
      const p2 = nodeXY(edge.toPos, edge.toIdx);
      const isWin =
        winPath[edge.fromPos] === edge.fromIdx && winPath[edge.toPos] === edge.toIdx;

      // Normalizar fuerza del bigrama: -2.0 es fuerte, -8.5 es muy débil
      const strength = Math.max(0, Math.min(1, (edge.bigramLogP + 8.5) / 6.5));
      if (!isWin && strength < 0.12 && cols.length > 6) continue; // evitar telaraña ilegible en palabras largas

      const stroke = isWin ? "#1a4be0" : strength > 0.5 ? "rgba(18,128,74,0.45)" : "rgba(17,17,17,0.14)";
      const strokeW = isWin ? 3.0 : 0.9 + strength * 1.4;
      const line = el("line", {
        x1: p1.x + 22,
        y1: p1.y,
        x2: p2.x - 22,
        y2: p2.y,
        stroke,
        "stroke-width": strokeW.toFixed(2),
      });
      if (!isWin && strength < 0.35) line.setAttribute("stroke-dasharray", "3 3");
      svg.appendChild(line);

      if (isWin) {
        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2 - 6;
        svg.appendChild(
          el(
            "text",
            {
              x: mx,
              y: my,
              "text-anchor": "middle",
              fill: "#1a4be0",
              "font-size": "10",
              "font-family": "ui-monospace, monospace",
              "font-weight": "600",
            },
            edge.bigramLogP.toFixed(1)
          )
        );
      }
    }

    // 2. Dibujar encabezados de posición y nodos
    for (const col of cols) {
      const hx = padX + col.pos * colGap;
      svg.appendChild(
        el(
          "text",
          {
            x: hx,
            y: 16,
            "text-anchor": "middle",
            fill: "#5c5f66",
            "font-size": "11",
            "font-family": "ui-monospace, monospace",
          },
          `#${col.pos + 1}`
        )
      );

      for (const nd of col.nodes) {
        const { x, y } = nodeXY(col.pos, nd.idx);
        const isWin = winPath[col.pos] === nd.idx;

        svg.appendChild(
          el("rect", {
            x: x - 24,
            y: y - 16,
            width: 48,
            height: 32,
            rx: 7,
            fill: isWin ? "#1a4be0" : "#ffffff",
            stroke: isWin ? "#1a4be0" : "#c9ccd4",
            "stroke-width": isWin ? "2" : "1",
          })
        );
        svg.appendChild(
          el(
            "text",
            {
              x,
              y: y - 1,
              "text-anchor": "middle",
              fill: isWin ? "#ffffff" : "#111111",
              "font-size": "13",
              "font-weight": "700",
              "font-family": "system-ui, sans-serif",
            },
            nd.char
          )
        );
        svg.appendChild(
          el(
            "text",
            {
              x,
              y: y + 11,
              "text-anchor": "middle",
              fill: isWin ? "rgba(255,255,255,0.88)" : "#5c5f66",
              "font-size": "9.5",
              "font-family": "ui-monospace, monospace",
            },
            `${Math.round(nd.prob * 100)}%`
          )
        );
      }
    }
  }

  function renderProcessPanel() {
    pipelineStats.innerHTML = "";
    if (procStage1) procStage1.innerHTML = "";
    if (procStage1Badge) { procStage1Badge.textContent = "—"; procStage1Badge.classList.remove("is-raw"); }
    if (procStage2Meta) procStage2Meta.textContent = "—";
    if (procStage2Img) { procStage2Img.removeAttribute("src"); procStage2Img.classList.add("hidden"); }
    if (procStage3Meta) procStage3Meta.textContent = "—";
    if (procStage3Img) { procStage3Img.removeAttribute("src"); procStage3Img.classList.add("hidden"); }
    procWordPicker.innerHTML = "";
    procGlyphs.innerHTML = "";
    procHyps.innerHTML = "";
    procBeamTable.innerHTML = "";
    beamTreeSvg.innerHTML = "";

    if (!photoResult) return;

    const r = photoResult;
    const pt = r.pipelineTrace || {};
    const s1 = pt.stage1 || null;
    const s2 = pt.stage2 || null;
    const s3 = pt.stage3 || null;
    const s4 = pt.stage4 || null;
    const s5 = pt.stage5 || null;
    const gsz = r.glyphSize || engine.glyphSize || 96;
    if (procGlyphTitle) {
      procGlyphTitle.innerHTML = `4. Recortes ${gsz}×${gsz} y distancias vectoriales <span class="mono-val">(handware.onnx)</span>`;
    }
    const isV2 = pt.version === "v2";
    const stats = [
      ["Pipeline", isV2 ? `v2 · 5 etapas · ${gsz}px` : `Híbrido · ${gsz}px`],
      ["Resolución", `${r.workW || 0}×${r.workH || 0}`],
      ["Idioma", selLang.value === "auto" ? `Auto → ${formatLangLabel(r.detectedLang)}` : formatLangLabel(r.detectedLang)],
      ["Orientación", r.autoRotCw ? `+${r.autoRotCw * 90}°` : "0°"],
      ["Deskew", `${(r.deskewDeg || 0).toFixed(1)}°`],
      ["Regiones E2", s2 ? String(s2.regionCount) : "—"],
      ["Letras", String(r.glyphCount)],
      ["Palabras", String(r.words.length)],
      ["Ruido", String(r.rejectedCount || 0)],
      ["Total", `${r.elapsedMs} ms`],
    ];
    if (s1 || s2 || s3 || s4) {
      const br = [];
      if (s1) br.push(`E1 ${s1.elapsedMs}ms`);
      if (s2) br.push(`E2 ${s2.elapsedMs}ms`);
      if (s3) br.push(`E3 ${s3.elapsedMs}ms`);
      if (s4 && s4.elapsedMs) br.push(`E4 ${s4.elapsedMs}ms`);
      if (s5 && s5.elapsedMs) br.push(`E5 ${s5.elapsedMs}ms`);
      if (br.length) stats.push(["Etapas", br.join(" · ")]);
    }
    for (const [k, v] of stats) {
      const chip = document.createElement("div");
      chip.className = "pipe-chip";
      chip.innerHTML = `<strong>${k}:</strong>${v}`;
      pipelineStats.appendChild(chip);
    }

    // Etapa 1: Orientación (orient.onnx)
    if (procStage1 && procStage1Badge) {
      if (s1) {
        const bestDeg = (s1.autoRotCw || 0) * 90;
        const v180Tag = s1.verified180 ? " · 180° verificado" : "";
        procStage1Badge.textContent = s1.usedNeural
          ? `${bestDeg}° · deskew ${(s1.deskewDeg || 0).toFixed(1)}° · ${Math.round((s1.confidence || 0) * 100)}%${v180Tag}`
          : `${bestDeg}° · fallback Radon`;
        const probs = Array.isArray(s1.probs) && s1.probs.length === 4 ? s1.probs : [0, 0, 0, 0];
        const bars = probs
          .map((p, i) => {
            const pct = Math.max(0, Math.min(100, p * 100));
            return `
              <div class="orient-bar-row${i === (s1.autoRotCw || 0) ? " is-best" : ""}">
                <span>${i * 90}°</span>
                <span class="orient-bar-track"><span class="orient-bar-fill" style="width:${pct.toFixed(0)}%"></span></span>
                <span>${pct.toFixed(0)}%</span>
              </div>`;
          })
          .join("");
        procStage1.innerHTML = `
          <div class="orient-bars">${bars}</div>
          <div class="stage-meta"><span>Tiempo: ${s1.elapsedMs} ms</span><span>Deskew fino (Radon ±44°): ${(s1.deskewDeg || 0).toFixed(1)}°</span></div>
        `;
      } else {
        procStage1Badge.textContent = "Omitida (zona manual / off)";
        procStage1Badge.classList.add("is-raw");
        procStage1.innerHTML = `<div class="stage-meta">No se ejecutó auto-orientación en esta lectura.</div>`;
      }
    }

    // Etapa 2: Selector de regiones (region_selector.onnx)
    if (procStage2Meta && procStage2Img) {
      if (s2) {
        procStage2Meta.textContent = `${s2.regionCount} regiones · ${s2.discardedPct}% fondo descartado · ${s2.darkCount} osc / ${s2.lightCount} cl · ${s2.elapsedMs} ms`;
        if (s2.overlayDataUrl) {
          procStage2Img.src = s2.overlayDataUrl;
          procStage2Img.classList.remove("hidden");
        }
      } else {
        procStage2Meta.textContent = "No disponible en esta lectura";
      }
    }

    // Etapa 3: Divisor de letras y espacios (letter_splitter.onnx)
    if (procStage3Meta && procStage3Img) {
      if (s3) {
        const splitTxt = s3.splitCount ? ` · ${s3.splitCount} cortes por valle` : "";
        procStage3Meta.textContent = `${s3.sheetCount} hojas · ${s3.stripCount} renglones · ${s3.charCount} glifos${splitTxt} · ${s3.elapsedMs} ms`;
        if (s3.previewDataUrl) {
          procStage3Img.src = s3.previewDataUrl;
          procStage3Img.classList.remove("hidden");
        }
      } else {
        procStage3Meta.textContent = "No disponible en esta lectura";
      }
    }

    if (r.binaryDataUrl) procBinaryImg.src = r.binaryDataUrl;

    if (!r.words.length) {
      procWordBadge.textContent = "Sin palabras";
      procWordBadge.classList.add("is-raw");
      return;
    }

    for (const w of r.words) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "word-token";
      if (!w.isConfirmed) chip.classList.add("is-raw");
      if (w.id === selectedWordId) chip.classList.add("is-selected");
      chip.textContent = w.text;
      chip.addEventListener("click", () => {
        selectedWordId = w.id;
        renderOutput();
        renderProcessPanel();
        drawPhoto();
      });
      procWordPicker.appendChild(chip);
    }

    const active = r.words.find((w) => w.id === selectedWordId) || r.words[0];
    selectedWordId = active.id;

    procWordBadge.textContent = active.isConfirmed
      ? `${active.text} · ${active.sources.join(" / ")}`
      : `${active.text} · Posible sigla`;
    procWordBadge.classList.toggle("is-raw", !active.isConfirmed);

    // 1. Recortes (64×64 o 96×96) + Top-K embeddings
    for (const g of active.glyphs) {
      const card = document.createElement("div");
      card.className = "glyph-card";
      const barsHtml = g.topK
        .slice(0, 4)
        .map((c, idx) => {
          const pct = Math.max(0, Math.min(100, c.prob * 100));
          return `
            <div class="gbar-row${idx === 0 ? " top1" : ""}">
              <span>${c.char}</span>
              <span class="gbar-track"><span class="gbar-fill" style="width:${pct.toFixed(0)}%"></span></span>
              <span>${pct.toFixed(0)}%</span>
            </div>`;
        })
        .join("");

      card.innerHTML = `
        <div class="glyph-top">
          <img src="${g.tileUrl}" alt="Recorte ${g.pos + 1}" />
          <div>
            <div class="glyph-pos">#${g.pos + 1}</div>
            <div class="glyph-best">${g.char}</div>
            <div class="glyph-sim">cos ${g.bestCharSim.toFixed(2)}</div>
          </div>
        </div>
        <div class="glyph-bars">${barsHtml}</div>
      `;
      procGlyphs.appendChild(card);
    }

    // 2. Hipótesis de segmentación (si hubo)
    if (active.hypotheses && active.hypotheses.length > 1) {
      procHypSection.classList.remove("hidden");
      for (const h of active.hypotheses) {
        const div = document.createElement("div");
        div.className = "hyp-card" + (h.winner ? " winner" : "");
        div.innerHTML = `<strong>${h.word}</strong> · ${h.label} · ${h.isConfirmed ? "Diccionario" : "Sin dicc."} · score ${h.normScore}`;
        procHyps.appendChild(div);
      }
    } else {
      procHypSection.classList.add("hidden");
    }

    // 3. Árbol SVG
    renderBeamTreeSvg(active);

    // 4. Tabla Beam Search
    const list = active.beamAll || [];
    list.forEach((row, idx) => {
      const tr = document.createElement("tr");
      if (row.word === active.text) tr.classList.add("is-winner");
      const status = row.isConfirmed ? row.sources.join(" · ") : "Sin dicc.";
      tr.innerHTML = `
        <td class="mono">${idx + 1}</td>
        <td><strong>${row.word}</strong></td>
        <td class="mono">${row.visualScore.toFixed(2)}</td>
        <td class="mono">${row.transScore.toFixed(2)}</td>
        <td class="mono">+${(row.freqBonus || 0).toFixed(2)}</td>
        <td class="mono">${row.score.toFixed(2)}</td>
        <td>${status}</td>
      `;
      tr.style.cursor = "pointer";
      tr.addEventListener("click", () => {
        active.text = row.word;
        active.isConfirmed = row.isConfirmed;
        active.sources = row.sources || [];
        renderOutput();
        renderProcessPanel();
        drawPhoto();
      });
      procBeamTable.appendChild(tr);
    });
  }

  function renderOutput() {
    tokensStrip.innerHTML = "";
    inspectorList.innerHTML = "";

    if (!photoResult || photoResult.words.length === 0) {
      liveTextBlock.textContent = rotatedCanvas
        ? "No se detectó texto válido. Probá rotar la hoja, acotar una zona o bajar la sensibilidad en Ajustes."
        : "";
      textSummary.textContent = "0 palabras";
      wordInspector.classList.add("hidden");
      return;
    }

    const words = photoResult.words;
    const fullText = rebuildPhotoText();
    const secs = (photoResult.elapsedMs / 1000).toFixed(1).replace(".", ",");
    const extras = [];
    if (selLang.value === "auto" && photoResult.detectedLang) {
      extras.push(`idioma ${formatLangLabel(photoResult.detectedLang)}`);
    }
    if (photoResult.autoRotCw) extras.push(`auto-rotada +${photoResult.autoRotCw * 90}°`);
    if (Math.abs(photoResult.deskewDeg || 0) >= 0.7) extras.push(`deskew ${photoResult.deskewDeg.toFixed(1)}°`);
    if (photoResult.rejectedCount) extras.push(`${photoResult.rejectedCount} ruido descartado`);
    textSummary.textContent =
      `${words.length} ${words.length === 1 ? "palabra" : "palabras"} · ${photoResult.glyphCount} letras · ${secs} s` +
      (extras.length ? ` (${extras.join(" · ")})` : "");
    liveTextBlock.textContent = fullText;

    for (const w of words) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "word-token";
      if (!w.isConfirmed) chip.classList.add("is-raw");
      if (w.id === selectedWordId) chip.classList.add("is-selected");
      chip.textContent = w.text;
      chip.addEventListener("click", () => {
        selectedWordId = w.id;
        renderOutput();
        drawPhoto();
      });
      tokensStrip.appendChild(chip);
    }

    const active = words.find((w) => w.id === selectedWordId) || words[0];
    selectedWordId = active.id;
    wordInspector.classList.remove("hidden");
    inspectorTitle.textContent = `Opciones para "${active.text}"`;

    if (!active.isConfirmed) {
      btnAddInspectorSigla.classList.remove("hidden");
      btnAddInspectorSigla.onclick = () => {
        engine.addSigla(active.text);
        renderSiglas();
        runAutoRead(currentRoi);
      };
    } else {
      btnAddInspectorSigla.classList.add("hidden");
    }

    const combined = [
      ...active.confirmed.slice(0, 6).map((x) => ({ ...x, isConf: true })),
      ...active.raw.slice(0, 4).map((x) => ({ ...x, isConf: false })),
    ];
    for (const opt of combined) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "alt-btn" + (opt.isConf ? " is-confirmed" : "");
      btn.textContent = opt.word;
      if (opt.isConf && opt.sources?.length) {
        const tag = document.createElement("span");
        tag.className = "alt-tag";
        tag.textContent = opt.sources.join("·");
        btn.appendChild(tag);
      }
      btn.addEventListener("click", () => {
        active.text = opt.word;
        active.isConfirmed = opt.isConf;
        active.sources = opt.sources || [];
        renderOutput();
        drawPhoto();
      });
      inspectorList.appendChild(btn);
    }
  }

  async function runAutoRead(roi = null) {
    if (!rotatedCanvas) return;
    currentRoi = roi;
    btnReadAll.classList.toggle("hidden", !roi);

    if (!engine.ready) {
      pendingRead = true;
      setStatus("loading", "Preparando motor para leer tu hoja…");
      liveTextBlock.textContent = "Preparando motor offline…";
      return;
    }

    // Evitar llamadas concurrentes sobre la misma sesión ONNX WASM (encola solo la última solicitud pendiente)
    if (isReading) {
      queuedReadRoi = roi;
      return;
    }

    isReading = true;
    queuedReadRoi = undefined;
    const mySeq = ++readSeq;
    binaryImgEl = null;
    clearError();
    pendingRead = false;
    setStatus("loading", roi ? "Leyendo zona…" : "Leyendo hoja entera…");

    try {
      const res = await engine.readPhotoAuto(rotatedCanvas, {
        roi,
        thresholdC: Number(photoRangeC.value),
        removeLines: photoChkLines.checked,
        polarity: selPolarity.value,
        topK: Number(rangeTopK.value),
        beamWidth: 70,
        bigramWeight: Number(rangeBigram.value),
        langMode: selLang.value,
        maxDim: 2800,
        autoOrient: chkAutoOrient.checked && !roi && !manualRotLock,
        onProgress: (msg) => {
          if (mySeq === readSeq) setStatus("loading", msg);
        },
      });
      if (mySeq !== readSeq || !rotatedCanvas) return;
      photoResult = res;
      selectedWordId = res.words.length ? res.words[0].id : null;
      displayCanvas = res.workCanvas || rotatedCanvas;

      if (res.binaryDataUrl) {
        const bi = new Image();
        bi.onload = () => { binaryImgEl = bi; drawPhoto(); };
        bi.src = res.binaryDataUrl;
      }

      setStatus("ready", "Listo");
      renderOutput();
      if (!tabProcess.classList.contains("hidden")) renderProcessPanel();
      resizePhotoStage();
      fitPhoto();
    } catch (err) {
      console.error(err);
      setStatus("error", "Error al leer la hoja");
      showError("Error al leer la foto: " + (err?.message || String(err)));
    } finally {
      isReading = false;
      if (queuedReadRoi !== undefined && rotatedCanvas) {
        const nextRoi = queuedReadRoi;
        queuedReadRoi = undefined;
        runAutoRead(nextRoi);
      }
    }
  }

  // ---- PHOTO STAGE ----
  function resizePhotoStage() {
    if (!photoStageWrap) return;
    photoStage.width = photoStageWrap.clientWidth || 640;
    photoStage.height = photoStageWrap.clientHeight || 420;
    drawPhoto();
  }

  function buildRotatedCanvas() {
    if (!photoImg) { rotatedCanvas = null; displayCanvas = null; return; }
    const k = photoRot % 4;
    const swap = k === 1 || k === 3;
    const c = document.createElement("canvas");
    c.width = swap ? photoImg.height : photoImg.width;
    c.height = swap ? photoImg.width : photoImg.height;
    const ctx = c.getContext("2d");
    ctx.translate(c.width / 2, c.height / 2);
    ctx.rotate((k * Math.PI) / 2);
    ctx.drawImage(photoImg, -photoImg.width / 2, -photoImg.height / 2);
    rotatedCanvas = c;
    displayCanvas = c;
  }

  function fitPhoto() {
    const src = displayCanvas || rotatedCanvas;
    if (!src) return;
    const sx = (photoStage.width - 16) / src.width;
    const sy = (photoStage.height - 16) / src.height;
    zoom = Math.min(sx, sy);
    panX = (photoStage.width - src.width * zoom) / 2;
    panY = (photoStage.height - src.height * zoom) / 2;
    drawPhoto();
  }

  function drawPhoto() {
    photoCtx.clearRect(0, 0, photoStage.width, photoStage.height);
    const src = displayCanvas || rotatedCanvas;
    if (!src) return;

    photoCtx.save();
    photoCtx.translate(panX, panY);
    photoCtx.scale(zoom, zoom);

    if (showBinaryLayer && binaryImgEl) {
      photoCtx.drawImage(binaryImgEl, 0, 0, src.width, src.height);
    } else {
      photoCtx.drawImage(src, 0, 0);
    }

    if (photoResult) {
      // Cajas rechazadas como ruido (rojo punteado)
      if (photoResult.rejectedBoxes) {
        photoCtx.strokeStyle = "rgba(220, 38, 38, 0.55)";
        photoCtx.lineWidth = Math.max(1, 1.2 / zoom);
        photoCtx.setLineDash([4 / zoom, 3 / zoom]);
        for (const b of photoResult.rejectedBoxes) {
          photoCtx.strokeRect(b.x, b.y, b.w, b.h);
        }
        photoCtx.setLineDash([]);
      }

      // Cajas válidas de cada palabra
      for (const w of photoResult.words || []) {
        const isSel = w.id === selectedWordId;
        photoCtx.strokeStyle = isSel
          ? "#1a4be0"
          : w.isConfirmed
          ? "rgba(18, 128, 74, 0.80)"
          : "rgba(180, 83, 9, 0.85)";
        photoCtx.lineWidth = isSel ? Math.max(2.5, 3 / zoom) : Math.max(1.2, 1.5 / zoom);
        for (const b of w.boxes) {
          photoCtx.strokeRect(b.x, b.y, b.w, b.h);
        }
      }
    }

    if (draftBox) {
      photoCtx.strokeStyle = "#1a4be0";
      photoCtx.lineWidth = Math.max(2, 2.5 / zoom);
      photoCtx.fillStyle = "rgba(26, 75, 224, 0.14)";
      photoCtx.fillRect(draftBox.x, draftBox.y, draftBox.w, draftBox.h);
      photoCtx.strokeRect(draftBox.x, draftBox.y, draftBox.w, draftBox.h);
    }
    photoCtx.restore();
  }

  async function loadPhotoFile(file) {
    if (!file) return;
    clearError();

    const loadBlobIntoImage = (blob) =>
      new Promise((resolve, reject) => {
        if (currentObjectUrl) {
          try { URL.revokeObjectURL(currentObjectUrl); } catch {}
          currentObjectUrl = null;
        }
        let url;
        try {
          url = URL.createObjectURL(blob);
          currentObjectUrl = url;
        } catch (err) {
          reject(err);
          return;
        }
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error("decode_failed"));
        im.src = url;
      });

    let im = null;
    const isHeic = await isHeicLikeFile(file);

    if (!isHeic) {
      try {
        im = await loadBlobIntoImage(file);
      } catch {
        im = null;
      }
    }

    if (!im) {
      // Intentar decodificación nativa (Safari/iOS/Android) primero si era HEIC
      if (isHeic) {
        try {
          im = await loadBlobIntoImage(file);
        } catch {
          im = null;
        }
      }
    }

    if (!im) {
      // Fallback universal offline para HEIC/HEIF (Chrome/Edge/Firefox/WebView)
      try {
        setStatus("loading", "Convirtiendo HEIC offline…");
        const heic2anyFn = await ensureHeicDecoder();
        const converted = await heic2anyFn({
          blob: file,
          toType: "image/jpeg",
          quality: 0.92,
        });
        const outBlob = Array.isArray(converted) ? converted[0] : converted;
        im = await loadBlobIntoImage(outBlob);
      } catch (err) {
        console.error("HEIC/Image decode failed:", err);
        showError(`No se pudo abrir "${file.name}". Probá otra foto (JPG, PNG, WEBP o HEIC).`);
        setStatus("error", "Formato de imagen no compatible");
        return;
      }
    }

    photoImg = im;
    photoRot = 0;
    manualRotLock = false;
    currentRoi = null;
    photoResult = null;
    binaryImgEl = null;
    selectedWordId = null;

    emptyState.classList.add("hidden");
    readerView.classList.remove("hidden");
    pushNavState("reader");
    switchTab("read", { skipHistory: true });
    buildRotatedCanvas();
    requestAnimationFrame(() => {
      resizePhotoStage();
      fitPhoto();
      runAutoRead(null);
    });
  }

  function screenToPhoto(sx, sy) {
    return { x: (sx - panX) / zoom, y: (sy - panY) / zoom };
  }

  function applyZoomAround(factor, sx, sy) {
    if (!displayCanvas && !rotatedCanvas) return;
    const nz = Math.max(0.1, Math.min(12, zoom * factor));
    panX = sx - (sx - panX) * (nz / zoom);
    panY = sy - (sy - panY) * (nz / zoom);
    zoom = nz;
    drawPhoto();
  }

  function pointerDistAndMid() {
    const pts = [...activePointers.values()];
    const dx = pts[1].sx - pts[0].sx;
    const dy = pts[1].sy - pts[0].sy;
    return {
      dist: Math.hypot(dx, dy),
      mx: (pts[0].sx + pts[1].sx) / 2,
      my: (pts[0].sy + pts[1].sy) / 2,
    };
  }

  photoStage.addEventListener("contextmenu", (e) => e.preventDefault());
  photoStage.addEventListener("pointerdown", (e) => {
    if (!displayCanvas) return;
    e.preventDefault();
    try { photoStage.setPointerCapture(e.pointerId); } catch {}
    const r = photoStage.getBoundingClientRect();
    const sx = e.clientX - r.left;
    const sy = e.clientY - r.top;
    activePointers.set(e.pointerId, { sx, sy });

    if (activePointers.size === 2) {
      draftBox = null;
      dragMode = "pinch";
      const pm = pointerDistAndMid();
      pinchState = { dist: pm.dist, zoom, mx: pm.mx, my: pm.my, panX, panY };
      drawPhoto();
      return;
    }
    if (activePointers.size > 2) return;

    const wantZone = zoneMode && e.button === 0 && !spaceDown;
    if (wantZone) {
      dragMode = "box";
      const pt = screenToPhoto(sx, sy);
      dragStart = pt;
      draftBox = { x: pt.x, y: pt.y, w: 0, h: 0 };
    } else {
      dragMode = "pan";
      dragStart = { sx, sy, panX, panY };
    }
  });

  photoStage.addEventListener("pointermove", (e) => {
    if (!activePointers.has(e.pointerId)) return;
    const r = photoStage.getBoundingClientRect();
    const sx = e.clientX - r.left;
    const sy = e.clientY - r.top;
    activePointers.set(e.pointerId, { sx, sy });

    if (dragMode === "pinch" && activePointers.size >= 2 && pinchState) {
      e.preventDefault();
      const pm = pointerDistAndMid();
      if (pinchState.dist > 4) {
        const nz = Math.max(0.1, Math.min(12, pinchState.zoom * (pm.dist / pinchState.dist)));
        const ax = (pinchState.mx - pinchState.panX) / pinchState.zoom;
        const ay = (pinchState.my - pinchState.panY) / pinchState.zoom;
        zoom = nz;
        panX = pm.mx - ax * nz;
        panY = pm.my - ay * nz;
        drawPhoto();
      }
      return;
    }

    if (dragMode === "pan" && dragStart) {
      e.preventDefault();
      panX = dragStart.panX + (sx - dragStart.sx);
      panY = dragStart.panY + (sy - dragStart.sy);
      drawPhoto();
    } else if (dragMode === "box" && dragStart) {
      e.preventDefault();
      const pt = screenToPhoto(sx, sy);
      draftBox = {
        x: Math.min(dragStart.x, pt.x),
        y: Math.min(dragStart.y, pt.y),
        w: Math.abs(pt.x - dragStart.x),
        h: Math.abs(pt.y - dragStart.y),
      };
      drawPhoto();
    }
  });

  async function finishPointer(e) {
    if (!activePointers.has(e.pointerId)) return;
    activePointers.delete(e.pointerId);
    try { photoStage.releasePointerCapture(e.pointerId); } catch {}

    if (dragMode === "pinch") {
      if (activePointers.size < 2) { pinchState = null; dragMode = null; }
      return;
    }

    if (!dragMode) return;
    const m = dragMode;
    dragMode = null;
    if (m === "box" && draftBox && draftBox.w >= 20 && draftBox.h >= 20) {
      // Si la imagen ya fue auto-rotada o enderezada (deskew), usar displayCanvas como base exacta del recorte
      if (photoResult?.workCanvas) {
        rotatedCanvas = displayCanvas;
      }
      const scaleToRotX = rotatedCanvas.width / (displayCanvas?.width || rotatedCanvas.width);
      const scaleToRotY = rotatedCanvas.height / (displayCanvas?.height || rotatedCanvas.height);
      const roi = {
        x: draftBox.x * scaleToRotX,
        y: draftBox.y * scaleToRotY,
        w: draftBox.w * scaleToRotX,
        h: draftBox.h * scaleToRotY,
      };
      draftBox = null;
      await runAutoRead(roi);
    } else {
      draftBox = null;
      drawPhoto();
    }
  }

  photoStage.addEventListener("pointerup", finishPointer);
  photoStage.addEventListener("pointercancel", finishPointer);

  photoStage.addEventListener("wheel", (e) => {
    if (!displayCanvas) return;
    e.preventDefault();
    const r = photoStage.getBoundingClientRect();
    applyZoomAround(e.deltaY < 0 ? 1.18 : 1 / 1.18, e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });

  // File input, drag-drop, paste
  photoInput.addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) loadPhotoFile(f);
    photoInput.value = "";
  });

  ["dragover", "dragenter"].forEach((ev) => {
    window.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("is-dragover"); });
  });
  ["dragleave", "drop"].forEach((ev) => {
    window.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("is-dragover"); });
  });
  window.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) loadPhotoFile(f);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const it of items) {
      if (it.type.startsWith("image/")) {
        const f = it.getAsFile();
        if (f) { loadPhotoFile(f); break; }
      }
    }
  });

  // Tabs & layer toggle
  document.querySelectorAll(".vtab").forEach((b) => {
    b.addEventListener("click", () => switchTab(b.dataset.tab));
  });
  btnJumpProcess.addEventListener("click", () => switchTab("process"));

  btnLayerOrig.addEventListener("click", () => {
    showBinaryLayer = false;
    btnLayerOrig.classList.add("active");
    btnLayerBin.classList.remove("active");
    drawPhoto();
  });
  btnLayerBin.addEventListener("click", () => {
    showBinaryLayer = true;
    btnLayerBin.classList.add("active");
    btnLayerOrig.classList.remove("active");
    drawPhoto();
  });

  // Buttons & Settings
  if (brandHome) {
    brandHome.addEventListener("click", () => {
      if (!readerView.classList.contains("hidden")) goHome();
    });
    brandHome.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && !readerView.classList.contains("hidden")) {
        e.preventDefault();
        goHome();
      }
    });
  }
  btnToggleSettings.addEventListener("click", () => {
    setSettingsOpen(settingsDrawer.classList.contains("hidden"));
  });
  btnCopyAll.addEventListener("click", () => copyText(rebuildPhotoText(), btnCopyAll));

  btnRotatePhoto.addEventListener("click", () => {
    if (!photoImg) return;
    // Si antes se auto-rotó, partir desde esa orientación actual sin apagar el ajuste global Auto-orientar
    const extra = photoResult?.autoRotCw || 0;
    photoRot = (photoRot + extra + 1) % 4;
    currentRoi = null;
    manualRotLock = true;
    buildRotatedCanvas();
    fitPhoto();
    runAutoRead(null);
  });

  btnZoneToggle.addEventListener("click", () => {
    setZoneMode(!zoneMode);
  });

  btnReadAll.addEventListener("click", () => { if (rotatedCanvas) runAutoRead(null); });
  btnZoomIn.addEventListener("click", () => applyZoomAround(1.25, photoStage.width / 2, photoStage.height / 2));
  btnZoomOut.addEventListener("click", () => applyZoomAround(1 / 1.25, photoStage.width / 2, photoStage.height / 2));
  btnFitPhoto.addEventListener("click", fitPhoto);

  photoRangeC.addEventListener("input", () => {
    photoCVal.textContent = photoRangeC.value;
    if (rotatedCanvas && engine.ready) runAutoRead(currentRoi);
  });
  rangeBigram.addEventListener("input", () => {
    bigramVal.textContent = Number(rangeBigram.value).toFixed(2);
    if (rotatedCanvas && engine.ready) runAutoRead(currentRoi);
  });
  rangeTopK.addEventListener("input", () => {
    topKVal.textContent = rangeTopK.value;
    if (rotatedCanvas && engine.ready) runAutoRead(currentRoi);
  });
  photoChkLines.addEventListener("change", () => { if (rotatedCanvas && engine.ready) runAutoRead(currentRoi); });
  chkAutoOrient.addEventListener("change", () => { manualRotLock = false; if (rotatedCanvas && engine.ready) runAutoRead(currentRoi); });
  selPolarity.addEventListener("change", () => { if (rotatedCanvas && engine.ready) runAutoRead(currentRoi); });
  selLang.addEventListener("change", () => { if (rotatedCanvas && engine.ready) runAutoRead(currentRoi); });

  window.addEventListener("keydown", (e) => { if (e.code === "Space" && e.target.tagName !== "INPUT") spaceDown = true; });
  window.addEventListener("keyup", (e) => { if (e.code === "Space") spaceDown = false; });
  window.addEventListener("resize", () => { if (!readerView.classList.contains("hidden")) resizePhotoStage(); });

  // Init
  renderSiglas();
  photoStage.style.cursor = "grab";

  engine
    .init((msg) => setStatus("loading", msg))
    .then(() => {
      setStatus("ready", "Listo · 100 % offline");
      if (pendingRead && rotatedCanvas) runAutoRead(currentRoi);
    })
    .catch((err) => {
      console.error(err);
      setStatus("error", "Error al cargar el motor local");
      showError("Error al cargar el motor: " + (err?.message || String(err)));
    });

  if (
    "serviceWorker" in navigator &&
    ((location.protocol === "https:" && location.hostname !== "appassets.androidplatform.net") ||
      location.hostname === "127.0.0.1")
  ) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("sw.js").catch((err) => console.warn("SW skipped:", err));
    });
  }
})();
