/**
 * HandwareEngine v11.1 — Motor 100 % local y offline con trazabilidad completa del pipeline:
 *   1. Luminancia consciente de color (elimina resaltador verde neón/amarillo brillante sin cortar verde oscuro)
 *      + enmascarado de madera/fondo oscuro no-papel (con guardia en carteles oscuros)
 *   2. Auto-orientación 360° (polaridad por zona interior 60% + Radon anti-aliasing ±90° con bonus de fuerza
 *      + piloto ONNX alfabético ignorando hits de 1-2 letras y con cortes asimétricos) + Deskew amplio (±45°)
 *   3. Binarización multi-escala inmune a brillos plásticos y sombras + guardia de polaridad en papel claro
 *      + eliminación quirúrgica de renglones curvos/inclinados por franjas (5-strip local Radon) + tablas/márgenes
 *   4. Escala dominante inmune a motas y espirales (peso sqrt(área) acotado) + partición multi-renglón vertical
 *      + partición DP de cadenas horizontales largas (3..20 letras) + unión segura de trazos sueltos
 *   5. Cortes asimétricos 2-way (M|I, L|I, I|N) con filtro de valle profundo (2-3x menos inferencias WASM)
 *      + lotes ONNX de 64 + normalización p98 al contrato 64×64 (compatible embDim 64/128)
 *   6. Separación de candidatas alfabéticas (top-6 A-Z/Ñ) y numéricas (top-3 0-9): evita que dígitos (0/6/5/8/4)
 *      roben slots del Beam Search en palabras de texto, manteniendo números puros (1200, 305) y etiquetas (2A, H2O)
 *   7. Renglones curvos + agrupación bimodal + fusión y división DP léxica rápida + consistencia de idioma
 */
(() => {
  const SIGLAS_STORAGE_KEY = "handware_siglas_v1";
  const MODEL_VER = "v12";

  function normalizeWord(str) {
    return String(str || "")
      .trim()
      .toLowerCase()
      .replace(/ñ/g, "\x01")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/\x01/g, "ñ");
  }

  function isDigitChar(ch) {
    return ch >= "0" && ch <= "9";
  }

  function isAllDigits(str) {
    if (!str || str.length === 0) return false;
    for (let i = 0; i < str.length; i++) {
      if (!isDigitChar(str[i])) return false;
    }
    return true;
  }

  function softmaxWithScale(scores, scale) {
    let maxVal = -Infinity;
    for (let i = 0; i < scores.length; i++) {
      const v = scores[i] * scale;
      if (v > maxVal) maxVal = v;
    }
    const exps = new Float32Array(scores.length);
    let sum = 0;
    for (let i = 0; i < scores.length; i++) {
      const e = Math.exp(scores[i] * scale - maxVal);
      exps[i] = e;
      sum += e;
    }
    for (let i = 0; i < scores.length; i++) exps[i] /= sum;
    return exps;
  }

  function float64ToDataUrl(arr, targetSize = null) {
    const sz = targetSize || Math.round(Math.sqrt(arr.length)) || 64;
    const c = document.createElement("canvas");
    c.width = sz;
    c.height = sz;
    const ctx = c.getContext("2d");
    const id = ctx.createImageData(sz, sz);
    for (let i = 0; i < arr.length; i++) {
      const v = Math.max(0, Math.min(255, Math.round(arr[i] * 255)));
      const p = i * 4;
      id.data[p] = v;
      id.data[p + 1] = v;
      id.data[p + 2] = v;
      id.data[p + 3] = 255;
    }
    ctx.putImageData(id, 0, 0);
    return c.toDataURL("image/png");
  }

  function inkMaskToPreviewDataUrl(ink, w, h, maxPreviewW = 900) {
    const s = Math.min(1.0, maxPreviewW / Math.max(w, h));
    const pw = Math.max(16, Math.round(w * s));
    const ph = Math.max(16, Math.round(h * s));
    const c = document.createElement("canvas");
    c.width = pw;
    c.height = ph;
    const ctx = c.getContext("2d");
    const id = ctx.createImageData(pw, ph);
    for (let y = 0; y < ph; y++) {
      const sy = Math.min(h - 1, Math.floor(y / s));
      for (let x = 0; x < pw; x++) {
        const sx = Math.min(w - 1, Math.floor(x / s));
        const v = ink[sy * w + sx];
        const p = (y * pw + x) * 4;
        id.data[p] = v;
        id.data[p + 1] = v;
        id.data[p + 2] = v;
        id.data[p + 3] = 255;
      }
    }
    ctx.putImageData(id, 0, 0);
    return c.toDataURL("image/png");
  }

  function rotateCanvas90(srcCanvas, kCw) {
    const k = ((kCw % 4) + 4) % 4;
    if (k === 0) return srcCanvas;
    const swap = k === 1 || k === 3;
    const c = document.createElement("canvas");
    c.width = swap ? srcCanvas.height : srcCanvas.width;
    c.height = swap ? srcCanvas.width : srcCanvas.height;
    const ctx = c.getContext("2d");
    ctx.translate(c.width * 0.5, c.height * 0.5);
    ctx.rotate((k * Math.PI) / 2);
    ctx.drawImage(srcCanvas, -srcCanvas.width * 0.5, -srcCanvas.height * 0.5);
    if (k === 2 && srcCanvas._rotMeta) {
      c._rotMeta = { ...srcCanvas._rotMeta, rad: srcCanvas._rotMeta.rad + Math.PI };
    }
    return c;
  }

  function estimateCanvasFillCss(srcCanvas, polarity = "dark") {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    const data = srcCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    const step = Math.max(1, Math.floor((w * h) / 2500));
    const rs = [], gs = [], bs = [];
    for (let i = 0; i < w * h; i += step) {
      const p = i * 4;
      rs.push(data[p]);
      gs.push(data[p + 1]);
      bs.push(data[p + 2]);
    }
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    // Para tinta oscura sobre fondo claro, usar el percentil 75 (color de papel, nunca pared/mesa oscura que crea cuñas negras al rotar!)
    const q = polarity === "light" ? 0.25 : 0.75;
    const idx = Math.min(rs.length - 1, Math.floor(rs.length * q));
    return `rgb(${rs[idx] ?? 200},${gs[idx] ?? 200},${bs[idx] ?? 200})`;
  }

  function rotateCanvasCw(srcCanvas, cwDeg, maxDim = 2200, fillCss = null) {
    const norm = ((cwDeg % 360) + 360) % 360;
    if (norm < 0.35 || norm > 359.65) return srcCanvas;
    const near90 = Math.round(norm / 90) % 4;
    if (Math.abs(norm - near90 * 90) < 0.35 || Math.abs(norm - 360) < 0.35) {
      return rotateCanvas90(srcCanvas, near90);
    }

    const rad = (norm * Math.PI) / 180;
    const cosA = Math.abs(Math.cos(rad));
    const sinA = Math.abs(Math.sin(rad));
    const rawW = Math.ceil(srcCanvas.width * cosA + srcCanvas.height * sinA);
    const rawH = Math.ceil(srcCanvas.width * sinA + srcCanvas.height * cosA);
    const down = Math.min(1.0, maxDim / Math.max(rawW, rawH));
    const outW = Math.max(16, Math.round(rawW * down));
    const outH = Math.max(16, Math.round(rawH * down));

    const c = document.createElement("canvas");
    c.width = outW;
    c.height = outH;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = fillCss || estimateCanvasFillCss(srcCanvas);
    ctx.fillRect(0, 0, outW, outH);
    ctx.translate(outW * 0.5, outH * 0.5);
    ctx.rotate(rad);
    ctx.scale(down, down);
    ctx.drawImage(srcCanvas, -srcCanvas.width * 0.5, -srcCanvas.height * 0.5);
    c._rotMeta = {
      srcW: srcCanvas.width,
      srcH: srcCanvas.height,
      outW,
      outH,
      rad,
      down,
    };
    return c;
  }

  function resizeCanvasToMax(srcCanvas, maxDim) {
    const m = Math.max(srcCanvas.width, srcCanvas.height);
    if (m <= maxDim) return srcCanvas;
    const s = maxDim / m;
    const c = document.createElement("canvas");
    c.width = Math.max(16, Math.round(srcCanvas.width * s));
    c.height = Math.max(16, Math.round(srcCanvas.height * s));
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(srcCanvas, 0, 0, c.width, c.height);
    return c;
  }

  function flipGlyph180(arr) {
    const out = new Float32Array(arr.length);
    const last = arr.length - 1;
    for (let i = 0; i <= last; i++) out[i] = arr[last - i];
    return out;
  }

  function boxFilterFloat(src, w, h, win) {
    const w1 = w + 1;
    const integral = new Float64Array(w1 * (h + 1));
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      const rowOff = y * w;
      const prevOff = y * w1;
      const currOff = (y + 1) * w1;
      for (let x = 0; x < w; x++) {
        rowSum += src[rowOff + x];
        integral[currOff + x + 1] = integral[prevOff + x + 1] + rowSum;
      }
    }
    const half = win >> 1;
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const y0 = y > half ? y - half : 0;
      const y1 = y + half < h ? y + half : h - 1;
      const r0 = y0 * w1;
      const r1 = (y1 + 1) * w1;
      const rowOff = y * w;
      const dy = y1 - y0 + 1;
      for (let x = 0; x < w; x++) {
        const x0 = x > half ? x - half : 0;
        const x1 = x + half < w ? x + half : w - 1;
        out[rowOff + x] =
          (integral[r1 + x1 + 1] - integral[r0 + x1 + 1] - integral[r1 + x0] + integral[r0 + x0]) /
          ((x1 - x0 + 1) * dy);
      }
    }
    return out;
  }

  function medianOf(arr) {
    if (!arr || arr.length === 0) return 0;
    const s = [...arr].sort((a, b) => a - b);
    return s[s.length >> 1];
  }

  class HandwareEngine {
    constructor() {
      this.session = null;
      this.detectorSession = null;
      this.orientStage = null;
      this.regionStage = null;
      this.splitterStage = null;
      this.glyphSize = 64;
      this.protosData = null;
      this.classes = [];
      this.noiseClass = "_NOISE_";
      this.noiseIdx = -1;
      this.minCharSim = 0.28;
      this.noiseMargin = 0.04;
      this.softmaxScale = 9.4;
      this.bigrams = null;
      this.freqBonus = { es: {}, en: {} };
      this.esDict = new Set();
      this.enDict = new Set();
      this.userSiglas = this.loadUserSiglas();
      this.ready = false;
    }

    loadUserSiglas() {
      try {
        const raw = localStorage.getItem(SIGLAS_STORAGE_KEY);
        if (!raw) {
          return new Set(["DNI", "ONU", "NASA", "PDF", "URL", "SQL", "CPU", "GPU", "RAM", "HTML", "CSS", "JS", "IA", "OCR", "BSAS", "H2O", "CO2"]);
        }
        const arr = JSON.parse(raw);
        return new Set(Array.isArray(arr) ? arr.map((s) => String(s).toUpperCase()) : []);
      } catch {
        return new Set();
      }
    }

    saveUserSiglas() {
      try {
        localStorage.setItem(SIGLAS_STORAGE_KEY, JSON.stringify([...this.userSiglas].sort()));
      } catch {}
    }

    addSigla(word) {
      const clean = String(word || "").trim().toUpperCase();
      if (!clean) return;
      this.userSiglas.add(clean);
      this.saveUserSiglas();
    }

    removeSigla(word) {
      this.userSiglas.delete(String(word || "").trim().toUpperCase());
      this.saveUserSiglas();
    }

    async init(onProgress) {
      const report = (msg) => {
        if (typeof onProgress === "function") onProgress(msg);
      };

      report("Cargando onnxruntime-web local…");
      ort.env.wasm.wasmPaths = new URL("./vendor/ort/", window.location.href).href;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      report("Cargando modelo clasificador (handware.onnx)…");
      const modelUrl = new URL(`./modelo/handware.onnx?v=${MODEL_VER}`, window.location.href).href;
      this.session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
      });

      if (window.HandwareOrientStage) {
        report("Cargando Etapa 1: orientación (orient.onnx)…");
        this.orientStage = new window.HandwareOrientStage();
        await this.orientStage.init(new URL(`./modelo/orient.onnx?v=${MODEL_VER}`, window.location.href).href);
      }
      if (window.HandwareRegionStage) {
        report("Cargando Etapa 2: selector de regiones (region_selector.onnx)…");
        this.regionStage = new window.HandwareRegionStage();
        await this.regionStage.init(new URL(`./modelo/region_selector.onnx?v=${MODEL_VER}`, window.location.href).href);
      }
      if (window.HandwareSplitterStage) {
        report("Cargando Etapa 3: divisor de letras (letter_splitter.onnx)…");
        this.splitterStage = new window.HandwareSplitterStage();
        await this.splitterStage.init(new URL(`./modelo/letter_splitter.onnx?v=${MODEL_VER}`, window.location.href).href);
      }

      report("Cargando prototipos, frecuencias y bigramas…");
      const [protosRes, bigramsRes, freqRes] = await Promise.all([
        fetch(`modelo/prototypes.json?v=${MODEL_VER}`).then((r) => r.json()),
        fetch("datos/bigrams.json").then((r) => r.json()),
        fetch("datos/freq.json").then((r) => (r.ok ? r.json() : { es: {}, en: {} })).catch(() => ({ es: {}, en: {} })),
      ]);
      this.protosData = protosRes;
      this.glyphSize = Number(protosRes.imageSize || 64);
      this.classes = protosRes.classes;
      this.noiseClass = protosRes.noiseClass || "_NOISE_";
      this.noiseIdx = this.classes.indexOf(this.noiseClass);
      this.minCharSim = Number(protosRes.minCharSim ?? 0.28);
      this.noiseMargin = Number(protosRes.noiseMargin ?? 0.04);
      this.softmaxScale = Number(protosRes.softmaxScale || 9.4);
      this.bigrams = bigramsRes;
      this.freqBonus = freqRes || { es: {}, en: {} };

      this.protoMats = this.classes.map((ch) => {
        const list = protosRes.prototypes[ch] || [];
        return list.map((vec) => Float32Array.from(vec));
      });

      report("Cargando diccionarios limpios ES/EN…");
      const [esText, enText] = await Promise.all([
        fetch("datos/es.txt").then((r) => r.text()),
        fetch("datos/en.txt").then((r) => r.text()),
      ]);
      for (const line of esText.split("\n")) {
        const w = line.trim();
        if (w) this.esDict.add(w);
      }
      for (const line of enText.split("\n")) {
        const w = line.trim();
        if (w) this.enDict.add(w);
      }

      const extraEs = [
        "peloponeso", "filipo", "biomoleculas", "biomolecula", "mercator", "montevideo",
        "canberra", "supramolecular", "supramoleculares", "macromolecular", "macromoleculas",
        "subatomicas", "subatomico", "subatomica", "autorregulacion", "autoregulacion",
        "antimeridiano", "cilindrica", "cilindricas", "conica", "conicas", "esparta", "solon",
        "atenas", "trajano", "adriano", "octavio", "portugues", "portuges", "esclabizaban",
        "cardemil", "capdevila", "nicolas", "greenwich", "madagascar", "tokio", "moscu",
        "santiago", "asuncion", "autotrofos", "heterotrofos", "fotosintesis",
      ];
      for (const w of extraEs) this.esDict.add(w);

      // Trie virtual sin sobrecarga de RAM sobre los 650k ES y 46k EN (arreglos ordenados para búsqueda binaria por prefijo)
      this.esSorted = [...this.esDict].sort();
      this.enSorted = [...this.enDict].sort();

      // Índice SymSpell 1-delete sobre palabras core frecuentes (Fase 3: rescate fuzzy 1-edit y fusión de fragmentos)
      this.extraEsSet = new Set(extraEs);
      const buildDel1 = (freqObj, extraWords = []) => {
        const map = new Map();
        const addWord = (w, f) => {
          if (!w || w.length < 4 || f < 0.15) return;
          for (let i = 0; i < w.length; i++) {
            const key = w.slice(0, i) + w.slice(i + 1);
            let bucket = map.get(key);
            if (!bucket) {
              map.set(key, [{ w, f }]);
              continue;
            }
            const exIdx = bucket.findIndex((it) => it.w === w);
            if (exIdx >= 0) {
              if (f > bucket[exIdx].f) {
                bucket[exIdx].f = f;
                bucket.sort((a, b) => b.f - a.f);
              }
              continue;
            }
            if (bucket.length < 2) {
              bucket.push({ w, f });
              bucket.sort((a, b) => b.f - a.f);
            } else if (f > bucket[1].f) {
              bucket[1] = { w, f };
              bucket.sort((a, b) => b.f - a.f);
            }
          }
        };
        for (const [w, f] of Object.entries(freqObj || {})) addWord(w, Number(f) || 0);
        for (const w of extraWords) addWord(w, Math.max(Number(freqObj?.[w]) || 0, 0.65));
        return map;
      };
      this.coreDel1Es = buildDel1(this.freqBonus.es, extraEs);
      this.coreDel1En = buildDel1(this.freqBonus.en, []);

      // Índice de palabras core largas (>= 7 letras) agrupadas por longitud para rescate 2-edit estricto
      const buildLongCore = (freqObj, extraWords = []) => {
        const byLen = new Map();
        const seen = new Set();
        const addWord = (w, f) => {
          if (!w || w.length < 7 || f < 0.48 || seen.has(w)) return;
          seen.add(w);
          const L = w.length;
          let list = byLen.get(L);
          if (!list) {
            list = [];
            byLen.set(L, list);
          }
          list.push({ w, f });
        };
        for (const [w, f] of Object.entries(freqObj || {})) addWord(w, Number(f) || 0);
        for (const w of extraWords) addWord(w, Math.max(Number(freqObj?.[w]) || 0, 0.65));
        for (const list of byLen.values()) list.sort((a, b) => b.f - a.f);
        return byLen;
      };
      this.longCoreEs = buildLongCore(this.freqBonus.es, extraEs);
      this.longCoreEn = buildLongCore(this.freqBonus.en, []);

      this.ready = true;
      const v2AllReady = Boolean(this.orientStage?.ready && this.regionStage?.ready && this.splitterStage?.ready);
      const modeTag = v2AllReady ? `v2 · 5 etapas · ${this.glyphSize}px` : `${this.glyphSize}px`;
      report(`Listo · ${modeTag} · ${this.esDict.size.toLocaleString()} ES · ${this.enDict.size.toLocaleString()} EN`);
    }

    /**
     * Paso O(log N) de Trie virtual sobre arreglo léxico ordenado:
     * Dado un rango [lo, hi) donde todas las palabras comparten prefijo de longitud `depth`,
     * devuelve el subrango [lo2, hi2) cuya letra en posición `depth` tiene charCode `cc` (o null).
     */
    _trieStep(arr, lo, hi, depth, cc) {
      if (lo < hi && arr[lo].length <= depth) lo++;
      if (lo >= hi) return null;
      let l = lo, r = hi;
      while (l < r) {
        const m = (l + r) >>> 1;
        if (arr[m].charCodeAt(depth) < cc) l = m + 1;
        else r = m;
      }
      const start = l;
      if (start >= hi || arr[start].charCodeAt(depth) !== cc) return null;
      l = start;
      r = hi;
      while (l < r) {
        const m = (l + r) >>> 1;
        if (arr[m].charCodeAt(depth) <= cc) l = m + 1;
        else r = m;
      }
      return [start, l];
    }

    /**
     * Enumera todos los hijos existentes (cc, lo2, hi2) en un subrango pequeño [lo, hi) del Trie virtual.
     * Usado para el comodín suave (1 letra fuera de Top-6) en palabras largas (>=6 letras) en <0.1ms.
     */
    _trieChildren(arr, lo, hi, depth) {
      if (lo < hi && arr[lo].length <= depth) lo++;
      const out = [];
      let cur = lo;
      while (cur < hi) {
        const cc = arr[cur].charCodeAt(depth);
        let l = cur + 1, r = hi;
        while (l < r) {
          const m = (l + r) >>> 1;
          if (arr[m].charCodeAt(depth) <= cc) l = m + 1;
          else r = m;
        }
        out.push([cc, cur, l]);
        cur = l;
      }
      return out;
    }

    /**
     * Búsqueda difusa acotada (Levenshtein <= maxEd) sobre el Trie virtual ordenado (650k ES / 46k EN).
     * Poda por mínimo de fila DP, presupuesto máximo de nodos y primera letra en edit=2 (<1 ms por token).
     */
    _trieFuzzySearch(arr, raw, maxEd, opts = {}) {
      if (!arr || !arr.length || !raw) return null;
      const M = raw.length;
      if (M < 4 || M > 19) return null;
      const freqTbl = opts.freqTbl || {};
      const langAdj = opts.langAdj || 0;
      const firstOkSet = opts.firstOkSet || null;
      const minLen = opts.minLen ?? Math.max(4, M - maxEd);
      const maxLen = opts.maxLen ?? M + maxEd;
      const nodeBudget = opts.nodeBudget ?? 2400;
      const rawCodes = new Uint16Array(M);
      for (let i = 0; i < M; i++) rawCodes[i] = raw.charCodeAt(i);

      let visited = 0;
      let best = null;
      const initRow = new Int16Array(M + 1);
      for (let j = 0; j <= M; j++) initRow[j] = j;

      const dfs = (lo, hi, depth, prevRow, buf) => {
        if (visited >= nodeBudget || depth >= maxLen) return;
        const children = this._trieChildren(arr, lo, hi, depth);
        for (let ci = 0; ci < children.length; ci++) {
          if (visited >= nodeBudget) return;
          const [cc, lo2, hi2] = children[ci];
          if (depth === 0 && maxEd >= 2 && firstOkSet && !firstOkSet.has(String.fromCharCode(cc))) continue;
          visited++;
          const curRow = new Int16Array(M + 1);
          curRow[0] = depth + 1;
          let rowMin = curRow[0];
          for (let j = 1; j <= M; j++) {
            const cost = cc === rawCodes[j - 1] ? 0 : 1;
            const d = Math.min(prevRow[j] + 1, curRow[j - 1] + 1, prevRow[j - 1] + cost);
            curRow[j] = d;
            if (d < rowMin) rowMin = d;
          }
          if (rowMin > maxEd) continue;
          const nextW = buf + String.fromCharCode(cc);
          const nextLen = depth + 1;
          const isWord = arr[lo2].length === nextLen;
          if (isWord && nextLen >= minLen) {
            const ed = curRow[M];
            if (ed > 0 && ed <= maxEd) {
              const okEd2 = ed < 2 || (nextLen >= 8 && ed / nextLen <= 0.22);
              if (okEd2) {
                const f = freqTbl[nextW] || 0;
                const sc = -ed * 2.5 + (f || 0.08) * 1.4 - Math.abs(nextLen - M) * 0.25 + langAdj;
                if (!best || sc > best.sc) {
                  best = { w: nextW, f: f || 0.25, ed, sc };
                }
              }
            }
          }
          if (nextLen < maxLen && hi2 - lo2 > (isWord ? 1 : 0)) {
            dfs(lo2, hi2, nextLen, curRow, nextW);
          }
        }
      };

      dfs(0, arr.length, 0, initRow, "");
      return best;
    }

    /**
     * Clasifica un lote de recortes 64×64 vía ONNX.
     * Devuelve `topK` (global para UI), `alphaTopK` (top-6 letras A-Z/Ñ, inmunes a robo de slots por dígitos)
     * y `digitTopK` (top-3 dígitos 0-9 para números puros/etiquetas).
     */
    async classifyBatch(glyphArrays, topK = 5, chunkSize = 64, onProgress = null) {
      if (!this.ready) throw new Error("Motor no inicializado");
      if (!glyphArrays || glyphArrays.length === 0) return [];

      const results = new Array(glyphArrays.length);
      const embDim = this.protosData.embDim || 64;
      const numClasses = this.classes.length;
      const sz = this.glyphSize || 64;
      const glyphLen = sz * sz;
      const keepK = Math.max(topK, 5);

      for (let start = 0; start < glyphArrays.length; start += chunkSize) {
        const end = Math.min(glyphArrays.length, start + chunkSize);
        const batchLen = end - start;
        const flat = new Float32Array(batchLen * glyphLen);
        for (let b = 0; b < batchLen; b++) {
          flat.set(glyphArrays[start + b], b * glyphLen);
        }
        const inputTensor = new ort.Tensor("float32", flat, [batchLen, 1, sz, sz]);
        const out = await this.session.run({ image: inputTensor });
        const data = out.embedding.data;

        for (let b = 0; b < batchLen; b++) {
          const offset = b * embDim;
          const sims = new Float32Array(numClasses);
          for (let c = 0; c < numClasses; c++) {
            const subs = this.protoMats[c];
            let best = -Infinity;
            for (let s = 0; s < subs.length; s++) {
              const pv = subs[s];
              let dot = 0;
              for (let d = 0; d < embDim; d++) dot += data[offset + d] * pv[d];
              if (dot > best) best = dot;
            }
            sims[c] = best;
          }

          const noiseSim = this.noiseIdx >= 0 ? sims[this.noiseIdx] : -1.0;

          const charIndices = [];
          const charSims = [];
          let bestCharSim = -Infinity;
          let bestChar = "";
          for (let c = 0; c < numClasses; c++) {
            if (c === this.noiseIdx) continue;
            charIndices.push(c);
            charSims.push(sims[c]);
            if (sims[c] > bestCharSim) {
              bestCharSim = sims[c];
              bestChar = this.classes[c];
            }
          }

          const probs = softmaxWithScale(charSims, this.softmaxScale);
          const ranked = [];
          const alphaRanked = [];
          const digitRanked = [];
          for (let i = 0; i < charIndices.length; i++) {
            const ch = this.classes[charIndices[i]];
            const p = Math.max(1e-7, probs[i]);
            const entry = {
              char: ch,
              sim: charSims[i],
              prob: probs[i],
              logProb: Math.log(p),
            };
            ranked.push(entry);
            if (isDigitChar(ch)) digitRanked.push(entry);
            else alphaRanked.push(entry);
          }
          ranked.sort((a, b2) => b2.prob - a.prob);
          alphaRanked.sort((a, b2) => b2.prob - a.prob);
          digitRanked.sort((a, b2) => b2.prob - a.prob);

          const isNoise =
            (this.noiseIdx >= 0 && noiseSim > bestCharSim + this.noiseMargin) ||
            bestCharSim < this.minCharSim;

          results[start + b] = {
            topK: ranked.slice(0, keepK),
            alphaTopK: alphaRanked.slice(0, 6),
            digitTopK: digitRanked.slice(0, 3),
            isNoise,
            noiseSim,
            bestCharSim,
            bestChar,
          };
        }

        if (typeof onProgress === "function") {
          onProgress(`Leyendo letras… ${end} / ${glyphArrays.length}`);
        }
        if (end < glyphArrays.length) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }
      return results;
    }

    rgbaToGray(rgba, len, polarity = "dark") {
      const gray = new Float32Array(len);
      if (polarity === "light") {
        for (let i = 0; i < len; i++) {
          const p = i * 4;
          const r = rgba[p];
          const g = rgba[p + 1];
          const b = rgba[p + 2];
          const lum = 0.25 * r + 0.65 * g + 0.10 * b;
          // Preservar contraste de tinta roja/naranja saturada sobre fondo oscuro (ej. "1984")
          const redBoost = 0.78 * r + 0.15 * g + 0.07 * b;
          gray[i] = redBoost > lum ? redBoost : lum;
        }
        return gray;
      }

      for (let i = 0; i < len; i++) {
        const p = i * 4;
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        // Resaltador verde neón y amarillo genuino: levantar fondo sin tocar papel cálido en sombra ni tinta oscura/roja/azul
        if (g > b + 18 && g > r + 8 && g >= 115 && r >= 65) {
          const chrom = Math.min(g - b, (g - r) * 1.5);
          const lifted = g + 0.22 * chrom;
          gray[i] = lifted > 255 ? 255 : lifted;
        } else if (r > b + 34 && g > b + 32 && g >= 145) {
          gray[i] = r > g ? r : g;
        } else {
          gray[i] = 0.12 * r + 0.78 * g + 0.10 * b;
        }
      }
      return gray;
    }

    extractInkMask(gray, w, h, thresholdC = 9, polarity = "dark", removeLines = true, rgba = null, fastMode = false, isPilot = false, rotMeta = null, softInsideRegions = false) {
      const n = w * h;
      const minDim = Math.min(w, h);
      const isLight = polarity === "light";

      const win1 = Math.max(35, Math.min(61, Math.round(minDim * 0.045) | 1));
      const m1 = boxFilterFloat(gray, w, h, win1);

      const ink = new Uint8Array(n);
      let bgMed;

      if (isLight) {
        const bgSrc = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const g = gray[i];
          const m = m1[i];
          bgSrc[i] = g > m + thresholdC ? m : g;
        }
        // Ventana amplia en letras claras gruesas (SUBE, carteles, portadas oscuras) para evitar halo gris alrededor
        const win2 = Math.max(55, Math.min(215, Math.round(minDim * 0.15) | 1));
        bgMed = boxFilterFloat(bgSrc, w, h, win2);
        const effC = Math.max(thresholdC, 9);
        for (let i = 0; i < n; i++) {
          const diff = gray[i] - bgMed[i];
          if (diff > effC) {
            ink[i] = Math.min(255, Math.round((diff - effC * 0.45) * 4.0));
          }
        }
      } else {
        const bgSrc1 = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const g = gray[i];
          const m = m1[i];
          bgSrc1[i] = g > m + 14 || g < m - thresholdC ? m : g;
        }
        const win2 = Math.max(45, Math.min(75, Math.round(minDim * 0.055) | 1));
        bgMed = boxFilterFloat(bgSrc1, w, h, win2);

        let bgWide = null;
        if (!fastMode) {
          const bgSrc2 = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            const g = gray[i];
            const m = bgMed[i];
            bgSrc2[i] = g > m + 14 || g < m - thresholdC ? m : g;
          }
          const win3 = Math.max(85, Math.min(225, Math.round(minDim * 0.16) | 1));
          bgWide = boxFilterFloat(bgSrc2, w, h, win3);
        }

        let paperRef = 180;
        if (rgba) {
          const step = Math.max(1, Math.floor(n / 3000));
          const samps = [];
          for (let i = 0; i < n; i += step) samps.push(bgMed[i]);
          samps.sort((a, b) => a - b);
          paperRef = samps[Math.floor(samps.length * 0.75)] ?? 180;
        }
        const darkCut = paperRef >= 115 ? paperRef * 0.44 : 0;
        const warmCut = paperRef >= 130 ? paperRef * 0.64 : 0;

        for (let i = 0; i < n; i++) {
          const bm = bgMed[i];
          if (rgba) {
            if (bm < darkCut) continue;
            const p = i * 4;
            const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
            // Nunca enmascarar tinta rojiza/bordó/marrón sobre papel claro (bm>=162) ni amarillo brillante ("PRO")
            const isBrightYellow = r >= 175 && g >= 160 && b <= 95 && Math.abs(r - g) <= 32;
            if (!isBrightYellow && bm < 162 && r > g + 12 && g > b + 18 && r - b > 38 && r < 218) continue;
            if (!isBrightYellow && bm < warmCut && r > g + 14 && g > b + 14 && r - b > 32) continue;
          }
          const g = gray[i];
          const dMed = bm - g;
          const dWide = bgWide ? bgWide[i] - g - 16.0 : -999;
          const diff = dMed > dWide ? dMed : dWide;
          const effC = Math.max(thresholdC, bm * 0.042);
          if (diff > effC) {
            ink[i] = Math.min(255, Math.round((diff - effC * 0.35) * 3.8));
          }
        }
      }

      // Borrar bordes artificiales generados por las cuñas de relleno al rotar (deskew)
      if (rotMeta && rotMeta.outW === w && rotMeta.outH === h && Math.abs(rotMeta.rad) > 0.005) {
        const cosR = Math.cos(rotMeta.rad);
        const sinR = Math.sin(rotMeta.rad);
        const invDown = 1.0 / (rotMeta.down || 1.0);
        const ocx = w * 0.5;
        const ocy = h * 0.5;
        const halfSW = rotMeta.srcW * 0.5 - 4.0;
        const halfSH = rotMeta.srcH * 0.5 - 4.0;
        for (let y = 0; y < h; y++) {
          const dy = (y - ocy) * invDown;
          const ro = y * w;
          for (let x = 0; x < w; x++) {
            if (ink[ro + x] === 0) continue;
            const dx = (x - ocx) * invDown;
            const ux = dx * cosR + dy * sinR;
            const uy = -dx * sinR + dy * cosR;
            if (ux < -halfSW || ux > halfSW || uy < -halfSH || uy > halfSH) {
              ink[ro + x] = 0;
            }
          }
        }
      }

      if (removeLines && polarity !== "light" && w >= 90 && h >= 90) {
        this.removeRuledAndGridLines(ink, w, h, rgba, isPilot);
      }

      return ink;
    }

    /**
     * Eliminación quirúrgica en 3 capas:
     *   1. Franjas solapadas × 2 bandas verticales (arriba/abajo) con Radon local ±9.7° (1 banda 7 pendientes en piloto)
     *      -> borra renglones curvos/arqueados (hojas 13, 16, 22) SIN tocar barras oscuras de E/F/H/T/G.
     *   2. Corridas horizontales largas ininterrumpidas -> borra bordes de tablas/recuadros (01, 02, 08).
     *   3. Corridas verticales finas largas + Radon vertical por margen izq/der consciente de color rojo/rosa.
     */
    removeRuledAndGridLines(ink, w, h, rgba = null, isPilot = false) {
      const n = w * h;
      const minDim = Math.min(w, h);
      const maxHt = Math.max(3, Math.min(5, Math.round(minDim * 0.0040)));

      const vRun = new Uint16Array(n);
      for (let x = 0; x < w; x++) vRun[x] = ink[x] > 0 ? 1 : 0;
      for (let y = 1; y < h; y++) {
        const ro = y * w;
        const po = ro - w;
        for (let x = 0; x < w; x++) {
          vRun[ro + x] = ink[ro + x] > 0 ? vRun[po + x] + 1 : 0;
        }
      }
      for (let y = h - 2; y >= 0; y--) {
        const ro = y * w;
        const no = ro + w;
        for (let x = 0; x < w; x++) {
          if (vRun[ro + x] > 0 && vRun[no + x] > 0) vRun[ro + x] = vRun[no + x];
        }
      }

      const thinH = new Uint8Array(n);
      const dimThin = new Uint8Array(n);
      const dimMaxV = Math.min(4, maxHt);
      for (let i = 0; i < n; i++) {
        const vr = vRun[i];
        if (vr > 0 && vr <= maxHt) {
          thinH[i] = 1;
          if (vr <= dimMaxV && ink[i] <= 175) dimThin[i] = 1;
        }
      }

      const eraseH = new Uint8Array(n);

      // Capa 1: Franjas solapadas horizontales × 2 bandas verticales (arriba/abajo) con Radon local ±9.7°
      // En modo piloto usa 1 banda × 7 pendientes (4× más rápido); en pasada final usa 2 bandas × 15 pendientes (hoja 16!).
      const stripW = Math.max(120, Math.floor(w * 0.30));
      const stepX = Math.max(60, Math.floor(w * 0.175));
      const slopes = isPilot
        ? [-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12]
        : [-0.17, -0.145, -0.12, -0.095, -0.07, -0.045, -0.02, 0.0, 0.02, 0.045, 0.07, 0.095, 0.12, 0.145, 0.17];
      const yBands = !isPilot && h >= 360 ? [[0, Math.floor(h * 0.56)], [Math.floor(h * 0.44), h]] : [[0, h]];
      const hist = new Float32Array(h);
      const smHist = new Float32Array(h);

      let x0 = 0;
      while (x0 < w) {
        const x1 = Math.min(w, x0 + stripW);
        const sw = x1 - x0;
        if (sw < 80) break;
        const halfSw = sw * 0.5;

        for (let bi = 0; bi < yBands.length; bi++) {
          const by0 = yBands[bi][0];
          const by1 = yBands[bi][1];
          const ptsX = [];
          const ptsY = [];
          for (let y = by0; y < by1; y++) {
            const ro = y * w + x0;
            for (let lx = 0; lx < sw; lx++) {
              if (dimThin[ro + lx]) {
                ptsX.push(lx - halfSw);
                ptsY.push(y);
              }
            }
          }

          if (ptsX.length >= (isPilot ? 90 : 60)) {
            let bestSl = 0;
            let bestSc = -1;
            let bestSm = null;
            const kStep = ptsX.length > 7000 ? 2 : 1;
            const minPk = (sw * 0.24) / kStep;

            for (let si = 0; si < slopes.length; si++) {
              const sl = slopes[si];
              hist.fill(0, by0, by1);
              for (let k = 0; k < ptsX.length; k += kStep) {
                const ry = Math.round(ptsY[k] - sl * ptsX[k]);
                if (ry >= by0 && ry < by1) hist[ry]++;
              }
              let sc = 0;
              const yStart = Math.max(1, by0);
              const yStop = Math.min(h - 1, by1);
              for (let y = yStart; y < yStop; y++) {
                const v = hist[y - 1] + hist[y] + hist[y + 1];
                smHist[y] = v;
                if (v >= minPk) sc += v * v;
              }
              smHist[by0] = hist[by0] + (by0 + 1 < by1 ? hist[by0 + 1] : 0);
              smHist[by1 - 1] = hist[by1 - 1] + (by1 - 2 >= by0 ? hist[by1 - 2] : 0);
              if (sc > bestSc) {
                bestSc = sc;
                bestSl = sl;
                bestSm = smHist.slice(by0, by1);
              }
            }

            if (bestSm && bestSc > 0) {
              const thresh = Math.max(32, sw * 0.24) / kStep;
              const bhLoc = by1 - by0;
              let ly0 = 4;
              while (ly0 < bhLoc - 4) {
                if (bestSm[ly0] >= thresh) {
                  const lo = Math.max(0, ly0 - 6);
                  const hi = Math.min(bhLoc - 1, ly0 + 6);
                  let pkL = lo;
                  for (let k = lo + 1; k <= hi; k++) {
                    if (bestSm[k] > bestSm[pkL]) pkL = k;
                  }
                  const pk = by0 + pkL;
                  const vals = [];
                  for (let lx = 0; lx < sw; lx += 2) {
                    const ly = Math.round(pk + bestSl * (lx - halfSw));
                    for (let dy = -2; dy <= 2; dy++) {
                      const yy = ly + dy;
                      if (yy >= by0 && yy < by1) {
                        const idx = yy * w + x0 + lx;
                        if (dimThin[idx]) vals.push(ink[idx]);
                      }
                    }
                  }
                  if (vals.length >= 6) {
                    const medV = medianOf(vals);
                    const inkCap = medV < 145 ? Math.max(145, medV * 1.55) : 255;
                    for (let lx = 0; lx < sw; lx++) {
                      const ly = Math.round(pk + bestSl * (lx - halfSw));
                      for (let dy = -2; dy <= 2; dy++) {
                        const yy = ly + dy;
                        if (yy >= by0 && yy < by1) {
                          const idx = yy * w + x0 + lx;
                          if (thinH[idx] && ink[idx] <= inkCap) eraseH[idx] = 1;
                        }
                      }
                    }
                  }
                  ly0 = pkL + 12;
                } else {
                  ly0++;
                }
              }
            }
          }
        }

        if (x1 >= w) break;
        x0 += stepX;
      }

      // Capa 2: Corridas horizontales largas ininterrumpidas restantes (incluye bordes de tablas/recuadros 01/02/08 algo más gruesos)
      const maxTableT = Math.max(6, Math.min(9, Math.round(minDim * 0.0065)));
      const tableH = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        if (!eraseH[i] && vRun[i] > 0 && vRun[i] <= maxTableT) tableH[i] = 1;
      }
      const labels = new Int32Array(n);
      const queue = new Int32Array(n);
      const minLongX = Math.max(62, Math.floor(w * 0.062));
      const minTableX = Math.max(115, Math.floor(w * 0.12));
      let nextId = 1;

      for (let i = 0; i < n; i++) {
        if (!tableH[i] || labels[i] !== 0) continue;
        const cid = nextId++;
        let head = 0, tail = 0;
        queue[tail++] = i;
        labels[i] = cid;
        let minX = w, maxX = -1, minY = h, maxY = -1, maxV = 0;

        while (head < tail) {
          const idx = queue[head++];
          const y = (idx / w) | 0;
          const x = idx - y * w;
          if (vRun[idx] > maxV) maxV = vRun[idx];
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= h) continue;
            const ro = ny * w;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = x + dx;
              if (nx < 0 || nx >= w) continue;
              const ni = ro + nx;
              if (tableH[ni] && labels[ni] === 0) {
                labels[ni] = cid;
                queue[tail++] = ni;
              }
            }
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        const isThinLine = maxV <= maxHt && bw >= minLongX && bh <= Math.max(14, Math.floor(bw * 0.12));
        const isTableLine = bw >= minTableX && bh <= Math.max(16, Math.floor(bw * 0.075));
        if (isThinLine || isTableLine) {
          for (let k = 0; k < tail; k++) eraseH[queue[k]] = 1;
        }
      }

      for (let i = 0; i < n; i++) {
        if (eraseH[i]) ink[i] = 0;
      }

      // Capa 3: Líneas verticales largas (márgenes, divisores de tablas morados/negros en 01/02/08, cuadrículas)
      const hRun = new Uint16Array(n);
      for (let y = 0; y < h; y++) {
        const ro = y * w;
        hRun[ro] = ink[ro] > 0 ? 1 : 0;
        for (let x = 1; x < w; x++) {
          hRun[ro + x] = ink[ro + x] > 0 ? hRun[ro + x - 1] + 1 : 0;
        }
        for (let x = w - 2; x >= 0; x--) {
          if (hRun[ro + x] > 0 && hRun[ro + x + 1] > 0) hRun[ro + x] = hRun[ro + x + 1];
        }
      }

      const thinV = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        if (hRun[i] > 0 && hRun[i] <= maxTableT) thinV[i] = 1;
      }

      labels.fill(0);
      const minRunY = Math.max(110, Math.floor(h * 0.11));
      const minTableY = Math.max(140, Math.floor(h * 0.14));
      let nextVId = 1;
      for (let i = 0; i < n; i++) {
        if (!thinV[i] || labels[i] !== 0) continue;
        const cid = nextVId++;
        let head = 0, tail = 0;
        queue[tail++] = i;
        labels[i] = cid;
        let minX = w, maxX = -1, minY = h, maxY = -1, maxH = 0;

        while (head < tail) {
          const idx = queue[head++];
          const y = (idx / w) | 0;
          const x = idx - y * w;
          if (hRun[idx] > maxH) maxH = hRun[idx];
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= h) continue;
            const ro = ny * w;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = x + dx;
              if (nx < 0 || nx >= w) continue;
              const ni = ro + nx;
              if (thinV[ni] && labels[ni] === 0) {
                labels[ni] = cid;
                queue[tail++] = ni;
              }
            }
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        const isThinV = maxH <= maxHt && bh >= minRunY && bw <= Math.max(16, Math.floor(bh * 0.12));
        const isTableV = bh >= minTableY && bw <= Math.max(18, Math.floor(bh * 0.08));
        if (isThinV || isTableV) {
          for (let k = 0; k < tail; k++) ink[queue[k]] = 0;
        }
      }

      // Capa 3B: Radon vertical de PÁGINA COMPLETA por margen independiente (izq <=27%, der >=73%) sobre pendientes
      // casi verticales (±4.6°, paso 0.016). Al separar márgenes y evaluar los mejores picos por pendiente (no un único
      // `bestSl` global), un borde inclinado -9° jamás oculta la doble línea roja vertical de margen (17/08/14/07/06/05).
      const maxMarginV = Math.min(maxTableT, maxHt + 2);
      const marginXLim = Math.floor(w * 0.27);
      const halfH = h * 0.5;
      if (h >= 220 && marginXLim >= 24) {
        const vSlopes = [-0.08, -0.064, -0.048, -0.032, -0.016, 0.0, 0.016, 0.032, 0.048, 0.064, 0.08];
        const nBins = (w >> 1) + 2;
        const vHist = new Int32Array(nBins);
        const lastRow = new Int32Array(nBins);

        const eraseMarginSide = (xStart, xEnd) => {
          const ptsX = [];
          const ptsY = [];
          for (let y = 0; y < h; y++) {
            const ro = y * w;
            for (let x = xStart; x < xEnd; x++) {
              const idx = ro + x;
              if (ink[idx] > 0 && hRun[idx] > 0 && hRun[idx] <= maxMarginV) {
                ptsX.push(x);
                ptsY.push(y);
              }
            }
          }
          if (ptsX.length < 110) return;

          // Encontrar los mejores picos (sl, pk) en todas las pendientes (soporta doble línea paralela + inclinación)
          const peaks = [];
          const minBin = Math.max(48, Math.floor(h * 0.20));
          for (let si = 0; si < vSlopes.length; si++) {
            const sl = vSlopes[si];
            vHist.fill(0);
            lastRow.fill(-1);
            for (let k = 0; k < ptsX.length; k++) {
              const ly = ptsY[k];
              const rx = Math.round(ptsX[k] - sl * (ly - halfH));
              if (rx >= xStart && rx < xEnd) {
                const bx = rx >> 1;
                if (lastRow[bx] !== ly) {
                  lastRow[bx] = ly;
                  vHist[bx]++;
                }
              }
            }
            const bStart = Math.max(1, xStart >> 1);
            const bEnd = Math.min(nBins - 2, (xEnd >> 1) + 1);
            for (let bx = bStart; bx < bEnd; bx++) {
              const v = vHist[bx];
              if (v >= minBin && v >= vHist[bx - 1] && v >= vHist[bx + 1]) {
                peaks.push({ sl, pk: bx * 2 + 1, count: v });
              }
            }
          }
          if (!peaks.length) return;
          peaks.sort((a, b) => b.count - a.count);

          const usedX = [];
          for (const p of peaks) {
            if (usedX.length >= 6) break;
            // Permitir líneas paralelas separadas >= 5px (doble margen rojo Rivadavia = ~7px de separación!)
            if (usedX.some((ux) => Math.abs(ux - p.pk) < 5)) continue;

            let hitRows = 0;
            let redHits = 0;
            const vals = [];
            for (let ly = 0; ly < h; ly++) {
              const lx = Math.round(p.pk + p.sl * (ly - halfH));
              const ro = ly * w;
              let hit = false;
              let hitRed = false;
              let minV = 255;
              for (let dx = -2; dx <= 2; dx++) {
                const xx = lx + dx;
                if (xx >= 0 && xx < w && ink[ro + xx] > 0 && hRun[ro + xx] <= maxMarginV) {
                  hit = true;
                  if (ink[ro + xx] < minV) minV = ink[ro + xx];
                  if (rgba) {
                    const q = (ro + xx) * 4;
                    if (rgba[q] > rgba[q + 1] + 12 && rgba[q] > rgba[q + 2] + 6) hitRed = true;
                  }
                }
              }
              if (hit) {
                hitRows++;
                if (hitRed) redHits++;
                if ((ly & 1) === 0) vals.push(minV);
              }
            }
            const occ = hitRows / h;
            const redFrac = hitRows > 0 ? redHits / hitRows : 0;
            const isRedMargin = redFrac >= 0.40 && occ >= 0.28;
            const isStrongLine = occ >= 0.46;
            if ((isRedMargin || isStrongLine) && vals.length >= 16) {
              usedX.push(p.pk);
              const medV = medianOf(vals);
              const inkCap = isRedMargin ? 255 : (medV < 150 ? Math.max(155, medV * 1.55) : 255);
              for (let ly = 0; ly < h; ly++) {
                const lx = Math.round(p.pk + p.sl * (ly - halfH));
                const ro = ly * w;
                for (let dx = -2; dx <= 2; dx++) {
                  const xx = lx + dx;
                  if (xx >= 0 && xx < w && hRun[ro + xx] <= maxMarginV && ink[ro + xx] <= inkCap) {
                    ink[ro + xx] = 0;
                  }
                }
              }
            }
          }
        };

        eraseMarginSide(0, marginXLim);
        eraseMarginSide(Math.max(marginXLim, w - marginXLim), w);
      }
    }

    async runDetector(srcCanvas, maxSide = 768) {
      if (!this.detectorSession || !srcCanvas) return null;
      const srcW = srcCanvas.width;
      const srcH = srcCanvas.height;
      const sc = Math.min(1.0, maxSide / Math.max(srcW, srcH));
      const inW = Math.max(64, Math.min(maxSide, Math.round((srcW * sc) / 16) * 16));
      const inH = Math.max(64, Math.min(maxSide, Math.round((srcH * sc) / 16) * 16));

      const c = document.createElement("canvas");
      c.width = inW;
      c.height = inH;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(srcCanvas, 0, 0, srcW, srcH, 0, 0, inW, inH);
      const rgba = ctx.getImageData(0, 0, inW, inH).data;

      const plane = inW * inH;
      const chw = new Float32Array(3 * plane);
      const inv = 1.0 / 255.0;
      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        chw[i] = rgba[p] * inv;
        chw[plane + i] = rgba[p + 1] * inv;
        chw[2 * plane + i] = rgba[p + 2] * inv;
      }

      const tensor = new ort.Tensor("float32", chw, [1, 3, inH, inW]);
      const out = await this.detectorSession.run({ image: tensor });
      const hm = out.heatmaps;
      const hmH = hm.dims[2];
      const hmW = hm.dims[3];
      const hmPlane = hmH * hmW;
      const raw = hm.data;
      return {
        region: raw.slice(0, hmPlane),
        center: raw.slice(hmPlane, 2 * hmPlane),
        affinity: raw.slice(2 * hmPlane, 3 * hmPlane),
        hmW,
        hmH,
        inW,
        inH,
        srcW,
        srcH,
        sx: srcW / hmW,
        sy: srcH / hmH,
      };
    }

    sampleDetectorRegionAt(det, x, y) {
      if (!det) return 1.0;
      const hx = Math.max(0, Math.min(det.hmW - 1, Math.round(x / det.sx)));
      const hy = Math.max(0, Math.min(det.hmH - 1, Math.round(y / det.sy)));
      return det.region[hy * det.hmW + hx];
    }

    sampleDetectorAffinity(det, prevBox, curBox) {
      if (prevBox && prevBox.fromSplitter && prevBox.affAfter >= 0 && curBox && curBox.regionId === prevBox.regionId) {
        return prevBox.affAfter;
      }
      if (!det) return -1;
      const x0 = prevBox.x + prevBox.w * 0.72;
      const y0 = prevBox.y + prevBox.h * 0.5;
      const x1 = curBox.x + curBox.w * 0.28;
      const y1 = curBox.y + curBox.h * 0.5;
      let maxA = 0;
      let sumA = 0;
      const steps = 7;
      for (let s = 0; s < steps; s++) {
        const t = (s + 0.5) / steps;
        const hx = Math.max(0, Math.min(det.hmW - 1, Math.round((x0 + (x1 - x0) * t) / det.sx)));
        const hy = Math.max(0, Math.min(det.hmH - 1, Math.round((y0 + (y1 - y0) * t) / det.sy)));
        let locMax = det.affinity[hy * det.hmW + hx];
        if (hy > 0) locMax = Math.max(locMax, det.affinity[(hy - 1) * det.hmW + hx]);
        if (hy + 1 < det.hmH) locMax = Math.max(locMax, det.affinity[(hy + 1) * det.hmW + hx]);
        if (locMax > maxA) maxA = locMax;
        sumA += locMax;
      }
      return 0.65 * maxA + 0.35 * (sumA / steps);
    }

    estimateDetectorRadonPeaks(det) {
      if (!det) return null;
      const { region, affinity, hmW, hmH } = det;
      const rawPts = [];
      for (let y = 2; y < hmH - 2; y++) {
        const ro = y * hmW;
        for (let x = 2; x < hmW - 2; x++) {
          const v = Math.max(region[ro + x], affinity[ro + x]);
          if (v >= 0.30) rawPts.push([x, y, v]);
        }
      }
      if (rawPts.length < 40) return null;

      const maxPts = 4200;
      const step = rawPts.length > maxPts ? rawPts.length / maxPts : 1;
      const count = Math.min(rawPts.length, maxPts);
      const fx = new Float32Array(count);
      const fy = new Float32Array(count);
      const fw = new Float32Array(count);
      const cx = hmW * 0.5;
      const cy = hmH * 0.5;
      let rng = 1337;
      const nextRand = () => {
        rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
        return rng / 4294967296 - 0.5;
      };
      for (let i = 0; i < count; i++) {
        const pt = rawPts[Math.min(rawPts.length - 1, Math.floor(i * step))];
        fx[i] = pt[0] - cx + nextRand();
        fy[i] = pt[1] - cy + nextRand();
        fw[i] = pt[2];
      }

      const diag = Math.ceil(Math.hypot(hmW, hmH)) + 14;
      const off = diag * 0.5;
      const bins = new Float64Array(diag);
      const sm = new Float64Array(diag);

      const scoreDeg = (deg) => {
        const rad = (deg * Math.PI) / 180;
        const sinA = Math.sin(rad);
        const cosA = Math.cos(rad);
        bins.fill(0);
        for (let i = 0; i < count; i++) {
          const ry = fx[i] * sinA + fy[i] * cosA + off;
          const lo = Math.floor(ry);
          if (lo >= 0 && lo < diag - 1) {
            const fr = ry - lo;
            const w = fw[i];
            bins[lo] += (1 - fr) * w;
            bins[lo + 1] += fr * w;
          }
        }
        let firstNz = -1, lastNz = -1;
        for (let i = 2; i < diag - 2; i++) {
          const v = (bins[i - 2] + 4 * bins[i - 1] + 6 * bins[i] + 4 * bins[i + 1] + bins[i + 2]) * 0.0625;
          sm[i] = v;
          if (v > 0.5) {
            if (firstNz === -1) firstNz = i;
            lastNz = i;
          }
        }
        if (firstNz === -1 || lastNz - firstNz < 8) return 0;
        const spanLen = lastNz - firstNz + 1;
        let mean = 0;
        for (let i = firstNz; i <= lastNz; i++) mean += sm[i];
        mean /= spanLen;
        if (mean < 1e-6) return 0;
        let varSum = 0;
        let d2Sum = 0;
        for (let i = firstNz; i <= lastNz; i++) {
          const dm = sm[i] - mean;
          varSum += dm * dm;
          if (i >= firstNz + 2) {
            const d2 = sm[i] - sm[i - 2];
            d2Sum += d2 * d2;
          }
        }
        const invM2 = 1.0 / (mean * mean);
        return (d2Sum / Math.max(1, spanLen - 2)) * invM2 + 0.5 * (varSum / spanLen) * invM2;
      };

      const degList = [];
      const scList = [];
      for (let d = -90; d < 90; d += 2.0) {
        degList.push(d);
        scList.push(scoreDeg(d));
      }
      let i1 = 0;
      for (let i = 1; i < scList.length; i++) {
        if (scList[i] > scList[i1]) i1 = i;
      }
      let bestD1 = degList[i1];
      let bestS1 = scList[i1];
      for (let d = bestD1 - 2.0; d <= bestD1 + 2.01; d += 0.5) {
        const sc = scoreDeg(d);
        if (sc > bestS1) { bestS1 = sc; bestD1 = d; }
      }

      const circDist = (a, b) => {
        const df = Math.abs(a - b) % 180;
        return Math.min(df, 180 - df);
      };
      let bestD2 = bestD1 + 90;
      let bestS2 = -1;
      for (let i = 0; i < degList.length; i++) {
        if (circDist(degList[i], bestD1) >= 55 && scList[i] > bestS2) {
          bestS2 = scList[i];
          bestD2 = degList[i];
        }
      }
      for (let d = bestD2 - 2.0; d <= bestD2 + 2.01; d += 0.5) {
        const sc = scoreDeg(d);
        if (sc > bestS2) { bestS2 = sc; bestD2 = d; }
      }
      return {
        peaks: [
          { degCw: bestD1, score: bestS1 },
          { degCw: bestD2, score: bestS2 },
        ],
        textPixels: rawPts.length,
      };
    }

    extractDetectorBoxes(det, workW, workH, thrReg = 0.34, thrCtr = 0.36) {
      if (!det) return [];
      const { region, center, hmW, hmH, sx, sy } = det;
      const n = hmW * hmH;
      const regLbl = new Int32Array(n);
      const q = new Int32Array(n);
      const boxes = [];
      let nextCid = 1;

      // Scratch array para marcar picos de centro dentro de cada región
      const ctrVis = new Int32Array(n);
      let ctrStamp = 1;

      for (let i = 0; i < n; i++) {
        if (region[i] < thrReg || regLbl[i] !== 0) continue;
        const cid = nextCid++;
        let head = 0, tail = 0;
        q[tail++] = i;
        regLbl[i] = cid;
        const pixels = [];
        let maxR = 0;

        while (head < tail) {
          const idx = q[head++];
          pixels.push(idx);
          const rv = region[idx];
          if (rv > maxR) maxR = rv;
          const y = (idx / hmW) | 0;
          const x = idx - y * hmW;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= hmH) continue;
            const ro = ny * hmW;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = x + dx;
              if (nx < 0 || nx >= hmW) continue;
              const ni = ro + nx;
              if (regLbl[ni] === 0 && region[ni] >= thrReg) {
                regLbl[ni] = cid;
                q[tail++] = ni;
              }
            }
          }
        }

        if (pixels.length < 3 || maxR < 0.40) continue;

        // Buscar máximos locales 2D de `center` dentro de esta región conectada (separa letras pegadas sin fusionar 6 letras!)
        const rawPeaks = [];
        for (let k = 0; k < pixels.length; k++) {
          const pIdx = pixels[k];
          const cv = center[pIdx];
          if (cv < thrCtr) continue;
          const cy = (pIdx / hmW) | 0;
          const cx = pIdx - cy * hmW;
          let isMax = true;
          for (let dy = -1; dy <= 1 && isMax; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= hmH) continue;
            const ro = ny * hmW;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = cx + dx;
              if (nx < 0 || nx >= hmW) continue;
              const nv = center[ro + nx];
              if (nv > cv || (nv === cv && (ny < cy || (ny === cy && nx < cx)))) {
                isMax = false;
                break;
              }
            }
          }
          if (isMax) {
            rawPeaks.push({ px: cx, py: cy, maxC: cv, cnt: 1 });
          }
        }

        // Fusionar picos redundantes muy próximos (< 2.5 px en mapa de calor)
        rawPeaks.sort((a, b) => b.maxC - a.maxC);
        const peaks = [];
        for (const pk of rawPeaks) {
          let merged = false;
          for (const ex of peaks) {
            if (Math.hypot(pk.px - ex.px, pk.py - ex.py) < 2.5) {
              merged = true;
              break;
            }
          }
          if (!merged) peaks.push(pk);
        }

        const emitBox = (hx0, hy0, hx1, hy1, detReg, detCtr) => {
          const bwRaw = (hx1 - hx0 + 1) * sx;
          const bhRaw = (hy1 - hy0 + 1) * sy;
          if (bwRaw < 5 || bhRaw < 8) return;
          if (bwRaw > workW * 0.85 || bhRaw > workH * 0.72) return;
          // Padding horizontal acotado para no invadir letras vecinas (ej. S U B E) y vertical cómodo para serifs
          const padX = Math.max(1, Math.min(5, Math.round(bwRaw * 0.03)));
          const padY = Math.max(2, Math.min(10, Math.round(bhRaw * 0.06)));
          const x0 = Math.max(0, Math.floor(hx0 * sx) - padX);
          const y0 = Math.max(0, Math.floor(hy0 * sy) - padY);
          const x1 = Math.min(workW, Math.ceil((hx1 + 1) * sx) + padX);
          const y1 = Math.min(workH, Math.ceil((hy1 + 1) * sy) + padY);
          const w = x1 - x0;
          const h = y1 - y0;
          if (w < 5 || h < 8) return;
          boxes.push({
            x: x0,
            y: y0,
            w,
            h,
            area: Math.round(w * h * 0.35),
            detReg,
            detCtr,
            fromDetector: true,
            compIds: null,
          });
        };

        if (peaks.length <= 1) {
          // Exigir pico de centro real (mata manchas/dedos/reflejos rosados sin centro como el reflejo "G" de amigos y dedos de 09!)
          if (peaks.length === 0) continue;
          if (peaks[0].maxC < 0.34) continue;
          let hx0 = hmW, hy0 = hmH, hx1 = -1, hy1 = -1;
          for (let k = 0; k < pixels.length; k++) {
            const idx = pixels[k];
            const y = (idx / hmW) | 0;
            const x = idx - y * hmW;
            if (x < hx0) hx0 = x;
            if (x > hx1) hx1 = x;
            if (y < hy0) hy0 = y;
            if (y > hy1) hy1 = y;
          }
          emitBox(hx0, hy0, hx1, hy1, maxR, peaks[0]?.maxC ?? 0);
        } else {
          // Partición multi-pico (separa letras pegadas conservando tamaños dispares!)
          const P = peaks.length;
          const pMinX = new Int32Array(P).fill(hmW);
          const pMinY = new Int32Array(P).fill(hmH);
          const pMaxX = new Int32Array(P).fill(-1);
          const pMaxY = new Int32Array(P).fill(-1);
          const pMaxR = new Float32Array(P);
          const pCnt = new Int32Array(P);

          for (let k = 0; k < pixels.length; k++) {
            const idx = pixels[k];
            const y = (idx / hmW) | 0;
            const x = idx - y * hmW;
            let bestP = 0;
            let bestD = Infinity;
            for (let p = 0; p < P; p++) {
              const dx = x - peaks[p].px;
              const dy = y - peaks[p].py;
              const d = dx * dx + dy * dy;
              if (d < bestD) { bestD = d; bestP = p; }
            }
            if (x < pMinX[bestP]) pMinX[bestP] = x;
            if (x > pMaxX[bestP]) pMaxX[bestP] = x;
            if (y < pMinY[bestP]) pMinY[bestP] = y;
            if (y > pMaxY[bestP]) pMaxY[bestP] = y;
            if (region[idx] > pMaxR[bestP]) pMaxR[bestP] = region[idx];
            pCnt[bestP]++;
          }

          for (let p = 0; p < P; p++) {
            if (pCnt[p] < 3 || pMaxX[p] < pMinX[p]) continue;
            emitBox(pMinX[p], pMinY[p], pMaxX[p], pMaxY[p], pMaxR[p], peaks[p].maxC);
          }
        }
      }
      return boxes;
    }

    normalizePatchToSize(patchInk, pw, ph, targetSize = null, paddingPct = 14) {
      const sz = targetSize || this.glyphSize || 64;
      let minX = pw, minY = ph, maxX = -1, maxY = -1;
      for (let y = 0; y < ph; y++) {
        const ro = y * pw;
        for (let x = 0; x < pw; x++) {
          if (patchInk[ro + x] > 16) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < minX || maxY < minY) return null;

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const cropCv = document.createElement("canvas");
      cropCv.width = bw;
      cropCv.height = bh;
      const cctx = cropCv.getContext("2d");
      const id = cctx.createImageData(bw, bh);
      for (let y = 0; y < bh; y++) {
        const srcOff = (minY + y) * pw + minX;
        for (let x = 0; x < bw; x++) {
          const v = patchInk[srcOff + x];
          const p = (y * bw + x) * 4;
          id.data[p] = v;
          id.data[p + 1] = v;
          id.data[p + 2] = v;
          id.data[p + 3] = 255;
        }
      }
      cctx.putImageData(id, 0, 0);

      const padPx = Math.round(sz * (paddingPct / 100));
      const inner = Math.max(8, sz - padPx * 2);
      const scale = Math.min(inner / bw, inner / bh);
      const dw = Math.max(1, Math.round(bw * scale));
      const dh = Math.max(1, Math.round(bh * scale));
      const ox = Math.floor((sz - dw) / 2);
      const oy = Math.floor((sz - dh) / 2);

      const off = document.createElement("canvas");
      off.width = sz;
      off.height = sz;
      const octx = off.getContext("2d", { willReadFrequently: true });
      octx.fillStyle = "#000000";
      octx.fillRect(0, 0, sz, sz);
      octx.imageSmoothingEnabled = true;
      octx.imageSmoothingQuality = "high";
      octx.drawImage(cropCv, 0, 0, bw, bh, ox, oy, dw, dh);

      const outData = octx.getImageData(0, 0, sz, sz).data;
      const arr = new Float32Array(sz * sz);
      const nz = [];
      let maxV = 0;
      for (let i = 0; i < arr.length; i++) {
        const v = outData[i * 4];
        arr[i] = v;
        if (v > maxV) maxV = v;
        if (v > 12) nz.push(v);
      }
      if (maxV <= 0) return null;
      let normDen = maxV;
      if (nz.length >= 16) {
        nz.sort((a, b) => a - b);
        const p98 = nz[Math.min(nz.length - 1, Math.floor(nz.length * 0.98))];
        if (p98 > maxV * 0.45) normDen = p98;
      }
      const inv = 1.0 / normDen;
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i] * inv;
        arr[i] = v > 1.0 ? 1.0 : v;
      }
      return { arr, minX, minY, bw, bh };
    }

    /**
     * Extractor híbrido por caja (para Modelo 1):
     *   1) Si la máscara global limpia (`segInk`, sin renglones) tiene tinta nítida y coherente dentro de la caja,
     *      la usa filtrando fragmentos periféricos desconectados del núcleo central.
     *   2) Si no (polaridad mixta como SUBE blanco/naranja sobre azul, PRO negro sobre amarillo, ESPERANZA blanco
     *      sobre verde, portadas con textura/contorno, títulos gigantes), extrae contraste RGB/luminancia LOCAL
     *      directamente del `workRgba` de alta resolución respecto al anillo exterior de la caja!
     */
    extractLocalBoxGlyph(workRgba, workW, workH, box, segInk = null, targetSize = null, paddingPct = 14) {
      const sz = targetSize || this.glyphSize || 64;
      const rx = Math.max(0, Math.floor(box.x));
      const ry = Math.max(0, Math.floor(box.y));
      const rw = Math.max(1, Math.min(workW - rx, Math.ceil(box.w)));
      const rh = Math.max(1, Math.min(workH - ry, Math.ceil(box.h)));
      if (rw < 4 || rh < 6) return null;

      // Helper para conservar solo componentes conectados que tocan el núcleo interior [18%..82%] de la caja
      const keepCentralCCs = (patch, pw, ph) => {
        const n = pw * ph;
        const vis = new Int32Array(n);
        const q = new Int32Array(n);
        const cx0 = Math.floor(pw * 0.16), cx1 = Math.ceil(pw * 0.84);
        const cy0 = Math.floor(ph * 0.16), cy1 = Math.ceil(ph * 0.84);
        const out = new Uint8Array(n);
        let keptAny = false;
        let maxCompArea = 0;
        const comps = [];

        for (let i = 0; i < n; i++) {
          if (patch[i] <= 18 || vis[i]) continue;
          let head = 0, tail = 0;
          q[tail++] = i;
          vis[i] = 1;
          let hitsCore = false;
          const idxs = [];
          while (head < tail) {
            const cur = q[head++];
            idxs.push(cur);
            const y = (cur / pw) | 0;
            const x = cur - y * pw;
            if (x >= cx0 && x <= cx1 && y >= cy0 && y <= cy1) hitsCore = true;
            for (let dy = -1; dy <= 1; dy++) {
              const ny = y + dy;
              if (ny < 0 || ny >= ph) continue;
              const ro = ny * pw;
              for (let dx = -1; dx <= 1; dx++) {
                if (dx === 0 && dy === 0) continue;
                const nx = x + dx;
                if (nx < 0 || nx >= pw) continue;
                const ni = ro + nx;
                if (!vis[ni] && patch[ni] > 18) {
                  vis[ni] = 1;
                  q[tail++] = ni;
                }
              }
            }
          }
          if (hitsCore) {
            if (idxs.length > maxCompArea) maxCompArea = idxs.length;
            comps.push(idxs);
          }
        }
        const minKeep = Math.max(4, Math.floor(maxCompArea * 0.08));
        for (const idxs of comps) {
          if (idxs.length < minKeep) continue;
          keptAny = true;
          for (let k = 0; k < idxs.length; k++) out[idxs[k]] = patch[idxs[k]];
        }
        return keptAny ? out : null;
      };

      // 1) Intentar primero con la máscara global limpia (ya tiene borrado quirúrgico de renglones!)
      if (segInk) {
        const gPatch = new Uint8Array(rw * rh);
        let nzCnt = 0;
        for (let y = 0; y < rh; y++) {
          const sOff = (ry + y) * workW + rx;
          const dOff = y * rw;
          for (let x = 0; x < rw; x++) {
            const v = segInk[sOff + x];
            gPatch[dOff + x] = v;
            if (v > 20) nzCnt++;
          }
        }
        const fill = nzCnt / (rw * rh);
        if (fill >= 0.035 && fill <= 0.78) {
          const clean = keepCentralCCs(gPatch, rw, rh);
          if (clean) {
            const norm = this.normalizePatchToSize(clean, rw, rh, sz, paddingPct);
            if (norm && norm.bh >= rh * 0.34 && norm.bw >= rw * 0.20) {
              return {
                arr: norm.arr,
                tightBox: {
                  ...box,
                  x: rx + norm.minX,
                  y: ry + norm.minY,
                  w: norm.bw,
                  h: norm.bh,
                },
                usedLocalRgb: false,
              };
            }
          }
        }
      }

      // 2) Contraste local RGB + luminancia directamente desde `workRgba` (polaridad mixta / color / gigante!)
      const pad = Math.max(3, Math.min(18, Math.round(Math.min(rw, rh) * 0.16)));
      const ex0 = Math.max(0, rx - pad);
      const ey0 = Math.max(0, ry - pad);
      const ex1 = Math.min(workW, rx + rw + pad);
      const ey1 = Math.min(workH, ry + rh + pad);
      const ew = ex1 - ex0;
      const eh = ey1 - ey0;

      // Muestrear bandas SUPERIOR e INFERIOR fuera de la caja (evita contaminarse con letras vecinas a izq/der en SUBE/PRO!)
      const bgRs = [], bgGs = [], bgBs = [];
      const ringH = Math.max(3, Math.min(pad, 8));
      for (let y = ey0; y < ey1; y++) {
        const isYBand = y < ey0 + ringH || y >= ey1 - ringH;
        if (!isYBand) continue;
        const ro = y * workW;
        for (let x = ex0; x < ex1; x++) {
          const p = (ro + x) * 4;
          bgRs.push(workRgba[p]);
          bgGs.push(workRgba[p + 1]);
          bgBs.push(workRgba[p + 2]);
        }
      }
      if (bgRs.length < 8) {
        const ringW = Math.max(2, Math.min(pad, 6));
        for (let y = ey0; y < ey1; y++) {
          const ro = y * workW;
          for (let x = ex0; x < ex1; x++) {
            if (x >= ex0 + ringW && x < ex1 - ringW) continue;
            const p = (ro + x) * 4;
            bgRs.push(workRgba[p]);
            bgGs.push(workRgba[p + 1]);
            bgBs.push(workRgba[p + 2]);
          }
        }
      }
      if (bgRs.length < 8) return null;
      bgRs.sort((a, b) => a - b);
      bgGs.sort((a, b) => a - b);
      bgBs.sort((a, b) => a - b);
      const mid = bgRs.length >> 1;
      const bgR = bgRs[mid], bgG = bgGs[mid], bgB = bgBs[mid];
      const bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;

      const posArr = new Float32Array(rw * rh);
      const negArr = new Float32Array(rw * rh);
      const rgbArr = new Float32Array(rw * rh);
      const posCore = [], negCore = [], rgbCore = [];
      const ix0 = Math.floor(rw * 0.18), ix1 = Math.ceil(rw * 0.82);
      const iy0 = Math.floor(rh * 0.18), iy1 = Math.ceil(rh * 0.82);

      for (let y = 0; y < rh; y++) {
        const sRo = (ry + y) * workW + rx;
        const dRo = y * rw;
        const inY = y >= iy0 && y < iy1;
        for (let x = 0; x < rw; x++) {
          const p = (sRo + x) * 4;
          const r = workRgba[p], g = workRgba[p + 1], b = workRgba[p + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const ld = lum - bgLum;
          const dr = r - bgR, dg = g - bgG, db = b - bgB;
          const cd = Math.sqrt(dr * dr + dg * dg + db * db) * 0.58;
          const posV = ld > 0 ? ld : 0;
          const negV = ld < 0 ? -ld : 0;
          posArr[dRo + x] = posV;
          negArr[dRo + x] = negV;
          rgbArr[dRo + x] = cd;
          if (inY && x >= ix0 && x < ix1) {
            posCore.push(posV);
            negCore.push(negV);
            rgbCore.push(cd);
          }
        }
      }
      if (posCore.length < 8) return null;
      posCore.sort((a, b) => a - b);
      negCore.sort((a, b) => a - b);
      rgbCore.sort((a, b) => a - b);
      const q90 = Math.min(posCore.length - 1, Math.floor(posCore.length * 0.90));
      const pPos = posCore[q90];
      const pNeg = negCore[q90];
      const pRgb = rgbCore[q90];

      let chosenArr;
      let peak;
      if (pRgb > Math.max(pPos, pNeg) * 1.28 && pRgb >= 26) {
        chosenArr = rgbArr;
        peak = pRgb;
      } else if (pPos >= pNeg) {
        chosenArr = posArr;
        peak = pPos;
      } else {
        chosenArr = negArr;
        peak = pNeg;
      }
      if (peak < 16) return null;

      // Umbral bimodal tipo Otsu sobre contraste local -> elimina halos grises alrededor de letras gruesas (ej. SUBE!)
      const hist = new Int32Array(64);
      const scaleBin = 63.0 / Math.max(1e-3, peak * 1.15);
      let totPix = 0;
      for (let i = 0; i < rw * rh; i++) {
        const b = Math.min(63, Math.max(0, Math.floor(chosenArr[i] * scaleBin)));
        hist[b]++;
        totPix++;
      }
      let sumAll = 0;
      for (let b = 0; b < 64; b++) sumAll += b * hist[b];
      let wB = 0, sumB = 0, bestVar = -1, otsuBin = 20;
      for (let b = 0; b < 63; b++) {
        wB += hist[b];
        if (wB === 0) continue;
        const wF = totPix - wB;
        if (wF === 0) break;
        sumB += b * hist[b];
        const mB = sumB / wB;
        const mF = (sumAll - sumB) / wF;
        const v = wB * wF * (mB - mF) * (mB - mF);
        if (v > bestVar) { bestVar = v; otsuBin = b; }
      }
      const otsuVal = (otsuBin + 0.5) / scaleBin;
      const thr = Math.max(15, Math.min(peak * 0.62, Math.max(peak * 0.36, otsuVal * 0.92)));
      const invScale = 255.0 / Math.max(10, peak - thr);
      const lPatch = new Uint8Array(rw * rh);
      for (let i = 0; i < rw * rh; i++) {
        const v = chosenArr[i];
        if (v > thr) {
          lPatch[i] = Math.min(255, Math.round(45 + (v - thr) * invScale * 0.85));
        }
      }

      const clean = keepCentralCCs(lPatch, rw, rh) || lPatch;
      const norm = this.normalizePatchToSize(clean, rw, rh, sz, paddingPct);
      if (!norm) return null;
      return {
        arr: norm.arr,
        tightBox: {
          ...box,
          x: rx + norm.minX,
          y: ry + norm.minY,
          w: norm.bw,
          h: norm.bh,
        },
        usedLocalRgb: true,
      };
    }

    estimateRadonPeaks(srcCanvas, polarity = "dark", minDeg = -90, maxDeg = 90, medGrayInner = 160, regionMask = null) {
      const smallCv = resizeCanvasToMax(srcCanvas, 360);
      const sw = smallCv.width;
      const sh = smallCv.height;
      const smallRgba = smallCv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, sw, sh).data;
      const smallGray = this.rgbaToGray(smallRgba, sw * sh, polarity);

      const useRgbaMask = polarity === "dark" && medGrayInner >= 115 ? smallRgba : null;
      const mask = this.extractInkMask(smallGray, sw, sh, 7, polarity, false, useRgbaMask, true);
      const mx = regionMask ? 2 : Math.max(4, Math.floor(sw * 0.08));
      const my = regionMask ? 2 : Math.max(4, Math.floor(sh * 0.08));
      const rawPts = [];
      const rmReg = regionMask?.reg || null;
      const rmW = regionMask?.hmW || 0;
      const rmH = regionMask?.hmH || 0;
      const rmMin = regionMask?.minScore ?? 0.24;
      for (let y = my; y < sh - my; y++) {
        const ro = y * sw;
        const rhy = rmReg ? Math.min(rmH - 1, Math.floor((y / sh) * rmH)) * rmW : 0;
        for (let x = mx; x < sw - mx; x++) {
          if (mask[ro + x] > 0) {
            if (rmReg) {
              const rhx = Math.min(rmW - 1, Math.floor((x / sw) * rmW));
              if (rmReg[rhy + rhx] < rmMin) continue;
            }
            rawPts.push([x, y]);
          }
        }
      }
      if (rawPts.length < 60) {
        return [
          { degCw: 0, score: 1 },
          { degCw: 90, score: 0 },
        ];
      }

      const maxPts = 4800;
      const step = rawPts.length > maxPts ? rawPts.length / maxPts : 1;
      const count = Math.min(rawPts.length, maxPts);
      const fx = new Float32Array(count);
      const fy = new Float32Array(count);
      const cx = sw * 0.5;
      const cy = sh * 0.5;
      let rng = 42;
      const nextRand = () => {
        rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
        return rng / 4294967296 - 0.5;
      };
      for (let i = 0; i < count; i++) {
        const pt = rawPts[Math.min(rawPts.length - 1, Math.floor(i * step))];
        fx[i] = pt[0] - cx + nextRand();
        fy[i] = pt[1] - cy + nextRand();
      }

      const diag = Math.ceil(Math.hypot(sw - 2 * mx, sh - 2 * my)) + 14;
      const off = diag * 0.5;
      const bins = new Float64Array(diag);
      const sm = new Float64Array(diag);

      const scoreDeg = (deg) => {
        const rad = (deg * Math.PI) / 180;
        const sinA = Math.sin(rad);
        const cosA = Math.cos(rad);
        bins.fill(0);
        for (let i = 0; i < count; i++) {
          const ry = fx[i] * sinA + fy[i] * cosA + off;
          const lo = Math.floor(ry);
          if (lo >= 0 && lo < diag - 1) {
            const fr = ry - lo;
            bins[lo] += 1 - fr;
            bins[lo + 1] += fr;
          }
        }
        let firstNz = -1, lastNz = -1;
        for (let i = 2; i < diag - 2; i++) {
          const v = (bins[i - 2] + 4 * bins[i - 1] + 6 * bins[i] + 4 * bins[i + 1] + bins[i + 2]) * 0.0625;
          sm[i] = v;
          if (v > 1.0) {
            if (firstNz === -1) firstNz = i;
            lastNz = i;
          }
        }
        if (firstNz === -1 || lastNz - firstNz < 12) return 0;
        const spanLen = lastNz - firstNz + 1;
        let mean = 0;
        for (let i = firstNz; i <= lastNz; i++) mean += sm[i];
        mean /= spanLen;
        if (mean < 1e-6) return 0;
        let varSum = 0;
        let d2Sum = 0;
        for (let i = firstNz; i <= lastNz; i++) {
          const dm = sm[i] - mean;
          varSum += dm * dm;
          if (i >= firstNz + 2) {
            const d2 = sm[i] - sm[i - 2];
            d2Sum += d2 * d2;
          }
        }
        const invM2 = 1.0 / (mean * mean);
        return (d2Sum / Math.max(1, spanLen - 2)) * invM2 + 0.5 * (varSum / spanLen) * invM2;
      };

      const degList = [];
      const scList = [];
      const coarseStep = maxDeg - minDeg <= 30 ? 1.0 : 2.0;
      for (let d = minDeg; d < maxDeg; d += coarseStep) {
        degList.push(d);
        scList.push(scoreDeg(d));
      }

      let i1 = 0;
      for (let i = 1; i < scList.length; i++) {
        if (scList[i] > scList[i1]) i1 = i;
      }
      let bestD1 = degList[i1];
      let bestS1 = scList[i1];
      for (let d = bestD1 - coarseStep; d <= bestD1 + coarseStep + 0.01; d += 0.5) {
        const sc = scoreDeg(d);
        if (sc > bestS1) {
          bestS1 = sc;
          bestD1 = d;
        }
      }

      if (maxDeg - minDeg <= 92) {
        return [{ degCw: bestD1, score: bestS1 }];
      }

      const circDist = (a, b) => {
        const df = Math.abs(a - b) % 180;
        return Math.min(df, 180 - df);
      };

      let bestD2 = bestD1 + 90;
      let bestS2 = -1;
      for (let i = 0; i < degList.length; i++) {
        if (circDist(degList[i], bestD1) >= 55 && scList[i] > bestS2) {
          bestS2 = scList[i];
          bestD2 = degList[i];
        }
      }
      for (let d = bestD2 - 2.0; d <= bestD2 + 2.01; d += 0.5) {
        const sc = scoreDeg(d);
        if (sc > bestS2) {
          bestS2 = sc;
          bestD2 = d;
        }
      }

      return [
        { degCw: bestD1, score: bestS1 },
        { degCw: bestD2, score: bestS2 },
      ];
    }

    estimateDominantHeight(boxes, imgW = 2000, imgH = 2000) {
      if (!boxes || boxes.length === 0) return 28;
      const many = boxes.length >= 10;
      const maxHLim = imgH * (many ? 0.20 : 0.30);
      const maxWLim = imgW * (many ? 0.32 : 0.50);
      const cands = [];
      for (const b of boxes) {
        if (b.h < 10 || b.w < 4) continue;
        if (b.h > maxHLim || b.w > maxWLim) continue;
        const fill = b.area / Math.max(1, b.w * b.h);
        if (fill < 0.075) continue;
        const asp = b.w / b.h;
        if (asp < 0.08 || asp > 8.0) continue;
        const weight = Math.min(Math.sqrt(b.area), 60.0);
        cands.push({ h: b.h, w: weight });
      }
      if (cands.length === 0) {
        const fallback = boxes.filter((b) => b.h >= 10 && b.h <= imgH * 0.35).map((b) => b.h);
        return fallback.length ? medianOf(fallback) : 28;
      }

      cands.sort((a, b) => a.h - b.h);
      let totalW = 0;
      for (const c of cands) totalW += c.w;
      let acc = 0;
      let wMed = cands[cands.length >> 1].h;
      for (const c of cands) {
        acc += c.w;
        if (acc >= totalW * 0.5) {
          wMed = c.h;
          break;
        }
      }

      const minLog = Math.log(10);
      const binSize = 0.18;
      const hist = new Float64Array(36);
      for (const c of cands) {
        const bi = Math.max(0, Math.min(35, Math.floor((Math.log(c.h) - minLog) / binSize)));
        hist[bi] += c.w;
      }
      let bestBi = 0;
      let bestMass = -1;
      for (let i = 0; i < 36; i++) {
        const m = (i > 0 ? hist[i - 1] * 0.5 : 0) + hist[i] + (i < 35 ? hist[i + 1] * 0.5 : 0);
        if (m > bestMass) {
          bestMass = m;
          bestBi = i;
        }
      }
      const modeH = Math.exp(minLog + (bestBi + 0.5) * binSize);
      const ratio = Math.max(modeH, wMed) / Math.max(1, Math.min(modeH, wMed));
      return ratio <= 1.6 ? Math.sqrt(modeH * wMed) : modeH;
    }

    filterSpiralCoils(boxes, w, h) {
      if (boxes.length < 7) return boxes;
      const drop = new Uint8Array(boxes.length);

      const checkEdgeBand = (isVerticalEdge, nearZero) => {
        const edgeLim = isVerticalEdge ? w * 0.115 : h * 0.115;
        const tightEdge = isVerticalEdge ? w * 0.055 : h * 0.055;
        const maxSpan = isVerticalEdge ? w : h;
        const idxs = [];
        const tightIdxs = [];
        for (let i = 0; i < boxes.length; i++) {
          const b = boxes[i];
          const pos = isVerticalEdge ? (nearZero ? b.x : w - (b.x + b.w)) : (nearZero ? b.y : h - (b.y + b.h));
          const size = Math.max(b.w, b.h);
          if (pos <= edgeLim && size >= 10 && size <= Math.min(115, maxSpan * 0.095)) {
            idxs.push(i);
            const thick = isVerticalEdge ? b.w : b.h;
            if (pos <= tightEdge && thick <= maxSpan * 0.045) tightIdxs.push(i);
          }
        }
        // Columna/fila densa de anillos de espiral pegada al borde exterior (<5.5%) abarcando >=35% del lado
        if (tightIdxs.length >= 8) {
          const coords = tightIdxs.map((i) => (isVerticalEdge ? boxes[i].y : boxes[i].x));
          const span = Math.max(...coords) - Math.min(...coords);
          const axisLen = isVerticalEdge ? h : w;
          if (span >= axisLen * 0.35) {
            for (const i of tightIdxs) drop[i] = 1;
          }
        }
        if (idxs.length < 6) return;

        idxs.sort((a, b) =>
          isVerticalEdge
            ? (boxes[a].y + boxes[a].h * 0.5) - (boxes[b].y + boxes[b].h * 0.5)
            : (boxes[a].x + boxes[a].w * 0.5) - (boxes[b].x + boxes[b].w * 0.5)
        );

        const perpCoords = idxs.map((i) =>
          isVerticalEdge ? boxes[i].x + boxes[i].w * 0.5 : boxes[i].y + boxes[i].h * 0.5
        );
        const perpMed = medianOf(perpCoords);
        const aligned = idxs.filter((_, k) => Math.abs(perpCoords[k] - perpMed) <= Math.max(24, edgeLim * 0.35));
        if (aligned.length < 6) return;

        // Columna larga de espirales o restos de línea de margen en banda exterior estrecha
        const along = aligned.map((i) =>
          isVerticalEdge ? boxes[i].y + boxes[i].h * 0.5 : boxes[i].x + boxes[i].w * 0.5
        );
        const axisLen = isVerticalEdge ? h : w;
        if (aligned.length >= 9 && along[along.length - 1] - along[0] >= axisLen * 0.38) {
          const ap = aligned.map((i) => (isVerticalEdge ? boxes[i].x + boxes[i].w * 0.5 : boxes[i].y + boxes[i].h * 0.5)).sort((a, b) => a - b);
          const iqr = ap[Math.floor(ap.length * 0.75)] - ap[Math.floor(ap.length * 0.25)];
          const medAsp = medianOf(aligned.map((i) => (isVerticalEdge ? boxes[i].w / Math.max(1, boxes[i].h) : boxes[i].h / Math.max(1, boxes[i].w))));
          if (
            (aligned.length >= 12 && iqr <= Math.max(20, maxSpan * 0.028)) ||
            (iqr <= Math.max(15, maxSpan * 0.018) && medAsp <= 0.62)
          ) {
            for (const i of aligned) drop[i] = 1;
            return;
          }
        }
        const gaps = [];
        for (let k = 1; k < along.length; k++) {
          const g = along[k] - along[k - 1];
          if (g > 6 && g < 160) gaps.push(g);
        }
        if (gaps.length < 5) return;
        const gMed = medianOf(gaps);
        let inBand = 0;
        for (const g of gaps) {
          if (Math.abs(g - gMed) <= gMed * 0.40) inBand++;
        }
        if (inBand / gaps.length >= 0.46) {
          for (const i of aligned) drop[i] = 1;
        }
      };

      checkEdgeBand(true, true);
      checkEdgeBand(true, false);
      checkEdgeBand(false, true);
      checkEdgeBand(false, false);

      return boxes.filter((_, i) => !drop[i]);
    }

    splitTallMultiLineBoxes(boxes, ink, labels, w, h, dominantH, nextLabelRef) {
      if (!boxes.length || dominantH < 12) return boxes;
      const out = [];
      const minBandH = Math.max(10, Math.floor(dominantH * 0.45));

      for (const box of boxes) {
        // Partir CUALQUIER bloque multi-renglón (desde 2 renglones hasta una tabla entera de 12 renglones en 01/20!)
        if (box.h <= dominantH * 1.72 || box.w < dominantH * 1.05) {
          out.push(box);
          continue;
        }
        const bw = box.w;
        const bh = box.h;
        const rowProj = new Float32Array(bh);
        let maxRow = 0;
        for (let y = 0; y < bh; y++) {
          let cnt = 0;
          const ro = (box.y + y) * w + box.x;
          for (let x = 0; x < bw; x++) {
            const idx = ro + x;
            if (box.compIds.has(labels[idx]) && ink[idx] > 0) cnt++;
          }
          rowProj[y] = cnt;
          if (cnt > maxRow) maxRow = cnt;
        }
        if (maxRow < 4) {
          out.push(box);
          continue;
        }

        const sm = new Float32Array(bh);
        for (let y = 0; y < bh; y++) {
          const u = y > 0 ? rowProj[y - 1] : rowProj[y];
          const d = y + 1 < bh ? rowProj[y + 1] : rowProj[y];
          sm[y] = (u + 2 * rowProj[y] + d) * 0.25;
        }

        // Búsqueda adaptativa de valles entre renglones (acepta valles locales profundos incluso en tablas/párrafos densos)
        const cuts = [0];
        const minSep = Math.max(minBandH, Math.floor(dominantH * 0.68));
        const valThresh = Math.max(4.0, maxRow * 0.28);
        let y = minSep;
        while (y < bh - minSep) {
          // Máximo local en ventana +-dominantH para detectar valles relativos en filas más angostas
          const wLo = Math.max(0, y - Math.floor(dominantH));
          const wHi = Math.min(bh - 1, y + Math.floor(dominantH));
          let locPeak = 1;
          for (let k = wLo; k <= wHi; k++) if (sm[k] > locPeak) locPeak = sm[k];
          if (sm[y] <= Math.min(valThresh, locPeak * 0.34)) {
            let bestY = y;
            let bestV = sm[y];
            const scanEnd = Math.min(bh - minSep, y + Math.floor(dominantH * 0.48));
            for (let k = y + 1; k <= scanEnd; k++) {
              if (sm[k] < bestV) {
                bestV = sm[k];
                bestY = k;
              }
            }
            cuts.push(bestY);
            y = bestY + minSep;
          } else {
            y++;
          }
        }
        // Si un bloque es altísimo (>2.6*dominantH) y los renglones se tocan demasiado para un valle limpio,
        // dividir en mínimos locales espaciados cada ~1.15*dominantH
        if (cuts.length === 1 && bh > dominantH * 2.55) {
          const estRows = Math.min(18, Math.max(2, Math.round(bh / (dominantH * 1.20))));
          for (let r = 1; r < estRows; r++) {
            const center = Math.round((r * bh) / estRows);
            const lo = Math.max(cuts[cuts.length - 1] + minSep, center - Math.floor(dominantH * 0.35));
            const hi = Math.min(bh - minSep, center + Math.floor(dominantH * 0.35));
            if (lo >= hi) continue;
            let bestY = lo;
            for (let k = lo + 1; k <= hi; k++) if (sm[k] < sm[bestY]) bestY = k;
            cuts.push(bestY);
          }
        }
        cuts.push(bh);

        if (cuts.length <= 2) {
          out.push(box);
          continue;
        }

        const locVisited = new Uint8Array(bw * bh);
        const lq = new Int32Array(bw * bh);
        for (let ci = 0; ci < cuts.length - 1; ci++) {
          const sy0 = cuts[ci];
          const sy1 = cuts[ci + 1];
          if (sy1 - sy0 < 8) continue;
          for (let ly = sy0; ly < sy1; ly++) {
            for (let lx = 0; lx < bw; lx++) {
              const li = ly * bw + lx;
              if (locVisited[li]) continue;
              const gi = (box.y + ly) * w + (box.x + lx);
              if (!box.compIds.has(labels[gi]) || ink[gi] === 0) continue;

              const newCid = nextLabelRef.val++;
              let hd = 0, tl = 0;
              lq[tl++] = li;
              locVisited[li] = 1;
              labels[gi] = newCid;
              let minX = bw, maxX = -1, minY = bh, maxY = -1, area = 0;

              while (hd < tl) {
                const cur = lq[hd++];
                const cy = (cur / bw) | 0;
                const cx = cur - cy * bw;
                area++;
                if (cx < minX) minX = cx;
                if (cx > maxX) maxX = cx;
                if (cy < minY) minY = cy;
                if (cy > maxY) maxY = cy;

                for (let dy = -1; dy <= 1; dy++) {
                  const ny = cy + dy;
                  if (ny < sy0 || ny >= sy1) continue;
                  for (let dx = -1; dx <= 1; dx++) {
                    if (dx === 0 && dy === 0) continue;
                    const nx = cx + dx;
                    if (nx < 0 || nx >= bw) continue;
                    const nli = ny * bw + nx;
                    if (locVisited[nli]) continue;
                    const ngi = (box.y + ny) * w + (box.x + nx);
                    if (box.compIds.has(labels[ngi]) && ink[ngi] > 0) {
                      locVisited[nli] = 1;
                      labels[ngi] = newCid;
                      lq[tl++] = nli;
                    }
                  }
                }
              }

              const sbw = maxX - minX + 1;
              const sbh = maxY - minY + 1;
              if (area >= 16 && sbh >= 8) {
                out.push({
                  x: box.x + minX,
                  y: box.y + minY,
                  w: sbw,
                  h: sbh,
                  area,
                  compIds: new Set([newCid]),
                });
              }
            }
          }
        }
      }
      return out;
    }

    splitLongChainDP(ink, labels, fullW, box, refH, charAspect = 0.68) {
      const bw = box.w;
      const bh = box.h;
      const inkCol = new Float32Array(bw);
      const spanCol = new Float32Array(bw);

      const normH = Math.max(12, Math.min(bh, refH * 1.15));
      for (let x = 0; x < bw; x++) {
        let sum = 0, topY = bh, botY = -1;
        for (let y = 0; y < bh; y++) {
          const idx = (box.y + y) * fullW + (box.x + x);
          if (box.compIds.has(labels[idx]) && ink[idx] > 0) {
            sum += ink[idx] / 255.0;
            if (y < topY) topY = y;
            if (y > botY) botY = y;
          }
        }
        inkCol[x] = sum / normH;
        spanCol[x] = botY >= topY ? Math.min(1.5, (botY - topY + 1) / normH) : 0;
      }

      const cost = new Float32Array(bw);
      for (let x = 0; x < bw; x++) {
        const c0 = 0.65 * inkCol[x] + 0.35 * spanCol[x];
        const l = x > 0 ? 0.65 * inkCol[x - 1] + 0.35 * spanCol[x - 1] : c0;
        const r = x + 1 < bw ? 0.65 * inkCol[x + 1] + 0.35 * spanCol[x + 1] : c0;
        cost[x] = (l + 2 * c0 + r) * 0.25;
      }

      // Paso de letra adaptativo por hoja (páginas apretadas 01/04/05 usan ~0.55*refH; imprenta ancha ~0.75*refH)
      const idealW = Math.max(9, refH * charAspect);
      const minW = Math.max(5, Math.floor(refH * Math.max(0.22, charAspect * 0.36)));
      const maxW = Math.max(minW + 4, Math.ceil(refH * Math.max(1.15, charAspect * 1.95)));

      const dp = new Float64Array(bw + 1).fill(1e18);
      const prev = new Int32Array(bw + 1).fill(-1);
      dp[0] = 0;

      for (let end = minW; end <= bw; end++) {
        const sLo = Math.max(0, end - maxW);
        const sHi = end - minW;
        const cutPen = end < bw ? cost[end] * 2.4 : 0;
        let bestV = 1e18;
        let bestS = -1;
        for (let st = sLo; st <= sHi; st++) {
          if (dp[st] >= 1e17) continue;
          const sw = end - st;
          const rel = (sw - idealW) / idealW;
          const wPen = rel * rel * 0.55;
          const v = dp[st] + wPen + cutPen;
          if (v < bestV) {
            bestV = v;
            bestS = st;
          }
        }
        dp[end] = bestV;
        prev[end] = bestS;
      }

      if (prev[bw] === -1) return [box];
      const cuts = [];
      let cur = bw;
      while (cur > 0) {
        cuts.push(cur);
        cur = prev[cur];
        if (cur < 0) return [box];
      }
      cuts.push(0);
      cuts.reverse();

      const subs = [];
      for (let i = 0; i < cuts.length - 1; i++) {
        const sx = cuts[i];
        const sw = cuts[i + 1] - sx;
        if (sw < 4) continue;
        // Ajustar [minY..maxY] de cada rebanada a su tinta real (crítico en renglones inclinados/curvos de 20, 07, 06, 05!)
        let sMinY = bh, sMaxY = -1, sArea = 0;
        for (let ly = 0; ly < bh; ly++) {
          const ro = (box.y + ly) * fullW + (box.x + sx);
          for (let lx = 0; lx < sw; lx++) {
            const idx = ro + lx;
            if (box.compIds.has(labels[idx]) && ink[idx] > 0) {
              sArea++;
              if (ly < sMinY) sMinY = ly;
              if (ly > sMaxY) sMaxY = ly;
            }
          }
        }
        if (sMaxY >= sMinY && sArea >= 14) {
          const sh = sMaxY - sMinY + 1;
          if (sh >= 7) {
            subs.push({ x: box.x + sx, y: box.y + sMinY, w: sw, h: sh, area: sArea, compIds: box.compIds });
          }
        }
      }
      return subs.length >= 2 ? subs : [box];
    }

    mergeDetachedStrokes(boxes, refH) {
      if (!boxes || boxes.length === 0) return [];
      const merged = boxes.map((b) => ({
        ...b,
        compIds: new Set(b.compIds),
      }));
      let changed = true;
      let guard = 0;
      while (changed && guard < 10) {
        changed = false;
        guard++;
        const used = new Uint8Array(merged.length);
        const out = [];
        for (let i = 0; i < merged.length; i++) {
          if (used[i]) continue;
          let cur = merged[i];
          // Nunca dejar que contenedores enormes/barras actúen como agujeros negros que se tragan letras vecinas (ej. amigos M/MIS)!
          if (cur.h > refH * 1.95 || cur.w > refH * 2.4) {
            out.push(cur);
            continue;
          }
          for (let j = i + 1; j < merged.length; j++) {
            if (used[j]) continue;
            const o = merged[j];
            if (o.h > refH * 1.95 || o.w > refH * 2.4) continue;
            const minH = Math.min(cur.h, o.h);
            const maxH = Math.max(cur.h, o.h);
            const localRef = Math.max(14, Math.min(refH * 1.4, maxH));

            const ox = Math.min(cur.x + cur.w, o.x + o.w) - Math.max(cur.x, o.x);
            const minW = Math.max(1, Math.min(cur.w, o.w));
            const oy = Math.min(cur.y + cur.h, o.y + o.h) - Math.max(cur.y, o.y);
            const vyGap = Math.max(0, -oy);

            const isSmallFrag = minH < Math.min(refH * 0.46, maxH * 0.50);
            const smallBox = cur.h <= o.h ? cur : o;
            const bigBox = cur.h <= o.h ? o : cur;
            const isWideBar = isSmallFrag && (smallBox.w > bigBox.w * 2.1 || smallBox.w > Math.max(refH, bigBox.h) * 1.65);
            const sameVerticalBand = oy > 0 && oy / Math.max(1, minH) >= 0.50;
            const canMergeVert =
              !isWideBar &&
              (isSmallFrag || sameVerticalBand) &&
              ox / minW >= (isSmallFrag ? 0.30 : 0.48) &&
              vyGap <= Math.max(6, Math.round(localRef * 0.34));

            const hxGap = Math.max(0, Math.max(cur.x, o.x) - Math.min(cur.x + cur.w, o.x + o.w));
            const canMergeHorizFrag =
              minH < Math.min(refH * 0.45, maxH * 0.40) &&
              oy > 0 &&
              oy / Math.max(1, minH) >= 0.55 &&
              hxGap <= Math.max(3, Math.round(Math.min(refH, maxH) * 0.12));

            if (canMergeVert || canMergeHorizFrag) {
              const nx0 = Math.min(cur.x, o.x);
              const ny0 = Math.min(cur.y, o.y);
              const nx1 = Math.max(cur.x + cur.w, o.x + o.w);
              const ny1 = Math.max(cur.y + cur.h, o.y + o.h);
              const nw = nx1 - nx0;
              const nh = ny1 - ny0;
              const maxAllowedH = Math.max(refH * 1.80, maxH * 1.42);
              if (nh <= maxAllowedH && (!canMergeHorizFrag || canMergeVert || nw <= Math.max(refH, maxH) * 1.15)) {
                const nextIds = new Set(cur.compIds);
                for (const cid of o.compIds) nextIds.add(cid);
                cur = {
                  x: nx0,
                  y: ny0,
                  w: nw,
                  h: nh,
                  area: cur.area + o.area,
                  compIds: nextIds,
                };
                used[j] = 1;
                changed = true;
              }
            }
          }
          out.push(cur);
        }
        merged.length = 0;
        merged.push(...out);
      }
      return merged;
    }

    segmentComponents(ink, w, h, trimBorders = false, segOpts = {}) {
      const n = w * h;
      const edgeSafe = Boolean(segOpts && segOpts.edgeSafe);
      // Limpiar aro exterior (1px si edgeSafe con Etapa 2; 3px en modo clasico)
      if (trimBorders && w > 24 && h > 24) {
        const rim = edgeSafe ? 1 : 3;
        for (let y = 0; y < rim; y++) {
          ink.fill(0, y * w, (y + 1) * w);
          ink.fill(0, (h - 1 - y) * w, (h - y) * w);
        }
        for (let y = rim; y < h - rim; y++) {
          const ro = y * w;
          for (let x = 0; x < rim; x++) {
            ink[ro + x] = 0;
            ink[ro + w - 1 - x] = 0;
          }
        }
      }
      const labels = new Int32Array(n);
      const queue = new Int32Array(n);
      const raw = [];
      const maxCompW = w * 0.96;
      const maxCompH = h * (trimBorders ? 0.85 : 0.92);
      const borderX = trimBorders ? (edgeSafe ? 2 : Math.max(5, Math.floor(w * 0.012))) : 0;
      const borderY = trimBorders ? (edgeSafe ? 2 : Math.max(5, Math.floor(h * 0.012))) : 0;
      const nextLabelRef = { val: 1 };

      for (let i = 0; i < n; i++) {
        if (ink[i] === 0 || labels[i] !== 0) continue;
        const cid = nextLabelRef.val++;
        let head = 0, tail = 0;
        queue[tail++] = i;
        labels[i] = cid;
        let minX = w, minY = h, maxX = -1, maxY = -1, area = 0;

        while (head < tail) {
          const idx = queue[head++];
          const y = (idx / w) | 0;
          const x = idx - y * w;
          area++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= h) continue;
            const roff = ny * w;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = x + dx;
              if (nx < 0 || nx >= w) continue;
              const nIdx = roff + nx;
              if (labels[nIdx] === 0 && ink[nIdx] > 0) {
                labels[nIdx] = cid;
                queue[tail++] = nIdx;
              }
            }
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        if (area < 16 || (bh < 6 && bw < 10)) continue;
        if (bw > maxCompW || bh > maxCompH) continue;
        const fill = area / (bw * bh);
        if (fill < 0.045 || fill > 0.93) continue;

        // trimBorders inteligente: en modo edgeSafe (Etapa 2 activa), nunca borrar letras tocando el borde (CERTIFICATE OF COMPLETION)!
        if (trimBorders) {
          const touchesEdge = minX <= borderX || minY <= borderY || maxX >= w - borderX || maxY >= h - borderY;
          if (touchesEdge) {
            const spansOpposite = (minX <= borderX && maxX >= w - borderX) || (minY <= borderY && maxY >= h - borderY);
            if (edgeSafe) {
              const asp = bw / Math.max(1, bh);
              const isEdgeWall = fill > 0.64 || asp > 5.0 || asp < 0.15 || (spansOpposite && fill < 0.08);
              if (isEdgeWall) continue;
            } else {
              const isSmallEdgeJunk = bw < w * 0.16 && bh < h * 0.16;
              const isSolidEdgeBlob = fill > 0.42;
              if (isSmallEdgeJunk || isSolidEdgeBlob || (spansOpposite && fill < 0.08)) {
                continue;
              }
            }
          }
        }

        // Detector exacto de marcos rectangulares huecos (ej. recuadro negro de MIS MEJORES AMIGOS, incluso con reflejo pegado):
        // Verifica el núcleo interior [34%..66%] (inmune a barras inclinadas o brillos pegados al borde superior/inferior)!
        if (bw > 95 && bh > 95 && fill < 0.16) {
          const ix0 = minX + Math.floor(bw * 0.34);
          const ix1 = maxX - Math.floor(bw * 0.34);
          const iy0 = minY + Math.floor(bh * 0.34);
          const iy1 = maxY - Math.floor(bh * 0.34);
          let innerCnt = 0, innerTot = 0;
          const stp = Math.max(1, Math.floor(Math.min(bw, bh) / 36));
          for (let sy = iy0; sy <= iy1; sy += stp) {
            const ro = sy * w;
            for (let sx = ix0; sx <= ix1; sx += stp) {
              innerTot++;
              if (labels[ro + sx] === cid) innerCnt++;
            }
          }
          const centerFill = innerTot > 0 ? innerCnt / innerTot : 1;
          if (centerFill < 0.022) continue;
        }
        raw.push({ x: minX, y: minY, w: bw, h: bh, area, compIds: new Set([cid]) });
      }

      if (raw.length === 0) {
        return { boxes: [], medianH: 0, ink, labels, w, h };
      }

      const noSpiral = trimBorders && !edgeSafe ? this.filterSpiralCoils(raw, w, h) : raw;
      if (noSpiral.length === 0) {
        return { boxes: [], medianH: 0, ink, labels, w, h };
      }

      const prelimH = this.estimateDominantHeight(noSpiral, w, h);

      // Filtrar líneas delgadas verticales/diagonales (márgenes rojos 17/14/08/07, dobleces 20, bordes de folio amigos,
      // líneas diagonales de página vecina 16, dedos) y restos planos de renglones (LLIIIIAIIII en 13, LLLLLL en 08)!
      const noLines = [];
      for (const b of noSpiral) {
        // Restos planos horizontales de renglón / subrayado (<=9px de espesor, evita borrar lápiz fino de hoja 07!)
        if (b.h <= Math.max(9, prelimH * 0.24) && b.w / Math.max(1, b.h) >= 4.5) {
          continue;
        }
        if (b.h > prelimH * 2.5) {
          const spans = [];
          const yStep = Math.max(1, Math.floor(b.h / 36));
          for (let ly = 0; ly < b.h; ly += yStep) {
            const ro = (b.y + ly) * w + b.x;
            let rMin = b.w, rMax = -1;
            for (let lx = 0; lx < b.w; lx++) {
              const idx = ro + lx;
              if (b.compIds.has(labels[idx]) && ink[idx] > 0) {
                if (lx < rMin) rMin = lx;
                if (lx > rMax) rMax = lx;
              }
            }
            if (rMax >= rMin) spans.push(rMax - rMin + 1);
          }
          if (spans.length >= 6) {
            spans.sort((a, c) => a - c);
            const medSpan = spans[spans.length >> 1];
            const p75Span = spans[Math.floor(spans.length * 0.75)];
            const isLongOrTiltedOrEdge =
              b.h > Math.max(prelimH * 3.2, h * 0.18) ||
              b.w > p75Span * 2.2 ||
              b.x < w * 0.14 ||
              b.x + b.w > w * 0.86;
            if (isLongOrTiltedOrEdge && p75Span <= Math.max(18, prelimH * 0.52) && medSpan <= Math.max(14, prelimH * 0.40)) {
              continue;
            }
          }
        }
        if (b.w > prelimH * 2.8 && b.h < h * 0.25) {
          const cSpans = [];
          const cFills = [];
          // Tope estricto <=6px para renglón fino (nunca borra palabras tenues en lápiz como CANBERRA/MONTEVIDEO en 07!)
          const thinColLim = Math.min(6, Math.max(4, Math.round(prelimH * 0.14)));
          let thinCols = 0;
          const xStep = Math.max(1, Math.floor(b.w / 44));
          for (let lx = 0; lx < b.w; lx += xStep) {
            let cMin = b.h, cMax = -1, cCnt = 0;
            for (let ly = 0; ly < b.h; ly++) {
              const idx = (b.y + ly) * w + (b.x + lx);
              if (b.compIds.has(labels[idx]) && ink[idx] > 0) {
                cCnt++;
                if (ly < cMin) cMin = ly;
                if (ly > cMax) cMax = ly;
              }
            }
            if (cMax >= cMin) {
              const sp = cMax - cMin + 1;
              cSpans.push(sp);
              cFills.push(cCnt / sp);
              if (sp <= thinColLim) thinCols++;
            }
          }
          if (cSpans.length >= 8) {
            // Verificar si hay múltiples fustes verticales (ej. fila de F/T/H unidas por sus barras superiores en hoja 22!)
            let tallCols = 0;
            const tallThr = Math.max(14, prelimH * 0.62);
            for (let ci = 0; ci < cSpans.length; ci++) {
              if (cSpans[ci] >= tallThr) tallCols++;
            }
            const hasManyVerticalStems = b.h >= prelimH * 0.68 && tallCols >= 4 && (tallCols / cSpans.length) >= 0.14;
            // Renglón inclinado residual: >=75% de columnas tienen espesor vertical <= 6px
            if (!hasManyVerticalStems && b.h < prelimH * 1.40 && thinCols / cSpans.length >= 0.75) {
              continue;
            }
            cSpans.sort((a, c) => a - c);
            cFills.sort((a, c) => a - c);
            const medCS = cSpans[cSpans.length >> 1];
            const p75CS = cSpans[Math.floor(cSpans.length * 0.75)];
            const medCF = cFills[cFills.length >> 1];
            const isThinHBar =
              !hasManyVerticalStems &&
              b.w > Math.max(prelimH * 5.5, w * 0.25) &&
              p75CS <= Math.max(12, prelimH * 0.30) &&
              medCS <= Math.max(9, prelimH * 0.24);
            // Cinta sólida horizontal/inclinada sin huecos internos (ej. bordes/reflejos de folio plástico en amigos)
            const isSolidRibbon =
              b.w > Math.max(prelimH * 4.0, w * 0.22) &&
              medCF >= 0.62 &&
              medCS <= Math.max(24, prelimH * 0.50) &&
              (b.y < h * 0.14 || b.y + b.h > h * 0.84 || b.w > w * 0.45);
            if (isThinHBar || isSolidRibbon) {
              continue;
            }
          }
        }
        noLines.push(b);
      }

      if (noLines.length === 0) {
        return { boxes: [], medianH: 0, ink, labels, w, h };
      }

      const unbridged = this.splitTallMultiLineBoxes(noLines, ink, labels, w, h, prelimH, nextLabelRef);
      const merged = this.mergeDetachedStrokes(unbridged, prelimH);
      const dominantH = this.estimateDominantHeight(merged, w, h);

      // Estimar razón de aspecto típica (w/h) de letras aisladas en ESTA hoja para splitLongChainDP (crítico en 01/04/05!)
      const isoAspects = [];
      for (const b of merged) {
        if (b.h >= dominantH * 0.62 && b.h <= dominantH * 1.45) {
          const asp = b.w / Math.max(1, b.h);
          if (asp >= 0.26 && asp <= 1.15) isoAspects.push(asp);
        }
      }
      let pageCharAspect = 0.68;
      if (isoAspects.length >= 12) {
        pageCharAspect = Math.max(0.52, Math.min(0.78, medianOf(isoAspects)));
      }
      const chainTrigger = Math.max(1.92, pageCharAspect * 3.15);

      const minPrimaryH = Math.max(10, dominantH * 0.34);
      const maxPrimaryH = dominantH * 2.55;
      const minSecondaryH = Math.max(12, dominantH * 0.16);
      const maxSecondaryH = Math.min(h * 0.34, dominantH * 6.0);

      const plausible = [];
      for (const b of merged) {
        if (b.h < Math.min(minPrimaryH, minSecondaryH) || b.h > maxSecondaryH) continue;
        if (b.area < (b.h >= minPrimaryH ? 14 : 20)) continue;
        const aspect = b.w / b.h;
        const maxAsp = b.h <= dominantH * 2.9 ? 28.0 : 8.0;
        if (aspect < 0.07 || aspect > maxAsp) continue;
        const refH = Math.max(dominantH * 0.78, Math.min(dominantH * 1.35, b.h));
        if (b.w > refH * chainTrigger && b.h <= dominantH * 2.9) {
          const parts = this.splitLongChainDP(ink, labels, w, b, refH, pageCharAspect);
          // Si una caja era alta/inclinada (>1.85*dominantH) y al rebanarla casi todas las piezas resultan chaparras (<0.55*dominantH),
          // era un borde/reflejo inclinado (ej. borde inferior del folio en amigos) y NO un renglón real de texto!
          if (b.h > dominantH * 1.85 && parts.length >= 3) {
            const shortCnt = parts.filter((p) => p.h < dominantH * 0.56).length;
            if (shortCnt / parts.length >= 0.60) continue;
          }
          for (const p of parts) plausible.push(p);
        } else {
          plausible.push(b);
        }
      }

      const boxes = [];
      for (let i = 0; i < plausible.length; i++) {
        const b = plausible[i];
        if (b.h >= minPrimaryH && b.h <= maxPrimaryH) {
          boxes.push(b);
          continue;
        }
        let peers = 0;
        for (let j = 0; j < plausible.length; j++) {
          if (i === j) continue;
          const o = plausible[j];
          const hRat = Math.max(b.h, o.h) / Math.max(1, Math.min(b.h, o.h));
          if (hRat > 1.85) continue;
          const oy = Math.min(b.y + b.h, o.y + o.h) - Math.max(b.y, o.y);
          if (oy / Math.max(1, Math.min(b.h, o.h)) < 0.30) continue;
          const hx = Math.max(0, Math.max(b.x, o.x) - Math.min(b.x + b.w, o.x + o.w));
          if (hx <= Math.max(b.h, o.h) * 3.8) {
            peers++;
            if (peers >= 2) break;
          }
        }
        if (peers >= 2) boxes.push(b);
      }

      return { boxes, medianH: dominantH, ink, labels, w, h };
    }

    /**
     * Genera cortes 2/3-way para letras pegadas:
     *  - En 2-way busca en TODO el interior [0.20*refH, bw - 0.20*refH] para partir pares asimétricos (M|I, L|I, I|N)
     *  - Exige un valle real (cost <= 0.25) en cajas medianas (<=1.40*refH) para evitar recortes inútiles y acelerar 2-3x
     */
    findSplitVariants(ink, labels, fullW, box, lineMedH) {
      if (box.usedLocalRgb) return [[box]];
      const refH = Math.max(lineMedH * 0.75, Math.min(lineMedH * 1.40, box.h));
      if (box.w <= refH * 1.04) return [[box]];

      const bw = box.w;
      const bh = box.h;
      const inkCol = new Float32Array(bw);
      const spanCol = new Float32Array(bw);

      for (let x = 0; x < bw; x++) {
        let sum = 0;
        let topY = bh, botY = -1;
        for (let y = 0; y < bh; y++) {
          const idx = (box.y + y) * fullW + (box.x + x);
          if ((!box.compIds || box.compIds.has(labels[idx])) && ink[idx] > 0) {
            sum += ink[idx] / 255.0;
            if (y < topY) topY = y;
            if (y > botY) botY = y;
          }
        }
        inkCol[x] = sum / bh;
        spanCol[x] = botY >= topY ? (botY - topY + 1) / bh : 0;
      }

      const rawCost = new Float32Array(bw);
      for (let x = 0; x < bw; x++) rawCost[x] = 0.65 * inkCol[x] + 0.35 * spanCol[x];
      const cost = new Float32Array(bw);
      for (let x = 0; x < bw; x++) {
        const l = x > 0 ? rawCost[x - 1] : rawCost[x];
        const r = x + 1 < bw ? rawCost[x + 1] : rawCost[x];
        cost[x] = (l + 2 * rawCost[x] + r) * 0.25;
      }

      const minSeg2 = Math.max(4, Math.floor(refH * 0.20));
      const minSegN = Math.max(5, Math.floor(refH * 0.26));
      const isMedium = box.w <= refH * 1.40;

      const buildPartition = (kParts) => {
        if (kParts <= 1) return [box];
        const cuts = [0];
        if (kParts === 2) {
          const lo = minSeg2;
          const hi = bw - minSeg2;
          if (lo >= hi) return null;
          const center = bw * 0.5;
          let bestX = lo;
          let bestV = Infinity;
          for (let x = lo; x <= hi; x++) {
            const v = cost[x] + Math.abs(x - center) * 0.0007;
            if (v < bestV) {
              bestV = v;
              bestX = x;
            }
          }
          const maxCost = isMedium ? 0.25 : bw > refH * 1.70 ? 0.55 : 0.36;
          if (cost[bestX] > maxCost) return null;
          cuts.push(bestX);
        } else {
          for (let k = 1; k < kParts; k++) {
            const center = Math.round((k * bw) / kParts);
            const margin = Math.max(4, Math.round((bw / kParts) * 0.42));
            const lo = Math.max(cuts[cuts.length - 1] + minSegN, center - margin);
            const hi = Math.min(bw - minSegN * (kParts - k), center + margin);
            if (lo >= hi) return null;
            let bestX = lo;
            let bestV = cost[lo];
            for (let x = lo + 1; x <= hi; x++) {
              const v = cost[x] + Math.abs(x - center) * 0.0015;
              if (v < bestV) {
                bestV = v;
                bestX = x;
              }
            }
            const maxCost = bw > refH * 1.75 ? 0.55 : 0.36;
            if (cost[bestX] > maxCost) return null;
            cuts.push(bestX);
          }
        }
        cuts.push(bw);
        const subs = [];
        for (let i = 0; i < cuts.length - 1; i++) {
          const sx = cuts[i];
          const sw = cuts[i + 1] - sx;
          if (sw < 4) return null;
          subs.push({ x: box.x + sx, y: box.y, w: sw, h: bh, compIds: box.compIds });
        }
        return subs.length === kParts ? subs : null;
      };

      const variants = [];
      const seenSig = new Set();
      const pushVar = (subs) => {
        if (!subs || subs.length === 0) return;
        const sig = subs.map((s) => `${s.x}:${s.w}`).join("|");
        if (seenSig.has(sig)) return;
        seenSig.add(sig);
        variants.push(subs);
      };

      if (isMedium) {
        const p2 = buildPartition(2);
        if (p2) pushVar(p2);
        pushVar([box]);
        return variants;
      }

      const expectedW = Math.max(9, refH * 0.74);
      const nEst = Math.max(2, Math.min(4, Math.round(bw / expectedW)));
      const pMain = buildPartition(nEst);
      if (pMain) pushVar(pMain);
      if (nEst !== 2) {
        const p2 = buildPartition(2);
        if (p2) pushVar(p2);
      } else if (bw > refH * 1.65) {
        const p3 = buildPartition(3);
        if (p3) pushVar(p3);
      }
      if (box.w <= refH * 1.85 || variants.length === 0) {
        pushVar([box]);
      }
      return variants.slice(0, 3);
    }

    normalizeComponentTo64(ink, labels, fullW, subBox, targetSize = null, paddingPct = 14) {
      targetSize = targetSize || this.glyphSize || 64;
      const rx = Math.max(0, Math.floor(subBox.x));
      const ry = Math.max(0, Math.floor(subBox.y));
      const rw = Math.max(1, Math.floor(subBox.w));
      const rh = Math.max(1, Math.floor(subBox.h));
      const ids = subBox.compIds;

      let minX = rw, minY = rh, maxX = -1, maxY = -1;
      for (let y = 0; y < rh; y++) {
        const rowOff = (ry + y) * fullW + rx;
        for (let x = 0; x < rw; x++) {
          const idx = rowOff + x;
          if ((!ids || ids.has(labels[idx])) && ink[idx] > 16) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < minX || maxY < minY) return null;

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const cropCv = document.createElement("canvas");
      cropCv.width = bw;
      cropCv.height = bh;
      const cctx = cropCv.getContext("2d");
      const id = cctx.createImageData(bw, bh);
      for (let y = 0; y < bh; y++) {
        const srcOff = (ry + minY + y) * fullW + (rx + minX);
        for (let x = 0; x < bw; x++) {
          const idx = srcOff + x;
          const v = (!ids || ids.has(labels[idx])) ? ink[idx] : 0;
          const p = (y * bw + x) * 4;
          id.data[p] = v;
          id.data[p + 1] = v;
          id.data[p + 2] = v;
          id.data[p + 3] = 255;
        }
      }
      cctx.putImageData(id, 0, 0);

      const padPx = Math.round(targetSize * (paddingPct / 100));
      const inner = Math.max(8, targetSize - padPx * 2);
      const scale = Math.min(inner / bw, inner / bh);
      const dw = Math.max(1, Math.round(bw * scale));
      const dh = Math.max(1, Math.round(bh * scale));
      const ox = Math.floor((targetSize - dw) / 2);
      const oy = Math.floor((targetSize - dh) / 2);

      const off = document.createElement("canvas");
      off.width = targetSize;
      off.height = targetSize;
      const octx = off.getContext("2d", { willReadFrequently: true });
      octx.fillStyle = "#000000";
      octx.fillRect(0, 0, targetSize, targetSize);
      octx.imageSmoothingEnabled = true;
      octx.imageSmoothingQuality = "high";
      octx.drawImage(cropCv, 0, 0, bw, bh, ox, oy, dw, dh);

      const outData = octx.getImageData(0, 0, targetSize, targetSize).data;
      const arr = new Float32Array(targetSize * targetSize);
      const nz = [];
      let maxV = 0;
      for (let i = 0; i < arr.length; i++) {
        const v = outData[i * 4];
        arr[i] = v;
        if (v > maxV) maxV = v;
        if (v > 12) nz.push(v);
      }
      if (maxV <= 0) return null;
      let normDen = maxV;
      if (nz.length >= 16) {
        nz.sort((a, b) => a - b);
        const p98 = nz[Math.min(nz.length - 1, Math.floor(nz.length * 0.98))];
        if (p98 > maxV * 0.45) normDen = p98;
      }
      const inv = 1.0 / normDen;
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i] * inv;
        arr[i] = v > 1.0 ? 1.0 : v;
      }
      return arr;
    }

    groupIntoLinesAndWords(boxes, medianH, det = null) {
      if (!boxes || boxes.length === 0) return [];
      const sortedByX = [...boxes].sort((a, b) => (a.x + a.w * 0.5) - (b.x + b.w * 0.5));
      const rawLines = [];

      for (const b of sortedByX) {
        const cy = b.y + b.h * 0.5;
        let best = null;
        let bestScore = Infinity;

        for (const line of rawLines) {
          const tailCount = Math.min(4, line.items.length);
          const tailStart = line.items.length - tailCount;
          const last = line.items[line.items.length - 1];
          const hRat = Math.max(b.h, line.medH) / Math.max(1, Math.min(b.h, line.medH));
          const sameGiantReg = b.regionId >= 900 && last.regionId === b.regionId;
          if (hRat > (sameGiantReg ? 3.4 : 2.35)) continue;

          let predCy = last.y + last.h * 0.5;
          if (tailCount >= 2) {
            const firstTail = line.items[tailStart];
            const dxTail = (last.x + last.w * 0.5) - (firstTail.x + firstTail.w * 0.5);
            if (dxTail > line.medH * 0.8) {
              const dyTail = (last.y + last.h * 0.5) - (firstTail.y + firstTail.h * 0.5);
              const slope = Math.max(-0.16, Math.min(0.16, dyTail / dxTail));
              const stepX = Math.min(line.medH * 5.0, Math.max(0, (b.x + b.w * 0.5) - (last.x + last.w * 0.5)));
              predCy += slope * stepX;
            }
          }

          const localRefH = Math.max(line.medH, b.h);
          const dy = Math.abs(cy - predCy);
          const dyLast = Math.abs(cy - (last.y + last.h * 0.5));
          const overlapY = Math.min(b.y + b.h, last.y + last.h) - Math.max(b.y, last.y);
          const minH = Math.max(1, Math.min(b.h, last.h));
          const overlapRatio = overlapY / minH;
          const dx = b.x - (last.x + last.w);
          const yTol = Math.max(10, localRefH * 0.54);

          if (dx > -localRefH * 0.50 && (Math.min(dy, dyLast) <= yTol || overlapRatio >= 0.28)) {
            const penalty = Math.min(dy, dyLast) + Math.max(0, dx) * 0.09;
            if (penalty < bestScore) {
              bestScore = penalty;
              best = line;
            }
          }
        }

        if (best) {
          best.items.push(b);
          best.hs.push(b.h);
          best.medH = medianOf(best.hs);
        } else {
          rawLines.push({ items: [b], hs: [b.h], medH: b.h });
        }
      }

      for (const rl of rawLines) rl.items.sort((a, b) => a.x - b.x);
      const lineAnchorY = (ln) => {
        const head = ln.items.slice(0, Math.min(4, ln.items.length));
        return head.reduce((s, it) => s + it.y + it.h * 0.5, 0) / head.length;
      };
      rawLines.sort((a, b) => lineAnchorY(a) - lineAnchorY(b));

      // Costura colineal de renglones partidos por inclinación residual o curvatura (ej. 01, 02, 16, 20)
      if (rawLines.length >= 2) {
        const lineEndSlope = (ln) => {
          const k = Math.min(4, ln.items.length);
          if (k < 2) return 0;
          const a = ln.items[ln.items.length - k];
          const b = ln.items[ln.items.length - 1];
          const dx = (b.x + b.w * 0.5) - (a.x + a.w * 0.5);
          if (dx <= ln.medH * 0.7) return 0;
          const dy = (b.y + b.h * 0.5) - (a.y + a.h * 0.5);
          return Math.max(-0.14, Math.min(0.14, dy / dx));
        };
        let mergedAny = true;
        let passes = 0;
        while (mergedAny && passes < 3) {
          mergedAny = false;
          passes++;
          for (let i = 0; i < rawLines.length; i++) {
            const A = rawLines[i];
            if (!A) continue;
            const aLast = A.items[A.items.length - 1];
            const aEndX = aLast.x + aLast.w;
            const aEndCx = aLast.x + aLast.w * 0.5;
            const aEndCy = aLast.y + aLast.h * 0.5;
            const slopeA = lineEndSlope(A);
            let bestJ = -1;
            let bestGap = Infinity;
            for (let j = 0; j < rawLines.length; j++) {
              if (i === j || !rawLines[j]) continue;
              const B = rawLines[j];
              const hRat = Math.max(A.medH, B.medH) / Math.max(1, Math.min(A.medH, B.medH));
              if (hRat > 1.65) continue;
              const bFirst = B.items[0];
              const gapX = bFirst.x - aEndX;
              const refH = Math.max(A.medH, B.medH);
              if (gapX < -refH * 0.15 || gapX > refH * 2.5) continue;
              const bStartCx = bFirst.x + bFirst.w * 0.5;
              const bStartCy = bFirst.y + bFirst.h * 0.5;
              const predCy = aEndCy + slopeA * (bStartCx - aEndCx);
              if (Math.abs(bStartCy - predCy) <= refH * 0.48 && gapX < bestGap) {
                bestGap = gapX;
                bestJ = j;
              }
            }
            if (bestJ >= 0) {
              const B = rawLines[bestJ];
              A.items.push(...B.items);
              A.items.sort((u, v) => u.x - v.x);
              A.hs.push(...B.hs);
              A.medH = medianOf(A.hs);
              rawLines[bestJ] = null;
              mergedAny = true;
            }
          }
          const kept = rawLines.filter(Boolean);
          rawLines.length = 0;
          rawLines.push(...kept);
        }
        rawLines.sort((a, b) => lineAnchorY(a) - lineAnchorY(b));
      }

      const normSmallGaps = [];
      const normAllGaps = [];
      for (const rl of rawLines) {
        const lh = Math.max(12, rl.medH);
        for (let i = 1; i < rl.items.length; i++) {
          const prev = rl.items[i - 1];
          const g = rl.items[i].x - (prev.x + prev.w);
          const ng = g / lh;
          if (ng >= -0.05 && ng <= 1.6) normAllGaps.push(Math.max(0, ng));
          if (ng > 0 && ng <= 0.42) normSmallGaps.push(ng);
        }
      }

      let pageWordRatio = 0.42;
      if (normAllGaps.length >= 10) {
        let c0 = 0.12;
        let c1 = 0.65;
        for (let it = 0; it < 8; it++) {
          let s0 = 0, n0 = 0, s1 = 0, n1 = 0;
          for (const v of normAllGaps) {
            if (Math.abs(v - c0) <= Math.abs(v - c1)) { s0 += v; n0++; }
            else { s1 += v; n1++; }
          }
          if (n0 > 0) c0 = s0 / n0;
          if (n1 > 0) c1 = s1 / n1;
        }
        if (c1 >= 0.44 && c1 - c0 >= 0.24) {
          pageWordRatio = c0 * 0.52 + c1 * 0.48;
        } else if (normSmallGaps.length >= 4) {
          pageWordRatio = Math.max(0.36, medianOf(normSmallGaps) * 2.25);
        }
      } else if (normSmallGaps.length >= 3) {
        pageWordRatio = Math.max(0.38, medianOf(normSmallGaps) * 2.30);
      }
      pageWordRatio = Math.max(0.36, Math.min(0.66, pageWordRatio));

      const lines = [];
      for (const rl of rawLines) {
        const lh = Math.max(12, rl.medH);
        // Escala consciente del ancho típico de letra: en tipografías altas y condensadas (ej. DEL EPISODIO) evita fusionar palabras!
        const lineMedW = medianOf(rl.items.map((it) => it.w)) || lh * 0.68;
        const effScale = Math.min(lh, Math.max(lh * 0.54, lineMedW * 1.45));
        const lineSmall = [];
        for (let i = 1; i < rl.items.length; i++) {
          const ng = (rl.items[i].x - (rl.items[i - 1].x + rl.items[i - 1].w)) / effScale;
          if (ng > 0 && ng <= 0.42) lineSmall.push(ng);
        }
        let ratio = pageWordRatio;
        if (lineSmall.length >= 4) {
          const loc = Math.max(0.35, Math.min(0.68, medianOf(lineSmall) * 2.25));
          ratio = 0.55 * pageWordRatio + 0.45 * loc;
        }
        const wordGap = effScale * ratio;

        const words = [[rl.items[0]]];
        for (let i = 1; i < rl.items.length; i++) {
          const prev = rl.items[i - 1];
          const cur = rl.items[i];
          const g = cur.x - (prev.x + prev.w);
          let isSpace = g >= wordGap;
          if (det || prev.fromSplitter) {
            const aff = this.sampleDetectorAffinity(det, prev, cur);
            if (aff >= 0.44 && g < effScale * 0.85) isSpace = false;
            else if (aff >= 0 && aff <= 0.14 && g >= effScale * 0.28) isSpace = true;
          }
          if (isSpace) words.push([cur]);
          else words[words.length - 1].push(cur);
        }
        lines.push({ lineMedH: lh, words });
      }
      return lines;
    }

    getBigramLogProb(prev, next, langMode, wordLen = 4) {
      const def = this.bigrams?.defaultPenalty ?? -9.5;
      const prevDig = prev !== "^" && isDigitChar(prev);
      const nextDig = next !== "$" && isDigitChar(next);

      if (prev === "^" && nextDig) return -2.5;
      if (prevDig && next === "$") return -2.2;
      if (prevDig && nextDig) return -2.3;
      // Fuerte penalización por mezclar dígitos y letras dentro de palabras (>=3 letras): evita EJERLIT0 / 60BERN / PER9
      if (prevDig && !nextDig) return wordLen <= 2 ? -3.8 : -7.8;
      if (!prevDig && prev !== "^" && nextDig) return wordLen <= 3 ? -5.8 : -8.5;

      const a = prev === "^" ? "^" : prev.toLowerCase();
      const b = next === "$" ? "$" : next.toLowerCase();
      const lpEs = this.bigrams?.es?.[a]?.[b];
      const lpEn = this.bigrams?.en?.[a]?.[b];
      if (langMode === "es") return lpEs !== undefined ? lpEs : def;
      if (langMode === "en") return lpEn !== undefined ? lpEn : def;
      if (lpEs !== undefined && lpEn !== undefined) return Math.max(lpEs, lpEn);
      if (lpEs !== undefined) return lpEs;
      if (lpEn !== undefined) return lpEn;
      return def;
    }

    lookupWord(wordUpper, langMode, langPrior = null) {
      const norm = normalizeWord(wordUpper);
      const sources = [];
      let freq = 0;
      let isCore = false;

      if (this.userSiglas.has(wordUpper)) {
        sources.push("SIGLA");
        freq = Math.max(freq, 1.45);
        isCore = true;
      }

      const isTripleJunk = norm.length === 3 && norm[0] === norm[1] && norm[1] === norm[2];

      if (!isTripleJunk && (langMode === "es" || langMode === "both")) {
        const esDirect = this.esDict.has(norm);
        const esEnclitic =
          !esDirect &&
          norm.length >= 6 &&
          norm.endsWith("se") &&
          this.esDict.has(norm.slice(0, -2)) &&
          /(ar|er|ir)$/.test(norm.slice(0, -2));
        if (esDirect || esEnclitic) {
          sources.push("ES");
          if (esDirect) {
            const f = this.freqBonus.es?.[norm];
            if (f !== undefined) {
              isCore = true;
              freq = Math.max(freq, f);
            } else {
              freq = Math.max(freq, norm.length <= 3 ? 0.0 : 0.10);
            }
          } else {
            const base = norm.slice(0, -2);
            const bf = Math.max(0.25, (this.freqBonus.es?.[base] || 0.25) * 0.85);
            isCore = this.freqBonus.es?.[base] !== undefined;
            freq = Math.max(freq, bf);
          }
        }
      }
      if (!isTripleJunk && (langMode === "en" || langMode === "both") && this.enDict.has(norm)) {
        sources.push("EN");
        const f = this.freqBonus.en?.[norm];
        if (f !== undefined) {
          isCore = true;
          freq = Math.max(freq, f);
        } else {
          freq = Math.max(freq, norm.length <= 3 ? 0.0 : 0.06);
        }
      }

      let langAdj = 0;
      if (langPrior && langMode === "both" && sources.length > 0) {
        const hasEs = sources.includes("ES");
        const hasEn = sources.includes("EN");
        if (hasEs && !hasEn) langAdj = langPrior.es || 0;
        else if (hasEn && !hasEs) langAdj = langPrior.en || 0;
      }

      return { sources, freqBonus: freq, isCore, langAdj };
    }

    /**
     * Barrera de anclaje visual: evita que el diccionario/bigrama pise una letra visualmente inequívoca
     * (p.ej. N con 94% nunca puede ser pisada por V con 3% para forzar "VICO").
     */
    _visualAnchorPenalty(top1Cand, cand, wordLen = 4) {
      if (!top1Cand || !cand || cand.char === top1Cand.char) return 0;
      const p0 = top1Cand.prob ?? 0;
      const s0 = top1Cand.sim ?? 0;
      const p = cand.prob ?? 0;
      if (p0 >= 0.90 && s0 >= 0.68 && p < 0.06) return -8.5;
      if (p0 >= 0.88 && s0 >= 0.70 && p < 0.04) return -6.5;
      if (wordLen <= 2 && p0 >= 0.60 && s0 >= 0.60 && p < 0.025) return -4.5;
      return 0;
    }

    /**
     * Ejecuta Beam Search sobre una lista ya seleccionada de candidatas por posición.
     */
    _runSingleBeam(candLists, opts) {
      const beamWidth = opts.beamWidth ?? 90;
      const bigramWeight = opts.bigramWeight ?? 0.35;
      const freqWeight = opts.freqWeight ?? 0.75;
      const langMode = opts.langMode ?? "es";
      const langPrior = opts.langPrior ?? null;
      const L = candLists.length;

      let beam = [{ word: "", visualScore: 0, transScore: 0, score: 0, path: [] }];
      for (let pos = 0; pos < L; pos++) {
        const cands = candLists[pos];
        const top0 = cands[0];
        const nextBeam = [];
        for (const node of beam) {
          const prev = pos === 0 ? "^" : node.word[node.word.length - 1];
          for (let ci = 0; ci < cands.length; ci++) {
            const cand = cands[ci];
            const anchorPen = this._visualAnchorPenalty(top0, cand, L);
            const tScore = this.getBigramLogProb(prev, cand.char, langMode, L);
            const vTotal = node.visualScore + cand.logProb + anchorPen;
            const tTotal = node.transScore + tScore;
            nextBeam.push({
              word: node.word + cand.char,
              visualScore: vTotal,
              transScore: tTotal,
              score: vTotal + bigramWeight * tTotal,
              path: [...node.path, ci],
            });
          }
        }
        nextBeam.sort((a, b) => b.score - a.score);
        beam = nextBeam.slice(0, beamWidth);
      }

      for (const node of beam) {
        const endT = this.getBigramLogProb(node.word[node.word.length - 1], "$", langMode, L);
        node.transScore += endT;
        const { sources, freqBonus, isCore, langAdj } = this.lookupWord(node.word, langMode, langPrior);
        node.sources = sources;
        node.isConfirmed = sources.length > 0;
        node.isCore = isCore;
        node.rawFreq = freqBonus;

        let dictBonus = 0;
        if (node.isConfirmed) {
          if (L === 1) dictBonus = 0.50;
          else if (L === 2) dictBonus = 1.65;
          else if (L === 3 && !isCore) dictBonus = 0.40;
          else dictBonus = isCore ? 2.05 : 1.45;
          node.freqBonus = Math.min(3.05, dictBonus + freqWeight * freqBonus) + langAdj;
        } else if (isAllDigits(node.word) && L >= 2) {
          node.freqBonus = 1.10;
        } else {
          node.freqBonus = 0;
        }
        node.score = node.visualScore + bigramWeight * node.transScore + node.freqBonus;
      }

      beam.sort((a, b) => b.score - a.score);
      return beam;
    }

    /**
     * Beam Search con canales separados alfabético (A-Z/Ñ) vs numérico (0-9):
     *   - Acepta tanto `preds` ({ topK, alphaTopK, digitTopK }) como arrays legacy `letterTopKList`.
     *   - Evita que dígitos (0/6/5/8/4/9) roben slots a letras en palabras alfabéticas (EJERLIT0->EJERCITO, 60BERN->GOBERN)
     *     y al mismo tiempo reconoce números puros (1200, 305, 33) y etiquetas cortas (2A, H2O, CO2).
     */
    decodeWord(letterInputs, opts = {}) {
      const bigramWeight = opts.bigramWeight ?? 0.35;
      const langMode = opts.langMode ?? "es";
      const maxCols = opts.topK ?? 4;
      const alphaOnly = Boolean(opts.alphaOnly);

      if (!letterInputs || letterInputs.length === 0) {
        return { confirmed: [], raw: [], beamAll: [], tree: { columns: [], edges: [] } };
      }

      const L = letterInputs.length;
      const isRich = !Array.isArray(letterInputs[0]) && letterInputs[0]?.topK;

      // Extraer listas alfabética, numérica y global por posición
      const alphaLists = [];
      const digitLists = [];
      const mixedLists = [];
      let allCanBeDigit = true;
      let strongDigitCount = 0;
      let hasDominantDigit = false;

      for (let pos = 0; pos < L; pos++) {
        const rawTopK = isRich ? letterInputs[pos].topK : letterInputs[pos];
        const rawAlpha = isRich && letterInputs[pos].alphaTopK?.length
          ? letterInputs[pos].alphaTopK
          : rawTopK.filter((c) => !isDigitChar(c.char));
        const rawDigit = isRich && letterInputs[pos].digitTopK?.length
          ? letterInputs[pos].digitTopK
          : rawTopK.filter((c) => isDigitChar(c.char));

        const aUse = rawAlpha.length ? rawAlpha : rawTopK;
        const aTake = aUse.length > maxCols && (aUse[0]?.prob ?? 1) < 0.78 ? Math.min(5, aUse.length) : Math.min(maxCols, aUse.length);
        alphaLists.push(aUse.slice(0, Math.max(1, aTake)));

        const top0 = rawTopK[0];
        if (top0 && isDigitChar(top0.char)) {
          if (top0.prob >= 0.65 && top0.sim >= 0.50) strongDigitCount++;
          if (top0.prob >= 0.80 && top0.sim >= 0.65) hasDominantDigit = true;
        }

        const dTake = rawDigit.slice(0, 2);
        if (dTake.length === 0 || dTake[0].sim < 0.36) allCanBeDigit = false;
        // Para el canal numérico, si 1 dígito quedó ruidoso permitir igual sus 2 dígitos más cercanos
        digitLists.push(dTake.length ? dTake : rawTopK.slice(0, 2));

        mixedLists.push(rawTopK.slice(0, Math.min(maxCols, rawTopK.length)));
      }

      // 1. Camino alfabético puro (nunca contaminado por 0/6/5/8/4/9)
      const alphaBeam = this._runSingleBeam(alphaLists, opts);
      let winningLists = alphaLists;
      let mergedBeam = alphaBeam;

      if (!alphaOnly) {
        const alphaUnconfirmed = !alphaBeam[0]?.isConfirmed;
        const majorityDigits = strongDigitCount >= Math.max(2, Math.ceil(L * 0.50));

        // 2. Camino numérico puro (ej. "1200", "6061", "9873", tarjetas SUBE aunque 1 dígito sea ruidoso!)
        let numBeam = [];
        if (allCanBeDigit || majorityDigits) {
          numBeam = this._runSingleBeam(digitLists, { ...opts, beamWidth: Math.min(36, opts.beamWidth ?? 85) });
        }

        // 3. Camino alfanumérico / visual libre: corre siempre si L<=4, hay un dígito >=80% o alpha no está en diccionario!
        let shortMixBeam = [];
        if (L <= 4 || hasDominantDigit || (alphaUnconfirmed && strongDigitCount >= 1)) {
          shortMixBeam = this._runSingleBeam(mixedLists, { ...opts, beamWidth: Math.min(56, opts.beamWidth ?? 85) });
        }

        const bestAlpha = alphaBeam[0]?.score ?? -1e9;
        const bestNum = numBeam[0]?.score ?? -1e9;
        const bestMix = shortMixBeam[0]?.score ?? -1e9;

        // Si alpha NO existe en diccionario, no se permite pisar dígitos >=80% con letras 0% (ej. SUBE 8->O, 9->S!)
        const numMargin = alphaUnconfirmed ? -0.10 : 0.15;
        const mixMargin = alphaUnconfirmed ? -0.10 : (L <= 4 ? 0.20 : 0.35);

        if (L === 1 && bestMix > bestAlpha) {
          winningLists = mixedLists;
          mergedBeam = shortMixBeam;
        } else if (numBeam.length > 0 && bestNum > bestAlpha + numMargin && bestNum >= bestMix) {
          winningLists = digitLists;
          mergedBeam = numBeam;
        } else if (shortMixBeam.length > 0 && bestMix > bestAlpha + mixMargin) {
          winningLists = mixedLists;
          mergedBeam = shortMixBeam;
        } else {
          // Combinar candidatos únicos (manteniendo la topología del ganador alfabético)
          const seen = new Set(alphaBeam.map((n) => n.word));
          const extra = [];
          for (const n of [...numBeam.slice(0, 3), ...shortMixBeam.slice(0, 4)]) {
            if (!seen.has(n.word)) {
              seen.add(n.word);
              extra.push(n);
            }
          }
          if (extra.length) {
            mergedBeam = [...alphaBeam, ...extra].sort((a, b) => b.score - a.score);
          }
        }
      }

      const confirmed = [];
      const raw = [];
      for (const node of mergedBeam) {
        if (node.isConfirmed) confirmed.push(node);
        else raw.push(node);
      }
      const winner = mergedBeam[0] || null;

      // Armar árbol SVG 100% consistente con `winningLists` y `winningPath`
      let columns = [];
      const edges = [];
      let winningPath = [];
      if (!opts.skipTree) {
        columns = winningLists.map((cands, pos) => ({
          pos,
          nodes: cands.map((c, idx) => ({
            idx,
            char: c.char,
            prob: c.prob,
            sim: c.sim,
            logProb: c.logProb,
          })),
        }));
        if (winner) {
          winningPath = [];
          for (let pos = 0; pos < columns.length; pos++) {
            const ch = winner.word[pos];
            let found = columns[pos].nodes.findIndex((nd) => nd.char === ch);
            if (found < 0 && ch) {
              // Asegurar que la letra ganadora siempre exista como nodo visible en el árbol SVG
              const srcList = isRich ? letterInputs[pos].topK : letterInputs[pos];
              const match = srcList?.find((c) => c.char === ch);
              found = columns[pos].nodes.length;
              columns[pos].nodes.push({
                idx: found,
                char: ch,
                prob: match?.prob ?? 0.01,
                sim: match?.sim ?? 0.3,
                logProb: match?.logProb ?? -4.6,
              });
            }
            winningPath.push(found >= 0 ? found : 0);
          }
        }
        for (let pos = 1; pos < columns.length; pos++) {
          const prevCol = columns[pos - 1];
          const currCol = columns[pos];
          for (const a of prevCol.nodes) {
            for (const b of currCol.nodes) {
              const bg = this.getBigramLogProb(a.char, b.char, langMode, L);
              edges.push({
                fromPos: pos - 1,
                fromIdx: a.idx,
                fromChar: a.char,
                toPos: pos,
                toIdx: b.idx,
                toChar: b.char,
                bigramLogP: bg,
                weight: bigramWeight * bg,
              });
            }
          }
        }
      }

      return {
        confirmed: confirmed.slice(0, 15),
        raw: raw.slice(0, 10),
        beamAll: mergedBeam.slice(0, 16),
        winner,
        tree: {
          columns,
          edges,
          winningPath,
          winningWord: winner ? winner.word : "",
        },
      };
    }

    /**
     * Evalúa una orientación candidata (degCw y degCw+180° en UN solo lote ONNX!):
     *  - Ignora palabras de 1-2 letras en `dictPower` (12 hits de "O/E/A/ES" de costado jamás ganan a texto real!)
     *  - Usa Beam alfabético puro + piso visual piloto 0.44 + nitidez softmax + bonus de fuerza Radon.
     */
    async scorePilotPair(srcCanvas, degCw, radonNorm, opts) {
      const { thresholdC, removeLines, polarity, bigramWeight, langMode, fillCss } = opts;
      const pilotBase = resizeCanvasToMax(srcCanvas, 980);
      const rotCv = rotateCanvasCw(pilotBase, degCw, 1050, fillCss);
      const rw = rotCv.width;
      const rh = rotCv.height;
      const rgba = rotCv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, rw, rh).data;
      const gr = this.rgbaToGray(rgba, rw * rh, polarity);
      const mask = this.extractInkMask(gr, rw, rh, thresholdC, polarity, removeLines, rgba, false, true);
      let seg = this.segmentComponents(mask, rw, rh, true);
      let pilotDet = null;
      let usedDetPilot = false;
      if ((opts.forceDetectorPilot || seg.boxes.length < 5) && this.detectorSession) {
        pilotDet = await this.runDetector(rotCv, 512);
        const detB = this.extractDetectorBoxes(pilotDet, rw, rh);
        if (detB.length >= 2) {
          seg = {
            ...seg,
            boxes: detB,
            medianH: medianOf(detB.map((b) => b.h)) || 28,
          };
          usedDetPilot = true;
        }
      }

      const d0 = ((degCw % 360) + 360) % 360;
      const d180 = (d0 + 180) % 360;
      if (!seg.boxes.length) {
        return [
          { degCw: d0, score: -9, validFrac: 0, dictPower: 0, wordCount: 0, totalBoxes: 0 },
          { degCw: d180, score: -9, validFrac: 0, dictPower: 0, wordCount: 0, totalBoxes: 0 },
        ];
      }

      const grouped = this.groupIntoLinesAndWords(seg.boxes, seg.medianH, pilotDet);
      const longWords = [];
      const shortWords = [];
      for (const ln of grouped) {
        for (const wb of ln.words) {
          const exp = [];
          for (const b of wb) {
            const vars = this.findSplitVariants(seg.ink, seg.labels, rw, b, ln.lineMedH);
            const chosenOpt = vars[0] || [b];
            for (const sb of chosenOpt) exp.push(sb);
          }
          if (exp.length >= 5 && exp.length <= 24) longWords.push(exp);
          else if (exp.length >= 3 && exp.length <= 4) shortWords.push(exp);
        }
      }
      // Priorizar palabras largas (5..24 letras, imposibles de leer al revés) sobre cortas de 3-4 letras (fija hoja 18 a 270°!)
      const allWords = longWords.length >= 4 ? [...longWords, ...shortWords] : [...longWords, ...shortWords];

      const sampleBoxes = [];
      const wordSlices = [];
      if (allWords.length > 0) {
        const pool = longWords.length >= 5 ? longWords : allWords;
        const takeW = Math.min(pool.length, 14);
        const stride = pool.length > takeW ? pool.length / takeW : 1;
        const picked = new Set();
        for (let k = 0; k < takeW; k++) {
          const wi = Math.min(pool.length - 1, Math.floor(k * stride));
          if (picked.has(wi)) continue;
          picked.add(wi);
          const wb = pool[wi];
          const st = sampleBoxes.length;
          for (const b of wb) {
            if (sampleBoxes.length >= 76) break;
            sampleBoxes.push(b);
          }
          if (sampleBoxes.length - st >= 3) wordSlices.push([st, sampleBoxes.length]);
          if (sampleBoxes.length >= 76) break;
        }
      }

      const usedWords = sampleBoxes.length >= 6;
      let chosenBoxes;
      if (usedWords) {
        chosenBoxes = sampleBoxes;
      } else {
        const takeB = Math.min(seg.boxes.length, 36);
        const stepB = seg.boxes.length / Math.max(1, takeB);
        chosenBoxes = [];
        for (let k = 0; k < takeB; k++) {
          chosenBoxes.push(seg.boxes[Math.min(seg.boxes.length - 1, Math.floor(k * stepB))]);
        }
      }

      const arrs0 = [];
      const boxToArr = new Int32Array(chosenBoxes.length).fill(-1);
      for (let i = 0; i < chosenBoxes.length; i++) {
        let a = null;
        if (usedDetPilot || chosenBoxes[i].fromDetector) {
          const ex = this.extractLocalBoxGlyph(rgba, rw, rh, chosenBoxes[i], opts.forceDetectorPilot ? null : seg.ink, this.glyphSize, 14);
          a = ex ? ex.arr : null;
        } else {
          a = this.normalizeComponentTo64(seg.ink, seg.labels, rw, chosenBoxes[i], this.glyphSize, 14);
        }
        if (a) {
          boxToArr[i] = arrs0.length;
          arrs0.push(a);
        }
      }
      if (arrs0.length === 0) {
        return [
          { degCw: d0, score: -9, validFrac: 0, dictPower: 0, wordCount: 0, totalBoxes: 0 },
          { degCw: d180, score: -9, validFrac: 0, dictPower: 0, wordCount: 0, totalBoxes: 0 },
        ];
      }

      const arrs180 = arrs0.map(flipGlyph180);
      const allPreds = await this.classifyBatch([...arrs0, ...arrs180], 5, 64);
      const preds0 = allPreds.slice(0, arrs0.length);
      const preds180 = allPreds.slice(arrs0.length);

      const radonBonus = 0.22 * radonNorm;

      const evalDirection = (preds, reverseOrder, normDeg) => {
        let simSum = 0;
        let sharpSum = 0;
        let validCnt = 0;
        const pilotSimFloor = Math.max(this.minCharSim + 0.08, 0.48);
        for (const p of preds) {
          if (p.isNoise || p.bestCharSim < pilotSimFloor) {
            simSum -= 0.35;
          } else {
            validCnt++;
            const marginPenalty = Math.max(0, p.noiseSim - 0.15) * 0.45;
            simSum += p.bestCharSim - marginPenalty;
            sharpSum += p.topK[0]?.prob ?? 0;
          }
        }
        const validFrac = validCnt / preds.length;
        const avgSharp = validCnt > 0 ? sharpSum / validCnt : 0;
        const visScore = simSum / preds.length + validFrac * 0.30 + avgSharp * 0.22;

        // Solo palabras REALES frecuentes (isCore con rawFreq alto): mata hits falsos tipo HIN/SAO/OCO/LUZ/POL!
        let dictPower = 0;
        let dictDen = 0;
        let longDictPower = 0;
        let bgSum = 0;
        let bgCnt = 0;

        if (usedWords) {
          for (const [sa, sb] of wordSlices) {
            const sub = [];
            const subItems = [];
            for (let idx = sa; idx < sb; idx++) {
              const ai = boxToArr[idx];
              if (ai >= 0 && !preds[ai].isNoise) {
                sub.push(preds[ai]);
                subItems.push({ box: chosenBoxes[idx], pred: preds[ai] });
              }
            }
            if (sub.length < 3) continue;
            if (reverseOrder) {
              sub.reverse();
              subItems.reverse();
            }
            const scoreWordWin = (win, wLen) => {
              const wt = Math.min(81, wLen * wLen);
              dictDen += wt;
              if (!win) return;
              bgSum += (win.transScore || -2 * wLen) / (wLen + 1);
              bgCnt++;
              const rf = win.rawFreq ?? 0;
              const isStrongPilotWord =
                win.isConfirmed &&
                ((wLen === 3 && win.isCore && rf >= 1.25) ||
                  (wLen === 4 && win.isCore && rf >= 0.65) ||
                  (wLen >= 5 && (win.isCore || wLen >= 6)));
              if (isStrongPilotWord) {
                // Fuerte peso a palabras reales >=5 letras (cero falsos positivos boca abajo -> fija 18 a 270° y amigos a 90°!)
                const mult = wLen >= 6 ? 2.40 : wLen === 5 ? 1.90 : wLen === 4 ? 0.70 : 0.12;
                dictPower += wt * mult;
                if (wLen >= 5) longDictPower += wt * mult;
                else if (wLen === 4) longDictPower += wt * 0.45;
              }
            };

            const pilotBeam = allWords.length <= 8 ? 48 : 32;
            const pilotTopK = allWords.length <= 8 ? 5 : 4;
            if (sub.length <= 14) {
              const dec = this.decodeWord(sub, {
                beamWidth: pilotBeam,
                bigramWeight,
                langMode,
                topK: pilotTopK,
                alphaOnly: true,
                skipTree: true,
              });
              if (dec.winner && dec.winner.isConfirmed) {
                scoreWordWin(dec.winner, sub.length);
                continue;
              }
            }
            // Si una palabra piloto está pegada (8..24 letras), intentar partición rápida con Trie virtual!
            if (sub.length >= 8) {
              const parts = this.trySplitGluedWord(subItems, seg.medianH || 28, {
                beamWidth: 28,
                bigramWeight,
                langMode,
                topK: 4,
                alphaOnly: true,
                skipTree: true,
              });
              if (parts && parts.length >= 2) {
                for (const pt of parts) {
                  if (pt.items.length >= 3) scoreWordWin(pt.dec.winner, pt.items.length);
                }
                continue;
              }
            }
            if (sub.length <= 16) {
              const dec = this.decodeWord(sub, {
                beamWidth: 28,
                bigramWeight,
                langMode,
                topK: 4,
                alphaOnly: true,
                skipTree: true,
              });
              scoreWordWin(dec.winner, sub.length);
            }
          }
        }

        const dictRate = dictDen > 0 ? Math.min(1.40, dictPower / Math.max(dictDen, 60)) : 0;
        const bgAvg = bgCnt > 0 ? bgSum / bgCnt : -4.5;
        const total = visScore + dictRate * 1.25 + Math.max(-5, Math.min(0, bgAvg + 3.5)) * 0.08 + radonBonus;
        return { degCw: normDeg, score: total, validFrac, dictPower, longDictPower, wordCount: allWords.length, totalBoxes: seg.boxes.length, fromDetPilot: usedDetPilot };
      };

      const r0 = evalDirection(preds0, false, d0);
      const r180 = evalDirection(preds180, true, d180);

      // Escalar el desempate 0° por validFrac para que un 0° con basura (ej. hoja 16 vf=0.16) no le robe ventaja a 270°!
      if (d0 <= 15 || d0 >= 345) {
        const vfScale = Math.min(1.0, r0.validFrac / 0.45);
        if (r180.longDictPower === 0) r0.score += 0.24 * vfScale;
        else if (r180.longDictPower <= r0.longDictPower + 18) r0.score += 0.14 * vfScale;
        else r0.score += 0.03 * vfScale;
      } else if (d180 <= 15 || d180 >= 345) {
        const vfScale = Math.min(1.0, r180.validFrac / 0.45);
        if (r0.longDictPower === 0) r180.score += 0.24 * vfScale;
        else if (r0.longDictPower <= r180.longDictPower + 18) r180.score += 0.14 * vfScale;
        else r180.score += 0.03 * vfScale;
      }

      return [r0, r180];
    }

    buildWordObject(id, lineIndex, validItems, dec, hypSummary = null, winnerIdx = 0) {
      const topCand = dec.winner || dec.confirmed[0] || dec.raw[0];
      if (!topCand) return null;
      const glyphs = validItems.map((it, k) => ({
        pos: k,
        char: topCand.word[k] || it.pred.topK[0]?.char || "?",
        box: { x: it.box.x, y: it.box.y, w: it.box.w, h: it.box.h },
        topK: it.pred.topK,
        bestCharSim: it.pred.bestCharSim,
        noiseSim: it.pred.noiseSim,
        tileUrl: float64ToDataUrl(it.arr),
      }));
      const hyps =
        hypSummary && hypSummary.length
          ? hypSummary.map((h, i) => ({ ...h, winner: i === winnerIdx }))
          : [
              {
                label: `Estándar (${validItems.length} letras)`,
                word: topCand.word,
                isConfirmed: Boolean(topCand.isConfirmed),
                score: Number(topCand.score.toFixed(2)),
                normScore: Number((topCand.score / Math.max(1, validItems.length)).toFixed(2)),
                winner: true,
              },
            ];
      return {
        id,
        lineIndex,
        text: topCand.word,
        confirmed: dec.confirmed,
        raw: dec.raw,
        beamAll: dec.beamAll,
        tree: dec.tree,
        hypotheses: hyps,
        isConfirmed: Boolean(topCand.isConfirmed),
        isCore: Boolean(topCand.isCore),
        sources: topCand.sources || [],
        score: topCand.score,
        glyphs,
        boxes: glyphs.map((g) => g.box),
        _items: validItems,
      };
    }

    /**
     * Segmentador DP sobre Lattice Top-K guiado por Trie virtual (650k ES / 46k EN) hasta 44 letras:
     *   - Separa oraciones completas pegadas sin espacios (ej. NOFUNCIONABAERAELSISTEMA -> NO FUNCIONABA ERA EL SISTEMA,
     *     YESCLAVOSPEROESONOPASABA -> Y ESCLAVOS PERO ESO NO PASABA, VNIMPERIOUNIVERSAL -> UN IMPERIO UNIVERSAL).
     *   - Conserva números (1200) y nombres/errores ortográficos mediante aristas raw de respaldo.
     *   - Re-decodifica cada palabra resultante con `decodeWord` para emitir árboles SVG completos en `app.js`.
     */
    trySplitGluedWord(items, lineMedH, decOpts) {
      const L = items.length;
      if (L < 4 || L > 44) return null;
      const predsAll = items.map((it) => it.pred);
      const langMode = decOpts.langMode ?? "es";
      const langPrior = decOpts.langPrior ?? null;
      const bigramWeight = decOpts.bigramWeight ?? 0.35;

      // Guardia anti-sobrepartición: si L<=18 y la palabra entera ya es válida y frecuente (ej. SOLUCIONAR, AMIGOS), no partir!
      let wholeScore = 0;
      if (L <= 18) {
        const wholeDec = this.decodeWord(predsAll, { ...decOpts, beamWidth: 40, skipTree: true });
        const wholeWin = wholeDec.winner;
        if (!wholeWin) return null;
        if (wholeWin.isConfirmed) {
          if (wholeWin.isCore || L <= 7) return null;
          let maxIntGap = 0;
          for (let i = 1; i < L; i++) {
            const g = items[i].box.x - (items[i - 1].box.x + items[i - 1].box.w);
            if (g > maxIntGap) maxIntGap = g;
          }
          if (maxIntGap < lineMedH * 0.22) return null;
        }
        wholeScore = wholeWin.score;
      } else {
        // Línea base visual + bigrama para cadenas >18 letras (nunca es una sola palabra válida)
        let prevCh = "^";
        for (let i = 0; i < L; i++) {
          const a0 = predsAll[i].alphaTopK?.[0] || predsAll[i].topK?.[0];
          const ch = a0?.char || "A";
          wholeScore += (a0?.logProb ?? -2.5) + bigramWeight * this.getBigramLogProb(prevCh, ch, langMode, L);
          prevCh = ch;
        }
        wholeScore += bigramWeight * this.getBigramLogProb(prevCh, "$", langMode, L);
      }

      const gaps = new Float32Array(L);
      for (let i = 1; i < L; i++) {
        gaps[i] = (items[i].box.x - (items[i - 1].box.x + items[i - 1].box.w)) / Math.max(12, lineMedH);
      }

      // Preparar candidatas alfabéticas Top-5 (con barrera de anclaje visual) y prefijos visuales Top-1
      const alphaCands = new Array(L);
      const prefTop1Vis = new Float64Array(L + 1);
      const prefDigVis = new Float64Array(L + 1);
      const canBeDig = new Uint8Array(L);
      for (let i = 0; i < L; i++) {
        const src = predsAll[i].alphaTopK?.length ? predsAll[i].alphaTopK : predsAll[i].topK;
        const take = Math.min(5, src.length);
        const top0 = src[0];
        const list = [];
        for (let k = 0; k < take; k++) {
          const anchorPen = this._visualAnchorPenalty(top0, src[k]);
          if (anchorPen <= -8.0) continue;
          const ch = src[k].char.toLowerCase();
          list.push({ ch, cc: ch.charCodeAt(0), logProb: src[k].logProb + anchorPen });
        }
        alphaCands[i] = list;
        prefTop1Vis[i + 1] = prefTop1Vis[i] + (src[0]?.logProb ?? -2.5);
        const d0 = predsAll[i].digitTopK?.[0];
        if (d0 && d0.sim >= 0.48) {
          canBeDig[i] = 1;
          prefDigVis[i + 1] = prefDigVis[i] + d0.logProb;
        } else {
          prefDigVis[i + 1] = prefDigVis[i] - 8.0;
        }
      }

      // Diccionarios activos en el Trie virtual
      const dictSpecs = [];
      if ((langMode === "es" || langMode === "both") && this.esSorted?.length) {
        dictSpecs.push({ arr: this.esSorted, lang: "es" });
      }
      if ((langMode === "en" || langMode === "both") && this.enSorted?.length) {
        dictSpecs.push({ arr: this.enSorted, lang: "en" });
      }
      if (dictSpecs.length === 0) return null;

      const oneCharOkEs = new Set(["a", "y", "o", "e"]);
      const oneCharOkEn = new Set(["a", "i"]);

      // Paso A: Caminata beam por Trie virtual desde cada posición `start` (encuentra todas las palabras válidas en el lattice Top-5)
      const trieEdges = Array.from({ length: L }, () => new Map());
      const MAX_WLEN = 18;
      const TRIE_BEAM = 22;

      for (let start = 0; start < L; start++) {
        const maxLen = Math.min(MAX_WLEN, L - start);
        const edgeMap = trieEdges[start];
        for (const { arr, lang } of dictSpecs) {
          const freqTbl = this.freqBonus?.[lang] || {};
          const lAdj = langPrior && langMode === "both" ? (langPrior[lang] || 0) : 0;
          let beam = [{ lo: 0, hi: arr.length, vis: 0 }];

          for (let d = 0; d < maxLen; d++) {
            const cands = alphaCands[start + d];
            const nextBeam = [];
            for (let bi = 0; bi < beam.length; bi++) {
              const st = beam[bi];
              for (let ci = 0; ci < cands.length; ci++) {
                const c = cands[ci];
                const rng = this._trieStep(arr, st.lo, st.hi, d, c.cc);
                if (!rng) continue;
                const vis2 = st.vis + c.logProb;
                const lo2 = rng[0];
                const hi2 = rng[1];
                const isWord = arr[lo2].length === d + 1;

                if (isWord) {
                  const w = arr[lo2];
                  const wLen = d + 1;
                  const f = freqTbl[w];
                  const isCore = f !== undefined;
                  let bonus = -999;
                  let strong = false;

                  if (wLen === 1) {
                    const ok1 = lang === "es" ? oneCharOkEs.has(w) : oneCharOkEn.has(w);
                    if (ok1) {
                      bonus = 0.25;
                      strong = true;
                    }
                  } else if (wLen === 2) {
                    if (isCore && f >= 0.75) {
                      bonus = 1.55 + 0.50 * f;
                      strong = true;
                    } else if (isCore && gaps[start] >= 0.14) {
                      bonus = 0.90 + 0.35 * f;
                      strong = true;
                    }
                  } else if (wLen === 3) {
                    if (isCore && f >= 0.55) {
                      bonus = 1.90 + 0.72 * f;
                      strong = true;
                    } else if (isCore || gaps[start] >= 0.14) {
                      bonus = 0.55 + 0.30 * (f || 0);
                      strong = isCore;
                    }
                  } else {
                    // Palabras reales >= 4 letras (incluye conjugaciones de los 650k ES: gobernaban, deportaban, etc.)
                    bonus = (isCore ? 2.25 : 1.75) + 0.85 * (f || 0.12);
                    strong = true;
                  }

                  if (bonus > -50) {
                    // Estimar término de bigrama para comparabilidad directa con `wholeScore`
                    let bgSum = this.getBigramLogProb("^", w[0].toUpperCase(), langMode, wLen);
                    for (let k = 1; k < wLen; k++) {
                      bgSum += this.getBigramLogProb(w[k - 1].toUpperCase(), w[k].toUpperCase(), langMode, wLen);
                    }
                    bgSum += this.getBigramLogProb(w[wLen - 1].toUpperCase(), "$", langMode, wLen);
                    const score = vis2 + bigramWeight * bgSum + bonus + lAdj;
                    const endPos = start + wLen;
                    const prevBest = edgeMap.get(endPos);
                    if (!prevBest || score > prevBest.score) {
                      edgeMap.set(endPos, { word: w, score, strong, isCore, wLen });
                    }
                  }
                }

                // Seguir descendiendo si existen palabras más largas en este subrango
                if (hi2 - lo2 > (isWord ? 1 : 0)) {
                  nextBeam.push({ lo: lo2, hi: hi2, vis: vis2 });
                }
              }
            }
            if (nextBeam.length === 0) break;
            if (nextBeam.length > TRIE_BEAM) {
              nextBeam.sort((a, b) => b.vis - a.vis);
              nextBeam.length = TRIE_BEAM;
            }
            beam = nextBeam;
          }
        }
      }

      // Paso B: Programación dinámica sobre [0..L] combinando aristas del Trie + números + respaldo raw
      const maxParts = Math.min(12, Math.max(4, Math.ceil(L / 2)));
      const dp = new Array(L + 1).fill(null);
      dp[0] = { sc: 0, cuts: [], parts: 0, confChars: 0, strongWords: 0, lastRaw: false };

      for (let end = 1; end <= L; end++) {
        let best = null;
        const sMin = Math.max(0, end - MAX_WLEN);
        for (let start = sMin; start < end; start++) {
          const prev = dp[start];
          if (!prev || prev.parts >= maxParts) continue;
          if (start === 0 && end === L) continue;
          const subLen = end - start;
          const gapBonus = start > 0 ? Math.min(1.05, Math.max(-0.35, (gaps[start] - 0.08) * 3.0)) : 0;
          const splitPen = start > 0 ? 1.12 - gapBonus : 0;

          // 1. Arista léxica del Trie
          const te = trieEdges[start].get(end);
          if (te) {
            const candSc = prev.sc + te.score - splitPen;
            if (!best || candSc > best.sc) {
              best = {
                sc: candSc,
                cuts: [...prev.cuts, [start, end]],
                parts: prev.parts + 1,
                confChars: prev.confChars + (te.strong ? subLen : 0),
                strongWords: prev.strongWords + (te.strong && subLen >= 2 ? 1 : 0),
                lastRaw: false,
              };
            }
          }

          // 2. Arista numérica pura (ej. "1200" pegado a "DEL1200")
          if (subLen >= 2 && subLen <= 5) {
            let allDig = true;
            for (let k = start; k < end; k++) {
              if (!canBeDig[k]) { allDig = false; break; }
            }
            if (allDig) {
              const digVis = prefDigVis[end] - prefDigVis[start];
              const digBg = bigramWeight * (-2.5 - 2.3 * (subLen - 1) - 2.2);
              const candSc = prev.sc + digVis + digBg + 1.15 - splitPen;
              if (!best || candSc > best.sc) {
                best = {
                  sc: candSc,
                  cuts: [...prev.cuts, [start, end]],
                  parts: prev.parts + 1,
                  confChars: prev.confChars + subLen,
                  strongWords: prev.strongWords + 1,
                  lastRaw: false,
                };
              }
            }
          }

          // 3. Arista raw de respaldo (evita que una letra inicial como "D" en DFALSO o un nombre propio/error bloquee la oración!)
          if (!prev.lastRaw && subLen <= 10) {
            const okRaw1 = subLen === 1 && (start === 0 || end === L || gaps[start] >= 0.14);
            const okRawMulti = subLen >= 2 && (start === 0 || end === L || gaps[start] >= 0.10 || L >= 12);
            if (okRaw1 || okRawMulti) {
              const rawVis = prefTop1Vis[end] - prefTop1Vis[start];
              const rawBg = bigramWeight * (-3.1 * (subLen + 1));
              const rawPen = subLen === 1 ? 2.15 : 1.75;
              const candSc = prev.sc + rawVis + rawBg - rawPen - splitPen;
              if (!best || candSc > best.sc) {
                best = {
                  sc: candSc,
                  cuts: [...prev.cuts, [start, end]],
                  parts: prev.parts + 1,
                  confChars: prev.confChars,
                  strongWords: prev.strongWords,
                  lastRaw: true,
                };
              }
            }
          }
        }
        dp[end] = best;
      }

      const fin = dp[L];
      if (!fin || fin.parts < 2) return null;
      const minConfChars = L <= 6 ? 4 : Math.max(4, Math.ceil(L * 0.46));
      if (fin.strongWords < 1 || fin.confChars < minConfChars) return null;
      const minGain = L <= 14 ? 0.55 : 0.25;
      if (fin.sc <= wholeScore + minGain) return null;

      return fin.cuts.map(([a, b]) => ({
        items: items.slice(a, b),
        dec: this.decodeWord(predsAll.slice(a, b), decOpts),
      }));
    }

    /**
     * Decodificador Viterbi de RENGLÓN COMPLETO guiado por Trie virtual (650k ES / 46k EN) + priors geométricos suaves:
     *   - Elimina la fragilidad de la pre-segmentación rígida por espacio: une palabras partidas por escritura irregular
     *     (M+AN+DA+MI+EN+TOS -> MANDAMIENTOS, D+MINIST+R+ADORE+S -> ADMINISTRADORES, ACON+SEJADO -> ACONSEJADO)
     *     Y al mismo tiempo separa oraciones pegadas (NOFUNCIONABAERAELSISTEMA -> NO FUNCIONABA ERA EL SISTEMA).
     *   - Admite hasta 1 comodín suave fuera de Top-6 en palabras largas (>=6 letras, penalizado -3.70) para rescatar
     *     palabras con 1 glifo ruidoso (CARACTERISTICAS, NUTRICION, RELACION, VERDADERO, ESCLAVIZABAN).
     *   - Preserva números (1200, 33), etiquetas (A, B, C, D) y hojas de letras aisladas (hoja 22) gracias a la barrera
     *     geométrica en huecos amplios (>1.32*refH) y aristas raw sin restricciones en espacios reales.
     */
    decodeLineViterbi(lineItems, lineMedH, decOpts, det = null) {
      const N = lineItems.length;
      if (N === 0) return [];
      const refH = Math.max(12, lineMedH);

      // Si un renglón es muy largo (>58 glifos), partirlo primero en sus huecos físicos más grandes (>0.90*refH)
      if (N > 58) {
        let bestSplit = -1;
        let bestGap = -Infinity;
        const lo = Math.floor(N * 0.30);
        const hi = Math.ceil(N * 0.70);
        for (let k = lo; k <= hi; k++) {
          const g = (lineItems[k].box.x - (lineItems[k - 1].box.x + lineItems[k - 1].box.w)) / refH;
          if (g > bestGap) {
            bestGap = g;
            bestSplit = k;
          }
        }
        if (bestSplit > 0) {
          return [
            ...this.decodeLineViterbi(lineItems.slice(0, bestSplit), lineMedH, decOpts, det),
            ...this.decodeLineViterbi(lineItems.slice(bestSplit), lineMedH, decOpts, det),
          ];
        }
      }

      const langMode = decOpts.langMode ?? "es";
      const langPrior = decOpts.langPrior ?? null;
      const bigramWeight = decOpts.bigramWeight ?? 0.35;

      const dictSpecs = [];
      if ((langMode === "es" || langMode === "both") && this.esSorted?.length) {
        dictSpecs.push({ arr: this.esSorted, lang: "es" });
      }
      if ((langMode === "en" || langMode === "both") && this.enSorted?.length) {
        dictSpecs.push({ arr: this.enSorted, lang: "en" });
      }

      // Huecos normalizados y costos suaves de unión/espacio (guiados también por affinity de Etapa 3 / Modelo 1!)
      const gaps = new Float32Array(N);
      const affs = new Float32Array(N).fill(-1);
      const prefJoinCost = new Float64Array(N + 1);
      const barrierIdx = new Uint8Array(N);
      const MAX_JOIN_GAP = 1.32;

      for (let i = 1; i < N; i++) {
        const g = (lineItems[i].box.x - (lineItems[i - 1].box.x + lineItems[i - 1].box.w)) / refH;
        gaps[i] = g;
        let jc = 0;
        if (g > MAX_JOIN_GAP) {
          barrierIdx[i] = 1;
          jc = 1e6;
        } else if (g > 0.90) {
          jc = 0.70 + (g - 0.90) * 3.8;
        } else if (g > 0.42) {
          jc = (g - 0.42) * 1.45;
        }
        if (!barrierIdx[i]) {
          const aff = this.sampleDetectorAffinity(det, lineItems[i - 1].box, lineItems[i].box);
          affs[i] = aff;
          if (aff >= 0.48 && g < 0.95) jc *= 0.45;
          else if (aff >= 0 && aff <= 0.14 && g >= 0.30) jc += 0.55;
        }
        prefJoinCost[i + 1] = prefJoinCost[i] + jc;
      }

      // Preparar candidatas Top-6 alfabéticas (con barrera de anclaje visual) + numéricas por posición
      const alphaCands = new Array(N);
      const top1Vis = new Float64Array(N);
      const top1Probs = new Float32Array(N);
      const prefTop1Vis = new Float64Array(N + 1);
      const prefDigVis = new Float64Array(N + 1);
      const canBeDig = new Uint8Array(N);
      const bestCharSims = new Float32Array(N);

      for (let i = 0; i < N; i++) {
        const pred = lineItems[i].pred;
        bestCharSims[i] = pred.bestCharSim ?? 0.5;
        const src = pred.alphaTopK?.length ? pred.alphaTopK : pred.topK;
        const take = Math.min(6, src.length);
        const top0 = src[0];
        top1Probs[i] = pred.topK?.[0]?.prob ?? top0?.prob ?? 0;
        const list = [];
        for (let k = 0; k < take; k++) {
          const anchorPen = this._visualAnchorPenalty(top0, src[k]);
          if (anchorPen <= -8.0) continue;
          const ch = src[k].char.toLowerCase();
          list.push({ ch, cc: ch.charCodeAt(0), logProb: src[k].logProb + anchorPen });
        }
        alphaCands[i] = list;
        const lp0 = pred.topK?.[0]?.logProb ?? src[0]?.logProb ?? -2.5;
        top1Vis[i] = lp0;
        prefTop1Vis[i + 1] = prefTop1Vis[i] + lp0;
        const d0 = pred.digitTopK?.[0];
        if (d0 && d0.sim >= 0.48) {
          canBeDig[i] = 1;
          prefDigVis[i + 1] = prefDigVis[i] + d0.logProb;
        } else {
          prefDigVis[i + 1] = prefDigVis[i] - 8.0;
        }
      }

      const oneCharOkEs = new Set(["a", "y", "o", "e"]);
      const oneCharOkEn = new Set(["a", "i"]);
      const realStopsEs = new Set(["a","y","o","e","el","la","de","en","un","no","se","su","lo","al","es","si","ni","me","te","le","ya","ha","va","tu","mi","ti"]);
      const realStopsEn = new Set(["a","i","of","to","in","is","it","on","at","by","or","as","an","be","we","he","no","so","up","if","do","my","go","us"]);
      const MAX_WLEN = 19;
      const TRIE_BEAM = 24;
      const WILD_PEN = -3.70;

      // Paso A: Caminata por Trie virtual sobre cada inicio `start` (con hasta 1 comodín suave en palabras >=6 letras)
      const trieEdges = Array.from({ length: N }, () => new Map());

      for (let start = 0; start < N; start++) {
        // Nunca cruzar una barrera geométrica gigante (>1.32*refH) dentro de una misma palabra
        let maxEnd = Math.min(N, start + MAX_WLEN);
        for (let k = start + 1; k < maxEnd; k++) {
          if (barrierIdx[k]) {
            maxEnd = k;
            break;
          }
        }
        const maxLen = maxEnd - start;
        const edgeMap = trieEdges[start];

        for (const { arr, lang } of dictSpecs) {
          const freqTbl = this.freqBonus?.[lang] || {};
          const lAdj = langPrior && langMode === "both" ? (langPrior[lang] || 0) : 0;
          let beam = [{ lo: 0, hi: arr.length, vis: 0, wild: 0 }];

          for (let d = 0; d < maxLen; d++) {
            const cands = alphaCands[start + d];
            const candSet = new Set(cands.map((c) => c.cc));
            const nextBeam = [];

            const considerMatch = (lo2, hi2, vis2, wild2) => {
              const isWord = arr[lo2].length === d + 1;
              if (isWord) {
                const w = arr[lo2];
                const wLen = d + 1;
                // Comodín suave SOLO autorizado en palabras largas (>=6 letras) para evitar alucinaciones cortas!
                if (wild2 === 0 || wLen >= 6) {
                  const f = freqTbl[w];
                  const isCore = f !== undefined;
                  // Recompensa proporcional a longitud (perChar * wLen) para que 1 palabra larga (LEYENDAS/LEYES/ENTERAS/POLITEISMO)
                  // SIEMPRE venza a partirla en 2-3 palabras cortas (LEY+EN+DAS, LEY+ES, ENTER+ASI) que pagan múltiples fronteras!
                  let bonus = -999;
                  if (wLen === 1) {
                    if (lang === "es" ? oneCharOkEs.has(w) : oneCharOkEn.has(w)) bonus = 0.25;
                  } else if (wLen === 2) {
                    if (isCore && f >= 0.72) bonus = 2 * 0.48 + 0.34 * f;
                    else if (isCore && (start === 0 || gaps[start] >= 0.28)) bonus = 2 * 0.32 + 0.22 * f;
                  } else if (wLen === 3) {
                    if (isCore && f >= 0.55) bonus = 3 * 0.54 + 0.34 * f;
                    else if (isCore && (start === 0 || gaps[start] >= 0.25)) bonus = 3 * 0.30 + 0.20 * f;
                  } else {
                    const perChar = isCore ? 0.67 : 0.52;
                    const lenExtra = wLen >= 5 ? Math.min(1.10, (wLen - 4) * 0.14) : 0;
                    bonus = wLen * perChar + 0.34 * (f || 0.10) + lenExtra;
                    if (!isCore && wLen <= 4) bonus = Math.min(bonus, 1.75);
                  }

                  if (bonus > -50) {
                    // Calcular hueco interno máximo dentro de la palabra candidata
                    let maxIntGap = 0;
                    for (let k = start + 1; k < start + wLen; k++) {
                      if (gaps[k] > maxIntGap) maxIntGap = gaps[k];
                    }
                    // Guardia de frecuencia vs espacio (evita que palabras arcaicas/raras como FUMAREN absorban FUMAR + EN!)
                    let rareGapPen = 0;
                    const rareGapLim = wLen <= 8 ? 0.28 : 0.40;
                    if ((!isCore || (f || 0) < 0.15) && maxIntGap >= rareGapLim) {
                      rareGapPen = (maxIntGap - (rareGapLim - 0.05)) * 8.5;
                    }
                    // Bonus de coherencia para palabras largas (>=7 letras) con huecos internos compactos (<0.48*refH):
                    // evita partir MANDAMIENTOS/FUNCIONARIOS/ESPECIALIZACION/ADMINISTRADORES en 2-3 trozos!
                    let longCoherence = 0;
                    if (wLen >= 7 && maxIntGap < 0.48) {
                      if (isCore) longCoherence = Math.min(1.65, 0.28 * (wLen - 5));
                      else if (wLen >= 8) longCoherence = Math.min(1.30, 0.22 * (wLen - 6));
                    }

                    let bgSum = this.getBigramLogProb("^", w[0].toUpperCase(), langMode, wLen);
                    for (let k = 1; k < wLen; k++) {
                      bgSum += this.getBigramLogProb(w[k - 1].toUpperCase(), w[k].toUpperCase(), langMode, wLen);
                    }
                    bgSum += this.getBigramLogProb(w[wLen - 1].toUpperCase(), "$", langMode, wLen);
                    const joinPen = prefJoinCost[start + wLen] - prefJoinCost[start + 1];
                    const endPos = start + wLen;
                    // Penalizar partir palabras largas en fragmentos de 1-2 letras no-stopword con huecos apretados
                    const stopPen =
                      wLen <= 2 &&
                      !(lang === "es" ? realStopsEs : realStopsEn).has(w) &&
                      ((start > 0 && gaps[start] < 0.34) || (endPos < N && gaps[endPos] < 0.34))
                        ? 0.95
                        : 0;
                    const score = vis2 + bigramWeight * bgSum + bonus + longCoherence + lAdj - joinPen - rareGapPen - stopPen;
                    const prevBest = edgeMap.get(endPos);
                    if (!prevBest || score > prevBest.score) {
                      edgeMap.set(endPos, { word: w.toUpperCase(), score, isCore, wild: wild2, wLen });
                    }
                  }
                }
              }
              if (hi2 - lo2 > (isWord ? 1 : 0)) {
                nextBeam.push({ lo: lo2, hi: hi2, vis: vis2, wild: wild2 });
              }
            };

            for (let bi = 0; bi < beam.length; bi++) {
              const st = beam[bi];
              for (let ci = 0; ci < cands.length; ci++) {
                const c = cands[ci];
                const rng = this._trieStep(arr, st.lo, st.hi, d, c.cc);
                if (rng) considerMatch(rng[0], rng[1], st.vis + c.logProb, st.wild);
              }
              // Expansión de 1 comodín suave fuera de Top-6 (NUNCA sobre una letra visualmente inequívoca >=88%!)
              const posStrongVisual = top1Probs[start + d] >= 0.88 && bestCharSims[start + d] >= 0.68;
              if (!posStrongVisual && st.wild === 0 && d >= 2 && maxLen >= 6 && st.hi - st.lo <= 160) {
                const children = this._trieChildren(arr, st.lo, st.hi, d);
                for (let ci = 0; ci < children.length; ci++) {
                  const [cc, lo2, hi2] = children[ci];
                  if (candSet.has(cc)) continue;
                  considerMatch(lo2, hi2, st.vis + WILD_PEN, 1);
                }
              }
            }

            if (nextBeam.length === 0) break;
            if (nextBeam.length > TRIE_BEAM) {
              nextBeam.sort((a, b) => b.vis - a.vis);
              // Mantener al menos los mejores estados exactos (wild=0) y hasta 8 con comodín
              const kept = [];
              let wCnt = 0;
              for (const s of nextBeam) {
                if (s.wild === 1) {
                  if (wCnt >= 8) continue;
                  wCnt++;
                }
                kept.push(s);
                if (kept.length >= TRIE_BEAM) break;
              }
              beam = kept;
            } else {
              beam = nextBeam;
            }
          }
        }
      }

      // Paso B: Viterbi DP sobre todo el renglón [0..N]
      const dp = new Array(N + 1).fill(null);
      dp[0] = { sc: 0, prev: -1, edge: null };

      for (let end = 1; end <= N; end++) {
        let best = null;
        const sMin = Math.max(0, end - MAX_WLEN);
        for (let start = sMin; start < end; start++) {
          const prev = dp[start];
          if (!prev) continue;
          const subLen = end - start;

          // Verificar barrera interna (no cruzar hueco >1.32*refH dentro de un mismo token)
          let hasBarrier = false;
          for (let k = start + 1; k < end; k++) {
            if (barrierIdx[k]) { hasBarrier = true; break; }
          }
          if (hasBarrier) continue;

          // Transición suave de espacio entre palabras (penaliza fuerte cortar en huecos apretados <0.26*refH y alta afinidad Etapa 3!)
          let splitPen = 0;
          if (start > 0) {
            const g = gaps[start];
            let gapBonus;
            if (g <= 0.12) gapBonus = -0.60;
            else if (g <= 0.26) gapBonus = -0.60 + ((g - 0.12) / 0.14) * 0.72;
            else if (g <= 0.65) gapBonus = 0.12 + ((g - 0.26) / 0.39) * 1.43;
            else gapBonus = Math.min(2.35, 1.55 + (g - 0.65) * 1.40);
            splitPen = 1.55 - gapBonus;
            const aff = affs[start];
            if (aff >= 0.55 && g < 0.30) splitPen += 0.85;
            else if (aff >= 0 && aff <= 0.12 && g >= 0.28) splitPen = Math.max(0.15, splitPen - 0.45);
          }

          // 1. Arista léxica del Trie virtual
          const te = trieEdges[start].get(end);
          if (te) {
            const candSc = prev.sc + te.score - splitPen;
            if (!best || candSc > best.sc) {
              best = { sc: candSc, prev: start, edge: { kind: "trie", word: te.word, wild: te.wild } };
            }
          }

          // 2. Arista numérica pura (ej. 1200, 33, 6, 7)
          if (subLen <= 5) {
            let allDig = true;
            for (let k = start; k < end; k++) {
              if (!canBeDig[k]) { allDig = false; break; }
            }
            if (allDig) {
              const d0 = lineItems[start].pred.digitTopK?.[0];
              if (subLen >= 2 || (d0 && d0.sim >= 0.58 && d0.prob >= 0.42)) {
                const digVis = prefDigVis[end] - prefDigVis[start];
                const digBg = bigramWeight * (-2.5 - 2.3 * Math.max(0, subLen - 1) - 2.2);
                const joinPen = prefJoinCost[end] - prefJoinCost[start + 1];
                const digBonus = subLen >= 2 ? 1.25 : 0.15;
                const candSc = prev.sc + digVis + digBg + digBonus - joinPen - splitPen;
                if (!best || candSc > best.sc) {
                  best = { sc: candSc, prev: start, edge: { kind: "num" } };
                }
              }
            }
          }

          // 3. Arista raw de respaldo (conserva nombres propios/OOV, etiquetas A/B/C/D y palabras largas compactas antes del rescate fuzzy)
          if (subLen <= 14) {
            let rawWideGap = false;
            let maxIntGapRaw = 0;
            for (let k = start + 1; k < end; k++) {
              if (gaps[k] > maxIntGapRaw) maxIntGapRaw = gaps[k];
              if (gaps[k] > 0.55) { rawWideGap = true; break; }
            }
            if (!rawWideGap) {
              const rawVis = prefTop1Vis[end] - prefTop1Vis[start];
              const rawBg = bigramWeight * (-2.95 * (subLen + 1));
              const joinPen = prefJoinCost[end] - prefJoinCost[start + 1];
              let rawPen;
              if (subLen === 1) {
                const isIsolated = (start === 0 || gaps[start] >= 0.45) && (end === N || gaps[end] >= 0.45);
                rawPen = isIsolated ? 0.65 : 1.75;
              } else {
                let simSumR = 0, minProbR = 1.0;
                for (let k = start; k < end; k++) {
                  simSumR += bestCharSims[k];
                  if (top1Probs[k] < minProbR) minProbR = top1Probs[k];
                }
                const meanSimR = simSumR / subLen;
                if (subLen >= 5 && maxIntGapRaw <= 0.26) {
                  rawPen = meanSimR >= 0.72 ? 0.55 : 0.80;
                } else {
                  rawPen = meanSimR >= 0.75 && minProbR >= 0.68 ? 0.60 : 1.45;
                }
              }
              const candSc = prev.sc + rawVis + rawBg - rawPen - joinPen - splitPen;
              if (!best || candSc > best.sc) {
                best = { sc: candSc, prev: start, edge: { kind: "raw" } };
              }
            }
          }
        }
        dp[end] = best;
      }

      if (!dp[N]) {
        return [{ items: lineItems, dec: this.decodeWord(lineItems.map((it) => it.pred), decOpts) }];
      }

      // Reconstruir partición óptima y emitir traza completa `decodeWord` (con árbol SVG intacto para app.js)
      const spans = [];
      let cur = N;
      while (cur > 0) {
        const node = dp[cur];
        spans.push([node.prev, cur, node.edge]);
        cur = node.prev;
      }
      spans.reverse();

      const out = [];
      for (const [a, b, edge] of spans) {
        const subItems = lineItems.slice(a, b);
        const subPreds = subItems.map((it) => it.pred);
        const dec = this.decodeWord(subPreds, decOpts);

        // Si Viterbi ganó con una palabra léxica del Trie (vía Top-6 o comodín suave >=6 letras) y el Beam estándar Top-4
        // no la eligió en top-1, promoverla como ganadora confirmada manteniendo `beamAll` y `tree` coherentes para app.js!
        if (edge?.kind === "trie" && edge.word && edge.word.length === subItems.length && dec.winner?.word !== edge.word) {
          const { sources, freqBonus, isCore } = this.lookupWord(edge.word, langMode, langPrior);
          if (sources.length > 0) {
            const wNode = {
              word: edge.word,
              visualScore: dec.winner ? dec.winner.visualScore - 1.5 : -6,
              transScore: dec.winner ? dec.winner.transScore : -6,
              freqBonus: 2.10 + 0.85 * freqBonus,
              rawFreq: freqBonus,
              sources,
              isConfirmed: true,
              isCore,
              score: (dec.winner?.score ?? -10) + 0.25,
              path: new Array(subItems.length).fill(0),
            };
            dec.winner = wNode;
            dec.confirmed = [wNode, ...dec.confirmed.filter((c) => c.word !== edge.word)].slice(0, 15);
            dec.beamAll = [wNode, ...dec.beamAll.filter((c) => c.word !== edge.word)].slice(0, 16);
            if (dec.tree && dec.tree.columns?.length === subItems.length) {
              dec.tree.winningWord = edge.word;
              dec.tree.winningPath = dec.tree.columns.map((col, pos) => {
                const idx = col.nodes.findIndex((nd) => nd.char === edge.word[pos]);
                return idx >= 0 ? idx : 0;
              });
            }
          }
        }
        out.push({ items: subItems, dec });
      }
      return out;
    }

    /**
     * Fase 3 — Fusión post-Viterbi de fragmentos partidos (ej. G BER ANTES -> GOBERNANTES,
     * TERRI TO R ES -> TERRITORIALES) + rescate fuzzy 1-edit (1 letra faltante o 1 débil sobrante)
     * exclusivamente sobre palabras core frecuentes (nunca toca palabras core confirmadas!).
     */
    _refineLineFuzzyAndMerge(linePlans, lh, decOpts, rejectedBoxes) {
      if (!linePlans || linePlans.length === 0) return linePlans;
      const langMode = decOpts?.langMode ?? "es";
      const langPrior = decOpts?.langPrior ?? null;
      const useEs = langMode === "es" || langMode === "both";
      const useEn = langMode === "en" || langMode === "both";
      const realStopsEs = new Set(["a","y","o","e","el","la","de","en","un","no","se","su","lo","al","es","si","ni","me","te","le","ya","ha","va","tu","mi","ti"]);
      const realStopsEn = new Set(["a","i","of","to","in","is","it","on","at","by","or","as","an","be","we","he","no","so","up","if","do","my","go","us"]);
      const realStops = new Set([...(useEs ? realStopsEs : []), ...(useEn ? realStopsEn : [])]);

      const lookupDel1 = (strLower) => {
        let best = null;
        let bestScore = -1;
        const check = (map, lang) => {
          if (!map) return;
          const bucket = map.get(strLower);
          if (!bucket) return;
          const adj = langPrior && langMode === "both" ? (langPrior[lang] || 0) * 0.12 : 0;
          for (const it of bucket) {
            const sc = it.f + adj;
            if (sc > bestScore) {
              bestScore = sc;
              best = { w: it.w, f: it.f, lang };
            }
          }
        };
        if (useEs) check(this.coreDel1Es, "es");
        if (useEn) check(this.coreDel1En, "en");
        return best;
      };

      const lookupCoreExact = (strLower) => {
        let best = null;
        if (useEs && this.esDict.has(strLower)) {
          const f = Math.max(Number(this.freqBonus?.es?.[strLower]) || 0, this.extraEsSet?.has(strLower) ? 0.65 : 0);
          if (f >= 0.40) best = { w: strLower, f, lang: "es" };
        }
        if (useEn && this.enDict.has(strLower)) {
          const f = Number(this.freqBonus?.en?.[strLower]) || 0;
          if (f >= 0.40 && (!best || f > best.f)) best = { w: strLower, f, lang: "en" };
        }
        return best;
      };

      const makeFuzzyDec = (origDec, wordUpper, lang, f, items) => {
        const wNode = {
          word: wordUpper,
          visualScore: origDec?.winner?.visualScore ?? -6,
          transScore: origDec?.winner?.transScore ?? -6,
          freqBonus: 2.1 + 0.85 * f,
          rawFreq: f,
          sources: [lang.toUpperCase()],
          isConfirmed: true,
          isCore: true,
          score: (origDec?.winner?.score ?? -8) + 0.5,
          path: new Array(items.length).fill(0),
        };
        const prevConf = origDec?.confirmed || [];
        const prevBeam = origDec?.beamAll || [];
        return {
          winner: wNode,
          confirmed: [wNode, ...prevConf.filter((c) => c.word !== wordUpper)].slice(0, 15),
          raw: origDec?.raw || [wNode],
          beamAll: [wNode, ...prevBeam.filter((c) => c.word !== wordUpper)].slice(0, 16),
          tree: origDec?.tree || null,
        };
      };

      const DIGIT_TO_LETTER = { "4": "a", "0": "o", "1": "i", "5": "s", "8": "b", "3": "e", "6": "g" };
      const normalizeCharForAlpha = (ch, allowDigMap) => {
        if (!ch) return "";
        const low = ch.toLowerCase();
        if (allowDigMap && DIGIT_TO_LETTER[low]) return DIGIT_TO_LETTER[low];
        return low;
      };
      const isPredomAlpha = (items) => {
        let letters = 0;
        for (const it of items) {
          const c = it.pred.topK?.[0]?.char || "";
          if (c && !isDigitChar(c)) letters++;
        }
        return letters >= 2 && letters < items.length;
      };
      const fastDecOpts = { ...decOpts, beamWidth: 28, skipTree: true };

      const findDel1Match = (items, minLen, minFreq5, minFreqLong, maxSubPos) => {
        const L = items.length;
        if (L < Math.max(3, minLen - 1)) return null;
        const allowDigMap = isPredomAlpha(items);
        const top1Chars = [];
        let simSum = 0;
        let allDig = true;
        const subCands = [];
        for (let idx = 0; idx < L; idx++) {
          const pred = items[idx].pred;
          const tk = pred.alphaTopK?.length ? pred.alphaTopK : pred.topK;
          const rawC0 = (allowDigMap ? pred.topK?.[0]?.char : tk?.[0]?.char) || tk?.[0]?.char || "";
          const c0 = normalizeCharForAlpha(rawC0, allowDigMap);
          if (!c0) return null;
          if (!isDigitChar(c0)) allDig = false;
          top1Chars.push(c0);
          simSum += pred.bestCharSim || 0;
          const p0 = pred.topK?.[0]?.prob ?? tk?.[0]?.prob ?? 0;
          if (p0 < 0.78 && tk && tk.length > 1) {
            subCands.push({ idx, p0, tk });
          }
        }
        if (allDig || simSum / L < 0.56) return null;

        let best = null;
        let bestSc = -999;
        const consider = (cand, subPen) => {
          if (!cand || cand.w.length < minLen) return;
          const minF = cand.w.length <= 5 ? minFreq5 : minFreqLong;
          if (cand.f < minF) return;
          const sc = cand.f - subPen;
          if (sc > bestSc) {
            bestSc = sc;
            best = cand;
          }
        };

        consider(lookupDel1(top1Chars.join("")), 0);
        subCands.sort((a, b) => a.p0 - b.p0);
        const limit = Math.min(maxSubPos, subCands.length);
        for (let si = 0; si < limit; si++) {
          const { idx, tk } = subCands[si];
          const origCh = top1Chars[idx];
          const limK = Math.min(4, tk.length);
          for (let k = 1; k < limK; k++) {
            const alt = tk[k];
            if ((alt.prob || 0) < 0.04 && (alt.sim || 0) < 0.45) continue;
            const ach = normalizeCharForAlpha(alt.char, allowDigMap);
            if (!ach || ach === origCh) continue;
            top1Chars[idx] = ach;
            consider(lookupDel1(top1Chars.join("")), 0.08 * k);
          }
          top1Chars[idx] = origCh;
        }
        return best;
      };

      const findDrop1Weak = (items, minFreq) => {
        const L = items.length;
        if (L < 5) return null;
        const allowDigMap = isPredomAlpha(items);
        const chars = items.map((it) => {
          const raw = (allowDigMap ? it.pred.topK?.[0]?.char : it.pred.alphaTopK?.[0]?.char) || it.pred.topK?.[0]?.char || "";
          return normalizeCharForAlpha(raw, allowDigMap);
        });
        if (chars.some((c) => !c)) return null;
        let best = null;
        for (let p = 0; p < L; p++) {
          const it = items[p];
          const prob = it.pred.topK?.[0]?.prob ?? 0;
          const sim = it.pred.bestCharSim || 0;
          if (!(prob < 0.80 || sim < 0.74 || it.box.w < lh * 0.38)) continue;
          const dropped = chars.slice(0, p).concat(chars.slice(p + 1)).join("");
          if (dropped.length < 4) continue;
          const hit = lookupCoreExact(dropped);
          if (hit && hit.f >= minFreq && (!best || hit.f > best.f)) {
            best = { p, hit };
          }
        }
        return best;
      };

      const levenshteinMax2 = (a, b) => {
        const m = a.length, n = b.length;
        if (Math.abs(m - n) > 2) return 99;
        let prev = new Int16Array(n + 1);
        let cur = new Int16Array(n + 1);
        for (let j = 0; j <= n; j++) prev[j] = j;
        for (let i = 1; i <= m; i++) {
          cur[0] = i;
          let rowMin = cur[0];
          const ca = a.charCodeAt(i - 1);
          for (let j = 1; j <= n; j++) {
            const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
            const d = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
            cur[j] = d;
            if (d < rowMin) rowMin = d;
          }
          if (rowMin > 2) return 99;
          const tmp = prev; prev = cur; cur = tmp;
        }
        return prev[n];
      };

      const findEdit2LongMatch = (items) => {
        const L = items.length;
        if (L < 7 || L > 18) return null;
        const allowDigMap = isPredomAlpha(items);
        let simSum = 0;
        let raw = "";
        for (let idx = 0; idx < L; idx++) {
          const pred = items[idx].pred;
          const chRaw = (allowDigMap ? pred.topK?.[0]?.char : pred.alphaTopK?.[0]?.char) || pred.topK?.[0]?.char || "";
          const ch = normalizeCharForAlpha(chRaw, allowDigMap);
          if (!ch) return null;
          raw += ch;
          simSum += pred.bestCharSim || 0;
        }
        if (simSum / L < 0.50) return null;
        const firstPred = items[0].pred;
        const firstSrc = firstPred.alphaTopK?.length ? firstPred.alphaTopK : firstPred.topK;
        const firstOk = new Set();
        for (let k = 0; k < Math.min(3, firstSrc?.length || 0); k++) {
          const fc = normalizeCharForAlpha(firstSrc[k].char, allowDigMap);
          if (fc) firstOk.add(fc);
        }
        if (raw[0]) firstOk.add(raw[0]);

        let best = null;
        let bestEd = 3;
        let bestSc = -1;
        const scanMap = (byLen, lang) => {
          if (!byLen) return;
          const adj = langPrior && langMode === "both" ? (langPrior[lang] || 0) * 0.12 : 0;
          for (let tl = Math.max(7, L - 2); tl <= L + 2; tl++) {
            const list = byLen.get(tl);
            if (!list) continue;
            for (let k = 0; k < list.length; k++) {
              const cand = list[k];
              if (cand.f < 0.48) break;
              const ed = levenshteinMax2(raw, cand.w);
              if (ed > 2 || ed === 0) continue;
              if (ed === 2) {
                if (cand.w.length < 8 || cand.f < 0.52 || ed / cand.w.length > 0.22) continue;
                if (!firstOk.has(cand.w[0])) continue;
              }
              const sc = cand.f + adj;
              if (ed < bestEd || (ed === bestEd && sc > bestSc)) {
                bestEd = ed;
                bestSc = sc;
                best = { w: cand.w, f: cand.f, lang, ed };
              }
            }
          }
        };
        if (useEs) scanMap(this.longCoreEs, "es");
        if (useEn) scanMap(this.longCoreEn, "en");
        return best;
      };

      const isPlanAllDigits = (items) =>
        items.every((it) => {
          const ch = it.pred.topK?.[0]?.char || "";
          return ch && isDigitChar(ch);
        });

      const gapBetweenPlans = (a, b) => {
        const lastA = a.validItems[a.validItems.length - 1]?.box;
        const firstB = b.validItems[0]?.box;
        if (!lastA || !firstB) return Infinity;
        return firstB.x - (lastA.x + lastA.w);
      };

      const findTrieFuzzyMatch = (items, maxEd, minSimAvg) => {
        const L = items.length;
        if (L < (maxEd === 1 ? 5 : 8) || L > 18) return null;
        const allowDigMap = isPredomAlpha(items);
        let simSum = 0;
        let raw = "";
        for (let idx = 0; idx < L; idx++) {
          const pred = items[idx].pred;
          const chRaw = (allowDigMap ? pred.topK?.[0]?.char : pred.alphaTopK?.[0]?.char) || pred.topK?.[0]?.char || "";
          const ch = normalizeCharForAlpha(chRaw, allowDigMap);
          if (!ch) return null;
          raw += ch;
          simSum += pred.bestCharSim || 0;
        }
        if (simSum / L < minSimAvg) return null;
        let firstOkSet = null;
        if (maxEd >= 2) {
          firstOkSet = new Set();
          const fp = items[0].pred;
          const fSrc = fp.alphaTopK?.length ? fp.alphaTopK : fp.topK;
          for (let k = 0; k < Math.min(3, fSrc?.length || 0); k++) {
            const fc = normalizeCharForAlpha(fSrc[k].char, allowDigMap);
            if (fc) firstOkSet.add(fc);
          }
          if (raw[0]) firstOkSet.add(raw[0]);
        }
        let best = null;
        const tryLang = (arr, lang) => {
          if (!arr?.length) return;
          const adj = langPrior && langMode === "both" ? (langPrior[lang] || 0) * 0.25 : 0;
          const hit = this._trieFuzzySearch(arr, raw, maxEd, {
            freqTbl: this.freqBonus?.[lang] || {},
            langAdj: adj,
            firstOkSet,
            minLen: maxEd === 1 ? Math.max(5, L - 1) : Math.max(8, L - 2),
            maxLen: L + maxEd,
            nodeBudget: 2400,
          });
          if (hit && (!best || hit.sc > best.sc)) best = { ...hit, lang };
        };
        if (useEs) tryLang(this.esSorted, "es");
        if (useEn) tryLang(this.enSorted, "en");
        return best;
      };

      // Pase A: Fusión de ventanas de k = 5, 4, 3, 2 tokens consecutivos
      const afterMerge = [];
      let i = 0;
      while (i < linePlans.length) {
        let merged = false;
        for (let k = Math.min(5, linePlans.length - i); k >= 2; k--) {
          const slice = linePlans.slice(i, i + k);
          let wideGap = false;
          let maxInternalGap = 0;
          for (let j = 0; j + 1 < k; j++) {
            const g = gapBetweenPlans(slice[j], slice[j + 1]);
            if (g > maxInternalGap) maxInternalGap = g;
            if (g > lh * 0.95) { wideGap = true; break; }
          }
          if (wideGap) continue;

          const allLongCore = slice.every((p) => {
            const w = p.dec.winner;
            return w && w.isConfirmed && w.isCore && w.word.length >= 3;
          });
          if (allLongCore && maxInternalGap >= lh * 0.45) continue;

          const hasDefect = slice.some((p) => {
            const w = p.dec.winner;
            return !w || !w.isConfirmed || !w.isCore || (w.word.length <= 2 && !realStops.has(w.word.toLowerCase()));
          });
          if (!hasDefect) continue;

          const mergedItems = [];
          for (const p of slice) for (const it of p.validItems) mergedItems.push(it);
          const L = mergedItems.length;
          if (L < 4 || L > 18 || isPlanAllDigits(mergedItems)) continue;

          // 1) Exacto Top-K (chequeo rápido primero, decode completo solo si se acepta)
          const fastDec = this.decodeWord(mergedItems.map((it) => it.pred), fastDecOpts);
          const ew = fastDec.winner;
          const hasUnconf = slice.some((p) => !p.dec.winner?.isConfirmed);
          const shortCnt = slice.filter((p) => (p.dec.winner?.word?.length || 0) <= 2).length;
          if (ew && ew.isConfirmed && ew.isCore && ew.word.length >= 4 && (hasUnconf || shortCnt >= 2 || allLongCore === false)) {
            const exactDec = this.decodeWord(mergedItems.map((it) => it.pred), decOpts);
            afterMerge.push({ lineIndex: slice[0].lineIndex, lineMedH: lh, validItems: mergedItems, dec: exactDec, hypSummary: null, hypIdx: 0 });
            i += k;
            merged = true;
            break;
          }

          // 2) 1 letra faltante (coreDel1) + fallback Virtual-Trie 650k 1-edit
          const m1 = findDel1Match(mergedItems, 5, 0.52, 0.42, 5) || findTrieFuzzyMatch(mergedItems, 1, 0.52);
          if (m1) {
            afterMerge.push({
              lineIndex: slice[0].lineIndex,
              lineMedH: lh,
              validItems: mergedItems,
              dec: makeFuzzyDec(null, m1.w.toUpperCase(), m1.lang, m1.f, mergedItems),
              hypSummary: null,
              hypIdx: 0,
            });
            i += k;
            merged = true;
            break;
          }

          // 3) 1 letra sobrante débil
          if (L >= 5) {
            const d1 = findDrop1Weak(mergedItems, 0.44);
            if (d1) {
              const dropIt = mergedItems[d1.p];
              rejectedBoxes.push({ x: dropIt.box.x, y: dropIt.box.y, w: dropIt.box.w, h: dropIt.box.h, noiseSim: dropIt.pred.noiseSim, bestCharSim: dropIt.pred.bestCharSim });
              const keptItems = mergedItems.slice(0, d1.p).concat(mergedItems.slice(d1.p + 1));
              let kDec = this.decodeWord(keptItems.map((it) => it.pred), decOpts);
              if (!kDec.winner?.isConfirmed || !kDec.winner?.isCore) {
                kDec = makeFuzzyDec(kDec, d1.hit.w.toUpperCase(), d1.hit.lang, d1.hit.f, keptItems);
              }
              afterMerge.push({ lineIndex: slice[0].lineIndex, lineMedH: lh, validItems: keptItems, dec: kDec, hypSummary: null, hypIdx: 0 });
              i += k;
              merged = true;
              break;
            }
          }

          // 4) 2-edit estricto para palabras largas fusionadas (core + Virtual-Trie 650k)
          if (L >= 7 && (hasUnconf || shortCnt >= 2)) {
            const m2 = findEdit2LongMatch(mergedItems) || findTrieFuzzyMatch(mergedItems, 2, 0.50);
            if (m2) {
              afterMerge.push({
                lineIndex: slice[0].lineIndex,
                lineMedH: lh,
                validItems: mergedItems,
                dec: makeFuzzyDec(null, m2.w.toUpperCase(), m2.lang, m2.f, mergedItems),
                hypSummary: null,
                hypIdx: 0,
              });
              i += k;
              merged = true;
              break;
            }
          }
        }
        if (!merged) {
          afterMerge.push(linePlans[i]);
          i++;
        }
      }

      // Pase B: Rescate 1-edit (y 2-edit largo estricto) en tokens individuales no confirmados restantes
      for (let pi = 0; pi < afterMerge.length; pi++) {
        const rp = afterMerge[pi];
        const w = rp.dec.winner;
        if (!w || w.isConfirmed) continue;
        const items = rp.validItems;
        const L = items.length;
        if (L < 4 || isPlanAllDigits(items) || this.userSiglas.has(w.word)) continue;

        let minSim = 1, minProb = 1;
        for (const it of items) {
          const s = it.pred.bestCharSim || 0;
          const p = it.pred.topK?.[0]?.prob ?? 0;
          if (s < minSim) minSim = s;
          if (p < minProb) minProb = p;
        }
        const sharpAll = minSim >= 0.78 && minProb >= 0.80;
        if (sharpAll && L < 6) continue;

        const m1 =
          findDel1Match(items, 5, sharpAll ? 0.58 : 0.55, sharpAll ? 0.58 : 0.48, 4) ||
          (!sharpAll ? findTrieFuzzyMatch(items, 1, 0.52) : null);
        if (m1) {
          rp.dec = makeFuzzyDec(rp.dec, m1.w.toUpperCase(), m1.lang, m1.f, items);
          continue;
        }
        if (L >= 5 && !sharpAll) {
          const d1 = findDrop1Weak(items, 0.50);
          if (d1) {
            const dropIt = items[d1.p];
            rejectedBoxes.push({ x: dropIt.box.x, y: dropIt.box.y, w: dropIt.box.w, h: dropIt.box.h, noiseSim: dropIt.pred.noiseSim, bestCharSim: dropIt.pred.bestCharSim });
            const keptItems = items.slice(0, d1.p).concat(items.slice(d1.p + 1));
            let kDec = this.decodeWord(keptItems.map((it) => it.pred), decOpts);
            if (!kDec.winner?.isConfirmed || !kDec.winner?.isCore) {
              kDec = makeFuzzyDec(kDec, d1.hit.w.toUpperCase(), d1.hit.lang, d1.hit.f, keptItems);
            }
            rp.validItems = keptItems;
            rp.dec = kDec;
            continue;
          }
        }
        if (L >= 7 && !sharpAll) {
          const m2 = findEdit2LongMatch(items) || findTrieFuzzyMatch(items, 2, 0.50);
          if (m2) {
            rp.dec = makeFuzzyDec(rp.dec, m2.w.toUpperCase(), m2.lang, m2.f, items);
          }
        }
      }

      return afterMerge;
    }

    async readPhotoAuto(imgEl, opts = {}) {
      if (!this.ready) throw new Error("Motor no inicializado");
      const t0 = performance.now();
      const thresholdC = opts.thresholdC ?? 9;
      const removeLines = opts.removeLines ?? true;
      const polarityOpt = opts.polarity ?? "auto";
      const topK = opts.topK ?? 4;
      const beamWidth = Math.max(opts.beamWidth ?? 95, 95);
      const bigramWeight = opts.bigramWeight ?? 0.35;
      const langModeReq = opts.langMode ?? "auto";
      const isAutoLang = langModeReq === "auto";
      const langMode = isAutoLang ? "both" : langModeReq;
      const maxDim = opts.maxDim ?? 2800;
      const autoOrient = opts.autoOrient ?? true;
      const onProgress = typeof opts.onProgress === "function" ? opts.onProgress : null;
      const trimBorders = !opts.roi;

      if (onProgress) onProgress("Preparando hoja…");

      const srcW = imgEl.width;
      const srcH = imgEl.height;
      const roi = opts.roi
        ? {
            x: Math.max(0, Math.floor(opts.roi.x)),
            y: Math.max(0, Math.floor(opts.roi.y)),
            w: Math.max(1, Math.min(srcW - Math.max(0, Math.floor(opts.roi.x)), Math.ceil(opts.roi.w))),
            h: Math.max(1, Math.min(srcH - Math.max(0, Math.floor(opts.roi.y)), Math.ceil(opts.roi.h))),
          }
        : { x: 0, y: 0, w: srcW, h: srcH };

      const scale = Math.min(1.0, maxDim / Math.max(roi.w, roi.h));
      let workCv = document.createElement("canvas");
      workCv.width = Math.max(16, Math.round(roi.w * scale));
      workCv.height = Math.max(16, Math.round(roi.h * scale));
      workCv.getContext("2d", { willReadFrequently: true }).drawImage(
        imgEl,
        roi.x,
        roi.y,
        roi.w,
        roi.h,
        0,
        0,
        workCv.width,
        workCv.height
      );

      const w0 = workCv.width;
      const h0 = workCv.height;
      const rgba0 = workCv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w0, h0).data;

      // Mediana en el 60% interior (detecta al instante carteles oscuros rodeados de pared clara como cartel.jpg)
      const ix0 = Math.floor(w0 * 0.2), ix1 = Math.ceil(w0 * 0.8);
      const iy0 = Math.floor(h0 * 0.2), iy1 = Math.ceil(h0 * 0.8);
      const strideIn = Math.max(1, Math.floor(Math.sqrt(((ix1 - ix0) * (iy1 - iy0)) / 2500)));
      const gSampsIn = [];
      for (let y = iy0; y < iy1; y += strideIn) {
        const ro = y * w0;
        for (let x = ix0; x < ix1; x += strideIn) {
          const p = (ro + x) * 4;
          gSampsIn.push(0.25 * rgba0[p] + 0.65 * rgba0[p + 1] + 0.10 * rgba0[p + 2]);
        }
      }
      gSampsIn.sort((a, b) => a - b);
      const medGrayInner = gSampsIn[gSampsIn.length >> 1] ?? 128;
      const pilotPol = polarityOpt === "auto" ? (medGrayInner < 95 ? "light" : "dark") : polarityOpt;
      const fillCss = estimateCanvasFillCss(workCv, pilotPol);

      // 1. Auto-orientación 360° (Etapa 1: orient.onnx + desempate de ejes con Etapa 2 + Radon ±44° enmascarado por texto)
      let autoRotCw = 0;
      let deskewDeg = 0;
      let stage1Trace = null;
      let oriPred = null;

      if (autoOrient && !opts.roi) {
        let usedOrientNet = false;
        if (this.orientStage && this.orientStage.ready) {
          if (onProgress) onProgress("Etapa 1: detectando orientación (orient.onnx)…");
          oriPred = await this.orientStage.predict(workCv);
          if (oriPred) {
            usedOrientNet = true;
            autoRotCw = oriPred.autoRotCw;

            // Si orient.onnx tiene baja confianza (<0.62) y Etapa 2 está lista, desempatar eje horizontal vs vertical con Etapa 2
            if (oriPred.confidence < 0.62 && this.regionStage && this.regionStage.ready) {
              const q0 = oriPred.autoRotCw;
              const qA = (q0 + 1) % 4;
              const qB = (q0 + 3) % 4;
              const qOrtho = oriPred.probs[qA] >= oriPred.probs[qB] ? qA : qB;
              const scoreAxis = async (q) => {
                const rc = q === 0 ? workCv : rotateCanvas90(workCv, q);
                const s2 = await this.regionStage.detectRegions(rc, { polarity: polarityOpt, maxSide: 448, thrReg: 0.18, thrKer: 0.19 });
                if (!s2 || !s2.regions.length) return oriPred.probs[q] * 0.5;
                let horizScore = 0;
                for (const r of s2.regions) {
                  const ar = r.w / Math.max(1, r.h);
                  horizScore += r.meanReg * (ar >= 1.25 ? Math.min(4.0, ar) : 0.35);
                }
                return horizScore + oriPred.probs[q] * 1.6;
              };
              const sc0 = await scoreAxis(q0);
              const scO = await scoreAxis(qOrtho);
              if (scO > sc0 * 1.15) autoRotCw = qOrtho;
            }

            if (autoRotCw !== 0) workCv = rotateCanvas90(workCv, autoRotCw);
            stage1Trace = {
              usedNeural: true,
              autoRotCw,
              rotDegCw: autoRotCw * 90,
              deskewDeg: 0,
              confidence: oriPred.confidence,
              probs: oriPred.probs,
              rawTiltDeg: Number((-oriPred.remCw).toFixed(1)),
              verified180: false,
              elapsedMs: oriPred.elapsedMs,
            };
          }
        }
        if (!usedOrientNet) {
          if (onProgress) onProgress("Analizando orientación e inclinación…");
          const peaks = this.estimateRadonPeaks(workCv, pilotPol, -90, 90, medGrayInner);
        const p1 = peaks[0];
        const p2 = peaks[1] || { degCw: p1.degCw + 90, score: 0 };
        const maxPk = Math.max(1e-6, p1.score, p2.score);

        const pilotOpts = {
          thresholdC,
          removeLines,
          polarity: pilotPol,
          bigramWeight,
          langMode,
          fillCss,
        };

        const pair1 = await this.scorePilotPair(workCv, p1.degCw, p1.score / maxPk, pilotOpts);
        const candidates = [...pair1];
        candidates.sort((a, b) => b.score - a.score);

        const p2Ratio = p2.score / maxPk;
        const sparsePoster = (candidates[0].wordCount ?? 0) <= 5;
        const p1Overwhelming = candidates[0].dictPower >= 75 && candidates[0].validFrac >= 0.70 && p2Ratio < 0.50;
        const needOrtho =
          !p1Overwhelming &&
          (sparsePoster ||
            p2Ratio >= 0.38 ||
            candidates[0].validFrac < 0.65 ||
            (candidates[0].dictPower < 28 && p2Ratio >= 0.25));

        if (needOrtho) {
          const pair2 = await this.scorePilotPair(workCv, p2.degCw, p2Ratio, pilotOpts);
          candidates.push(...pair2);
        }

        candidates.sort((a, b) => b.score - a.score);
        const hasNear = (target) =>
          candidates.some((c) => {
            const df = Math.abs(((c.degCw - target + 540) % 360) - 180);
            return df <= 18;
          });
        const skewFromAxis = (deg) => {
          const m = ((deg % 90) + 90) % 90;
          return Math.min(m, 90 - m);
        };
        if (candidates[0].score < 0.72 || p1.score < 0.24 || skewFromAxis(p1.degCw) > 24 || (sparsePoster && candidates[0].dictPower < 35)) {
          if (!hasNear(0) && !hasNear(180)) {
            candidates.push(...(await this.scorePilotPair(workCv, 0, 0.35, pilotOpts)));
          }
          if (!hasNear(90) && !hasNear(270)) {
            candidates.push(...(await this.scorePilotPair(workCv, 90, 0.35, pilotOpts)));
          }
        }

        candidates.sort((a, b) => b.score - a.score);
        const maxValidBoxes = Math.max(...candidates.map((c) => Math.round((c.totalBoxes || 0) * (c.validFrac || 0))), 1);
        for (const c of candidates) {
          const tb = c.totalBoxes || 0;
          const vb = Math.round(tb * (c.validFrac || 0));
          if (vb < Math.min(18, maxValidBoxes * 0.25)) {
            c.score -= 0.65;
          } else if (maxValidBoxes >= 45) {
            c.score += 0.10 * Math.min(1.0, vb / maxValidBoxes);
          }
          const sk = skewFromAxis(c.degCw);
          if (sk > 25 && c.validFrac < 0.48 && (c.longDictPower || 0) < 35) {
            c.score -= 0.26;
          }
        }
        candidates.sort((a, b) => b.score - a.score);

        const bestTotalCw = candidates[0].degCw;
        autoRotCw = ((Math.round(bestTotalCw / 90) % 4) + 4) % 4;
        let remCw = ((bestTotalCw - autoRotCw * 90 + 540) % 360) - 180;
        if (Math.abs(remCw) < 0.7) remCw = 0;
        deskewDeg = Number((-remCw).toFixed(1));

        if (autoRotCw !== 0) workCv = rotateCanvas90(workCv, autoRotCw);
        if (Math.abs(remCw) >= 0.7) workCv = rotateCanvasCw(workCv, remCw, maxDim, fillCss);
        stage1Trace = {
          usedNeural: false,
          autoRotCw,
          rotDegCw: autoRotCw * 90,
          deskewDeg,
          confidence: oriPred ? oriPred.confidence : 0,
          probs: oriPred ? oriPred.probs : [0, 0, 0, 0],
          elapsedMs: oriPred ? oriPred.elapsedMs : 0,
        };
        }
      } else if (!this.regionStage || !this.regionStage.ready) {
        const peaks = this.estimateRadonPeaks(workCv, pilotPol, -12, 12, medGrayInner);
        const remCw = peaks[0]?.degCw ?? 0;
        if (Math.abs(remCw) >= 0.7) {
          deskewDeg = Number((-remCw).toFixed(1));
          workCv = rotateCanvasCw(workCv, remCw, maxDim, fillCss);
        }
      }

      // 1.5. Etapa 2 (region_selector.onnx) + Deskew fino Radon ±44° (enmascarado solo en tapas/ilustraciones o ángulos fuertes)
      const runStage2 = async (cv) => {
        if (!this.regionStage || !this.regionStage.ready) return null;
        return this.regionStage.detectRegions(cv, {
          polarity: polarityOpt,
          isUserRoi: Boolean(opts.roi),
          maxSide: 704,
          thrReg: 0.16,
          thrKer: 0.17,
        });
      };

      const computeDomPol = (s2) => {
        if (polarityOpt !== "auto") return polarityOpt;
        if (!s2 || s2.regionCount === 0) return pilotPol;
        const lightArea = s2.regions.filter((r) => r.polarity === "light").reduce((s, r) => s + r.areaHm, 0);
        const darkArea = s2.regions.filter((r) => r.polarity === "dark").reduce((s, r) => s + r.areaHm, 0);
        return lightArea > darkArea * 1.15 ? "light" : "dark";
      };

      let stage2Res = null;
      let stage2Trace = null;
      let stage3Trace = null;
      let stage4Ms = 0;
      let stage2DominantPol = polarityOpt === "auto" ? pilotPol : polarityOpt;

      if (this.regionStage && this.regionStage.ready) {
        if (onProgress) onProgress("Etapa 2: seleccionando regiones de texto…");
        stage2Res = await runStage2(workCv);
        stage2DominantPol = computeDomPol(stage2Res);

        const allowWideDeskew = autoOrient && !opts.roi && Boolean(stage1Trace?.usedNeural);
        const deskewLimit = allowWideDeskew ? 29 : 12;
        if (allowWideDeskew || !autoOrient || opts.roi) {
          // 1) Radon clásico sobre la hoja (excelente en cuadernos rayados como 09 y fotos limpias como amigos!)
          const unmaskedPeaks = this.estimateRadonPeaks(workCv, stage2DominantPol, -deskewLimit, deskewLimit, medGrayInner, null);
          let bestPeak = unmaskedPeaks?.[0] || { degCw: 0, score: 0 };

          // 2) En escenas con mucho fondo/ilustración (discardedPct >= 75%, ej. tapas de libros) o inclinación > 5°,
          //    consultar también Radon enmascarado a las regiones de texto de Etapa 2 en rango ampliado ±44°
          const hasTextMask = Boolean(stage2Res && stage2Res.regionCount > 0 && stage2Res.rawMaps);
          const isSparseCover = Boolean(stage2Res && stage2Res.regionCount <= 10 && stage2Res.discardedPct >= 75);
          if (hasTextMask && (isSparseCover || bestPeak.score < 0.14)) {
            const textMask = { reg: stage2Res.rawMaps.reg, hmW: stage2Res.rawMaps.hmW, hmH: stage2Res.rawMaps.hmH, minScore: 0.16 };
            const maskedLim = allowWideDeskew ? 44 : 12;
            const maskedPeaks = this.estimateRadonPeaks(workCv, stage2DominantPol, -maskedLim, maskedLim, medGrayInner, textMask);
            const mp = maskedPeaks?.[0];
            if (mp && mp.score >= 0.10) {
              const unmaskedStraightStrong = Math.abs(bestPeak.degCw) <= 4.0 && bestPeak.score >= 0.22;
              const maskedHugeTilt = Math.abs(mp.degCw) >= 24.0 && mp.score >= 0.35 && mp.score > bestPeak.score * 1.45;
              const tooFewRegsForHugeTilt = stage2Res.regionCount <= 2 && Math.abs(mp.degCw) >= 20.0;
              if (!tooFewRegsForHugeTilt && (maskedHugeTilt || !unmaskedStraightStrong)) {
                bestPeak = mp;
              }
            }
          }

          let remCw = 0;
          if (bestPeak.score >= 0.08) {
            const nearZero = Math.abs(bestPeak.degCw) <= 20;
            if (nearZero || bestPeak.score >= 0.24) {
              remCw = bestPeak.degCw;
            } else {
              const zPeaks = this.estimateRadonPeaks(workCv, stage2DominantPol, -12, 12, medGrayInner, null);
              if (zPeaks && zPeaks.length > 0 && zPeaks[0].score >= bestPeak.score * 0.55) {
                remCw = zPeaks[0].degCw;
              } else {
                remCw = bestPeak.degCw;
              }
            }
          } else if (allowWideDeskew && oriPred && Math.abs(oriPred.remCw) >= 1.5 && Math.abs(oriPred.remCw) <= 29) {
            remCw = oriPred.remCw;
          }
          if (Math.abs(remCw) < 0.7) remCw = 0;
          if (Math.abs(remCw) >= 0.7) {
            const preDeskewS2 = stage2Res;
            const fillDeskew = estimateCanvasFillCss(workCv, stage2DominantPol);
            workCv = rotateCanvasCw(workCv, remCw, maxDim, fillDeskew);
            deskewDeg = Number((-remCw).toFixed(1));
            if (stage1Trace) stage1Trace.deskewDeg = deskewDeg;
            if (Math.abs(remCw) >= 1.2 || !stage2Res || stage2Res.regionCount === 0) {
              stage2Res = await runStage2(workCv);
              // Consistencia Etapa 2 pre-deskew vs post-deskew: evita que hojas vecinas rechazadas reaparezcan tras rotar fuerte (ej. 20 at -24°)
              if (Math.abs(remCw) >= 10 && preDeskewS2?.rawMaps && workCv._rotMeta && stage2Res?.regions?.length) {
                const rm = workCv._rotMeta;
                const pMap = preDeskewS2.rawMaps;
                const cosR = Math.cos(rm.rad);
                const sinR = Math.sin(rm.rad);
                const invDown = 1.0 / (rm.down || 1.0);
                const ocx = rm.outW * 0.5;
                const ocy = rm.outH * 0.5;
                const keptRegs = [];
                const dropRegs = [];
                for (const r of stage2Res.regions) {
                  let maxPreReg = 0;
                  let validPts = 0;
                  for (let gy = 0; gy < 3; gy++) {
                    const py = r.y + ((gy + 0.5) / 3) * r.h;
                    const dy = (py - ocy) * invDown;
                    for (let gx = 0; gx < 3; gx++) {
                      const px = r.x + ((gx + 0.5) / 3) * r.w;
                      const dx = (px - ocx) * invDown;
                      const sx = dx * cosR + dy * sinR + rm.srcW * 0.5;
                      const sy = -dx * sinR + dy * cosR + rm.srcH * 0.5;
                      if (sx < 0 || sx >= rm.srcW || sy < 0 || sy >= rm.srcH) continue;
                      validPts++;
                      const hx = Math.max(0, Math.min(pMap.hmW - 1, Math.round(sx / pMap.sx)));
                      const hy = Math.max(0, Math.min(pMap.hmH - 1, Math.round(sy / pMap.sy)));
                      const rv = pMap.reg[hy * pMap.hmW + hx];
                      if (rv > maxPreReg) maxPreReg = rv;
                    }
                  }
                  if (validPts === 0 || maxPreReg >= 0.14) keptRegs.push(r);
                  else dropRegs.push(r);
                }
                if (dropRegs.length > 0 && keptRegs.length > 0) {
                  const curMap = stage2Res.rawMaps;
                  for (const dr of dropRegs) {
                    const x0 = Math.max(0, Math.floor(dr.x / curMap.sx));
                    const x1 = Math.min(curMap.hmW - 1, Math.ceil((dr.x + dr.w) / curMap.sx));
                    const y0 = Math.max(0, Math.floor(dr.y / curMap.sy));
                    const y1 = Math.min(curMap.hmH - 1, Math.ceil((dr.y + dr.h) / curMap.sy));
                    for (let hy = y0; hy <= y1; hy++) {
                      const ro = hy * curMap.hmW;
                      for (let hx = x0; hx <= x1; hx++) curMap.reg[ro + hx] = 0;
                    }
                  }
                  keptRegs.forEach((kr, ki) => { kr.id = ki; });
                  stage2Res.regions = keptRegs;
                  stage2Res.regionCount = keptRegs.length;
                  stage2Res.lightCount = keptRegs.filter((kr) => kr.polarity === "light").length;
                  stage2Res.darkCount = keptRegs.length - stage2Res.lightCount;
                }
              }
              stage2DominantPol = computeDomPol(stage2Res);
            }
          }
        }
      }

      const updateStage2Trace = (s2) => {
        if (!s2) return null;
        return {
          regionCount: s2.regionCount,
          discardedPct: s2.discardedPct,
          lightCount: s2.lightCount,
          darkCount: s2.darkCount,
          overlayDataUrl: s2.overlayDataUrl,
          elapsedMs: s2.elapsedMs,
        };
      };
      stage2Trace = updateStage2Trace(stage2Res);

      let workW = workCv.width;
      let workH = workCv.height;
      let workRgba = workCv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, workW, workH).data;

      const gSize = this.glyphSize || 64;
      let det = null;
      let chosen = null;
      let usedStage3 = false;
      let stage3BinaryUrl = "";
      let stage3SegByPol = null;

      // Helper reutilizable para Etapas 3 + 4 (permite verificación limpia de 180° si orient.onnx dudó)
      const runStages3And4 = async (cv, s2, domPol) => {
        if (!this.splitterStage || !this.splitterStage.ready || !s2) return null;
        if (s2.regionCount === 0 && !opts.roi) {
          return {
            used: true,
            binaryUrl: "",
            s3Trace: { sheetCount: 0, stripCount: 0, splitCount: 0, charCount: 0, previewDataUrl: "", elapsedMs: 0 },
            s4Ms: 0,
            segByPol: null,
            chosenObj: {
              pol: domPol,
              seg: { ink: new Uint8Array(0), labels: new Int32Array(0), boxes: [], medianH: 28 },
              glyphs: [],
              bmap: [],
              preds: [],
              validCount: 0,
            },
          };
        }
        if (onProgress) onProgress("Etapa 3: dividiendo letras y espacios…");
        const splRes = await this.splitterStage.splitRegions(cv, s2.regions, this, {
          thresholdC,
          removeLines,
          glyphSize: gSize,
          thrCtr: 0.34,
          regionStage: this.regionStage,
          stage2Res: s2,
          rotValidMask: cv._rotMeta || null,
        });
        if (!splRes || splRes.glyphs.length === 0) {
          return { used: false, binaryUrl: splRes?.binaryDataUrl || "", s3Trace: null, s4Ms: 0, segByPol: null, chosenObj: null };
        }
        // Reunir glifos principales + todas las propuestas de corte Etapa 3 en UN SOLO classifyBatch (cero cortes ciegos!)
        const proposals = splRes.splitProposals || [];
        const batchGlyphs = splRes.glyphs.slice();
        const propEntries = [];
        for (const prop of proposals) {
          const mappedParts = prop.parts.map((pt) => {
            const batchIdx = batchGlyphs.length;
            batchGlyphs.push(pt.arr);
            return { box: pt.box, arr: pt.arr, batchIdx };
          });
          propEntries.push({ boxIdx: prop.boxIdx, lineCharH: prop.lineCharH, parts: mappedParts });
        }

        if (onProgress) onProgress(`Etapa 4: clasificando ${batchGlyphs.length} letras a ${gSize}×${gSize}…`);
        const t4 = performance.now();
        const allPreds = await this.classifyBatch(batchGlyphs, Math.max(topK, 5), 64, onProgress);
        const s4Ms = Math.round(performance.now() - t4);

        // Evaluar cada propuesta de corte Etapa 3 usando la similitud real de Etapa 4 (protege M, W, Ñ, H, A y rescata cadenas de 3+!)
        const acceptedByBoxIdx = new Map();
        let acceptedSplits = 0;
        for (const prop of propEntries) {
          const origBox = splRes.boxes[prop.boxIdx];
          const origPred = allPreds[prop.boxIdx];
          if (!origBox || !origPred) continue;
          const unsplitSim = origPred.isNoise ? 0.25 : origPred.bestCharSim;
          const wRat = origBox.w / Math.max(12, prop.lineCharH || origBox.h);

          if (prop.parts.length === 2 && wRat < 1.65) {
            // Caso A: par pegado en zona crítica de letras anchas (M en amigos, W, Ñ, H, A) y angostas limpias (U/H/N/J)
            if (!origPred.isNoise && unsplitSim >= 0.70 && wRat < 1.38) continue;
            if (!origPred.isNoise && unsplitSim >= 0.74 && wRat < 1.55) continue;
            if (wRat < 1.05 && !origPred.isNoise && unsplitSim >= 0.58) continue;
            let allValid = true;
            let sumSim = 0;
            let minPartSim = Infinity;
            for (const pt of prop.parts) {
              const pp = allPreds[pt.batchIdx];
              if (!pp || pp.isNoise || pp.bestCharSim < this.minCharSim) {
                allValid = false;
                break;
              }
              sumSim += pp.bestCharSim;
              if (pp.bestCharSim < minPartSim) minPartSim = pp.bestCharSim;
            }
            if (!allValid || minPartSim < 0.45) continue;
            const meanSplitSim = sumSim / prop.parts.length;
            const acceptNarrow = wRat < 1.05 && meanSplitSim > unsplitSim + 0.08;
            const acceptNormal = wRat >= 1.05 && (origPred.isNoise || unsplitSim < 0.74) && meanSplitSim > unsplitSim + 0.02;
            const acceptWide = wRat >= 1.50 && (origPred.isNoise || unsplitSim < 0.78) && meanSplitSim >= unsplitSim - 0.02 && minPartSim >= 0.48;
            if (acceptNarrow || acceptNormal || acceptWide) {
              const children = prop.parts.map((pt, ki) => ({
                box: {
                  ...pt.box,
                  _stage3Accepted: true,
                  affAfter: ki + 1 < prop.parts.length ? 0.85 : origBox.affAfter,
                },
                arr: pt.arr,
                pred: allPreds[pt.batchIdx],
              }));
              acceptedByBoxIdx.set(prop.boxIdx, children);
              acceptedSplits++;
            }
          } else {
            // Caso B: cadenas multi-letra (3+ partes o wRat >= 1.65) — filtrar válidas individualmente (F-rows en 22, 13, 15!)
            const validParts = [];
            let sumSim = 0;
            for (const pt of prop.parts) {
              const pp = allPreds[pt.batchIdx];
              if (pp && !pp.isNoise && pp.bestCharSim >= this.minCharSim) {
                validParts.push({ pt, pp });
                sumSim += pp.bestCharSim;
              }
            }
            if (validParts.length < 2) continue;
            const meanValidSim = sumSim / validParts.length;
            const isRealSplitGain =
              (origPred.isNoise && meanValidSim >= 0.48) ||
              (unsplitSim < 0.78 && meanValidSim >= Math.max(0.50, unsplitSim + 0.03)) ||
              (meanValidSim >= unsplitSim + 0.06);
            if (isRealSplitGain) {
              const children = validParts.map(({ pt, pp }, ki) => ({
                box: {
                  ...pt.box,
                  _stage3Accepted: true,
                  affAfter: ki + 1 < validParts.length ? 0.85 : origBox.affAfter,
                },
                arr: pt.arr,
                pred: pp,
              }));
              acceptedByBoxIdx.set(prop.boxIdx, children);
              acceptedSplits++;
            }
          }
        }

        const finalBoxes = [];
        const finalGlyphs = [];
        const finalPreds = [];
        for (let bi = 0; bi < splRes.boxes.length; bi++) {
          const rep = acceptedByBoxIdx.get(bi);
          if (rep) {
            for (const ch of rep) {
              finalBoxes.push(ch.box);
              finalGlyphs.push(ch.arr);
              finalPreds.push(ch.pred);
            }
          } else {
            const b = splRes.boxes[bi];
            const p = allPreds[bi];
            // Descartar rescates locales por pico Etapa 3 que no superen filtro de calidad
            if (b.fromPeakRescue && (!p || p.isNoise || p.bestCharSim < 0.68)) continue;
            finalBoxes.push(b);
            finalGlyphs.push(splRes.glyphs[bi]);
            finalPreds.push(p);
          }
        }

        const s3Trace = {
          sheetCount: splRes.sheetCount,
          stripCount: splRes.stripCount,
          splitCount: acceptedSplits,
          charCount: finalGlyphs.length,
          previewDataUrl: splRes.previewDataUrl,
          elapsedMs: splRes.elapsedMs,
        };
        const sMedH = medianOf(finalBoxes.map((b) => b.h)) || 28;
        return {
          used: true,
          binaryUrl: splRes.binaryDataUrl || "",
          s3Trace,
          s4Ms,
          segByPol: splRes.segByPol || null,
          chosenObj: {
            pol: domPol,
            seg: { ink: splRes.fullInk || new Uint8Array(0), labels: splRes.fullLabels || null, boxes: finalBoxes, medianH: sMedH },
            glyphs: finalGlyphs,
            bmap: finalBoxes.map((_, idx) => ({ boxIdx: idx, gIdx: idx })),
            preds: finalPreds,
            validCount: finalPreds.filter((p) => !p.isNoise).length,
          },
        };
      };

      // Camino rapido v2: Etapa 2 -> Etapa 3 -> Etapa 4
      const s34 = await runStages3And4(workCv, stage2Res, stage2DominantPol);
      if (s34 && s34.used) {
        usedStage3 = true;
        stage3BinaryUrl = s34.binaryUrl;
        stage3Trace = s34.s3Trace;
        stage4Ms = s34.s4Ms;
        stage3SegByPol = s34.segByPol;
        chosen = s34.chosenObj;

        // Verificación rápida 180° (~25ms en 1 lote ONNX) si orient.onnx dudó (<85%) o los glifos salieron débiles (ej. 1984 / SUBE dorso!)
        if (autoOrient && !opts.roi && chosen && chosen.glyphs.length >= 4) {
          const validSims = chosen.preds.filter((p) => !p.isNoise).map((p) => p.bestCharSim);
          const meanValidSim = validSims.length ? validSims.reduce((a, b) => a + b, 0) / validSims.length : 0;
          const lowConfOrient = !stage1Trace || !stage1Trace.usedNeural || stage1Trace.confidence < 0.85;
          const allowFlipCheck = lowConfOrient || (chosen.validCount >= 10 && meanValidSim < 0.68);
          const flipMargin = lowConfOrient ? 0.075 : 0.12;
          if (allowFlipCheck) {
            const sampleIdxs = [];
            const medH = chosen.seg.medianH || 28;
            for (let i = 0; i < chosen.seg.boxes.length; i++) {
              if (chosen.seg.boxes[i].h >= medH * 0.55) sampleIdxs.push(i);
            }
            const pool = sampleIdxs.length >= 4 ? sampleIdxs : chosen.seg.boxes.map((_, i) => i);
            const takeN = Math.min(28, pool.length);
            const stride = pool.length / takeN;
            const picked = [];
            for (let k = 0; k < takeN; k++) {
              picked.push(pool[Math.min(pool.length - 1, Math.floor(k * stride))]);
            }
            const preds0 = picked.map((idx) => chosen.preds[idx]);
            const preds180 = await this.classifyBatch(picked.map((idx) => flipGlyph180(chosen.glyphs[idx])), 5, 64);

            const scoreDir180 = (pList, rev) => {
              let simSum = 0, sharpSum = 0, vCnt = 0, digStrong = 0;
              for (const p of pList) {
                if (p.isNoise || p.bestCharSim < 0.44) {
                  simSum -= 0.25;
                } else {
                  vCnt++;
                  simSum += p.bestCharSim;
                  sharpSum += p.topK[0]?.prob ?? 0;
                  if (isDigitChar(p.bestChar) && p.bestCharSim >= 0.76 && (p.topK[0]?.prob ?? 0) >= 0.80) digStrong++;
                }
              }
              const vFrac = vCnt / Math.max(1, pList.length);
              const avgSharp = vCnt > 0 ? sharpSum / vCnt : 0;
              // Mini-chequeo de palabras reales en los grupos de cajas muestreados
              let dictBonus = 0;
              const boxesSub = picked.map((idx, k) => ({ ...chosen.seg.boxes[idx], _p: pList[k] }));
              const grp = this.groupIntoLinesAndWords(boxesSub, medH, null);
              let wTested = 0, wHits = 0;
              for (const ln of grp) {
                for (const wb of ln.words) {
                  if (wb.length < 3 || wb.length > 14 || wTested >= 6) continue;
                  wTested++;
                  const seq = wb.map((b) => b._p);
                  if (rev) seq.reverse();
                  const dec = this.decodeWord(seq, { topK: 4, beamWidth: 40, bigramWeight, langMode, skipTree: true });
                  const w = dec.winner;
                  if (w && ((w.isConfirmed && w.isCore) || (isAllDigits(w.word) && seq.every((sp) => sp.bestCharSim >= 0.72)))) {
                    wHits++;
                  }
                }
              }
              if (wTested > 0) dictBonus = 0.28 * (wHits / wTested);
              const digBonus = 0.14 * (digStrong / Math.max(1, pList.length));
              return simSum / Math.max(1, pList.length) + 0.30 * vFrac + 0.22 * avgSharp + dictBonus + digBonus;
            };

            const s0 = scoreDir180(preds0, false);
            const s180 = scoreDir180(preds180, true);
            if (s180 > s0 + flipMargin) {
              workCv = rotateCanvas90(workCv, 2);
              autoRotCw = (autoRotCw + 2) % 4;
              if (stage1Trace) {
                stage1Trace.autoRotCw = autoRotCw;
                stage1Trace.rotDegCw = autoRotCw * 90;
                stage1Trace.verified180 = true;
              }
              workW = workCv.width;
              workH = workCv.height;
              workRgba = workCv.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, workW, workH).data;
              stage2Res = await runStage2(workCv);
              stage2DominantPol = computeDomPol(stage2Res);
              stage2Trace = updateStage2Trace(stage2Res);
              const s34Flip = await runStages3And4(workCv, stage2Res, stage2DominantPol);
              if (s34Flip && s34Flip.used) {
                stage3BinaryUrl = s34Flip.binaryUrl;
                stage3Trace = s34Flip.s3Trace;
                stage4Ms += s34Flip.s4Ms;
                stage3SegByPol = s34Flip.segByPol;
                chosen = s34Flip.chosenObj;
              }
            }
          }
        }
      }

      // Fallback v1 (solo si Etapa 3 no esta cargada o no devolvio glifos)
      let detBoxes = [];
      if (!chosen) {
        if (onProgress) onProgress(this.detectorSession ? "Detectando letras y espacios…" : "Binarizando y segmentando letras…");
        det = this.detectorSession ? await this.runDetector(workCv, 832) : null;
        const detBoxesRaw = det ? this.extractDetectorBoxes(det, workW, workH) : [];
        detBoxes =
          stage2Res && stage2Res.regionCount > 0
            ? detBoxesRaw.filter((b) => this.regionStage.containsBox(stage2Res, b, 0.28).ok)
            : stage2Res
            ? []
            : detBoxesRaw;
      }

      const evalPolarity = async (pol, skipClassify = false) => {
        const gr = this.rgbaToGray(workRgba, workW * workH, pol);
        const mask = this.extractInkMask(gr, workW, workH, thresholdC, pol, removeLines, workRgba, false);
        const sObj = this.segmentComponents(mask, workW, workH, trimBorders);
        if (skipClassify) {
          return { pol, seg: sObj, glyphs: [], bmap: [], preds: [], validCount: sObj.boxes.length };
        }
        const glyphs = [];
        const bmap = [];
        for (let i = 0; i < sObj.boxes.length; i++) {
          const arr = this.normalizeComponentTo64(sObj.ink, sObj.labels, workW, sObj.boxes[i], gSize, 14);
          if (arr) {
            bmap.push({ boxIdx: i, gIdx: glyphs.length });
            glyphs.push(arr);
          }
        }
        const preds = glyphs.length ? await this.classifyBatch(glyphs, Math.max(topK, 5), 64, onProgress) : [];
        let validCount = 0;
        for (const m of bmap) {
          const box = sObj.boxes[m.boxIdx];
          if (!preds[m.gIdx].isNoise || box.w > Math.min(sObj.medianH, box.h) * 1.15) validCount++;
        }
        return { pol, seg: sObj, glyphs, bmap, preds, validCount };
      };

      const useNeuralFusion = Boolean(!chosen && det && detBoxes.length >= 2);
      if (chosen) {
        // Ya resuelto por Etapa 2 -> Etapa 3 -> Etapa 4
      } else if (stage2Res && stage2Res.regionCount === 0 && !opts.roi) {
        chosen = {
          pol: stage2DominantPol,
          seg: { ink: new Uint8Array(workW * workH), labels: new Int32Array(workW * workH), boxes: [], medianH: 28 },
          glyphs: [],
          bmap: [],
          preds: [],
          validCount: 0,
        };
      } else if (useNeuralFusion) {
        const firstPol = polarityOpt === "auto" ? stage2DominantPol : polarityOpt;
        chosen = await evalPolarity(firstPol, true);
        const segC = chosen.seg;
        // Gatear cajas clásicas a regiones aprobadas por Etapa 2 (elimina sopas de letras, cuerpos minúscula, dedos, mesas y dibujos!)
        if (stage2Res && stage2Res.regionCount > 0) {
          segC.boxes = segC.boxes.filter((cb) => this.regionStage.containsBox(stage2Res, cb, 0.28).ok);
        }

        // Fusión complementaria Modelo 1 + Alta Resolución (cero pérdida en hojas densas, rescate total en multi-escala y polaridad mixta):
        //   Paso 1: Filtrar `segC.boxes` (recortes 2800px pixel-exactos sin renglones) usando el mapa `region` del Modelo 1.
        //           Esto conserva ~98% de letras reales en páginas densas (01..20, amigos, cartel) y elimina espirales,
        //           dibujos (avión), stickers CNEA, ilustraciones, marcos, brillos de cielo y mesas de madera!
        //   Paso 2: Para toda caja `db` de `detBoxes` que NO esté cubierta por las cajas clásicas retenidas
        //           (ej. BIOLOGIA/HISTORIA gigante, SUBE blanco/naranja sobre azul, PRO negro sobre amarillo,
        //            ESPERANZA sobre verde, MENTALISTA, LA GUERRA DE LOS MUNDOS), extraer por contraste RGB local directo!
        const fusedBoxes = [];
        const fusedGlyphs = [];

        const boxOverlapMin = (a, b) => {
          const ix0 = Math.max(a.x, b.x), iy0 = Math.max(a.y, b.y);
          const ix1 = Math.min(a.x + a.w, b.x + b.w), iy1 = Math.min(a.y + a.h, b.y + b.h);
          if (ix1 <= ix0 || iy1 <= iy0) return 0;
          const inter = (ix1 - ix0) * (iy1 - iy0);
          const minA = Math.max(1, Math.min(a.w * a.h, b.w * b.h));
          return inter / minA;
        };

        const sampleBoxRegMax = (b) => {
          const cx = b.x + b.w * 0.5, cy = b.y + b.h * 0.5;
          let m = this.sampleDetectorRegionAt(det, cx, cy);
          m = Math.max(m, this.sampleDetectorRegionAt(det, b.x + b.w * 0.25, cy));
          m = Math.max(m, this.sampleDetectorRegionAt(det, b.x + b.w * 0.75, cy));
          m = Math.max(m, this.sampleDetectorRegionAt(det, cx, b.y + b.h * 0.25));
          m = Math.max(m, this.sampleDetectorRegionAt(det, cx, b.y + b.h * 0.75));
          return m;
        };

        // Paso 1: Cajas clásicas de alta resolución filtradas por Modelo 1 (`region >= 0.28`)
        // Si una caja clásica fundió >=2 picos fuertes y separados del Modelo 1 (ej. S+U fusionados por halo en SUBE!),
        // omitir la caja clásica pegada para que Paso 2 rescate cada letra individual limpia!
        for (let ci = 0; ci < segC.boxes.length; ci++) {
          const cb = segC.boxes[ci];
          const regVal = sampleBoxRegMax(cb);
          if (regVal < 0.28) continue;
          if (cb.w > cb.h * 1.18 && detBoxes.length >= 2) {
            const innerXs = [];
            for (const db of detBoxes) {
              if ((db.detReg || 0) < 0.70 || (db.detCtr || 0) < 0.52) continue;
              const dcx = db.x + db.w * 0.5;
              const dcy = db.y + db.h * 0.5;
              if (dcx >= cb.x && dcx <= cb.x + cb.w && dcy >= cb.y && dcy <= cb.y + cb.h && db.w <= cb.w * 0.65) {
                innerXs.push(dcx);
              }
            }
            if (innerXs.length >= 2 && (Math.max(...innerXs) - Math.min(...innerXs)) >= cb.h * 0.38) continue;
          }
          const arr = this.normalizeComponentTo64(segC.ink, segC.labels, workW, cb, gSize, 14);
          if (arr) {
            fusedBoxes.push({ ...cb, detReg: regVal, detCtr: 0, fromDetector: false });
            fusedGlyphs.push(arr);
          }
        }

        const classicKeptCount = fusedBoxes.length;
        const classicMedH = classicKeptCount > 0 ? medianOf(fusedBoxes.map((b) => b.h)) : 28;
        const dropClassicIdx = new Set();
        const rescuedBoxes = [];
        const rescuedGlyphs = [];

        // Paso 2: Rescate multi-escala y polaridad mixta desde `detBoxes`:
        //   - Si `db` es una letra GIGANTE (h >= 1.85*classicMedH y >=85px, ej. HISTORIA en 09, BIOLOGIA, U-1) y está
        //     descubierta o solo contiene fragmentos rotos chicos, rescata la letra gigante usando `segC.ink` (sin renglones!)
        //     con fallback automático a contraste RGB local (si la polaridad es distinta!).
        //   - Si `db` es una letra estándar no cubierta (ej. SUBE blanco/naranja sobre azul, PRO sobre amarillo, ESPERANZA verde,
        //     MENTALISTA, LA GUERRA DE LOS MUNDOS), rescata directo con contraste bimodal RGB local!
        for (const db of detBoxes) {
          if (db.w > workW * 0.50 || db.h > workH * 0.45) continue;
          const dbArea = Math.max(1, db.w * db.h);
          let covArea = 0;
          const overlappingIdx = [];

          for (let fi = 0; fi < classicKeptCount; fi++) {
            const fb = fusedBoxes[fi];
            const ix0 = Math.max(db.x, fb.x), iy0 = Math.max(db.y, fb.y);
            const ix1 = Math.min(db.x + db.w, fb.x + fb.w), iy1 = Math.min(db.y + db.h, fb.y + fb.h);
            if (ix1 > ix0 && iy1 > iy0) {
              const inter = (ix1 - ix0) * (iy1 - iy0);
              if (inter >= Math.min(dbArea, fb.w * fb.h) * 0.22) {
                overlappingIdx.push(fi);
                covArea += inter;
              }
            }
          }

          if ((db.detReg || 0) < 0.65 || (db.detCtr || 0) < 0.36) continue;

          const allVerySmallFrags =
            overlappingIdx.length > 0 &&
            overlappingIdx.every((fi) => fusedBoxes[fi].h < db.h * 0.46);

          const isGiantReplacingFrags =
            allVerySmallFrags &&
            db.h >= Math.max(105, classicMedH * 2.15) &&
            (db.detCtr || 0) >= 0.38;

          const isLowCov = overlappingIdx.length === 0 || covArea / dbArea < 0.16;
          const isGiantUncovered =
            isLowCov &&
            db.h >= Math.max(85, classicMedH * 1.85) &&
            (db.detReg || 0) >= 0.68 &&
            (db.detCtr || 0) >= 0.36;

          const isUncovered =
            isLowCov &&
            (db.detReg || 0) >= 0.70 &&
            (db.detCtr || 0) >= 0.50;

          if (!isGiantReplacingFrags && !isGiantUncovered && !isUncovered) continue;

          // En títulos gigantes sobre papel rayado (HISTORIA/BIOLOGIA/U-1) probar primero `segC.ink` (sin renglones);
          // si la polaridad es mixta/vacía en segC.ink, extractLocalBoxGlyph cae automáticamente al contraste RGB bimodal!
          const trySegInk = (isGiantReplacingFrags || isGiantUncovered) ? segC.ink : null;
          const ex = this.extractLocalBoxGlyph(workRgba, workW, workH, db, trySegInk, gSize, 14);
          if (!ex) continue;
          const tb = { ...ex.tightBox, usedLocalRgb: ex.usedLocalRgb, detReg: db.detReg, detCtr: db.detCtr, fromDetector: true };

          if (isGiantReplacingFrags) {
            for (const fi of overlappingIdx) dropClassicIdx.add(fi);
          }

          let dupWithRescued = false;
          for (let ri = 0; ri < rescuedBoxes.length; ri++) {
            if (boxOverlapMin(tb, rescuedBoxes[ri]) >= 0.55) { dupWithRescued = true; break; }
          }
          if (dupWithRescued) continue;
          rescuedBoxes.push(tb);
          rescuedGlyphs.push(ex.arr);
        }

        const dedupBoxes = [];
        const dedupGlyphs = [];
        for (let fi = 0; fi < classicKeptCount; fi++) {
          if (dropClassicIdx.has(fi)) continue;
          dedupBoxes.push(fusedBoxes[fi]);
          dedupGlyphs.push(fusedGlyphs[fi]);
        }
        for (let ri = 0; ri < rescuedBoxes.length; ri++) {
          dedupBoxes.push(rescuedBoxes[ri]);
          dedupGlyphs.push(rescuedGlyphs[ri]);
        }

        if (dedupGlyphs.length >= 2) {
          if (onProgress) onProgress(`Identificando ${dedupGlyphs.length} letras a ${gSize}×${gSize} (Modelo 2)…`);
          const fusedPreds = await this.classifyBatch(dedupGlyphs, Math.max(topK, 5), 64, onProgress);
          const fMedH = medianOf(dedupBoxes.map((b) => b.h)) || segC.medianH || 28;
          chosen = {
            pol: firstPol,
            seg: { ...segC, boxes: dedupBoxes, medianH: fMedH },
            glyphs: dedupGlyphs,
            bmap: dedupBoxes.map((_, idx) => ({ boxIdx: idx, gIdx: idx })),
            preds: fusedPreds,
            validCount: fusedPreds.filter((p) => !p.isNoise).length,
          };
        } else {
          chosen = await evalPolarity(firstPol, false);
        }
      } else if (polarityOpt === "auto") {
        const firstPol = pilotPol;
        const secondPol = firstPol === "dark" ? "light" : "dark";
        const res1 = await evalPolarity(firstPol);
        const allowFallback =
          firstPol === "dark" && medGrayInner >= 120
            ? res1.validCount < 5
            : res1.validCount < 12;
        if (!allowFallback) {
          chosen = res1;
        } else {
          const res2 = await evalPolarity(secondPol);
          if (firstPol === "dark" && medGrayInner >= 120) {
            chosen = res2.validCount >= Math.max(16, res1.validCount * 3) ? res2 : res1;
          } else {
            chosen = res2.validCount > res1.validCount ? res2 : res1;
          }
        }
      } else {
        chosen = await evalPolarity(polarityOpt);
      }

      const polarityUsed = chosen.pol;
      const seg = chosen.seg;
      const baseGlyphs = chosen.glyphs;
      const baseMap = chosen.bmap;
      const basePreds = chosen.preds;
      let binaryDataUrl = stage3BinaryUrl || (seg && seg.ink.length > 0 ? inkMaskToPreviewDataUrl(seg.ink, workW, workH, 900) : "");
      if (!binaryDataUrl && workW > 0 && workH > 0) {
        const fbGray = this.rgbaToGray(workRgba, workW * workH, polarityUsed);
        const fbInk = this.extractInkMask(fbGray, workW, workH, thresholdC, polarityUsed, removeLines && polarityUsed === "dark", workRgba, true, false, workCv._rotMeta || null);
        binaryDataUrl = inkMaskToPreviewDataUrl(fbInk, workW, workH, 900);
      }

      const buildEmptyTrace = () => ({
        version: usedStage3 || Boolean(stage2Trace) ? "v2" : "v2-fallback",
        stage1: stage1Trace,
        stage2: stage2Trace,
        stage3: stage3Trace,
        stage4: { glyphSize: gSize, glyphCount: baseGlyphs.length, elapsedMs: stage4Ms },
        stage5: { wordCount: 0, confirmedCount: 0, rejectedCount: 0, detectedLang: isAutoLang ? "es" : langModeReq, elapsedMs: 0 },
      });

      if (!seg || seg.boxes.length === 0) {
        return {
          text: "",
          lines: [],
          words: [],
          rejectedBoxes: [],
          rejectedCount: 0,
          polarityUsed,
          detectedLang: isAutoLang ? "es" : langModeReq,
          detectorUsed: Boolean(det),
          glyphSize: gSize,
          autoRotCw,
          deskewDeg,
          pipelineTrace: buildEmptyTrace(),
          binaryDataUrl,
          workCanvas: workCv,
          workW,
          workH,
          glyphCount: 0,
          elapsedMs: Math.round(performance.now() - t0),
        };
      }

      // Rescate ONNX de letras partidas verticalmente (ej. M de MEJORES cortada por línea verde o H/M/A/N en lápiz tenue):
      // Si dos cajas vecinas muy juntas (gap <= 0.16*h, superposición Y >= 70%) tienen al menos una con _NOISE_ o sim < 0.58,
      // probar su unión en ONNX y fusionar si el carácter unido gana con claridad (>= 0.62 y +0.10 sobre el promedio)!
      const boxMeta = baseMap.map((m) => ({
        box: seg.boxes[m.boxIdx],
        pred: basePreds[m.gIdx],
        arr: baseGlyphs[m.gIdx],
      }));
      boxMeta.sort((a, b) => a.box.x - b.box.x);
      const pairCands = [];
      const pairArrs = [];
      const maxPairs = usedStage3 ? 24 : 36;
      for (let i = 0; i < boxMeta.length; i++) {
        const a = boxMeta[i];
        const aWeak = a.pred.isNoise || a.pred.bestCharSim < 0.62;
        for (let j = i + 1; j < boxMeta.length; j++) {
          const b = boxMeta[j];
          const gap = b.box.x - (a.box.x + a.box.w);
          const maxH = Math.max(a.box.h, b.box.h);
          if (gap > Math.max(12, a.box.h * 0.25)) break;
          if (gap > Math.max(10, maxH * 0.16) || gap < -maxH * 0.20) continue;
          const bWeak = b.pred.isNoise || b.pred.bestCharSim < 0.62;
          const bothNarrowClose =
            gap <= Math.max(8, maxH * 0.14) &&
            a.box.w < maxH * 0.68 &&
            b.box.w < maxH * 0.68 &&
            (a.pred.bestCharSim < 0.74 || b.pred.bestCharSim < 0.74);
          if (!aWeak && !bWeak && !bothNarrowClose) continue;
          const oy = Math.min(a.box.y + a.box.h, b.box.y + b.box.h) - Math.max(a.box.y, b.box.y);
          const minH = Math.max(1, Math.min(a.box.h, b.box.h));
          if (oy / minH < 0.68) continue;
          const nx0 = Math.min(a.box.x, b.box.x);
          const ny0 = Math.min(a.box.y, b.box.y);
          const nx1 = Math.max(a.box.x + a.box.w, b.box.x + b.box.w);
          const ny1 = Math.max(a.box.y + a.box.h, b.box.y + b.box.h);
          const nw = nx1 - nx0;
          const nh = ny1 - ny0;
          if (nw > nh * 1.38 || nh > maxH * 1.30) continue;
          const ids = a.box.compIds && b.box.compIds ? new Set([...a.box.compIds, ...b.box.compIds]) : null;
          const mergedBox = { x: nx0, y: ny0, w: nw, h: nh, area: (a.box.area || 0) + (b.box.area || 0), compIds: ids, usedLocalRgb: Boolean(a.box.usedLocalRgb || b.box.usedLocalRgb), regionId: a.box.regionId, polarity: a.box.polarity };
          let arr = null;
          if (mergedBox.usedLocalRgb || usedStage3) {
            const exM = this.extractLocalBoxGlyph(workRgba, workW, workH, mergedBox, seg.ink, gSize, 14);
            arr = exM ? exM.arr : null;
          } else {
            arr = this.normalizeComponentTo64(seg.ink, seg.labels, workW, mergedBox, gSize, 14);
          }
          if (arr) {
            pairCands.push({ i, j, mergedBox, arr, strict: !aWeak && !bWeak });
            pairArrs.push(arr);
          }
          if (pairArrs.length >= maxPairs) break;
        }
        if (pairArrs.length >= maxPairs) break;
      }

      const mergedOut = new Set();
      const rescuedList = [];
      if (pairArrs.length > 0) {
        const pairPreds = await this.classifyBatch(pairArrs, Math.max(topK, 5), 64);
        for (let k = 0; k < pairCands.length; k++) {
          const pc = pairCands[k];
          if (mergedOut.has(pc.i) || mergedOut.has(pc.j)) continue;
          const mp = pairPreds[k];
          if (mp.isNoise) continue;
          const sA = boxMeta[pc.i].pred.isNoise ? 0.25 : boxMeta[pc.i].pred.bestCharSim;
          const sB = boxMeta[pc.j].pred.isNoise ? 0.25 : boxMeta[pc.j].pred.bestCharSim;
          const needSim = pc.strict
            ? Math.max(0.68, (sA + sB) * 0.5 + 0.11, Math.max(sA, sB) + 0.03)
            : Math.max(0.65, (sA + sB) * 0.5 + 0.11);
          if (mp.bestCharSim >= needSim) {
            mergedOut.add(pc.i);
            mergedOut.add(pc.j);
            rescuedList.push({ box: pc.mergedBox, pred: mp, arr: pc.arr });
          }
        }
      }

      const finalMeta = [];
      for (let i = 0; i < boxMeta.length; i++) {
        if (!mergedOut.has(i)) finalMeta.push(boxMeta[i]);
      }
      for (const r of rescuedList) finalMeta.push(r);

      // Partición de pares estrechos pegados guiada por similitud ONNX (05, 04, 01, 03, 07: RO, YE, IO, ME, RC, AT, UB, IC, AR):
      // Letras anchas limpias (M, W, O, N) obtienen sim>=0.78 y JAMÁS se tocan; topa en <=64 recortes (1 solo lote ONNX!)
      // ordenando primero por menor similitud, y exige box.h <= 1.65*medianH (evita partir íconos altos como `!` en cartel!).
      const tightSplitPlans = [];
      const tightSplitArrs = [];
      const MAX_TIGHT_ARRS = 144;

      const buildRelaxedCuts = (box, refH, kParts) => {
        const bw = box.w;
        const bh = box.h;
        const inkCol = new Float32Array(bw);
        const spanCol = new Float32Array(bw);
        const normH = Math.max(12, Math.min(bh, refH * 1.15));
        for (let x = 0; x < bw; x++) {
          let sum = 0, topY = bh, botY = -1;
          for (let y = 0; y < bh; y++) {
            const idx = (box.y + y) * workW + (box.x + x);
            if ((!box.compIds || box.compIds.has(seg.labels[idx])) && seg.ink[idx] > 0) {
              sum += seg.ink[idx] / 255.0;
              if (y < topY) topY = y;
              if (y > botY) botY = y;
            }
          }
          inkCol[x] = sum / normH;
          spanCol[x] = botY >= topY ? Math.min(1.5, (botY - topY + 1) / normH) : 0;
        }
        const cost = new Float32Array(bw);
        for (let x = 0; x < bw; x++) {
          const c0 = 0.65 * inkCol[x] + 0.35 * spanCol[x];
          const l = x > 0 ? 0.65 * inkCol[x - 1] + 0.35 * spanCol[x - 1] : c0;
          const r = x + 1 < bw ? 0.65 * inkCol[x + 1] + 0.35 * spanCol[x + 1] : c0;
          cost[x] = (l + 2 * c0 + r) * 0.25;
        }

        const minSeg = Math.max(4, Math.floor(refH * 0.22));
        const maxTightCost = bw < refH * 1.35 ? 0.56 : 0.72;
        const cuts = [0];
        if (kParts === 2) {
          const lo = minSeg;
          const hi = bw - minSeg;
          if (lo >= hi) return null;
          const center = bw * 0.5;
          let bestX = lo, bestV = Infinity;
          for (let x = lo; x <= hi; x++) {
            const v = cost[x] + Math.abs(x - center) * 0.0012;
            if (v < bestV) { bestV = v; bestX = x; }
          }
          if (cost[bestX] > maxTightCost) return null;
          cuts.push(bestX);
        } else {
          for (let k = 1; k < kParts; k++) {
            const center = Math.round((k * bw) / kParts);
            const margin = Math.max(4, Math.round((bw / kParts) * 0.42));
            const lo = Math.max(cuts[cuts.length - 1] + minSeg, center - margin);
            const hi = Math.min(bw - minSeg * (kParts - k), center + margin);
            if (lo >= hi) return null;
            let bestX = lo, bestV = Infinity;
            for (let x = lo; x <= hi; x++) {
              const v = cost[x] + Math.abs(x - center) * 0.0018;
              if (v < bestV) { bestV = v; bestX = x; }
            }
            if (cost[bestX] > maxTightCost) return null;
            cuts.push(bestX);
          }
        }
        cuts.push(bw);

        const subs = [];
        for (let i = 0; i < cuts.length - 1; i++) {
          const sx = cuts[i];
          const sw = cuts[i + 1] - sx;
          if (sw < 4) return null;
          let sMinY = bh, sMaxY = -1, sArea = 0;
          for (let ly = 0; ly < bh; ly++) {
            const ro = (box.y + ly) * workW + (box.x + sx);
            for (let lx = 0; lx < sw; lx++) {
              const idx = ro + lx;
              if ((!box.compIds || box.compIds.has(seg.labels[idx])) && seg.ink[idx] > 0) {
                sArea++;
                if (ly < sMinY) sMinY = ly;
                if (ly > sMaxY) sMaxY = ly;
              }
            }
          }
          if (sMaxY < sMinY || sArea < 12) return null;
          const sh = sMaxY - sMinY + 1;
          if (sh < 7) return null;
          subs.push({ x: box.x + sx, y: box.y + sMinY, w: sw, h: sh, area: sArea, compIds: box.compIds });
        }
        return subs.length === kParts ? subs : null;
      };

      const tightOrder = [];
      const pageHRef = seg.medianH || 28;
      // Corte estrecho guiado por similitud ONNX (hasta 128 recortes) como refuerzo post-Etapa 3
      for (let idx = 0; idx < finalMeta.length; idx++) {
        const entry = finalMeta[idx];
        const box = entry.box;
        const pred = entry.pred;
        const refH = Math.max(12, Math.min(pageHRef * 1.35, box.h));
        const wRat = box.w / refH;
        const unsplitSim = pred.isNoise ? 0.30 : pred.bestCharSim;
        if (!pred.isNoise && pred.bestCharSim >= 0.74 && wRat < 1.50) continue;
        if (!pred.isNoise && pred.bestCharSim >= 0.78) continue;
        if (box.usedLocalRgb) continue;
        if (box.polarity && box.polarity !== polarityUsed) continue;
        if (box.h > pageHRef * 1.65) continue;
        const allowWide = wRat >= 1.50 && unsplitSim < 0.78;
        const allowMid = wRat >= 1.10 && unsplitSim < 0.72;
        const allowTight = wRat >= 0.88 && unsplitSim < 0.58;
        if (wRat > 2.45 || (!allowWide && !allowMid && !allowTight)) continue;
        tightOrder.push({ idx, refH, wRat, unsplitSim });
      }
      tightOrder.sort((a, b) => a.unsplitSim - b.unsplitSim);

      for (const cand of tightOrder) {
        if (tightSplitArrs.length >= MAX_TIGHT_ARRS) break;
        const entry = finalMeta[cand.idx];
        const box = entry.box;
        const variants = [];
        const p2 = buildRelaxedCuts(box, cand.refH, 2);
        if (p2) variants.push(p2);
        if (cand.wRat >= 1.45) {
          const p3 = buildRelaxedCuts(box, cand.refH, 3);
          if (p3) variants.push(p3);
        }
        if (variants.length === 0) continue;

        const planVars = [];
        for (const subs of variants) {
          if (tightSplitArrs.length + subs.length > MAX_TIGHT_ARRS) break;
          const items = [];
          let okAll = true;
          for (const sb of subs) {
            const arr = this.normalizeComponentTo64(seg.ink, seg.labels, workW, sb, gSize, 14);
            if (!arr) { okAll = false; break; }
            items.push({ box: sb, arr, arrIdx: tightSplitArrs.length + items.length });
          }
          if (okAll && items.length === subs.length) {
            for (const it of items) tightSplitArrs.push(it.arr);
            planVars.push(items);
          }
        }
        if (planVars.length > 0) {
          tightSplitPlans.push({ metaIdx: cand.idx, unsplitSim: cand.unsplitSim, planVars });
        }
      }

      const splitReplacements = new Map();
      if (tightSplitArrs.length > 0) {
        const splitPreds = await this.classifyBatch(tightSplitArrs, Math.max(topK, 5), 64, onProgress);
        for (const plan of tightSplitPlans) {
          let bestVar = null;
          let bestAdjSim = -Infinity;
          for (const items of plan.planVars) {
            let ok = true;
            let sumSim = 0;
            const built = [];
            for (const it of items) {
              const cp = splitPreds[it.arrIdx];
              if (!cp || cp.isNoise || cp.bestCharSim < this.minCharSim) { ok = false; break; }
              sumSim += cp.bestCharSim;
              built.push({ box: { ...it.box, _tightSplit: true }, pred: cp, arr: it.arr });
            }
            if (!ok) continue;
            const meanSim = sumSim / built.length;
            // Leve preferencia a 2-way salvo que 3-way gane al menos +0.03 en similitud promedio
            const adjSim = built.length === 3 ? meanSim - 0.03 : meanSim;
            if (meanSim > plan.unsplitSim + 0.07 && adjSim > bestAdjSim) {
              bestAdjSim = adjSim;
              bestVar = built;
            }
          }
          if (bestVar) splitReplacements.set(plan.metaIdx, bestVar);
        }
      }

      const resolvedMeta = [];
      for (let i = 0; i < finalMeta.length; i++) {
        const rep = splitReplacements.get(i);
        if (rep) {
          for (const child of rep) resolvedMeta.push(child);
        } else {
          resolvedMeta.push(finalMeta[i]);
        }
      }

      const cleanBoxes = [];
      const rejectedBoxes = [];
      const basePredByKey = new Map();
      const baseArrByKey = new Map();

      for (const entry of resolvedMeta) {
        const box = entry.box;
        const pred = entry.pred;
        const key = `${box.x},${box.y},${box.w},${box.h}`;
        const isWide = box.w > Math.min(seg.medianH, box.h) * 1.08;
        if (pred.isNoise && !isWide) {
          rejectedBoxes.push({
            x: box.x,
            y: box.y,
            w: box.w,
            h: box.h,
            noiseSim: pred.noiseSim,
            bestCharSim: pred.bestCharSim,
          });
        } else {
          cleanBoxes.push(box);
          basePredByKey.set(key, pred);
          baseArrByKey.set(key, entry.arr);
        }
      }

      if (cleanBoxes.length === 0) {
        const emptyTrace = buildEmptyTrace();
        emptyTrace.stage5.rejectedCount = rejectedBoxes.length;
        return {
          text: "",
          lines: [],
          words: [],
          rejectedBoxes,
          rejectedCount: rejectedBoxes.length,
          polarityUsed,
          detectedLang: isAutoLang ? "es" : langModeReq,
          detectorUsed: Boolean(det),
          glyphSize: gSize,
          autoRotCw,
          deskewDeg,
          pipelineTrace: emptyTrace,
          binaryDataUrl,
          workCanvas: workCv,
          workW,
          workH,
          glyphCount: 0,
          elapsedMs: Math.round(performance.now() - t0),
        };
      }

      // 3. Agrupar cajas limpias en renglones curvos y palabras (con afinidad de Etapa 3!)
      const t5Start = performance.now();
      const groupedLines = this.groupIntoLinesAndWords(cleanBoxes, seg.medianH, det);

      // 4. Clasificar en lote solo los cortes reales (con valle profundo)
      const extraGlyphs = [];
      const extraKeyToIdx = new Map();

      const rawWordPlans = [];
      for (let li = 0; li < groupedLines.length; li++) {
        const lineMedH = groupedLines[li].lineMedH;
        for (const wBoxes of groupedLines[li].words) {
          const boxSplitLists = [];
          for (const box of wBoxes) {
            const bKey = `${box.x},${box.y},${box.w},${box.h}`;
            const bPred = basePredByKey.get(bKey);
            const skipSplit =
              box._tightSplit ||
              (usedStage3 && box.stage3Processed && (box.w <= lineMedH * 1.18 || (bPred && !bPred.isNoise && bPred.bestCharSim >= 0.72))) ||
              (bPred && !bPred.isNoise && bPred.bestCharSim >= 0.78 && box.w <= lineMedH * 1.48) ||
              (box.fromDetector && bPred && !bPred.isNoise && bPred.bestCharSim >= 0.68 && box.w <= lineMedH * 1.55);
            const boxOpts = skipSplit ? [[box]] : this.findSplitVariants(seg.ink, seg.labels, workW, box, lineMedH);
            const mappedOpts = [];
            for (const opt of boxOpts) {
              const items = [];
              for (const sb of opt) {
                const key = `${sb.x},${sb.y},${sb.w},${sb.h}`;
                if (basePredByKey.has(key)) {
                  items.push({ box: sb, key, isExtra: false });
                } else {
                  if (!extraKeyToIdx.has(key)) {
                    const arr = this.normalizeComponentTo64(seg.ink, seg.labels, workW, sb, gSize, 14);
                    if (!arr) continue;
                    extraKeyToIdx.set(key, { idx: extraGlyphs.length, arr });
                    extraGlyphs.push(arr);
                  }
                  items.push({ box: sb, key, isExtra: true });
                }
              }
              if (items.length > 0) mappedOpts.push(items);
            }
            if (mappedOpts.length > 0) boxSplitLists.push({ origBox: box, opts: mappedOpts });
          }
          if (boxSplitLists.length > 0) rawWordPlans.push({ lineIndex: li, lineMedH, boxSplitLists });
        }
      }

      const extraPreds = extraGlyphs.length
        ? await this.classifyBatch(extraGlyphs, Math.max(topK, 5), 64, onProgress)
        : [];

      const getPredAndArr = (item) => {
        if (!item.isExtra) {
          return { pred: basePredByKey.get(item.key), arr: baseArrByKey.get(item.key) };
        }
        const info = extraKeyToIdx.get(item.key);
        return { pred: extraPreds[info.idx], arr: info.arr };
      };

      const scoreBoxOptVisual = (items, origBox, lineMedH) => {
        let sum = 0;
        let valid = 0;
        for (const it of items) {
          const pa = getPredAndArr(it);
          if (!pa.pred) continue;
          if (pa.pred.isNoise) sum -= 0.40;
          else { valid++; sum += pa.pred.bestCharSim; }
        }
        if (valid === 0) return -5;
        const avgSim = sum / items.length;
        const asp = origBox.w / Math.max(12, Math.min(lineMedH * 1.3, origBox.h));
        let geomPen = 0;
        if (items.length === 1 && asp > 1.75) geomPen = (asp - 1.75) * 0.45;
        if (items.length > 1 && asp / items.length < 0.30) geomPen = 0.25;
        return avgSim - geomPen;
      };

      const decOptsBase = { beamWidth, bigramWeight, langMode, topK };
      const prelimWords = [];

      for (const plan of rawWordPlans) {
        const prunedLists = plan.boxSplitLists.map(({ origBox, opts }) => {
          if (opts.length <= 1) return { origBox, opts };
          const scored = opts.map((items) => ({
            items,
            vis: scoreBoxOptVisual(items, origBox, plan.lineMedH),
          }));
          scored.sort((a, b) => b.vis - a.vis);
          const kept = [scored[0].items];
          if (scored.length > 1 && scored[1].vis >= scored[0].vis - 0.28) kept.push(scored[1].items);
          return { origBox, opts: kept };
        });

        let wordVars = [{ label: "Estándar", items: [], visAcc: 0, splits: 0 }];
        for (const { origBox, opts } of prunedLists) {
          const nextVars = [];
          for (const v of wordVars) {
            for (const opt of opts) {
              const vs = scoreBoxOptVisual(opt, origBox, plan.lineMedH);
              const isSplit = opt.length > 1;
              const nextSplits = v.splits + (isSplit ? 1 : 0);
              const lbl = opts.length > 1 ? (isSplit ? `Corte (${opt.length} partes)` : "Letra entera") : v.label;
              nextVars.push({
                label: nextSplits > 0 ? (opts.length > 1 ? lbl : v.label) : "Estándar",
                items: [...v.items, ...opt],
                visAcc: v.visAcc + vs,
                splits: nextSplits,
              });
            }
          }
          nextVars.sort((a, b) => b.visAcc - a.visAcc);
          wordVars = nextVars.slice(0, 4);
        }

        let bestChoice = null;
        const hypSummary = [];

        for (const variant of wordVars) {
          const validItems = [];
          for (const it of variant.items) {
            const pa = getPredAndArr(it);
            if (!pa.pred || pa.pred.isNoise) continue;
            validItems.push({ ...it, pred: pa.pred, arr: pa.arr });
          }
          if (validItems.length === 0) continue;

          const dec = this.decodeWord(
            validItems.map((it) => it.pred),
            decOptsBase
          );
          const topCand = dec.winner || dec.confirmed[0] || dec.raw[0];
          if (!topCand) continue;
          const L = validItems.length;
          const perVis = topCand.visualScore / L;
          const perTrans = topCand.transScore / (L + 1);
          const dictTerm = topCand.isConfirmed
            ? (L === 1 ? 0.35 : (topCand.isCore ? 0.85 : 0.65) + Math.min(0.65, (topCand.freqBonus || 0) * 0.14))
            : isAllDigits(topCand.word) && L >= 2
            ? 0.45
            : 0;
          const compScore = perVis + bigramWeight * perTrans + dictTerm;

          hypSummary.push({
            label: `${variant.label} (${L} letras)`,
            word: topCand.word,
            isConfirmed: Boolean(topCand.isConfirmed),
            score: Number(topCand.score.toFixed(2)),
            normScore: Number(compScore.toFixed(2)),
          });

          if (!bestChoice || compScore > bestChoice.compScore) {
            bestChoice = { compScore, topCand, dec, validItems, hypIdx: hypSummary.length - 1 };
          }
        }

        if (!bestChoice) continue;
        prelimWords.push({
          lineIndex: plan.lineIndex,
          lineMedH: plan.lineMedH,
          validItems: bestChoice.validItems,
          dec: bestChoice.dec,
          hypSummary,
          hypIdx: bestChoice.hypIdx,
        });
      }

      // 6. Detección automática de idioma (langModeReq === "auto") o consistencia en modo "both"
      let effectiveLang = langMode;
      let langPrior = null;
      if (isAutoLang) {
        const shortEnStop = new Set(["OF", "THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT", "ARE", "WAS", "NOT", "YOUR", "ALL", "NEW", "BY", "TO"]);
        const shortEsStop = new Set(["DE", "EN", "AL", "DEL", "CON", "POR", "SIN", "EL", "LA", "LOS", "LAS", "QUE", "PARA", "UNA", "UNO", "COMO", "PERO", "SUS", "MAS", "SON", "FUE", "SER", "VER", "SOL", "MES", "DIA", "MUY", "TODO", "CADA"]);
        let esScore = 0, enScore = 0, esHits = 0, enHits = 0;
        for (const pw of prelimWords) {
          const w = pw.dec.winner;
          if (!w || !w.isConfirmed) continue;
          const up = w.word;
          if (up.length === 2 || up.length === 3) {
            if (shortEnStop.has(up) && !shortEsStop.has(up)) { enScore += 1.6; enHits += 0.6; continue; }
            if (shortEsStop.has(up) && !shortEnStop.has(up)) { esScore += 1.6; esHits += 0.6; continue; }
            if (up.length === 2) continue;
          }
          if (up.length < 3) continue;
          const hasEs = w.sources.includes("ES");
          const hasEn = w.sources.includes("EN");
          const wt = up.length * (0.6 + (w.rawFreq || 0));
          if (hasEs && !hasEn) { esScore += wt; esHits++; }
          else if (hasEn && !hasEs) { enScore += wt; enHits++; }
        }
        // Si preliminarmente hay pocas palabras sueltas (ej. hoja con palabras pegadas), desempatar rápido con Viterbi ES vs EN (<8 ms)
        if (esHits + enHits < 4 && prelimWords.length > 0) {
          const byLineTmp = new Map();
          for (const pw of prelimWords) {
            if (!byLineTmp.has(pw.lineIndex)) byLineTmp.set(pw.lineIndex, []);
            byLineTmp.get(pw.lineIndex).push(pw);
          }
          const scoreLangQuick = (lm) => {
            let sc = 0, hits = 0;
            const dOpts = { ...decOptsBase, langMode: lm, langPrior: null };
            let linesChecked = 0;
            for (const row of byLineTmp.values()) {
              if (linesChecked++ >= 6) break;
              const lItems = [];
              for (const pw of row) for (const it of pw.validItems) lItems.push(it);
              lItems.sort((a, b) => a.box.x - b.box.x);
              const parts = this.decodeLineViterbi(lItems, row[0]?.lineMedH || seg.medianH || 28, dOpts, det);
              for (const p of parts) {
                const w = p.dec.winner;
                if (w && w.isConfirmed && w.word.length >= 3) {
                  sc += w.word.length * (w.isCore ? 1.3 : 0.7) * (0.6 + (w.rawFreq || 0));
                  hits++;
                }
              }
            }
            return { sc, hits };
          };
          const qEs = scoreLangQuick("es");
          const qEn = scoreLangQuick("en");
          esScore += qEs.sc; esHits += qEs.hits;
          enScore += qEn.sc; enHits += qEn.hits;
        }
        if (enHits >= 1.5 && enScore > esScore * 1.40) {
          effectiveLang = "en";
        } else if (esHits >= 1.5 && enHits >= 1.5 && Math.min(esScore, enScore) > Math.max(esScore, enScore) * 0.35) {
          effectiveLang = "both";
          langPrior = esScore >= enScore ? { es: 0.35, en: -0.25 } : { es: -0.25, en: 0.35 };
        } else if (esHits > 0) {
          effectiveLang = "es";
        } else if (enHits >= 1) {
          effectiveLang = "en";
        } else {
          effectiveLang = "both";
          langPrior = { es: 0.35, en: -0.25 };
        }
        if (effectiveLang !== langMode) {
          for (const pw of prelimWords) {
            pw.dec = this.decodeWord(
              pw.validItems.map((it) => it.pred),
              { ...decOptsBase, langMode: effectiveLang, langPrior }
            );
          }
        }
      } else if (langMode === "both" && prelimWords.length >= 4) {
        let esOnly = 0, enOnly = 0;
        for (const pw of prelimWords) {
          const w = pw.dec.winner;
          if (!w || !w.isConfirmed || w.word.length < 3) continue;
          const hasEs = w.sources.includes("ES");
          const hasEn = w.sources.includes("EN");
          if (hasEs && !hasEn) esOnly++;
          else if (hasEn && !hasEs) enOnly++;
        }
        if (esOnly >= 3 && esOnly > enOnly * 2.2) langPrior = { es: 0.55, en: -0.45 };
        else if (enOnly >= 3 && enOnly > esOnly * 2.2) langPrior = { es: -0.45, en: 0.55 };
        if (langPrior) {
          for (const pw of prelimWords) {
            pw.dec = this.decodeWord(
              pw.validItems.map((it) => it.pred),
              { ...decOptsBase, langPrior }
            );
          }
        }
      }

      const finalDecOpts = { ...decOptsBase, langMode: effectiveLang, langPrior };

      // 7. Decodificación Viterbi de renglón completo (Trie virtual 650k ES + priors geométricos suaves) + limpieza de puntuación
      const byLine = new Map();
      for (const pw of prelimWords) {
        if (!byLine.has(pw.lineIndex)) byLine.set(pw.lineIndex, []);
        byLine.get(pw.lineIndex).push(pw);
      }

      // Detección de hoja de práctica de letras aisladas (ej. hoja 22: JJJJJJJJ -> J J J J J J J J)
      let drillTotalGlyphs = 0;
      let drillAdjPairs = 0;
      let drillSameAdjPairs = 0;
      let drillConfCoreGlyphs = 0;
      for (const row of byLine.values()) {
        const lItems = [];
        for (const pw of row) {
          const w = pw.dec.winner;
          if (w && w.isConfirmed && w.isCore && w.word.length >= 3) drillConfCoreGlyphs += pw.validItems.length;
          for (const it of pw.validItems) lItems.push(it);
        }
        lItems.sort((a, b) => a.box.x - b.box.x);
        drillTotalGlyphs += lItems.length;
        for (let k = 1; k < lItems.length; k++) {
          drillAdjPairs++;
          const c0 = lItems[k - 1].pred.topK?.[0]?.char || "";
          const c1 = lItems[k].pred.topK?.[0]?.char || "";
          if (c0 && c0 === c1) drillSameAdjPairs++;
        }
      }
      const sameCharNeighborFrac = drillAdjPairs > 0 ? drillSameAdjPairs / drillAdjPairs : 0;
      const confirmedCoreCharFrac = drillTotalGlyphs > 0 ? drillConfCoreGlyphs / drillTotalGlyphs : 0;
      const isDrillPage = drillTotalGlyphs >= 25 && sameCharNeighborFrac >= 0.28 && confirmedCoreCharFrac < 0.22;

      const refinedPlans = [];
      for (const li of [...byLine.keys()].sort((a, b) => a - b)) {
        const row = byLine.get(li);
        const lh = row[0]?.lineMedH || seg.medianH || 28;

        // Limpieza de puntuación pegada al inicio/fin (ej. SOLO, -> SOLOI, VERDADERO: -> VERDADEROI, "ESCLABIZABAN -> IESCLABIZABAN)
        const trimEdgePunctuation = (pw) => {
          const items = pw.validItems;
          const dec = pw.dec;
          const win = dec.winner;
          if (!win || win.isConfirmed || items.length < 4) return pw;
          const isPunctLike = (it, ch) =>
            it.box.w < lh * 0.36 ||
            it.box.h < lh * 0.56 ||
            ((ch === "I" || ch === "1" || ch === "J" || ch === "L") && it.box.w < lh * 0.42);
          const lastCh = win.word[win.word.length - 1];
          if (isPunctLike(items[items.length - 1], lastCh)) {
            const sub = items.slice(0, -1);
            const subDec = this.decodeWord(sub.map((it) => it.pred), finalDecOpts);
            const sw = subDec.winner;
            if (sw && sw.isConfirmed && (sw.isCore || sw.word.length >= 5)) {
              const rb = items[items.length - 1].box;
              rejectedBoxes.push({ x: rb.x, y: rb.y, w: rb.w, h: rb.h, noiseSim: items[items.length - 1].pred.noiseSim, bestCharSim: items[items.length - 1].pred.bestCharSim });
              return { ...pw, validItems: sub, dec: subDec, hypSummary: null, hypIdx: 0 };
            }
          }
          const firstCh = win.word[0];
          if (isPunctLike(items[0], firstCh)) {
            const sub = items.slice(1);
            const subDec = this.decodeWord(sub.map((it) => it.pred), finalDecOpts);
            const sw = subDec.winner;
            if (sw && sw.isConfirmed && (sw.isCore || sw.word.length >= 5)) {
              const rb = items[0].box;
              rejectedBoxes.push({ x: rb.x, y: rb.y, w: rb.w, h: rb.h, noiseSim: items[0].pred.noiseSim, bestCharSim: items[0].pred.bestCharSim });
              return { ...pw, validItems: sub, dec: subDec, hypSummary: null, hypIdx: 0 };
            }
          }
          return pw;
        };

        // Reunir todos los glifos del renglón en orden X y resolver conjuntamente fronteras y palabras con Viterbi!
        const lineItems = [];
        for (const pw of row) {
          for (const it of pw.validItems) lineItems.push(it);
        }
        lineItems.sort((a, b) => a.box.x - b.box.x);

        // Hoja/renglón de práctica de letras aisladas: emitir cada glifo como token individual
        const charCounts = new Map();
        let lineSameAdj = 0;
        for (let k = 0; k < lineItems.length; k++) {
          const ch = lineItems[k].pred.topK?.[0]?.char || "";
          if (ch) charCounts.set(ch, (charCounts.get(ch) || 0) + 1);
          if (k > 0 && ch && ch === (lineItems[k - 1].pred.topK?.[0]?.char || "")) lineSameAdj++;
        }
        let maxDomChar = 0;
        for (const cnt of charCounts.values()) if (cnt > maxDomChar) maxDomChar = cnt;
        const domCharFrac = lineItems.length > 0 ? maxDomChar / lineItems.length : 0;
        const sameLineNeighborFrac = lineItems.length >= 2 ? lineSameAdj / (lineItems.length - 1) : 0;
        const confirmedCoreWordsOnLine = row.filter((pw) => pw.dec.winner?.isConfirmed && pw.dec.winner?.isCore && pw.dec.winner?.word.length >= 3).length;
        const isDrillLine =
          isDrillPage ||
          (lineItems.length >= 5 && domCharFrac >= 0.58 && confirmedCoreWordsOnLine === 0 && sameLineNeighborFrac >= 0.45);
        if (isDrillLine) {
          for (const it of lineItems) {
            const singleDec = this.decodeWord([it.pred], finalDecOpts);
            refinedPlans.push({
              lineIndex: li,
              lineMedH: lh,
              validItems: [it],
              dec: singleDec,
              hypSummary: null,
              hypIdx: 0,
              _isDrill: true,
            });
          }
          continue;
        }

        // Filtro PRE-Viterbi contra restos planos de renglón (ej. LLIIIIAIIIIIIIIIIII en hoja 13, LLLLLL en 08)
        if (lineItems.length >= 6) {
          let ilCnt = 0;
          let lx0 = Infinity, ly0 = Infinity, lx1 = -Infinity, ly1 = -Infinity;
          const lHs = [];
          for (const it of lineItems) {
            const ch = it.pred.topK?.[0]?.char || "";
            if (ch === "I" || ch === "L" || ch === "1") ilCnt++;
            lHs.push(it.box.h);
            if (it.box.x < lx0) lx0 = it.box.x;
            if (it.box.y < ly0) ly0 = it.box.y;
            if (it.box.x + it.box.w > lx1) lx1 = it.box.x + it.box.w;
            if (it.box.y + it.box.h > ly1) ly1 = it.box.y + it.box.h;
          }
          const lMedH = medianOf(lHs);
          const ilFrac = ilCnt / lineItems.length;
          if (ilFrac >= 0.62 && (lMedH < (seg.medianH || 28) * 0.52 || (lx1 - lx0) / Math.max(1, ly1 - ly0) >= 8.0)) {
            for (const it of lineItems) {
              rejectedBoxes.push({ x: it.box.x, y: it.box.y, w: it.box.w, h: it.box.h, noiseSim: it.pred.noiseSim, bestCharSim: it.pred.bestCharSim });
            }
            continue;
          }
        }

        // Si el renglón ya es 1 sola palabra core confirmada corta (ej. MIS, MEJORES, AMIGOS, RECORDA), conservar sus hipótesis intactas
        if (row.length === 1 && row[0].dec.winner?.isConfirmed && row[0].dec.winner?.isCore && lineItems.length <= 12) {
          refinedPlans.push(row[0]);
          continue;
        }

        const viterbiParts = this.decodeLineViterbi(lineItems, lh, finalDecOpts, det);
        const lineCandidates = [];
        for (const part of viterbiParts) {
          const cand = trimEdgePunctuation({
            lineIndex: li,
            lineMedH: lh,
            validItems: part.items,
            dec: part.dec,
            hypSummary: null,
            hypIdx: 0,
          });
          // Guardia contra restos planos de renglón (ej. LLIIIIAIIIIIIIIIIII en hoja 13, LLLLLL en hoja 08)
          const cw = cand.dec.winner;
          if (cw && !cw.isConfirmed && cw.word.length >= 5) {
            let ilCnt = 0;
            for (let k = 0; k < cw.word.length; k++) {
              const ch = cw.word[k];
              if (ch === "I" || ch === "L" || ch === "1") ilCnt++;
            }
            if (ilCnt / cw.word.length >= 0.72) {
              let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
              for (const it of cand.validItems) {
                if (it.box.x < x0) x0 = it.box.x;
                if (it.box.y < y0) y0 = it.box.y;
                if (it.box.x + it.box.w > x1) x1 = it.box.x + it.box.w;
                if (it.box.y + it.box.h > y1) y1 = it.box.y + it.box.h;
              }
              if ((x1 - x0) / Math.max(1, y1 - y0) >= 4.0) {
                for (const it of cand.validItems) {
                  rejectedBoxes.push({ x: it.box.x, y: it.box.y, w: it.box.w, h: it.box.h, noiseSim: it.pred.noiseSim, bestCharSim: it.pred.bestCharSim });
                }
                continue;
              }
            }
          }
          lineCandidates.push(cand);
        }
        const refinedLine = this._refineLineFuzzyAndMerge(lineCandidates, lh, finalDecOpts, rejectedBoxes);
        for (const cand of refinedLine) refinedPlans.push(cand);
      }

      // 8. Filtro de motas aisladas / bordes (limpia specks de amigos, cartel y bordes de mesa/dedos) + salida final
      const pageMedH = seg.medianH || 28;
      const plansByLine = new Map();
      for (const rp of refinedPlans) {
        if (!plansByLine.has(rp.lineIndex)) plansByLine.set(rp.lineIndex, []);
        plansByLine.get(rp.lineIndex).push(rp);
      }

      // Precomputar centros Y de renglones con palabras core confirmadas (Regla E) + conteo de renglones con palabra larga (Regla F)
      const confirmedLineYs = [];
      let confirmedLongWordLines = 0;
      const keepGeoLabels = new Set(["LONG", "LAT", "SUR", "ESTE", "OESTE", "NORTE", "ROMA", "BSAS"]);
      const stop1Set = new Set(["A", "Y", "O", "E", "I"]);
      for (const lPlans of plansByLine.values()) {
        const hasCore = lPlans.some((rp) => {
          const w = rp.dec.winner;
          return w && w.isConfirmed && w.isCore && w.word.length >= 3;
        });
        const hasLongAlpha = lPlans.some((rp) => {
          const w = rp.dec.winner;
          return w && w.isConfirmed && w.word.length >= 4 && /^[A-ZÑ]+$/.test(w.word);
        });
        if (hasLongAlpha) confirmedLongWordLines++;
        if (!hasCore) continue;
        let minY = workH, maxY = 0;
        for (const rp of lPlans) {
          for (const it of rp.validItems) {
            if (it.box.y < minY) minY = it.box.y;
            if (it.box.y + it.box.h > maxY) maxY = it.box.y + it.box.h;
          }
        }
        if (maxY >= minY) confirmedLineYs.push((minY + maxY) * 0.5);
      }

      const filteredPlans = [];
      for (const li of [...plansByLine.keys()].sort((a, b) => a - b)) {
        const lPlans = plansByLine.get(li);
        let lineGlyphs = 0;
        let lineMaxH = 0;
        const lineHs = [];
        let lineSimSum = 0;
        let lineDetRegSum = 0;
        let lineMinX = workW, lineMaxX = 0, lineMinY = workH, lineMaxY = 0;
        let hasCoreConfirmed = false;

        for (const rp of lPlans) {
          const w = rp.dec.winner;
          if (w && w.isConfirmed && w.isCore && w.word.length >= 3) hasCoreConfirmed = true;
          for (const it of rp.validItems) {
            lineGlyphs++;
            lineHs.push(it.box.h);
            if (it.box.h > lineMaxH) lineMaxH = it.box.h;
            lineSimSum += it.pred.bestCharSim || 0;
            lineDetRegSum += it.box.detReg || 0;
            if (it.box.x < lineMinX) lineMinX = it.box.x;
            if (it.box.x + it.box.w > lineMaxX) lineMaxX = it.box.x + it.box.w;
            if (it.box.y < lineMinY) lineMinY = it.box.y;
            if (it.box.y + it.box.h > lineMaxY) lineMaxY = it.box.y + it.box.h;
          }
        }
        const lineMedH = medianOf(lineHs);
        const lineMeanSim = lineGlyphs > 0 ? lineSimSum / lineGlyphs : 0;
        const lineMeanDetReg = lineGlyphs > 0 ? lineDetRegSum / lineGlyphs : 0;
        const nearTopBot = lineMinY < workH * 0.11 || lineMaxY > workH * 0.87;
        const nearAnyEdge = nearTopBot || lineMinX < workW * 0.08 || lineMaxX > workW * 0.92;

        // Proteger renglones multi-escala reales confirmados por Etapa 2/3 o Modelo 1 (ej. dígitos SUBE, H. G. WELLS, subtítulos EL HOMBRE!)
        // sin proteger motas/dedos en los bordes superior/inferior (ej. FEJ en amigos o dedos en 09)
        const protectedMultiScale =
          Boolean(det || usedStage3) && !nearTopBot && lineGlyphs >= 4 && lineMeanDetReg >= 0.68 && lineMeanSim >= 0.64;

        // Regla A: renglón diminuto (medH < 46% de dominantH, o maxH < 58% con <=6 glifos en bordes/baja sim) — limpia O M 2I A en amigos!
        const dropTinyLine =
          trimBorders &&
          !protectedMultiScale &&
          ((lineMedH < pageMedH * 0.46 && (!hasCoreConfirmed || lineMeanSim < 0.68)) ||
            (lineGlyphs <= 6 && lineMaxH < pageMedH * 0.58 && !hasCoreConfirmed && (nearTopBot || lineMeanSim < 0.72)));

        // Regla B: renglón solitario de 1 sola letra (mota de reflejo, borde de cartel, residuo de margen)
        const dropSoloCharLine =
          trimBorders &&
          lPlans.length === 1 &&
          lineGlyphs === 1 &&
          (lineMaxH < pageMedH * 0.68 || lineMeanSim < 0.76 || nearAnyEdge);

        // Regla E: renglón corto de <=2 glifos no confirmados aislado verticalmente (llaves/flechas/ruido geométrico en 08, 03, 01)
        const lineMidY = (lineMinY + lineMaxY) * 0.5;
        const dropIsolatedNoiseLine =
          trimBorders &&
          !isDrillPage &&
          !hasCoreConfirmed &&
          lineGlyphs <= 2 &&
          lineMeanSim < 0.72 &&
          confirmedLineYs.length > 0 &&
          !confirmedLineYs.some((cy) => Math.abs(cy - lineMidY) <= pageMedH * 1.8);

        // Regla F: renglón suelto de cálculos/fórmulas (ej. hoja 08: "I 3", "X 17 I", "E 7 V", "LI 2J E 8 E 9")
        let dropMathScratchLine = false;
        if (trimBorders && !isDrillPage && confirmedLongWordLines >= 2 && lineGlyphs <= 16) {
          let hasProtWord = false;
          let digitChars = 0;
          let singleCharNonStopGlyphs = 0;
          for (const rp of lPlans) {
            const w = rp.dec.winner;
            const wt = w?.word || "";
            if (keepGeoLabels.has(wt) || (w && w.isConfirmed && wt.length >= 4 && /^[A-ZÑ]+$/.test(wt))) {
              hasProtWord = true;
              break;
            }
            for (let ci = 0; ci < wt.length; ci++) {
              if (isDigitChar(wt[ci])) digitChars++;
            }
            if (rp.validItems.length === 1 && wt.length === 1 && !stop1Set.has(wt) && !isDigitChar(wt)) {
              singleCharNonStopGlyphs++;
            }
          }
          if (!hasProtWord) {
            const tokCount = lPlans.length;
            const avgTokLen = lineGlyphs / Math.max(1, tokCount);
            const mathFrac = (digitChars + singleCharNonStopGlyphs) / Math.max(1, lineGlyphs);
            dropMathScratchLine =
              mathFrac >= 0.50 && (digitChars >= 2 || (tokCount >= 2 && avgTokLen <= 2.2 && lineMeanSim < 0.78));
          }
        }

        if (dropTinyLine || dropSoloCharLine || dropIsolatedNoiseLine || dropMathScratchLine) {
          for (const rp of lPlans) {
            for (const it of rp.validItems) {
              rejectedBoxes.push({
                x: it.box.x,
                y: it.box.y,
                w: it.box.w,
                h: it.box.h,
                noiseSim: it.pred.noiseSim,
                bestCharSim: it.pred.bestCharSim,
              });
            }
          }
          continue;
        }
        // Regla C: Limpiar reflejo/mota aislada de 1 carácter sin diccionario al borde de un renglón confirmado corto (ej. brillo "7" tras MIS en amigos)
        for (let pi = 0; pi < lPlans.length; pi++) {
          const rp = lPlans[pi];
          const w = rp.dec.winner;
          if (
            trimBorders &&
            lPlans.length >= 2 &&
            hasCoreConfirmed &&
            (pi === 0 || pi === lPlans.length - 1) &&
            rp.validItems.length === 1 &&
            w &&
            !w.isConfirmed
          ) {
            const it = rp.validItems[0];
            const nbr = pi === 0 ? lPlans[1] : lPlans[lPlans.length - 2];
            const nFirst = nbr.validItems[0].box;
            const nLast = nbr.validItems[nbr.validItems.length - 1].box;
            const gap = pi === 0 ? nFirst.x - (it.box.x + it.box.w) : it.box.x - (nLast.x + nLast.w);
            const weakGlare = (it.pred.bestCharSim || 0) < 0.64 && (gap > lineMedH * 0.65 || it.box.h < lineMedH * 0.78);
            if (weakGlare) {
              rejectedBoxes.push({
                x: it.box.x,
                y: it.box.y,
                w: it.box.w,
                h: it.box.h,
                noiseSim: it.pred.noiseSim,
                bestCharSim: it.pred.bestCharSim,
              });
              continue;
            }
          }
          // Regla D: token huérfano de 1 carácter débil aislado horizontalmente (símbolos/ruido matemático en 08, 03, 01)
          if (trimBorders && !rp._isDrill && rp.validItems.length === 1 && w && !w.isConfirmed) {
            const it = rp.validItems[0];
            if ((it.pred.bestCharSim || 0) < 0.68) {
              const gapLeft =
                pi === 0
                  ? Infinity
                  : it.box.x - (lPlans[pi - 1].validItems[lPlans[pi - 1].validItems.length - 1].box.x + lPlans[pi - 1].validItems[lPlans[pi - 1].validItems.length - 1].box.w);
              const gapRight =
                pi === lPlans.length - 1
                  ? Infinity
                  : lPlans[pi + 1].validItems[0].box.x - (it.box.x + it.box.w);
              if (gapLeft > lineMedH * 1.35 && gapRight > lineMedH * 1.35) {
                rejectedBoxes.push({
                  x: it.box.x,
                  y: it.box.y,
                  w: it.box.w,
                  h: it.box.h,
                  noiseSim: it.pred.noiseSim,
                  bestCharSim: it.pred.bestCharSim,
                });
                continue;
              }
            }
          }
          filteredPlans.push(rp);
        }
      }

      const words = [];
      const lineTexts = new Map();
      for (let wi = 0; wi < filteredPlans.length; wi++) {
        const rp = filteredPlans[wi];
        const wordObj = this.buildWordObject(wi, rp.lineIndex, rp.validItems, rp.dec, rp.hypSummary, rp.hypIdx);
        if (!wordObj) continue;
        delete wordObj._items;
        words.push(wordObj);
        if (!lineTexts.has(rp.lineIndex)) lineTexts.set(rp.lineIndex, []);
        lineTexts.get(rp.lineIndex).push(wordObj.text);
      }

      const lines = [...lineTexts.keys()]
        .sort((a, b) => a - b)
        .map((li) => lineTexts.get(li).join(" "));

      return {
        text: lines.join("\n"),
        lines,
        words,
        rejectedBoxes,
        rejectedCount: rejectedBoxes.length,
        polarityUsed,
        detectedLang: effectiveLang,
        detectorUsed: Boolean(det),
        glyphSize: gSize,
        autoRotCw,
        deskewDeg,
        pipelineTrace: {
          version: usedStage3 ? "v2" : "v2-fallback",
          stage1: stage1Trace,
          stage2: stage2Trace,
          stage3: stage3Trace,
          stage4: {
            glyphSize: gSize,
            glyphCount: baseGlyphs.length,
            elapsedMs: stage4Ms,
          },
          stage5: {
            wordCount: words.length,
            confirmedCount: words.filter((w) => w.isConfirmed).length,
            rejectedCount: rejectedBoxes.length,
            detectedLang: effectiveLang,
            elapsedMs: Math.round(performance.now() - t5Start),
          },
        },
        binaryDataUrl,
        workCanvas: workCv,
        workW,
        workH,
        glyphCount: words.reduce((s, w) => s + w.glyphs.length, 0),
        elapsedMs: Math.round(performance.now() - t0),
      };
    }
  }

  window.HandwareEngine = HandwareEngine;
})();
