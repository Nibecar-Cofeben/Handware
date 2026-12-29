/**
 * Handware v2 — Etapa 3: Divisor dedicado de letras y espacios (letter_splitter.onnx)
 *
 * Arquitectura v2.3 (limpia, rapida y sin duplicados):
 *   1. Calcula mascara limpia + segmentComponents(..., trimBorders=true) UNA SOLA VEZ a pagina
 *      completa por polaridad presente en Etapa 2 (cero ruido de bordes, cero cajas duplicadas!).
 *   2. Filtra las cajas estrictamente dentro de las regiones aprobadas por Etapa 2
 *      (elimina sabanas, dibujos, espirales, mesas, dedos, sopas de letras y minusculas impresas).
 *   3. Rebanando cada region con cajas anchas/pegadas en renglones individuales (~48 px/letra),
 *      corre Etapa 3 (letter_splitter.onnx) en hojas empaquetadas (<= 768×512) para:
 *        - Partir cajas pegadas/fusionadas (w >= 1.08 * charH) por el valle vertical real entre
 *          picos de char_center (sin sangrado Voronoi ni sobre-particion de letras finas!).
 *        - Adjuntar afinidad real de palabra (affAfter) entre letras consecutivas del renglon.
 *   4. Normaliza cada glifo al contrato exacto 96×96 de Etapa 4 (handware.onnx intacto).
 */
(() => {
  const TARGET_CHAR_H = 38;
  const MAX_SHEET_W = 768;
  const MAX_SHEET_H = 512;
  const STRIP_GUTTER = 12;

  function roundUp16(v) {
    return Math.max(16, Math.ceil(v / 16) * 16);
  }

  function medianOf(arr) {
    if (!arr || !arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    return s[s.length >> 1];
  }

  function medianBgCss(workRgba, srcW, rx, ry, rw, rh, polarity) {
    const step = Math.max(1, Math.floor(Math.sqrt((rw * rh) / 140)));
    const rs = [], gs = [], bs = [];
    for (let y = ry; y < ry + rh; y += step) {
      const ro = y * srcW;
      for (let x = rx; x < rx + rw; x += step) {
        const p = (ro + x) * 4;
        rs.push(workRgba[p]);
        gs.push(workRgba[p + 1]);
        bs.push(workRgba[p + 2]);
      }
    }
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    const q = polarity === "light" ? 0.25 : 0.78;
    const idx = Math.min(rs.length - 1, Math.floor(rs.length * q));
    return `rgb(${rs[idx] ?? 220},${gs[idx] ?? 220},${bs[idx] ?? 220})`;
  }

  class HandwareSplitterStage {
    constructor() {
      this.session = null;
      this.ready = false;
    }

    async init(modelUrl) {
      try {
        this.session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ["wasm"],
        });
        this.ready = true;
      } catch (err) {
        console.warn("Etapa 3 (letter_splitter.onnx) no disponible:", err);
        this.session = null;
        this.ready = false;
      }
      return this.ready;
    }

    /**
     * Corta una caja ancha/pegada usando los picos de Etapa 3 con guardias estrictas:
     *   - Picos separados >= 0.34 * refH
     *   - Valle real de tinta (minCol <= 0.62 * peakCol)
     *   - Cada sub-caja resultante >= 0.24 * refH de ancho y >= 12 px de area
     */
    _splitBoxByPeaks(mask, labels, fullW, box, peakXs, refH) {
      if (peakXs.length < 2) return [box];
      const sorted = [...peakXs].sort((a, b) => a - b);
      // Filtrar picos demasiado cercanos (< 0.28 * refH)
      const filtered = [sorted[0]];
      const minGap = Math.max(6, refH * 0.28);
      for (let i = 1; i < sorted.length; i++) {
        if (sorted[i] - filtered[filtered.length - 1] >= minGap) filtered.push(sorted[i]);
      }
      if (filtered.length < 2) return [box];

      const bw = box.w;
      const bh = box.h;
      const inkCol = new Float32Array(bw);
      let maxCol = 0;
      for (let x = 0; x < bw; x++) {
        let sum = 0;
        for (let y = 0; y < bh; y++) {
          const idx = (box.y + y) * fullW + (box.x + x);
          if ((!box.compIds || (labels && box.compIds.has(labels[idx]))) && mask[idx] > 20) sum += mask[idx];
        }
        inkCol[x] = sum;
        if (sum > maxCol) maxCol = sum;
      }
      if (maxCol < 1) return [box];

      const minSegW = Math.max(4, Math.floor(refH * 0.18));
      const cuts = [0];
      for (let i = 0; i + 1 < filtered.length; i++) {
        const mid = (filtered[i] + filtered[i + 1]) * 0.5 - box.x;
        const halfWin = Math.max(3, Math.round((filtered[i + 1] - filtered[i]) * 0.30));
        const lo = Math.max(cuts[cuts.length - 1] + minSegW, Math.floor(mid - halfWin));
        const hi = Math.min(bw - minSegW * (filtered.length - 1 - i), Math.ceil(mid + halfWin));
        if (lo >= hi) continue;
        let bestX = Math.round(mid), bestV = Infinity, bestInk = Infinity;
        for (let x = lo; x <= hi; x++) {
          const v = inkCol[x] + Math.abs(x - mid) * 1.5;
          if (v < bestV) {
            bestV = v;
            bestInk = inkCol[x];
            bestX = x;
          }
        }
        // Etapa 4 verifica cada propuesta de corte (protegiendo M/W/Ñ/H/A limpias), por lo que permitimos valles más someros
        const maxRatio = bw >= refH * 1.32 ? 0.84 : 0.74;
        if (bestInk <= maxCol * maxRatio && bestX > cuts[cuts.length - 1] + minSegW - 1 && bestX < bw - minSegW + 1) {
          cuts.push(bestX);
        }
      }
      cuts.push(bw);
      if (cuts.length <= 2) return [box];

      const subs = [];
      for (let i = 0; i < cuts.length - 1; i++) {
        const sx = cuts[i];
        const sw = cuts[i + 1] - sx;
        if (sw < minSegW - 1) return [box];
        let minY = bh, maxY = -1, minX = sw, maxX = -1, area = 0;
        for (let ly = 0; ly < bh; ly++) {
          const ro = (box.y + ly) * fullW + (box.x + sx);
          for (let lx = 0; lx < sw; lx++) {
            const idx = ro + lx;
            if ((!box.compIds || (labels && box.compIds.has(labels[idx]))) && mask[idx] > 20) {
              area++;
              if (ly < minY) minY = ly;
              if (ly > maxY) maxY = ly;
              if (lx < minX) minX = lx;
              if (lx > maxX) maxX = lx;
            }
          }
        }
        if (area >= 12 && maxY >= minY && maxX >= minX) {
          subs.push({
            ...box,
            x: box.x + sx + minX,
            y: box.y + minY,
            w: maxX - minX + 1,
            h: maxY - minY + 1,
            area,
          });
        }
      }
      return subs.length >= 2 ? subs : [box];
    }

    /**
     * Agrupa cajas CC en bandas de renglon limpias (sin duplicar cajas ni aplastar bloques).
     */
    _groupBoxesToLines(boxes) {
      const sorted = [...boxes].sort((a, b) => a.y + a.h * 0.5 - (b.y + b.h * 0.5));
      const lines = [];
      for (const b of sorted) {
        const cy = b.y + b.h * 0.5;
        let best = null, bestDy = Infinity;
        for (const ln of lines) {
          const hRat = Math.max(b.h, ln.medH) / Math.max(1, Math.min(b.h, ln.medH));
          if (hRat > 2.2) continue;
          const dy = Math.abs(cy - ln.cy);
          const tol = Math.max(8, Math.min(ln.medH, b.h) * 0.55);
          if (dy <= tol && dy < bestDy) {
            bestDy = dy;
            best = ln;
          }
        }
        if (best) {
          best.boxes.push(b);
          best.hs.push(b.h);
          best.medH = medianOf(best.hs);
          best.minX = Math.min(best.minX, b.x);
          best.maxX = Math.max(best.maxX, b.x + b.w);
          best.minY = Math.min(best.minY, b.y);
          best.maxY = Math.max(best.maxY, b.y + b.h);
          best.cy = best.boxes.reduce((s, it) => s + it.y + it.h * 0.5, 0) / best.boxes.length;
        } else {
          lines.push({
            boxes: [b],
            hs: [b.h],
            medH: b.h,
            minX: b.x,
            maxX: b.x + b.w,
            minY: b.y,
            maxY: b.y + b.h,
            cy,
          });
        }
      }
      for (const ln of lines) ln.boxes.sort((a, b) => a.x - b.x);
      return lines;
    }

    async splitRegions(workCanvas, regions, engine, opts = {}) {
      if (!this.ready || !this.session || !workCanvas || !regions?.length) return null;
      const t0 = performance.now();
      const thresholdC = opts.thresholdC ?? 9;
      const removeLines = opts.removeLines ?? true;
      const gSize = opts.glyphSize ?? engine.glyphSize ?? 96;
      const thrCtr = opts.thrCtr ?? 0.36;
      const regionStage = opts.regionStage || null;
      const stage2Res = opts.stage2Res || null;

      const srcW = workCanvas.width;
      const srcH = workCanvas.height;
      const workRgba = workCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, srcW, srcH).data;

      // 1. Mascara limpia + segmentComponents(..., trimBorders=true) UNA VEZ por polaridad a pagina completa
      const polSet = new Set(regions.map((r) => r.polarity || "dark"));
      const domPol = polSet.has("dark") ? "dark" : "light";
      const segByPol = new Map();

      for (const pol of polSet) {
        const gr = engine.rgbaToGray(workRgba, srcW * srcH, pol);
        const rmLines = removeLines && pol === "dark";
        const ink = engine.extractInkMask(gr, srcW, srcH, thresholdC, pol, rmLines, workRgba, false, false, opts.rotValidMask || null);
        // edgeSafe=true: Etapa 2 ya filtra bordes/fondos, asi que letras tocando el borde (CERTIFICATE OF COMPLETION) se preservan!
        const seg = engine.segmentComponents(ink, srcW, srcH, true, { edgeSafe: true });
        // Gatear cajas estrictamente a regiones aprobadas por Etapa 2 (margen suave 0.17 para sombras como 20!)
        let filteredBoxes = seg.boxes;
        if (regionStage && stage2Res && stage2Res.regionCount > 0) {
          filteredBoxes = seg.boxes.filter((b) => {
            const check = regionStage.containsBox(stage2Res, b, 0.17);
            return check.ok && (polSet.size === 1 || check.polarity === pol);
          });
        }
        segByPol.set(pol, { pol, ink, labels: seg.labels, boxes: filteredBoxes, medianH: medianOf(filteredBoxes.map((b) => b.h)) || seg.medianH || 28 });
      }

      const domSeg = segByPol.get(domPol);
      const allLines = [];
      for (const [pol, sObj] of segByPol.entries()) {
        const lines = this._groupBoxesToLines(sObj.boxes);
        for (const ln of lines) {
          const totalArea = ln.boxes.reduce((s, b) => s + (b.area || b.w * b.h * 0.35), 0);
          allLines.push({
            ...ln,
            pol,
            ink: sObj.ink,
            labels: sObj.labels,
            charH: Math.max(10, ln.medH),
            totalArea,
            hasWide: ln.boxes.some((b) => b.w >= ln.medH * 0.88),
            peaks: [],
            affSamples: null,
          });
        }
      }

      if (allLines.length === 0) return null;

      // 2. Empaquetar solo renglones reales (sin polvo!) priorizando mayor área de tinta
      const realLines = allLines.filter((ln) => ln.boxes.length >= 2 && ln.medH >= 11 && ln.totalArea >= 120);
      const wantStage3 = realLines
        .filter((ln) => ln.hasWide || realLines.length <= 36)
        .sort((a, b) => (b.hasWide ? 1 : 0) - (a.hasWide ? 1 : 0) || b.totalArea - a.totalArea);
      const targetCharH = realLines.length >= 14 ? 30 : TARGET_CHAR_H;
      const strips = [];
      const MAX_SHEETS = 10;

      for (const ln of wantStage3) {
        const padX = Math.max(6, Math.round(ln.charH * 0.22));
        const padY = Math.max(4, Math.round(ln.charH * 0.16));
        const rx = Math.max(0, Math.floor(ln.minX - padX));
        const ry = Math.max(0, Math.floor(ln.minY - padY));
        const rw = Math.max(16, Math.min(srcW - rx, Math.ceil(ln.maxX - ln.minX + padX * 2)));
        const rh = Math.max(16, Math.min(srcH - ry, Math.ceil(ln.maxY - ln.minY + padY * 2)));
        ln.rx = rx; ln.ry = ry; ln.rw = rw; ln.rh = rh;
        ln.bgCss = medianBgCss(workRgba, srcW, rx, ry, rw, rh, ln.pol);

        let scale = targetCharH / Math.max(12, ln.charH);
        scale = Math.max(0.28, Math.min(2.0, scale));
        if (rh * scale > 96) scale = 96 / rh;
        if (rh * scale < 40) scale = Math.min(2.2, 40 / rh);

        const scaledW = Math.max(24, Math.round(rw * scale));
        const scaledH = Math.max(32, Math.min(96, Math.round(rh * scale)));
        const tileMaxW = MAX_SHEET_W - 16;
        const overlap = 48;

        if (scaledW <= tileMaxW) {
          strips.push({ ln, sx0: 0, sw: rw, sh: rh, dw: scaledW, dh: scaledH, scaleX: scaledW / rw, scaleY: scaledH / rh });
        } else {
          const step = tileMaxW - overlap;
          for (let tx = 0; tx < scaledW; tx += step) {
            const tw = Math.min(tileMaxW, scaledW - tx);
            const sx0 = tx / scale;
            const sw = Math.min(rw - sx0, tw / scale);
            strips.push({ ln, sx0, sw, sh: rh, dw: Math.max(16, Math.round(tw)), dh: scaledH, scaleX: scaledW / rw, scaleY: scaledH / rh });
            if (tx + tw >= scaledW) break;
          }
        }
      }

      const sheets = [];
      let cur = [], curY = 8, curMaxW = 0;
      for (const st of strips) {
        const needH = st.dh + (cur.length > 0 ? STRIP_GUTTER : 0);
        if (cur.length > 0 && curY + needH + 8 > MAX_SHEET_H) {
          if (sheets.length >= MAX_SHEETS) break;
          sheets.push({ strips: cur, W: Math.min(MAX_SHEET_W, roundUp16(curMaxW + 16)), H: Math.min(MAX_SHEET_H, roundUp16(curY + 8)) });
          cur = []; curY = 8; curMaxW = 0;
        }
        st.sheetX = 8;
        st.sheetY = curY;
        cur.push(st);
        curY += st.dh + STRIP_GUTTER;
        if (st.dw > curMaxW) curMaxW = st.dw;
      }
      if (cur.length > 0 && sheets.length < MAX_SHEETS) {
        sheets.push({ strips: cur, W: Math.min(MAX_SHEET_W, roundUp16(curMaxW + 16)), H: Math.min(MAX_SHEET_H, roundUp16(curY + 8)) });
      }

      // 3. Ejecutar Etapa 3 (letter_splitter.onnx) sobre las hojas empaquetadas
      for (const sh of sheets) {
        const scv = document.createElement("canvas");
        scv.width = sh.W;
        scv.height = sh.H;
        const sctx = scv.getContext("2d", { willReadFrequently: true });
        sctx.fillStyle = sh.strips[0]?.ln?.bgCss || "#dcdcdc";
        sctx.fillRect(0, 0, sh.W, sh.H);
        sctx.imageSmoothingEnabled = true;
        sctx.imageSmoothingQuality = "high";

        for (const st of sh.strips) {
          sctx.fillStyle = st.ln.bgCss;
          sctx.fillRect(0, Math.max(0, st.sheetY - 4), sh.W, st.dh + 8);
          sctx.drawImage(workCanvas, st.ln.rx + st.sx0, st.ln.ry, st.sw, st.sh, st.sheetX, st.sheetY, st.dw, st.dh);
        }

        const rgba = sctx.getImageData(0, 0, sh.W, sh.H).data;
        const plane = sh.W * sh.H;
        const chw = new Float32Array(3 * plane);
        const inv = 1.0 / 255.0;
        for (let i = 0; i < plane; i++) {
          const p = i * 4;
          chw[i] = rgba[p] * inv;
          chw[plane + i] = rgba[p + 1] * inv;
          chw[2 * plane + i] = rgba[p + 2] * inv;
        }

        const out = await this.session.run({ strip: new ort.Tensor("float32", chw, [1, 3, sh.H, sh.W]) });
        const hm = out.heatmaps;
        const hmH = hm.dims[2];
        const hmW = hm.dims[3];
        const hmPlane = hmH * hmW;
        const raw = hm.data;
        const reg = raw.slice(0, hmPlane);
        const ctr = raw.slice(hmPlane, 2 * hmPlane);
        const aff = raw.slice(2 * hmPlane, 3 * hmPlane);

        for (const st of sh.strips) {
          st.ln.stage3Run = true;
          const hx0 = Math.max(0, Math.floor(st.sheetX * 0.5));
          const hy0 = Math.max(0, Math.floor(st.sheetY * 0.5));
          const hx1 = Math.min(hmW, Math.ceil((st.sheetX + st.dw) * 0.5));
          const hy1 = Math.min(hmH, Math.ceil((st.sheetY + st.dh) * 0.5));

          const rawPeaks = [];
          for (let y = hy0; y < hy1; y++) {
            const ro = y * hmW;
            for (let x = hx0; x < hx1; x++) {
              const cv = ctr[ro + x];
              if (cv < thrCtr || reg[ro + x] < 0.28) continue;
              let isMax = true;
              for (let dy = -1; dy <= 1 && isMax; dy++) {
                const ny = y + dy;
                if (ny < hy0 || ny >= hy1) continue;
                const nro = ny * hmW;
                for (let dx = -1; dx <= 1; dx++) {
                  if (dx === 0 && dy === 0) continue;
                  const nx = x + dx;
                  if (nx < hx0 || nx >= hx1) continue;
                  const nv = ctr[nro + nx];
                  if (nv > cv || (nv === cv && (ny < y || (ny === y && nx < x)))) {
                    isMax = false;
                    break;
                  }
                }
              }
              if (isMax) rawPeaks.push({ hx: x, hy: y, c: cv });
            }
          }

          const minPeakDist = Math.max(2.6, Math.min(5.0, st.dh * 0.095));
          rawPeaks.sort((a, b) => b.c - a.c);
          const kept = [];
          for (const pk of rawPeaks) {
            if (!kept.some((ex) => Math.hypot(pk.hx - ex.hx, (pk.hy - ex.hy) * 0.55) < minPeakDist)) {
              kept.push(pk);
              // Mapear a coordenadas de workCanvas
              const wx = st.ln.rx + st.sx0 + (pk.hx * 2 - st.sheetX) / st.scaleX;
              const wy = st.ln.ry + (pk.hy * 2 - st.sheetY) / st.scaleY;
              if (!st.ln.peaks.some((ep) => Math.hypot(ep.x - wx, ep.y - wy) < Math.max(7, st.ln.charH * 0.30))) {
                st.ln.peaks.push({ x: wx, y: wy, c: pk.c });
              }
            }
          }

          if (!st.ln.affSamples) st.ln.affSamples = new Float32Array(st.ln.rw).fill(-1);
          const midY = (hy0 + hy1) >> 1;
          for (let sx = 0; sx < st.dw; sx += 2) {
            const hx = Math.max(hx0, Math.min(hx1 - 1, Math.floor((st.sheetX + sx) * 0.5)));
            let mv = 0;
            for (let dy = -2; dy <= 2; dy++) {
              const hy = Math.max(hy0, Math.min(hy1 - 1, midY + dy));
              const v = aff[hy * hmW + hx];
              if (v > mv) mv = v;
            }
            const rx = Math.max(0, Math.min(st.ln.rw - 1, Math.round(st.sx0 + sx / st.scaleX)));
            st.ln.affSamples[rx] = Math.max(st.ln.affSamples[rx], mv);
          }
        }
      }

      // 4. Emitir cajas originales y proponer cortes de Etapa 3 para que Etapa 4 los verifique (cero cortes ciegos!)
      const allBoxes = [];
      const allGlyphs = [];
      let proposalCount = 0;

      for (let li = 0; li < allLines.length; li++) {
        const ln = allLines[li];
        const resolved = [];
        for (const box of ln.boxes) {
          let stage3Proposal = null;
          if (box.w >= ln.charH * 0.88 && ln.peaks.length >= 2) {
            const inner = ln.peaks
              .filter((p) => p.c >= 0.36 && p.x >= box.x + 2 && p.x <= box.x + box.w - 2 && p.y >= box.y - 3 && p.y <= box.y + box.h + 3)
              .map((p) => p.x);
            if (inner.length >= 2) {
              const parts = this._splitBoxByPeaks(ln.ink, ln.labels, srcW, box, inner, ln.charH);
              if (parts.length > 1) {
                const partItems = [];
                for (const pb of parts) {
                  const pArr = engine.normalizeComponentTo64(ln.ink, ln.labels, srcW, pb, gSize, 14);
                  if (!pArr) continue;
                  partItems.push({
                    box: {
                      ...pb,
                      regionId: li,
                      polarity: ln.pol,
                      detReg: 0.9,
                      detCtr: 0.78,
                      affAfter: -1,
                      fromSplitter: true,
                      stage3Processed: Boolean(ln.stage3Run),
                    },
                    arr: pArr,
                  });
                }
                if (partItems.length >= 2) {
                  stage3Proposal = partItems;
                  proposalCount++;
                }
              }
            }
          }
          resolved.push({ ...box, lineCharH: ln.charH, _stage3Proposal: stage3Proposal });
        }

        resolved.sort((a, b) => a.x - b.x);
        const lineOut = [];
        for (const b of resolved) {
          const arr = engine.normalizeComponentTo64(ln.ink, ln.labels, srcW, b, gSize, 14);
          if (!arr) continue;
          lineOut.push({
            box: {
              ...b,
              regionId: li,
              polarity: ln.pol,
              detReg: 0.9,
              detCtr: 0.78,
              affAfter: -1,
              fromSplitter: true,
              stage3Processed: Boolean(ln.stage3Run),
            },
            arr,
          });
        }

        // Afinidad de palabra desde Etapa 3 (solo si el renglon paso por Etapa 3)
        if (ln.affSamples && lineOut.length >= 2) {
          for (let i = 0; i + 1 < lineOut.length; i++) {
            const a = lineOut[i].box;
            const b = lineOut[i + 1].box;
            const x0 = Math.max(0, Math.min(ln.rw - 1, Math.round(a.x - ln.rx + a.w * 0.75)));
            const x1 = Math.max(x0, Math.min(ln.rw - 1, Math.round(b.x - ln.rx + b.w * 0.25)));
            let maxA = -1, sumA = 0, cntA = 0;
            for (let x = x0; x <= x1; x++) {
              const v = ln.affSamples[x];
              if (v >= 0) {
                if (v > maxA) maxA = v;
                sumA += v;
                cntA++;
              }
            }
            if (cntA > 0) a.affAfter = Number((0.6 * maxA + 0.4 * (sumA / cntA)).toFixed(3));
          }
        }

        for (const it of lineOut) {
          allBoxes.push(it.box);
          allGlyphs.push(it.arr);
        }
      }

      // 4.4. Rescate local RGB de picos fuertes de Etapa 3 sin caja CC (ej. letras borradas por resaltador/renglón/sombra)
      if (allLines.length > 0 && stage2Res && stage2Res.rawMaps) {
        const { reg: s2Reg, hmW: s2W, hmH: s2H, sx: s2Sx, sy: s2Sy } = stage2Res.rawMaps;
        let rescuedPeakCnt = 0;
        const MAX_PEAK_RESCUES = 16;
        for (const ln of allLines) {
          if (!ln.stage3Run || !ln.peaks || ln.peaks.length === 0) continue;
          if (rescuedPeakCnt >= MAX_PEAK_RESCUES) break;
          const distThr = Math.max(8, ln.charH * 0.32);
          for (const pk of ln.peaks) {
            if (rescuedPeakCnt >= MAX_PEAK_RESCUES) break;
            if (pk.c < 0.56) continue;
            // Verificar que ningún centro/caja existente cubra este pico
            let covered = false;
            for (let bi = 0; bi < allBoxes.length; bi++) {
              const b = allBoxes[bi];
              if (pk.x >= b.x - 4 && pk.x <= b.x + b.w + 4 && pk.y >= b.y - 4 && pk.y <= b.y + b.h + 4) {
                covered = true;
                break;
              }
              const bcx = b.x + b.w * 0.5, bcy = b.y + b.h * 0.5;
              if (Math.hypot(pk.x - bcx, pk.y - bcy) <= distThr) {
                covered = true;
                break;
              }
            }
            if (covered) continue;
            const hx = Math.max(0, Math.min(s2W - 1, Math.round(pk.x / s2Sx)));
            const hy = Math.max(0, Math.min(s2H - 1, Math.round(pk.y / s2Sy)));
            if (s2Reg[hy * s2W + hx] < 0.55) continue;
            const rw = Math.max(12, Math.round(ln.charH * 0.92));
            const rh = Math.max(14, Math.round(ln.charH * 1.28));
            const bx = Math.max(0, Math.round(pk.x - rw * 0.5));
            const by = Math.max(0, Math.round(pk.y - rh * 0.5));
            const bw = Math.min(srcW - bx, rw);
            const bh = Math.min(srcH - by, rh);
            if (bw < 10 || bh < 12) continue;
            const ex = engine.extractLocalBoxGlyph(workRgba, srcW, srcH, { x: bx, y: by, w: bw, h: bh }, ln.ink, gSize, 14);
            if (!ex) continue;
            const tb = {
              ...ex.tightBox,
              area: Math.round(ex.tightBox.w * ex.tightBox.h * 0.35),
              regionId: 800,
              polarity: ln.pol,
              detReg: s2Reg[hy * s2W + hx],
              detCtr: pk.c,
              affAfter: -1,
              usedLocalRgb: ex.usedLocalRgb,
              fromSplitter: true,
              fromPeakRescue: true,
              stage3Processed: true,
            };
            allBoxes.push(tb);
            allGlyphs.push(ex.arr);
            rescuedPeakCnt++;
          }
        }
      }

      // 4.5. Rescate puro v2 de titulos gigantes partidos por renglones (ej. HISTORIA en 09, sin duplicar letras ya extraidas!)
      const boxInterMinRatio = (a, b) => {
        const ix0 = Math.max(a.x, b.x), iy0 = Math.max(a.y, b.y);
        const ix1 = Math.min(a.x + a.w, b.x + b.w), iy1 = Math.min(a.y + a.h, b.y + b.h);
        if (ix1 <= ix0 || iy1 <= iy0) return 0;
        const inter = (ix1 - ix0) * (iy1 - iy0);
        return inter / Math.max(1, Math.min(a.w * a.h, b.w * b.h));
      };

      const isSparseForGiant = regions.length <= 8 && (!stage2Res || stage2Res.discardedPct >= 75);
      if (isSparseForGiant) {
        const giantRegs = regions
          .filter((r) => r.h >= Math.max(140, (domSeg.medianH || 28) * 2.3) && r.w >= r.h * 1.35)
          .sort((a, b) => b.h - a.h)
          .slice(0, 2);
        for (const gr of giantRegs) {
          // Verificar cobertura por huecos horizontales: solo saltear si >=80% ancho cubierto, >=4 cajas altas Y sin hueco >=0.42*gr.h
          const tallSpans = [];
          let tallCovW = 0;
          let tallCount = 0;
          for (const b of allBoxes) {
            const bcx = b.x + b.w * 0.5, bcy = b.y + b.h * 0.5;
            if (bcx >= gr.x && bcx <= gr.x + gr.w && bcy >= gr.y && bcy <= gr.y + gr.h && b.h >= gr.h * 0.48 && b.w >= gr.h * 0.16) {
              tallSpans.push([Math.max(gr.x, b.x), Math.min(gr.x + gr.w, b.x + b.w)]);
              tallCovW += b.w;
              tallCount++;
            }
          }
          tallSpans.sort((a, b) => a[0] - b[0]);
          let maxGapW = gr.w;
          if (tallSpans.length > 0) {
            maxGapW = tallSpans[0][0] - gr.x;
            let curEnd = tallSpans[0][1];
            for (let si = 1; si < tallSpans.length; si++) {
              if (tallSpans[si][0] > curEnd) {
                maxGapW = Math.max(maxGapW, tallSpans[si][0] - curEnd);
              }
              if (tallSpans[si][1] > curEnd) curEnd = tallSpans[si][1];
            }
            maxGapW = Math.max(maxGapW, gr.x + gr.w - curEnd);
          }
          if (tallCovW >= gr.w * 0.80 && tallCount >= 4 && maxGapW < gr.h * 0.42) continue;

          const gw = Math.max(32, Math.round(gr.w));
          const gh = Math.max(32, Math.round(gr.h));
          const gScale = 84 / gh;
          const dw = Math.min(MAX_SHEET_W - 16, Math.max(32, Math.round(gw * gScale)));
          const dh = 84;
          const scW = roundUp16(dw + 16);
          const scH = roundUp16(dh + 16);

          const gc = document.createElement("canvas");
          gc.width = scW;
          gc.height = scH;
          const effMask = segByPol.get(gr.polarity || "dark")?.ink || domSeg.ink;
          const gctx = gc.getContext("2d", { willReadFrequently: true });
          let usedCleanMask = false;
          if ((gr.polarity || "dark") === "dark" && gScale < 0.55) {
            let maskInkCnt = 0;
            const gy1 = Math.min(srcH, gr.y + gh);
            const gx1 = Math.min(srcW, gr.x + gw);
            for (let y = Math.max(0, gr.y); y < gy1; y++) {
              const ro = y * srcW;
              for (let x = Math.max(0, gr.x); x < gx1; x++) {
                if (effMask[ro + x] > 20) maskInkCnt++;
              }
            }
            if (maskInkCnt >= 120) {
              usedCleanMask = true;
              gctx.fillStyle = "rgb(235,235,235)";
              gctx.fillRect(0, 0, scW, scH);
              const gImg = gctx.getImageData(0, 0, scW, scH);
              const gd = gImg.data;
              for (let dy = 0; dy < dh; dy++) {
                const sy0 = Math.max(0, Math.floor(gr.y + dy / gScale) - 1);
                const sy1 = Math.min(srcH - 1, Math.ceil(gr.y + (dy + 1) / gScale) + 1);
                for (let dx = 0; dx < dw; dx++) {
                  const sx0 = Math.max(0, Math.floor(gr.x + dx / gScale) - 1);
                  const sx1 = Math.min(srcW - 1, Math.ceil(gr.x + (dx + 1) / gScale) + 1);
                  let maxInk = 0;
                  for (let sy = sy0; sy <= sy1; sy++) {
                    const ro = sy * srcW;
                    for (let sx = sx0; sx <= sx1; sx++) {
                      const mv = effMask[ro + sx];
                      if (mv > maxInk) maxInk = mv;
                    }
                  }
                  if (maxInk > 12) {
                    const v = Math.max(18, Math.round(235 - maxInk * 0.85));
                    const p = ((8 + dy) * scW + (8 + dx)) * 4;
                    gd[p] = v;
                    gd[p + 1] = v;
                    gd[p + 2] = v;
                    gd[p + 3] = 255;
                  }
                }
              }
              gctx.putImageData(gImg, 0, 0);
            }
          }
          if (!usedCleanMask) {
            gctx.fillStyle = medianBgCss(workRgba, srcW, gr.x, gr.y, gw, gh, gr.polarity || "dark");
            gctx.fillRect(0, 0, scW, scH);
            gctx.imageSmoothingEnabled = true;
            gctx.imageSmoothingQuality = "high";
            gctx.drawImage(workCanvas, gr.x, gr.y, gw, gh, 8, 8, dw, dh);
          }

          const gRgba = gctx.getImageData(0, 0, scW, scH).data;
          const gp = scW * scH;
          const gChw = new Float32Array(3 * gp);
          for (let i = 0; i < gp; i++) {
            const p = i * 4;
            gChw[i] = gRgba[p] / 255;
            gChw[gp + i] = gRgba[p + 1] / 255;
            gChw[2 * gp + i] = gRgba[p + 2] / 255;
          }
          const gOut = await this.session.run({ strip: new ort.Tensor("float32", gChw, [1, 3, scH, scW]) });
          const ghm = gOut.heatmaps;
          const gH = ghm.dims[2], gW = ghm.dims[3], gPl = gH * gW;
          const gReg = ghm.data.slice(0, gPl);
          const gCtr = ghm.data.slice(gPl, 2 * gPl);

          const rawP = [];
          for (let y = 4; y < gH - 4; y++) {
            const ro = y * gW;
            for (let x = 4; x < gW - 4; x++) {
              const cv = gCtr[ro + x];
              if (cv < 0.28 || gReg[ro + x] < 0.20) continue;
              let isM = true;
              for (let dy = -1; dy <= 1 && isM; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                  if (dx === 0 && dy === 0) continue;
                  if (gCtr[(y + dy) * gW + (x + dx)] > cv) { isM = false; break; }
                }
              }
              if (isM) rawP.push({ hx: x, hy: y, c: cv });
            }
          }
          rawP.sort((a, b) => b.c - a.c);
          const xMinGap = Math.max(3, (dh * 0.5) * 0.19);
          const gPeaks = [];
          for (const pk of rawP) {
            if (!gPeaks.some((ex) => Math.abs(pk.hx - ex.hx) < xMinGap)) gPeaks.push(pk);
          }
          if (gPeaks.length < 2) continue;

          gPeaks.sort((a, b) => a.hx - b.hx);
          const halfW = Math.round(gh * 0.30);
          const rescuedHere = [];
          for (let pi = 0; pi < gPeaks.length; pi++) {
            const wx = gr.x + (gPeaks[pi].hx * 2 - 8) / gScale;
            const prevMid = pi > 0 ? gr.x + ((gPeaks[pi - 1].hx + gPeaks[pi].hx) - 8) / gScale : wx - halfW;
            const nextMid = pi + 1 < gPeaks.length ? gr.x + ((gPeaks[pi].hx + gPeaks[pi + 1].hx) - 8) / gScale : wx + halfW;
            const bx0 = Math.max(0, Math.floor(Math.max(wx - halfW, prevMid)));
            const bx1 = Math.min(srcW, Math.ceil(Math.min(wx + halfW, nextMid)));
            const bw = bx1 - bx0;
            if (bw < 10) continue;
            const ex = engine.extractLocalBoxGlyph(workRgba, srcW, srcH, { x: bx0, y: gr.y, w: bw, h: gh }, effMask, gSize, 14);
            if (!ex) continue;
            // Engrosado 3x3 suave en glifos gigantes muy finos (ej. HISTORIA 323->96px)
            let gArr = ex.arr;
            if (ex.tightBox.h >= 150 && gArr.length === gSize * gSize) {
              let sumA = 0;
              for (let k = 0; k < gArr.length; k++) sumA += gArr[k];
              if (sumA / gArr.length < 0.085) {
                const thick = new Float32Array(gArr.length);
                for (let y = 0; y < gSize; y++) {
                  for (let x = 0; x < gSize; x++) {
                    let maxNbr = 0;
                    for (let dy = -1; dy <= 1; dy++) {
                      const ny = y + dy;
                      if (ny < 0 || ny >= gSize) continue;
                      const ro = ny * gSize;
                      for (let dx = -1; dx <= 1; dx++) {
                        const nx = x + dx;
                        if (nx < 0 || nx >= gSize) continue;
                        const nv = gArr[ro + nx];
                        if (nv > maxNbr) maxNbr = nv;
                      }
                    }
                    const ci = y * gSize + x;
                    thick[ci] = Math.max(gArr[ci], maxNbr * 0.88);
                  }
                }
                gArr = thick;
              }
            }
            const candBox = {
              ...ex.tightBox,
              area: Math.round(ex.tightBox.w * ex.tightBox.h * 0.35),
              regionId: 900 + gr.id,
              polarity: gr.polarity || "dark",
              detReg: gr.meanReg || 0.9,
              detCtr: gPeaks[pi].c,
              affAfter: pi + 1 < gPeaks.length ? 0.65 : -1,
              usedLocalRgb: ex.usedLocalRgb,
              fromSplitter: true,
              stage3Processed: true,
            };
            // Omitir si solapa con una caja alta ya existente (preserva LA GUERRA sin duplicados)
            if (allBoxes.some((eb) => eb.h >= gh * 0.48 && boxInterMinRatio(candBox, eb) >= 0.35)) continue;
            if (rescuedHere.some((rh) => boxInterMinRatio(candBox, rh.box) >= 0.45)) continue;
            rescuedHere.push({ box: candBox, arr: gArr });
          }

          if (rescuedHere.length > 0) {
            // Eliminar solo fragmentos chicos que efectivamente solapen con alguna caja gigante rescatada
            for (let idx = allBoxes.length - 1; idx >= 0; idx--) {
              const b = allBoxes[idx];
              if (b.h < gh * 0.48 && rescuedHere.some((rh) => boxInterMinRatio(b, rh.box) >= 0.25)) {
                allBoxes.splice(idx, 1);
                allGlyphs.splice(idx, 1);
              }
            }
            for (const rh of rescuedHere) {
              allBoxes.push(rh.box);
              allGlyphs.push(rh.arr);
            }
          }
        }
      }

      // 4.6. NMS global anti-duplicados (garantiza cero letras dobles tipo MUNNI)
      if (allBoxes.length >= 2) {
        const order = allBoxes
          .map((b, idx) => {
            const asp = b.w / Math.max(1, b.h);
            const cleanAsp = asp >= 0.16 && asp <= 1.85 ? 1.0 : 0.7;
            return { idx, score: (b.area || b.w * b.h) * cleanAsp * (b.usedLocalRgb ? 0.95 : 1.0) };
          })
          .sort((a, b) => b.score - a.score);
        const keptIdx = [];
        for (const item of order) {
          const b = allBoxes[item.idx];
          let dup = false;
          for (const ki of keptIdx) {
            const eb = allBoxes[ki];
            const ix0 = Math.max(b.x, eb.x), iy0 = Math.max(b.y, eb.y);
            const ix1 = Math.min(b.x + b.w, eb.x + eb.w), iy1 = Math.min(b.y + b.h, eb.y + eb.h);
            if (ix1 <= ix0 || iy1 <= iy0) continue;
            const inter = (ix1 - ix0) * (iy1 - iy0);
            const a1 = b.w * b.h, a2 = eb.w * eb.h;
            const iou = inter / Math.max(1, a1 + a2 - inter);
            const minRat = inter / Math.max(1, Math.min(a1, a2));
            if (iou >= 0.42 || minRat >= 0.58) {
              dup = true;
              break;
            }
          }
          if (!dup) keptIdx.push(item.idx);
        }
        if (keptIdx.length < allBoxes.length) {
          keptIdx.sort((a, b) => a - b);
          const nBoxes = [];
          const nGlyphs = [];
          for (const ki of keptIdx) {
            nBoxes.push(allBoxes[ki]);
            nGlyphs.push(allGlyphs[ki]);
          }
          allBoxes.length = 0;
          allGlyphs.length = 0;
          for (let k = 0; k < nBoxes.length; k++) {
            allBoxes.push(nBoxes[k]);
            allGlyphs.push(nGlyphs[k]);
          }
        }
      }

      // Recolectar propuestas de corte Etapa 3 sobrevivientes tras NMS global
      const splitProposals = [];
      for (let bi = 0; bi < allBoxes.length; bi++) {
        const b = allBoxes[bi];
        if (b._stage3Proposal && b._stage3Proposal.length >= 2) {
          splitProposals.push({
            boxIdx: bi,
            lineCharH: b.lineCharH || b.h,
            parts: b._stage3Proposal,
          });
        }
        delete b._stage3Proposal;
      }

      // 5. Vistas previas compactas: Etapa 3 + mascara binarizada limpia (filtrada por regiones Etapa 2)
      const pvScale = Math.min(1.0, 720 / Math.max(srcW, srcH));
      const pvW = Math.max(16, Math.round(srcW * pvScale));
      const pvH = Math.max(16, Math.round(srcH * pvScale));

      const pc = document.createElement("canvas");
      pc.width = pvW;
      pc.height = pvH;
      const pctx = pc.getContext("2d");
      pctx.drawImage(workCanvas, 0, 0, pvW, pvH);
      pctx.fillStyle = "rgba(255, 255, 255, 0.22)";
      pctx.fillRect(0, 0, pvW, pvH);
      for (const b of allBoxes) {
        const bx = b.x * pvScale, by = b.y * pvScale, bw = b.w * pvScale, bh = b.h * pvScale;
        pctx.strokeStyle = b.polarity === "light" ? "#1a4be0" : "#12804a";
        pctx.lineWidth = 1.2;
        pctx.strokeRect(bx, by, bw, bh);
        if (b.affAfter >= 0.36) {
          pctx.fillStyle = "rgba(26, 75, 224, 0.85)";
          pctx.fillRect(bx + bw - 2, by + bh * 0.5 - 1.5, 4, 3);
        }
      }

      const bc = document.createElement("canvas");
      bc.width = pvW;
      bc.height = pvH;
      const bctx = bc.getContext("2d");
      const id = bctx.createImageData(pvW, pvH);
      const maskSrc = domSeg.ink;
      for (let y = 0; y < pvH; y++) {
        const sy = Math.min(srcH - 1, Math.floor(y / pvScale));
        for (let x = 0; x < pvW; x++) {
          const sx = Math.min(srcW - 1, Math.floor(x / pvScale));
          const v = maskSrc[sy * srcW + sx];
          const p = (y * pvW + x) * 4;
          id.data[p] = v;
          id.data[p + 1] = v;
          id.data[p + 2] = v;
          id.data[p + 3] = 255;
        }
      }
      bctx.putImageData(id, 0, 0);

      return {
        boxes: allBoxes,
        glyphs: allGlyphs,
        splitProposals,
        fullInk: domSeg.ink,
        fullLabels: domSeg.labels,
        segByPol,
        sheetCount: sheets.length,
        stripCount: wantStage3.length,
        splitCount: proposalCount,
        previewDataUrl: pc.toDataURL("image/jpeg", 0.82),
        binaryDataUrl: bc.toDataURL("image/png"),
        elapsedMs: Math.round(performance.now() - t0),
      };
    }
  }

  window.HandwareSplitterStage = HandwareSplitterStage;
})();
