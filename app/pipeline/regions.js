/**
 * Handware v2 — Etapa 2: Selector dedicado de regiones de texto (region_selector.onnx)
 *
 * Separa renglones/bloques validos usando expansion PSENet (BFS multi-fuente desde line_kernel
 * hacia text_region), estima polaridad local por region (oscuro/claro vs claro/oscuro) y genera
 * overlay visual para el inspector de 5 etapas.
 */
(() => {
  class HandwareRegionStage {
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
        console.warn("Etapa 2 (region_selector.onnx) no disponible:", err);
        this.session = null;
        this.ready = false;
      }
      return this.ready;
    }

    /**
     * Detecta regiones de texto aprobadas sobre workCanvas.
     * Retorna { regions, rawMaps, overlayDataUrl, discardedPct, elapsedMs }.
     */
    async detectRegions(workCanvas, opts = {}) {
      if (!this.ready || !this.session || !workCanvas) return null;
      const t0 = performance.now();
      const maxSide = opts.maxSide ?? 704;
      const thrReg = opts.thrReg ?? 0.16;
      const thrKer = opts.thrKer ?? 0.17;
      const polarityOpt = opts.polarity ?? "auto";
      const isUserRoi = Boolean(opts.isUserRoi);

      const srcW = workCanvas.width;
      const srcH = workCanvas.height;
      const sc = Math.min(1.0, maxSide / Math.max(srcW, srcH));
      const inW = Math.max(64, Math.min(maxSide, Math.round((srcW * sc) / 32) * 32));
      const inH = Math.max(64, Math.min(maxSide, Math.round((srcH * sc) / 32) * 32));

      const c = document.createElement("canvas");
      c.width = inW;
      c.height = inH;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(workCanvas, 0, 0, srcW, srcH, 0, 0, inW, inH);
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
      const out = await this.session.run({ image: tensor });
      const maps = out.maps;
      const hmH = maps.dims[2];
      const hmW = maps.dims[3];
      const hmPlane = hmH * hmW;
      const raw = maps.data;
      const reg = raw.slice(0, hmPlane);
      const ker = raw.slice(hmPlane, 2 * hmPlane);
      const pol = raw.slice(2 * hmPlane, 3 * hmPlane);

      const sx = srcW / hmW;
      const sy = srcH / hmH;

      // 1. Componentes conexas en line_kernel (nucleos separados de cada renglon/columna)
      const lbl = new Int32Array(hmPlane);
      const q = new Int32Array(hmPlane);
      const seeds = [];
      let nextId = 1;

      const collectCC = (srcMap, thr, minPix, seedMapOut) => {
        for (let i = 0; i < hmPlane; i++) {
          if (srcMap[i] < thr || lbl[i] !== 0) continue;
          const id = nextId++;
          let head = 0, tail = 0;
          q[tail++] = i;
          lbl[i] = id;
          let sumR = 0, maxR = 0, cnt = 0;
          while (head < tail) {
            const idx = q[head++];
            cnt++;
            const rv = reg[idx];
            sumR += rv;
            if (rv > maxR) maxR = rv;
            const y = (idx / hmW) | 0;
            const x = idx - y * hmW;
            if (x > 0 && lbl[idx - 1] === 0 && srcMap[idx - 1] >= thr) { lbl[idx - 1] = id; q[tail++] = idx - 1; }
            if (x + 1 < hmW && lbl[idx + 1] === 0 && srcMap[idx + 1] >= thr) { lbl[idx + 1] = id; q[tail++] = idx + 1; }
            if (y > 0 && lbl[idx - hmW] === 0 && srcMap[idx - hmW] >= thr) { lbl[idx - hmW] = id; q[tail++] = idx - hmW; }
            if (y + 1 < hmH && lbl[idx + hmW] === 0 && srcMap[idx + hmW] >= thr) { lbl[idx + hmW] = id; q[tail++] = idx + hmW; }
          }
          if (cnt >= minPix && maxR >= 0.36) {
            seeds.push(id);
          } else {
            for (let k = 0; k < tail; k++) lbl[q[k]] = -1;
          }
        }
        return seedMapOut;
      };

      collectCC(ker, thrKer, 4, null);
      // Rescate de regiones fuertes sin nucleo (ej. titulos gigantes muy finos como HISTORIA en 09)
      const fallbackLbl = new Int32Array(hmPlane);
      for (let i = 0; i < hmPlane; i++) {
        if (reg[i] < 0.42 || lbl[i] > 0 || fallbackLbl[i] !== 0) continue;
        let head = 0, tail = 0;
        let hasExisting = false;
        q[tail++] = i;
        fallbackLbl[i] = 1;
        let maxR = 0;
        while (head < tail) {
          const idx = q[head++];
          if (lbl[idx] > 0) hasExisting = true;
          if (reg[idx] > maxR) maxR = reg[idx];
          const y = (idx / hmW) | 0;
          const x = idx - y * hmW;
          if (x > 0 && fallbackLbl[idx - 1] === 0 && reg[idx - 1] >= 0.36) { fallbackLbl[idx - 1] = 1; q[tail++] = idx - 1; }
          if (x + 1 < hmW && fallbackLbl[idx + 1] === 0 && reg[idx + 1] >= 0.36) { fallbackLbl[idx + 1] = 1; q[tail++] = idx + 1; }
          if (y > 0 && fallbackLbl[idx - hmW] === 0 && reg[idx - hmW] >= 0.36) { fallbackLbl[idx - hmW] = 1; q[tail++] = idx - hmW; }
          if (y + 1 < hmH && fallbackLbl[idx + hmW] === 0 && reg[idx + hmW] >= 0.36) { fallbackLbl[idx + hmW] = 1; q[tail++] = idx + hmW; }
        }
        // Solo agregar si no toca ningun nucleo ya detectado
        if (!hasExisting && tail >= 10 && maxR >= 0.48) {
          const id = nextId++;
          for (let k = 0; k < tail; k++) lbl[q[k]] = id;
          seeds.push(id);
        }
      }

      // 2. Expansion BFS multi-fuente (PSENet) desde nucleos hacia text_region >= thrReg
      const finalLbl = new Int32Array(hmPlane);
      let head = 0, tail = 0;
      for (let i = 0; i < hmPlane; i++) {
        if (lbl[i] > 0) {
          finalLbl[i] = lbl[i];
          q[tail++] = i;
        }
      }
      while (head < tail) {
        const idx = q[head++];
        const id = finalLbl[idx];
        const y = (idx / hmW) | 0;
        const x = idx - y * hmW;
        if (x > 0 && finalLbl[idx - 1] === 0 && reg[idx - 1] >= thrReg) { finalLbl[idx - 1] = id; q[tail++] = idx - 1; }
        if (x + 1 < hmW && finalLbl[idx + 1] === 0 && reg[idx + 1] >= thrReg) { finalLbl[idx + 1] = id; q[tail++] = idx + 1; }
        if (y > 0 && finalLbl[idx - hmW] === 0 && reg[idx - hmW] >= thrReg) { finalLbl[idx - hmW] = id; q[tail++] = idx - hmW; }
        if (y + 1 < hmH && finalLbl[idx + hmW] === 0 && reg[idx + hmW] >= thrReg) { finalLbl[idx + hmW] = id; q[tail++] = idx + hmW; }
      }

      // 2.5. Expansión horizontal corta de cola (hasta 6 px estrictamente x±1) para rescatar márgenes derechos sin fusionar renglones
      {
        const curFront = [];
        for (let i = 0; i < hmPlane; i++) {
          if (finalLbl[i] > 0) curFront.push(i);
        }
        let front = curFront;
        for (let step = 0; step < 10 && front.length > 0; step++) {
          const next = [];
          for (let fi = 0; fi < front.length; fi++) {
            const idx = front[fi];
            const id = finalLbl[idx];
            const y = (idx / hmW) | 0;
            const x = idx - y * hmW;
            if (x > 0 && finalLbl[idx - 1] === 0 && reg[idx - 1] >= 0.11) {
              finalLbl[idx - 1] = id;
              next.push(idx - 1);
            }
            if (x + 1 < hmW && finalLbl[idx + 1] === 0 && reg[idx + 1] >= 0.11) {
              finalLbl[idx + 1] = id;
              next.push(idx + 1);
            }
          }
          front = next;
        }
      }

      // 3. Agrupar estadisticas por region y mapear a workCanvas
      const stats = new Map();
      let approvedPixels = 0;
      for (let i = 0; i < hmPlane; i++) {
        const id = finalLbl[i];
        if (id <= 0) continue;
        approvedPixels++;
        const y = (i / hmW) | 0;
        const x = i - y * hmW;
        let st = stats.get(id);
        if (!st) {
          st = { id, minX: x, maxX: x, minY: y, maxY: y, cnt: 0, sumR: 0, maxR: 0, sumP: 0, sx: 0, sy: 0, sxx: 0, syy: 0, sxy: 0 };
          stats.set(id, st);
        }
        if (x < st.minX) st.minX = x;
        if (x > st.maxX) st.maxX = x;
        if (y < st.minY) st.minY = y;
        if (y > st.maxY) st.maxY = y;
        st.cnt++;
        const rv = reg[i];
        st.sumR += rv;
        if (rv > st.maxR) st.maxR = rv;
        st.sumP += pol[i];
        st.sx += x;
        st.sy += y;
        st.sxx += x * x;
        st.syy += y * y;
        st.sxy += x * y;
      }

      const verifyPhysicalPolarity = (x, y, w, h, modelLightProb) => {
        const ix0 = Math.max(0, Math.floor((x / srcW) * inW));
        const iy0 = Math.max(0, Math.floor((y / srcH) * inH));
        const ix1 = Math.min(inW, Math.ceil(((x + w) / srcW) * inW));
        const iy1 = Math.min(inH, Math.ceil(((y + h) / srcH) * inH));
        const iw = ix1 - ix0;
        const ih = iy1 - iy0;
        if (iw < 6 || ih < 6) return modelLightProb > 0.52 ? "light" : "dark";

        const pad = Math.max(3, Math.min(10, Math.round(Math.min(iw, ih) * 0.16)));
        const ex0 = Math.max(0, ix0 - pad);
        const ey0 = Math.max(0, iy0 - pad);
        const ex1 = Math.min(inW, ix1 + pad);
        const ey1 = Math.min(inH, iy1 + pad);

        const borderLums = [];
        const bStep = Math.max(1, Math.floor(Math.sqrt(((ex1 - ex0) * (ey1 - ey0)) / 320)));
        for (let py = ey0; py < ey1; py += bStep) {
          const ro = py * inW;
          for (let px = ex0; px < ex1; px += bStep) {
            if (px >= ix0 && px < ix1 && py >= iy0 && py < iy1) continue;
            const p = (ro + px) * 4;
            borderLums.push(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
          }
        }
        if (borderLums.length < 10) return modelLightProb > 0.52 ? "light" : "dark";
        borderLums.sort((a, b) => a - b);
        const borderP25 = borderLums[Math.floor(borderLums.length * 0.25)];
        const borderP75 = borderLums[Math.min(borderLums.length - 1, Math.floor(borderLums.length * 0.75))];

        const innerDark = [];
        const innerLight = [];
        const iStep = Math.max(1, Math.floor(Math.sqrt((iw * ih) / 480)));
        for (let py = iy0; py < iy1; py += iStep) {
          const ro = py * inW;
          for (let px = ix0; px < ix1; px += iStep) {
            const p = (ro + px) * 4;
            const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            // Tinta roja/saturada sobre fondo oscuro (ej. "1984") cuenta como luminancia clara
            const lumRedBoost = Math.max(lum, 0.78 * r + 0.15 * g + 0.07 * b);
            innerDark.push(lum);
            innerLight.push(lumRedBoost);
          }
        }
        if (innerDark.length < 12) return modelLightProb > 0.52 ? "light" : "dark";
        innerDark.sort((a, b) => a - b);
        innerLight.sort((a, b) => a - b);
        const p15 = innerDark[Math.floor(innerDark.length * 0.15)];
        const p50 = innerDark[innerDark.length >> 1];
        const p85 = innerLight[Math.min(innerLight.length - 1, Math.floor(innerLight.length * 0.85))];

        const darkContrast = borderP75 - p15;
        const lightContrast = p85 - borderP75;
        const lightOverDarkBg = p85 - borderP25;

        // Guardia físico bimodal (inmune a sombras locales Y a renglones blancos vecinos como FUMAR EN en cartel!):
        // En texto oscuro sobre papel, la mediana interna p50 está pegada al papel p85 ((p85 - p50) << (p50 - p15)).
        if (borderP75 >= 100 && darkContrast >= 32 && lightContrast <= 22 && p85 - p50 < (p50 - p15) * 0.72) {
          return "dark";
        }
        // Simétrico: texto claro/rojo sobre fondo realmente oscuro (p50 pegada al fondo p15)
        if (borderP25 <= 95 && lightContrast >= 30 && borderP25 - p15 <= 24 && p50 - p15 < (p85 - p50) * 0.72 && lightOverDarkBg >= 36) {
          return "light";
        }
        return modelLightProb > 0.52 ? "light" : "dark";
      };

      const regions = [];
      for (const st of stats.values()) {
        const bwRaw = (st.maxX - st.minX + 1) * sx;
        const bhRaw = (st.maxY - st.minY + 1) * sy;
        if (st.cnt < 8 || bwRaw < 16 || bhRaw < 12) continue;
        const meanR = st.sumR / st.cnt;
        if (meanR < 0.28 || st.maxR < 0.42) continue;

        // Padding generoso para no cortar acentos, ascendentes ni letras extremas de subtítulos/márgenes derechos/títulos gigantes
        const isGiantReg = bhRaw >= 120;
        const padXCap = isGiantReg ? 84 : 48;
        const padYCap = isGiantReg ? 72 : 24;
        const padX = bwRaw > bhRaw * 1.8
          ? Math.max(8, Math.min(padXCap, Math.round(bhRaw * 0.30)))
          : Math.max(8, Math.min(isGiantReg ? 64 : 34, Math.round(bhRaw * (isGiantReg ? 0.22 : 0.15))));
        const padY = Math.max(4, Math.min(padYCap, Math.round(bhRaw * (isGiantReg ? 0.20 : 0.13))));
        const x = Math.max(0, Math.floor(st.minX * sx) - padX);
        const y = Math.max(0, Math.floor(st.minY * sy) - padY);
        const x2 = Math.min(srcW, Math.ceil((st.maxX + 1) * sx) + padX);
        const y2 = Math.min(srcH, Math.ceil((st.maxY + 1) * sy) + padY);
        const w = x2 - x;
        const h = y2 - y;

        // Inclinacion local por momentos de segundo orden (solo para bloques alargados)
        let localTiltDeg = 0;
        const mx = st.sx / st.cnt;
        const my = st.sy / st.cnt;
        const mu20 = st.sxx / st.cnt - mx * mx;
        const mu02 = st.syy / st.cnt - my * my;
        const mu11 = st.sxy / st.cnt - mx * my;
        if (bwRaw > bhRaw * 2.2 && Math.abs(mu20 - mu02) > 1e-3) {
          const ang = (0.5 * Math.atan2(2 * mu11, mu20 - mu02) * 180) / Math.PI;
          if (Math.abs(ang) >= 2.0 && Math.abs(ang) <= 14.0) {
            localTiltDeg = Number(ang.toFixed(1));
          }
        }

        const lightProb = st.sumP / st.cnt;
        const polarity = polarityOpt === "auto" ? verifyPhysicalPolarity(x, y, w, h, lightProb) : polarityOpt;

        regions.push({
          id: regions.length,
          x,
          y,
          w,
          h,
          rawX: st.minX * sx,
          rawY: st.minY * sy,
          rawW: bwRaw,
          rawH: bhRaw,
          estCharH: Math.max(14, Math.min(bhRaw * 0.92, srcH * 0.45)),
          meanReg: Number(meanR.toFixed(3)),
          maxReg: Number(st.maxR.toFixed(3)),
          lightProb: Number(lightProb.toFixed(3)),
          polarity,
          localTiltDeg,
          areaHm: st.cnt,
        });
      }

      // Fallback para recorte manual ("Acotar zona")
      if (regions.length === 0 && isUserRoi) {
        regions.push({
          id: 0,
          x: 0,
          y: 0,
          w: srcW,
          h: srcH,
          rawX: 0,
          rawY: 0,
          rawW: srcW,
          rawH: srcH,
          estCharH: Math.max(20, Math.min(srcH * 0.45, 96)),
          meanReg: 1.0,
          maxReg: 1.0,
          lightProb: polarityOpt === "light" ? 1.0 : 0.0,
          polarity: polarityOpt === "auto" ? "dark" : polarityOpt,
          localTiltDeg: 0,
          areaHm: hmPlane,
          isFallbackRoi: true,
        });
      }

      // 4. Orden de lectura por bandas Y (preserva filas de tablas 01/02) + izquierda a derecha
      regions.sort((a, b) => a.y + a.h * 0.5 - (b.y + b.h * 0.5));
      const bands = [];
      for (const r of regions) {
        const cy = r.y + r.h * 0.5;
        let placed = null;
        for (const b of bands) {
          const tol = 0.55 * Math.min(b.medH, r.h);
          if (Math.abs(cy - b.cy) <= tol) {
            placed = b;
            break;
          }
        }
        if (placed) {
          placed.items.push(r);
          placed.cy = placed.items.reduce((s, it) => s + it.y + it.h * 0.5, 0) / placed.items.length;
        } else {
          bands.push({ cy, medH: r.h, items: [r] });
        }
      }
      bands.sort((a, b) => a.cy - b.cy);
      const ordered = [];
      for (const b of bands) {
        b.items.sort((a, b) => a.x - b.x);
        // Puenteo horizontal de pequeños huecos de sombra dentro del mismo renglon (ej. parrafo D de 20, filas de 01)
        const mergedBand = [];
        for (const it of b.items) {
          const prev = mergedBand[mergedBand.length - 1];
          if (prev && prev.polarity === it.polarity) {
            const ovY = Math.min(prev.y + prev.h, it.y + it.h) - Math.max(prev.y, it.y);
            const minH = Math.max(1, Math.min(prev.h, it.h));
            const maxH = Math.max(prev.h, it.h);
            const gapX = it.x - (prev.x + prev.w);
            if (ovY / minH >= 0.55 && maxH / minH <= 1.65 && gapX >= -minH * 0.2 && gapX <= minH * 2.2) {
              const nx0 = Math.min(prev.x, it.x);
              const ny0 = Math.min(prev.y, it.y);
              const nx1 = Math.max(prev.x + prev.w, it.x + it.w);
              const ny1 = Math.max(prev.y + prev.h, it.y + it.h);
              prev.x = nx0;
              prev.y = ny0;
              prev.w = nx1 - nx0;
              prev.h = ny1 - ny0;
              prev.rawW = Math.max(prev.rawW, nx1 - nx0);
              prev.rawH = Math.max(prev.rawH, ny1 - ny0);
              prev.areaHm += it.areaHm;
              prev.maxReg = Math.max(prev.maxReg, it.maxReg);
              prev.meanReg = (prev.meanReg + it.meanReg) * 0.5;
              continue;
            }
          }
          mergedBand.push({ ...it });
        }
        for (const it of mergedBand) {
          it.id = ordered.length;
          ordered.push(it);
        }
      }

      // 4.5. Fusionar cajas fuertemente solapadas de igual polaridad (evita regiones duplicadas en tapas como LA GUERRA)
      const deduped = [];
      for (const r of ordered) {
        let mergedInto = null;
        for (const ex of deduped) {
          if (ex.polarity !== r.polarity) continue;
          const ix0 = Math.max(ex.x, r.x), iy0 = Math.max(ex.y, r.y);
          const ix1 = Math.min(ex.x + ex.w, r.x + r.w), iy1 = Math.min(ex.y + ex.h, r.y + r.h);
          if (ix1 <= ix0 || iy1 <= iy0) continue;
          const inter = (ix1 - ix0) * (iy1 - iy0);
          const a1 = ex.w * ex.h;
          const a2 = r.w * r.h;
          const iou = inter / Math.max(1, a1 + a2 - inter);
          const contain = inter / Math.max(1, Math.min(a1, a2));
          if (iou >= 0.35 || contain >= 0.65) {
            mergedInto = ex;
            break;
          }
        }
        if (mergedInto) {
          const nx0 = Math.min(mergedInto.x, r.x);
          const ny0 = Math.min(mergedInto.y, r.y);
          const nx1 = Math.max(mergedInto.x + mergedInto.w, r.x + r.w);
          const ny1 = Math.max(mergedInto.y + mergedInto.h, r.y + r.h);
          mergedInto.x = nx0;
          mergedInto.y = ny0;
          mergedInto.w = nx1 - nx0;
          mergedInto.h = ny1 - ny0;
          mergedInto.rawW = Math.max(mergedInto.rawW, mergedInto.w);
          mergedInto.rawH = Math.max(mergedInto.rawH, mergedInto.h);
          mergedInto.areaHm += r.areaHm;
          mergedInto.maxReg = Math.max(mergedInto.maxReg, r.maxReg);
          mergedInto.meanReg = (mergedInto.meanReg + r.meanReg) * 0.5;
        } else {
          deduped.push({ ...r, id: deduped.length });
        }
      }
      ordered.length = 0;
      for (const it of deduped) {
        it.id = ordered.length;
        ordered.push(it);
      }

      // 5. Generar overlay visual para inspector de 5 etapas (<= 900px)
      const ovScale = Math.min(1.0, 720 / Math.max(srcW, srcH));
      const ovW = Math.max(16, Math.round(srcW * ovScale));
      const ovH = Math.max(16, Math.round(srcH * ovScale));
      const oc = document.createElement("canvas");
      oc.width = ovW;
      oc.height = ovH;
      const octx = oc.getContext("2d");
      octx.drawImage(workCanvas, 0, 0, ovW, ovH);
      // Oscurecer fondo descartado y destacar zonas aprobadas
      octx.fillStyle = "rgba(17, 17, 17, 0.52)";
      octx.fillRect(0, 0, ovW, ovH);
      for (const r of ordered) {
        const rx = r.x * ovScale;
        const ry = r.y * ovScale;
        const rw = r.w * ovScale;
        const rh = r.h * ovScale;
        octx.save();
        octx.beginPath();
        octx.rect(rx, ry, rw, rh);
        octx.clip();
        octx.drawImage(workCanvas, 0, 0, ovW, ovH);
        octx.restore();
        octx.strokeStyle = r.polarity === "light" ? "#1a4be0" : "#12804a";
        octx.lineWidth = 2;
        octx.strokeRect(rx, ry, rw, rh);
      }

      const discardedPct = Number(((1 - approvedPixels / Math.max(1, hmPlane)) * 100).toFixed(1));
      const lightCount = ordered.filter((r) => r.polarity === "light").length;

      return {
        regions: ordered,
        rawMaps: { reg, ker, pol, hmW, hmH, sx, sy, srcW, srcH },
        overlayDataUrl: oc.toDataURL("image/jpeg", 0.82),
        discardedPct,
        regionCount: ordered.length,
        lightCount,
        darkCount: ordered.length - lightCount,
        elapsedMs: Math.round(performance.now() - t0),
      };
    }

    /** Verifica si una caja (workCanvas coords) cae dentro de alguna region aprobada por Etapa 2. */
    containsBox(det2, box, minScore = 0.25) {
      if (!det2 || !det2.rawMaps) return { ok: true, score: 1.0, polarity: "dark" };
      const { reg, pol, hmW, hmH, sx, sy } = det2.rawMaps;
      const cx = box.x + box.w * 0.5;
      const cy = box.y + box.h * 0.5;
      // Chequear si cae dentro de alguna caja de region aprobada (con pequeño margen para trazos finos de borde)
      if (det2.regions && det2.regions.length > 0) {
        for (const r of det2.regions) {
          if (cx >= r.x - 4 && cx <= r.x + r.w + 4 && cy >= r.y - 4 && cy <= r.y + r.h + 4) {
            return { ok: true, score: Math.max(minScore, r.meanReg || 0.7), polarity: r.polarity };
          }
        }
      }
      const sample = (px, py) => {
        const hx = Math.max(0, Math.min(hmW - 1, Math.round(px / sx)));
        const hy = Math.max(0, Math.min(hmH - 1, Math.round(py / sy)));
        return { r: reg[hy * hmW + hx], p: pol[hy * hmW + hx] };
      };
      const c = sample(cx, cy);
      const l = sample(box.x + box.w * 0.25, cy);
      const ri = sample(box.x + box.w * 0.75, cy);
      const t = sample(cx, box.y + box.h * 0.25);
      const b = sample(cx, box.y + box.h * 0.75);
      const maxR = Math.max(c.r, l.r, ri.r, t.r, b.r);
      const meanR = (c.r * 2 + l.r + ri.r + t.r + b.r) / 6;
      const score = 0.55 * maxR + 0.45 * meanR;
      const meanP = (c.p * 2 + l.p + ri.p + t.p + b.p) / 6;
      return { ok: score >= minScore, score, polarity: meanP > 0.52 ? "light" : "dark" };
    }
  }

  window.HandwareRegionStage = HandwareRegionStage;
})();
