/**
 * Handware v2 — Etapa 1: Orientacion 360° e inclinacion fina (orient.onnx)
 *
 * Preprocesado identico a modelo/train_orient.py:
 *   - Letterbox preservando aspect ratio a 256×256 RGB en [0, 1]
 *   - Relleno = mediana RGB de los bordes (evita cuñas negras y distorsion de angulos)
 *
 * Salida:
 *   { autoRotCw: 0|1|2|3, remCw: deg, deskewDeg: -remCw, confidence: 0..1, probs: [4], elapsedMs }
 */
(() => {
  const INPUT_SIZE = 256;

  function computeBorderMedianRgb(rgba, w, h) {
    const b = Math.max(1, Math.min(4, (h / 16) | 0, (w / 16) | 0));
    const rs = [], gs = [], bs = [];
    const stride = Math.max(1, Math.floor((w + h) / 160));
    const push = (x, y) => {
      const p = (y * w + x) * 4;
      rs.push(rgba[p]);
      gs.push(rgba[p + 1]);
      bs.push(rgba[p + 2]);
    };
    for (let x = 0; x < w; x += stride) {
      for (let y = 0; y < b; y++) push(x, y);
      for (let y = h - b; y < h; y++) push(x, y);
    }
    for (let y = b; y < h - b; y += stride) {
      for (let x = 0; x < b; x++) push(x, y);
      for (let x = w - b; x < w; x++) push(x, y);
    }
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    const m = rs.length >> 1;
    return [rs[m] ?? 200, gs[m] ?? 200, bs[m] ?? 200];
  }

  class HandwareOrientStage {
    constructor() {
      this.session = null;
      this.ready = false;
      this.size = INPUT_SIZE;
    }

    async init(modelUrl) {
      try {
        this.session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ["wasm"],
        });
        this.ready = true;
      } catch (err) {
        console.warn("Etapa 1 (orient.onnx) no disponible:", err);
        this.session = null;
        this.ready = false;
      }
      return this.ready;
    }

    async predict(srcCanvas) {
      if (!this.ready || !this.session || !srcCanvas) return null;
      const t0 = performance.now();
      const sw = srcCanvas.width;
      const sh = srcCanvas.height;

      // Muestreo rapido de mediana de bordes en un canvas chico si la foto es gigante
      const sampleScale = Math.min(1.0, 256 / Math.max(sw, sh));
      const mw = Math.max(8, Math.round(sw * sampleScale));
      const mh = Math.max(8, Math.round(sh * sampleScale));
      const mc = document.createElement("canvas");
      mc.width = mw;
      mc.height = mh;
      const mctx = mc.getContext("2d", { willReadFrequently: true });
      mctx.drawImage(srcCanvas, 0, 0, sw, sh, 0, 0, mw, mh);
      const [fr, fg, fb] = computeBorderMedianRgb(mctx.getImageData(0, 0, mw, mh).data, mw, mh);

      // Letterbox manteniendo aspect ratio a 256x256
      const sz = this.size;
      const scale = sz / Math.max(sw, sh);
      const nw = Math.max(1, Math.min(sz, Math.round(sw * scale)));
      const nh = Math.max(1, Math.min(sz, Math.round(sh * scale)));
      const ox = Math.floor((sz - nw) / 2);
      const oy = Math.floor((sz - nh) / 2);

      const c = document.createElement("canvas");
      c.width = sz;
      c.height = sz;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.fillStyle = `rgb(${fr},${fg},${fb})`;
      ctx.fillRect(0, 0, sz, sz);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(srcCanvas, 0, 0, sw, sh, ox, oy, nw, nh);
      const rgba = ctx.getImageData(0, 0, sz, sz).data;

      const plane = sz * sz;
      const chw = new Float32Array(3 * plane);
      const inv = 1.0 / 255.0;
      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        chw[i] = rgba[p] * inv;
        chw[plane + i] = rgba[p + 1] * inv;
        chw[2 * plane + i] = rgba[p + 2] * inv;
      }

      const tensor = new ort.Tensor("float32", chw, [1, 3, sz, sz]);
      const out = await this.session.run({ image: tensor });
      const probsRaw = out.rot_probs.data;
      const remRaw = out.rem_cw.data[0];

      let bestIdx = 0;
      let bestP = probsRaw[0];
      for (let i = 1; i < 4; i++) {
        if (probsRaw[i] > bestP) {
          bestP = probsRaw[i];
          bestIdx = i;
        }
      }

      let remCw = Number.isFinite(remRaw) ? Math.max(-44.5, Math.min(44.5, remRaw)) : 0;
      if (Math.abs(remCw) < 0.7) remCw = 0;

      return {
        autoRotCw: bestIdx,
        rotDegCw: bestIdx * 90,
        remCw,
        deskewDeg: Number((-remCw).toFixed(1)),
        confidence: Number(bestP.toFixed(4)),
        probs: [
          Number(probsRaw[0].toFixed(4)),
          Number(probsRaw[1].toFixed(4)),
          Number(probsRaw[2].toFixed(4)),
          Number(probsRaw[3].toFixed(4)),
        ],
        elapsedMs: Math.round(performance.now() - t0),
      };
    }
  }

  window.HandwareOrientStage = HandwareOrientStage;
})();
