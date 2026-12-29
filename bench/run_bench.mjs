/**
 * Handware End-to-End Headless Edge Benchmark Runner
 *
 * Drives the REAL production web engine (`app/engine.js` + `app/modelo/handware.onnx`
 * + `app/modelo/prototypes.json` + ES/EN dictionaries) inside headless Microsoft Edge
 * via CDP against http://127.0.0.1:8770/ (auto-launching app/server.py on a fallback
 * port if 8770 is not reachable).
 *
 * Usage:
 *   node bench/run_bench.mjs
 *   node bench/run_bench.mjs --only 01,13,20,amigos
 *   node bench/run_bench.mjs --category handwritten_page,real_photo
 *   node bench/run_bench.mjs --out bench/baseline_report.json
 *   node bench/run_bench.mjs --no-debug
 */
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const PY_VENV = path.join(ROOT, ".venv", "Scripts", "python.exe");

function parseArgs(argv) {
  const opts = {
    only: null,
    category: null,
    out: path.join(ROOT, "bench", "report.json"),
    raw: path.join(ROOT, "bench", "raw_results.json"),
    gt: path.join(ROOT, "bench", "ground_truth.json"),
    debugDir: path.join(ROOT, "bench", "debug"),
    saveDebug: true,
    appPort: 8770,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--only" && argv[i + 1]) opts.only = new Set(argv[++i].split(",").map((s) => s.trim()));
    else if (a === "--category" && argv[i + 1]) opts.category = new Set(argv[++i].split(",").map((s) => s.trim()));
    else if (a === "--out" && argv[i + 1]) opts.out = path.resolve(ROOT, argv[++i]);
    else if (a === "--raw" && argv[i + 1]) opts.raw = path.resolve(ROOT, argv[++i]);
    else if (a === "--port" && argv[i + 1]) opts.appPort = Number(argv[++i]);
    else if (a === "--no-debug") opts.saveDebug = false;
  }
  return opts;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
    srv.on("error", reject);
  });
}

async function isHttpAlive(url) {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(1500) });
    return res.ok;
  } catch {
    return false;
  }
}

async function ensureAppServer(preferredPort) {
  const prefUrl = `http://127.0.0.1:${preferredPort}/`;
  if (await isHttpAlive(prefUrl)) {
    return { url: prefUrl, proc: null };
  }
  // Launch a temporary local server serving app/
  const port = await getFreePort();
  const pyCode = `
import mimetypes
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/octet-stream", ".onnx")
class Q(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", ${port}), partial(Q, directory=r"${path.join(ROOT, "app")}")).serve_forever()
`;
  const proc = spawn(PY_VENV, ["-c", pyCode], { stdio: "ignore" });
  const url = `http://127.0.0.1:${port}/`;
  for (let i = 0; i < 30; i++) {
    if (await isHttpAlive(url)) return { url, proc };
    await sleep(200);
  }
  proc.kill("SIGKILL");
  throw new Error("Could not start temporary local app server");
}

async function getWsUrl(cdpPort) {
  for (let i = 0; i < 60; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${cdpPort}/json/list`);
      const list = await res.json();
      const page = list.find((t) => t.type === "page");
      if (page && page.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(200);
  }
  throw new Error("Could not connect to Edge CDP");
}

function makeCdp(wsUrl) {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const pending = new Map();
  const errors = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result);
    } else if (
      msg.method === "Runtime.exceptionThrown" ||
      (msg.method === "Runtime.consoleAPICalled" && msg.params?.type === "error")
    ) {
      errors.push(msg.params);
    }
  };
  const ready = new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = rej;
  });
  return {
    ready,
    errors,
    send(method, params = {}) {
      const mid = ++id;
      return new Promise((resolve, reject) => {
        pending.set(mid, { resolve, reject });
        ws.send(JSON.stringify({ id: mid, method, params }));
      });
    },
    async evalAsync(expression) {
      const res = await this.send("Runtime.evaluate", {
        expression,
        awaitPromise: true,
        returnByValue: true,
      });
      if (res.exceptionDetails) {
        const desc =
          res.exceptionDetails.exception?.description ||
          res.exceptionDetails.text ||
          JSON.stringify(res.exceptionDetails);
        throw new Error(`Browser eval error: ${desc}`);
      }
      return res.result?.value;
    },
    close() {
      ws.close();
    },
  };
}

async function main() {
  const opts = parseArgs(process.argv);
  const gt = JSON.parse(fs.readFileSync(opts.gt, "utf-8"));
  let items = gt.items;
  if (opts.only) items = items.filter((it) => opts.only.has(it.id));
  if (opts.category) items = items.filter((it) => opts.category.has(it.category));
  if (items.length === 0) {
    console.error("No benchmark items match filters.");
    process.exit(1);
  }

  if (opts.saveDebug) fs.mkdirSync(opts.debugDir, { recursive: true });

  const { url: appUrl, proc: serverProc } = await ensureAppServer(opts.appPort);
  const cdpPort = await getFreePort();
  const profileDir = path.join(ROOT, "bench", `.edge_prof_${Date.now()}_${process.pid}`);
  fs.mkdirSync(profileDir, { recursive: true });

  const edgeProc = spawn(
    EDGE,
    [
      "--headless=new",
      `--remote-debugging-port=${cdpPort}`,
      `--user-data-dir=${profileDir}`,
      "--no-first-run",
      "--disable-gpu",
      "--disable-extensions",
      "--window-size=1440,900",
      "about:blank",
    ],
    { stdio: "ignore" }
  );

  let cdp;
  const tSuiteStart = Date.now();
  try {
    const wsUrl = await getWsUrl(cdpPort);
    cdp = makeCdp(wsUrl);
    await cdp.ready;
    await cdp.send("Runtime.enable");
    await cdp.send("Page.enable");
    await cdp.send("DOM.enable");
    await cdp.send("Network.enable");
    await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
    await cdp.send("Page.navigate", { url: appUrl });

    // Wait for page + HandwareEngine to exist, unregister any SW, and init our dedicated benchmark engine
    // reading EXACT default UI options from index.html so we mirror production 100%!
    const initInfo = await cdp.evalAsync(`(async () => {
      for (let i = 0; i < 120; i++) {
        if (window.HandwareEngine && document.getElementById('photoRangeC')) break;
        await new Promise(r => setTimeout(r, 150));
      }
      if (!window.HandwareEngine) throw new Error('HandwareEngine not loaded');
      if (navigator.serviceWorker) {
        const regs = await navigator.serviceWorker.getRegistrations();
        for (const r of regs) await r.unregister();
      }
      const eng = new HandwareEngine();
      await eng.init();
      window.__benchEng = eng;

      const inp = document.createElement('input');
      inp.type = 'file';
      inp.id = '__benchFileInput';
      inp.style.display = 'none';
      document.body.appendChild(inp);

      window.__benchUiOpts = () => ({
        thresholdC: Number(document.getElementById('photoRangeC')?.value ?? 9),
        removeLines: Boolean(document.getElementById('photoChkLines')?.checked ?? true),
        polarity: document.getElementById('selPolarity')?.value ?? 'auto',
        topK: Number(document.getElementById('rangeTopK')?.value ?? 4),
        beamWidth: 70,
        bigramWeight: Number(document.getElementById('rangeBigram')?.value ?? 0.35),
        langMode: document.getElementById('selLang')?.value ?? 'es',
        maxDim: 2200,
        autoOrient: Boolean(document.getElementById('chkAutoOrient')?.checked ?? true),
      });

      window.__renderDebugOverlay = async (res, id, trueRotDeg) => {
        const wc = res.workCanvas;
        if (!wc) return null;
        const maxH = 1280;
        const s = Math.min(1.0, maxH / Math.max(wc.width, wc.height));
        const lw = Math.max(16, Math.round(wc.width * s));
        const lh = Math.max(16, Math.round(wc.height * s));
        const headH = 38;
        const hasBin = Boolean(res.binaryDataUrl);
        let binImg = null;
        if (hasBin) {
          binImg = await new Promise((resolve) => {
            const bi = new Image();
            bi.onload = () => resolve(bi);
            bi.onerror = () => resolve(null);
            bi.src = res.binaryDataUrl;
          });
        }
        const totalW = binImg ? lw * 2 + 8 : lw;
        const cv = document.createElement('canvas');
        cv.width = totalW;
        cv.height = lh + headH;
        const ctx = cv.getContext('2d');
        ctx.fillStyle = '#111827';
        ctx.fillRect(0, 0, cv.width, cv.height);

        // Header strip
        ctx.fillStyle = '#f9fafb';
        ctx.font = 'bold 16px monospace';
        const rotDeg = ((res.autoRotCw || 0) * 90) % 360;
        const rotOk = rotDeg === (trueRotDeg % 360) ? 'OK' : 'WRONG';
        ctx.fillText(
          \`[\${id}] rot=+\${rotDeg}deg (exp \${trueRotDeg}deg \${rotOk}) | deskew=\${(res.deskewDeg||0).toFixed(1)}deg | pol=\${res.polarityUsed} | words=\${(res.words||[]).length} glyphs=\${res.glyphCount||0} rej=\${res.rejectedCount||0} | \${res.elapsedMs}ms\`,
          12,
          25
        );

        // Left: workCanvas + boxes + decoded word labels
        ctx.save();
        ctx.translate(0, headH);
        ctx.drawImage(wc, 0, 0, lw, lh);

        // Rejected boxes (red dashed)
        if (res.rejectedBoxes && res.rejectedBoxes.length) {
          ctx.strokeStyle = 'rgba(239, 68, 68, 0.75)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([4, 3]);
          for (const b of res.rejectedBoxes) {
            ctx.strokeRect(b.x * s, b.y * s, b.w * s, b.h * s);
          }
          ctx.setLineDash([]);
        }

        // Valid word boxes + labels
        ctx.font = 'bold 11px monospace';
        for (const w of res.words || []) {
          ctx.strokeStyle = w.isConfirmed ? 'rgba(16, 185, 129, 0.9)' : 'rgba(245, 158, 11, 0.95)';
          ctx.lineWidth = 1.6;
          let minX = Infinity, minY = Infinity;
          for (const b of w.boxes || []) {
            ctx.strokeRect(b.x * s, b.y * s, b.w * s, b.h * s);
            if (b.x * s < minX) minX = b.x * s;
            if (b.y * s < minY) minY = b.y * s;
          }
          if (isFinite(minX) && w.text) {
            const tw = ctx.measureText(w.text).width + 4;
            const ly = Math.max(12, minY - 2);
            ctx.fillStyle = w.isConfirmed ? 'rgba(6, 78, 59, 0.82)' : 'rgba(146, 64, 14, 0.85)';
            ctx.fillRect(minX, ly - 10, tw, 12);
            ctx.fillStyle = '#ffffff';
            ctx.fillText(w.text, minX + 2, ly);
          }
        }
        ctx.restore();

        // Right: binarized mask
        if (binImg) {
          ctx.drawImage(binImg, lw + 8, headH, lw, lh);
        }
        return cv.toDataURL('image/jpeg', 0.82);
      };

      window.__runOneBench = async (id, trueRotDeg, saveDebug) => {
        const inp = document.getElementById('__benchFileInput');
        const file = inp.files && inp.files[0];
        if (!file) throw new Error('No file set on __benchFileInput');
        const url = URL.createObjectURL(file);
        try {
          const img = await new Promise((resolve, reject) => {
            const im = new Image();
            im.onload = () => resolve(im);
            im.onerror = (e) => reject(new Error('Image load failed'));
            im.src = url;
          });
          const srcCv = document.createElement('canvas');
          srcCv.width = img.width;
          srcCv.height = img.height;
          srcCv.getContext('2d').drawImage(img, 0, 0);

          const uiOpts = window.__benchUiOpts();
          const res = await window.__benchEng.readPhotoAuto(srcCv, uiOpts);

          let debugDataUrl = null;
          if (saveDebug) {
            debugDataUrl = await window.__renderDebugOverlay(res, id, trueRotDeg);
          }

          const wordsOut = (res.words || []).map((w) => {
            const gs = w.glyphs || [];
            const sims = gs.map((g) => g.bestCharSim).filter((v) => typeof v === 'number');
            const meanSim = sims.length ? Number((sims.reduce((a, b) => a + b, 0) / sims.length).toFixed(4)) : null;
            const top1Raw = gs.map((g) => g.topK?.[0]?.char || '?').join('');
            return {
              lineIndex: w.lineIndex,
              text: w.text,
              top1Raw,
              isConfirmed: Boolean(w.isConfirmed),
              sources: w.sources || [],
              score: Number((w.score || 0).toFixed(3)),
              len: gs.length,
              meanSim,
            };
          });

          const autoRotCw = res.autoRotCw || 0;
          return {
            id,
            text: res.text || '',
            lines: res.lines || [],
            words: wordsOut,
            glyphCount: res.glyphCount || 0,
            rejectedCount: res.rejectedCount || 0,
            autoRotCw,
            autoRotDeg: ((autoRotCw % 4) + 4) % 4 * 90,
            deskewDeg: Number((res.deskewDeg || 0).toFixed(2)),
            polarityUsed: res.polarityUsed || '',
            workW: res.workW || 0,
            workH: res.workH || 0,
            srcW: img.width,
            srcH: img.height,
            elapsedMs: res.elapsedMs || 0,
            debugDataUrl,
          };
        } finally {
          URL.revokeObjectURL(url);
        }
      };

      return {
        uiOpts: window.__benchUiOpts(),
        classes: eng.classes.length,
        esDict: eng.esDict.size,
        enDict: eng.enDict.size,
        minCharSim: eng.minCharSim,
        softmaxScale: eng.softmaxScale,
      };
    })()`);

    console.log("Engine initialized in headless Edge:", JSON.stringify(initInfo));

    const doc = await cdp.send("DOM.getDocument");
    const inpNode = await cdp.send("DOM.querySelector", {
      nodeId: doc.root.nodeId,
      selector: "#__benchFileInput",
    });

    const results = [];
    for (let idx = 0; idx < items.length; idx++) {
      const it = items[idx];
      const absFile = path.isAbsolute(it.file) ? it.file : path.resolve(ROOT, it.file);
      if (!fs.existsSync(absFile)) {
        console.error(`[${it.id}] MISSING FILE: ${absFile}`);
        results.push({ id: it.id, error: `Missing file: ${absFile}` });
        continue;
      }

      process.stdout.write(`[${idx + 1}/${items.length}] Running ${it.id} (${path.basename(absFile)})... `);
      try {
        await cdp.send("DOM.setFileInputFiles", {
          nodeId: inpNode.nodeId,
          files: [absFile],
        });
        const r = await cdp.evalAsync(
          `window.__runOneBench(${JSON.stringify(it.id)}, ${it.true_rot_cw}, ${opts.saveDebug})`
        );
        let debugRel = "";
        if (opts.saveDebug && r.debugDataUrl) {
          const b64 = r.debugDataUrl.replace(/^data:image\/\w+;base64,/, "");
          const dbgPath = path.join(opts.debugDir, `${it.id}.jpg`);
          fs.writeFileSync(dbgPath, Buffer.from(b64, "base64"));
          debugRel = path.relative(ROOT, dbgPath).replace(/\\/g, "/");
        }
        delete r.debugDataUrl;
        r.debugImage = debugRel;
        results.push(r);
        const rotMark = r.autoRotDeg === it.true_rot_cw ? "OK" : `WRONG(exp ${it.true_rot_cw})`;
        console.log(
          `rot=${r.autoRotDeg}°[${rotMark}] deskew=${r.deskewDeg}° words=${r.words.length} glyphs=${r.glyphCount} rej=${r.rejectedCount} ${r.elapsedMs}ms`
        );
      } catch (err) {
        console.log(`ERROR: ${err.message}`);
        results.push({ id: it.id, error: err.message });
      }
    }

    const rawOut = {
      meta: {
        timestamp: new Date().toISOString(),
        appUrl,
        uiOpts: initInfo.uiOpts,
        engineInfo: {
          classes: initInfo.classes,
          esDict: initInfo.esDict,
          enDict: initInfo.enDict,
          minCharSim: initInfo.minCharSim,
          softmaxScale: initInfo.softmaxScale,
        },
        consoleErrors: cdp.errors.length,
        suiteElapsedMs: Date.now() - tSuiteStart,
      },
      results,
    };
    fs.writeFileSync(opts.raw, JSON.stringify(rawOut, null, 2), "utf-8");

    console.log(`\nSaved raw results to ${path.relative(ROOT, opts.raw)} (console errors: ${cdp.errors.length})`);
    if (cdp.errors.length) {
      for (const e of cdp.errors.slice(0, 5)) console.log("  CONSOLE_ERR:", JSON.stringify(e).slice(0, 250));
    }

    // Invoke bench/score.py to produce bench/report.json and print table
    const py = spawnSync(
      PY_VENV,
      [path.join(ROOT, "bench", "score.py"), "--gt", opts.gt, "--raw", opts.raw, "--out", opts.out],
      { cwd: ROOT, encoding: "utf-8" }
    );
    if (py.stdout) process.stdout.write(py.stdout);
    if (py.stderr) process.stderr.write(py.stderr);
    if (py.status !== 0) process.exit(py.status || 1);
  } finally {
    if (cdp) cdp.close();
    try { edgeProc.kill("SIGKILL"); } catch {}
    if (serverProc) {
      try { serverProc.kill("SIGKILL"); } catch {}
    }
    await sleep(300);
    try { fs.rmSync(profileDir, { recursive: true, force: true }); } catch {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
