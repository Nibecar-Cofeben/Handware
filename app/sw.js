const CACHE_NAME = "handware-offline-v12";

const APP_SHELL = [
  "./",
  "./index.html",
  "./styles.css",
  "./app.js",
  "./engine.js",
  "./pipeline/orient.js",
  "./pipeline/regions.js",
  "./pipeline/splitter.js",
  "./manifest.json",
  "./icon.svg",
];

const HEAVY_ASSETS = [
  "./modelo/orient.onnx?v=v12",
  "./modelo/region_selector.onnx?v=v12",
  "./modelo/letter_splitter.onnx?v=v12",
  "./modelo/handware.onnx?v=v12",
  "./modelo/prototypes.json?v=v12",
  "./datos/bigrams.json",
  "./datos/freq.json",
  "./datos/es.txt",
  "./datos/en.txt",
  "./vendor/ort/ort.min.js",
  "./vendor/ort/ort-wasm-simd-threaded.mjs",
  "./vendor/ort/ort-wasm-simd-threaded.wasm",
  "./vendor/heic2any/heic2any.min.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll([...APP_SHELL, ...HEAVY_ASSETS]))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.includes("/downloads/")) return;

  const isHeavy =
    url.pathname.includes("/modelo/") ||
    url.pathname.includes("/datos/") ||
    url.pathname.includes("/vendor/");

  if (isHeavy) {
    event.respondWith(
      caches.open(CACHE_NAME).then((cache) =>
        cache.match(event.request).then(
          (cached) =>
            cached ||
            fetch(event.request).then((res) => {
              if (res && res.ok) {
                cache.put(event.request, res.clone());
              }
              return res;
            })
        )
      )
    );
    return;
  }

  event.respondWith(
    fetch(event.request)
      .then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
        }
        return res;
      })
      .catch(() =>
        caches.open(CACHE_NAME).then((c) => c.match(event.request).then((m) => m || c.match("./index.html")))
      )
  );
});
