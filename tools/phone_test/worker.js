// One run: load the engine and model, time one recording twice. A fresh worker per run frees the memory.
const say = (type, data = {}) => postMessage({ type, ...data });

async function download(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const size = Number(r.headers.get("Content-Length"));
  const out = new Uint8Array(size), reader = r.body.getReader();
  let at = 0, shown = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, at);
    at += value.length;
    if (at - shown > size / 50) { shown = at; say("status", { text: `Downloading model: ${Math.round((100 * at) / size)}%` }); }
  }
  if (at !== size) throw new Error("the model download was cut short");
  return out;
}

onmessage = async ({ data: { engine, threads, audio } }) => {
  try {
    const gpu = engine === "gpu";
    const ort = await import(gpu ? "./ort/ort.webgpu.bundle.min.mjs" : "./ort/ort.wasm.bundle.min.mjs");
    const wasm = `ort-wasm-simd-threaded${gpu ? ".asyncify" : ""}.wasm`;
    ort.env.wasm.wasmPaths = { wasm: new URL(`./ort/${wasm}`, location.href).href };  // the rest is inside the bundle
    ort.env.wasm.numThreads = threads;
    let model = await download(gpu ? "./q8_gpu.onnx" : "./q8_cpu.onnx");
    say("status", { text: "Loading the model into memory…" });
    let t = performance.now();
    const session = await ort.InferenceSession.create(model, { executionProviders: [gpu ? "webgpu" : "wasm"] });
    model = null;
    const load = (performance.now() - t) / 1000;

    // Same preparation as the Python version: zero mean, unit variance.
    let mean = 0, variance = 0;
    for (const v of audio) mean += v / audio.length;
    for (const v of audio) variance += (v - mean) ** 2 / audio.length;
    const x = audio.map((v) => (v - mean) / Math.sqrt(variance + 1e-7));

    const runs = [];
    let ids;
    for (const n of [1, 2]) {
      say("status", { text: `Analysing the recording, run ${n} of 2…` });
      t = performance.now();
      const { logits } = await session.run({ input_values: new ort.Tensor("float32", x, [1, x.length]) });
      const y = await logits.getData();
      runs.push((performance.now() - t) / 1000);
      const V = logits.dims[2];
      ids = new Array(logits.dims[1]);
      for (let f = 0; f < ids.length; f++) {
        let best = 0;
        for (let j = 0; j < V; j++) {
          const v = y[f * V + j];
          if (!Number.isFinite(v)) throw new Error("the engine returned invalid numbers");
          if (v > y[f * V + best]) best = j;
        }
        ids[f] = best;
      }
      logits.dispose();
    }
    say("done", { load, runs, ids });
  } catch (e) {
    say("error", { text: String(e?.message ?? e) });
  }
};
