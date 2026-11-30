// Runs the SRGAN model off the main thread so the page stays responsive.
// The model takes a fixed 128x128 RGB tile in [0,1] (NCHW) and returns 512x512.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const TILE = 128;     // model input size
const SCALE = 4;
const OVERLAP = 16;   // LR pixels shared by neighbouring tiles, hides seams

let session = null;
let backend = null;

async function createSession() {
  const opts = (ep) => ({
    executionProviders: [ep],
    externalData: [{ path: "srgan.data", data: "srgan.data" }],
    graphOptimizationLevel: "all",
  });
  if ("gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        session = await ort.InferenceSession.create("srgan.onnx", opts("webgpu"));
        backend = "webgpu";
        return;
      }
    } catch (e) {
      console.warn("WebGPU unavailable, falling back to WASM:", e);
    }
  }
  session = await ort.InferenceSession.create("srgan.onnx", opts("wasm"));
  backend = "wasm";
}

// Tile start positions along one axis, plus the slice of each tile's output we keep.
// Neighbouring tiles overlap; each owns the half of the overlap nearest to it.
function layout(size) {
  const stride = TILE - OVERLAP;
  const starts = [];
  for (let s = 0; ; s += stride) {
    if (s + TILE >= size) { starts.push(Math.max(0, size - TILE)); break; }
    starts.push(s);
  }
  const uniq = [...new Set(starts)];
  return uniq.map((s, i) => {
    const from = i === 0 ? 0 : Math.floor((s + uniq[i - 1] + TILE) / 2);
    const to = i === uniq.length - 1 ? size : Math.floor((uniq[i + 1] + s + TILE) / 2);
    return { start: s, from, to };
  });
}

async function upscale({ width, height, rgba }) {
  // Pad small images up to one tile by repeating edge pixels.
  const W = Math.max(width, TILE), H = Math.max(height, TILE);
  const px = (x, y) => (Math.min(y, height - 1) * width + Math.min(x, width - 1)) * 4;

  const outW = width * SCALE, outH = height * SCALE;
  const out = new Uint8ClampedArray(outW * outH * 4);
  const cols = layout(W), rows = layout(H);
  const total = cols.length * rows.length;
  const input = new Float32Array(3 * TILE * TILE);
  const plane = TILE * TILE, oPlane = TILE * SCALE * TILE * SCALE, oT = TILE * SCALE;
  let done = 0;

  for (const r of rows) {
    for (const c of cols) {
      for (let y = 0; y < TILE; y++) {
        for (let x = 0; x < TILE; x++) {
          const i = px(c.start + x, r.start + y), j = y * TILE + x;
          input[j] = rgba[i] / 255;
          input[plane + j] = rgba[i + 1] / 255;
          input[2 * plane + j] = rgba[i + 2] / 255;
        }
      }
      const feeds = { image: new ort.Tensor("float32", input, [1, 3, TILE, TILE]) };
      const result = await session.run(feeds);
      const sr = result.upscaled_image.data;

      // Copy the part of this tile we own into the output, skipping padding.
      const x0 = c.from * SCALE, x1 = Math.min(c.to, width) * SCALE;
      const y0 = r.from * SCALE, y1 = Math.min(r.to, height) * SCALE;
      const ox = c.start * SCALE, oy = r.start * SCALE;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const j = (y - oy) * oT + (x - ox), o = (y * outW + x) * 4;
          out[o] = sr[j] * 255;
          out[o + 1] = sr[oPlane + j] * 255;
          out[o + 2] = sr[2 * oPlane + j] * 255;
          out[o + 3] = 255;
        }
      }
      for (const t of Object.values(result)) t.dispose?.();
      done++;
      postMessage({ type: "progress", done, total });
    }
  }
  postMessage({ type: "done", width: outW, height: outH, rgba: out }, [out.buffer]);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      await createSession();
      postMessage({ type: "ready", backend });
    } else if (data.type === "upscale") {
      await upscale(data);
    }
  } catch (e) {
    postMessage({ type: "error", message: String(e?.message || e) });
  }
};
