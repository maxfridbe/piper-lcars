// Web Worker hosting piper-lcars-wasm so model decompression and VITS inference
// never block the LCARS browser UI thread.

import init, {
  init_engine,
  phonemize,
  preprocess_text,
  synthesize_wav,
} from "./pkg/piper_lcars_wasm.js";

let ready = false;

async function ensureReady() {
  if (!ready) {
    await init();
    const sampleRate = init_engine();
    ready = true;
    self.postMessage({ type: "ready", sampleRate });
  }
}

self.addEventListener("message", async (event) => {
  const msg = event.data;
  try {
    await ensureReady();

    if (msg.type === "init") {
      return;
    }

    if (msg.type === "preview") {
      const preprocessed = preprocess_text(
        msg.text,
        msg.collapseComplex,
        msg.expandText,
      );
      const ipa = phonemize(msg.text, msg.collapseComplex, msg.expandText);
      self.postMessage({
        type: "preview",
        id: msg.id,
        preprocessed,
        ipa,
      });
      return;
    }

    if (msg.type === "synthesize") {
      const t0 = performance.now();
      const preprocessed = preprocess_text(
        msg.text,
        msg.collapseComplex,
        msg.expandText,
      );
      const ipa = phonemize(msg.text, msg.collapseComplex, msg.expandText);
      const wav = synthesize_wav(
        msg.text,
        msg.speed,
        msg.volume,
        msg.noiseScale,
        msg.noiseW,
        msg.seed >>> 0,
        msg.sentenceSilence,
        msg.collapseComplex,
        msg.expandText,
      );
      const elapsedMs = performance.now() - t0;
      const copy = new Uint8Array(wav);
      self.postMessage(
        {
          type: "synthesized",
          id: msg.id,
          preprocessed,
          ipa,
          elapsedMs,
          wavBuffer: copy.buffer,
        },
        [copy.buffer],
      );
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});

ensureReady().catch((err) => {
  self.postMessage({
    type: "error",
    message: err instanceof Error ? err.message : String(err),
  });
});
