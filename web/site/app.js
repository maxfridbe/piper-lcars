// LCARS Vocal Synthesis browser controller (pure ES module, zero build tools).

const PRESETS = {
  nebula:
    "Long range sensors detect a class two nebula, approximately four light years from our present position. Shield efficiency within the cloud will be reduced by 37%.",
  redalert:
    "Warning. Red alert. All hands to battle stations. Coolant pressure in the secondary system is falling. Engineering has been notified.",
  log:
    "Session 686c7a8a-942b-48ee-b95f-2af69633fea0 verified on 2026-12-21 at 14:30. Check https://github.com/OHF-Voice/piper1-gpl and /var/log/lcars.log for v1.2.3 telemetry.",
  chrono:
    "The ship's chronometer reads 14:30. There are 412 crew members aboard. The temperature in the observation lounge has been adjusted to 21°C.",
  diagnostic:
    "Diagnostic level three completed with zero errors detected. Authorization accepted. Library computer access and retrieval system is fully operational.",
};

const DEFAULTS = {
  speed: 0.85,
  volume: 1.2,
  noiseScale: 0.667,
  noiseW: 0.8,
  silence: 0.2,
  seed: 0,
  collapseComplex: true,
  expandText: true,
};

const els = {
  status: document.getElementById("engine-status"),
  text: document.getElementById("text-input"),
  charCount: document.getElementById("char-count"),
  clearBtn: document.getElementById("clear-btn"),
  toggleCollapse: document.getElementById("toggle-collapse"),
  toggleExpand: document.getElementById("toggle-expand"),
  previewBtn: document.getElementById("preview-btn"),
  synthBtn: document.getElementById("synth-btn"),
  downloadLink: document.getElementById("download-link"),
  chimeToggle: document.getElementById("chime-toggle"),
  resetBtn: document.getElementById("reset-btn"),
  optSpeed: document.getElementById("opt-speed"),
  optVolume: document.getElementById("opt-volume"),
  optNoiseScale: document.getElementById("opt-noise-scale"),
  optNoiseW: document.getElementById("opt-noise-w"),
  optSilence: document.getElementById("opt-silence"),
  optSeed: document.getElementById("opt-seed"),
  valSpeed: document.getElementById("val-speed"),
  valVolume: document.getElementById("val-volume"),
  valNoiseScale: document.getElementById("val-noise-scale"),
  valNoiseW: document.getElementById("val-noise-w"),
  valSilence: document.getElementById("val-silence"),
  valSeed: document.getElementById("val-seed"),
  waveform: document.getElementById("waveform"),
  player: document.getElementById("audio-player"),
  metaDuration: document.getElementById("meta-duration"),
  metaElapsed: document.getElementById("meta-elapsed"),
  metaRtf: document.getElementById("meta-rtf"),
  metaSize: document.getElementById("meta-size"),
  preprocessedOut: document.getElementById("preprocessed-out"),
  phonemesOut: document.getElementById("phonemes-out"),
};

let engineReady = false;
let busy = false;
let chimeEnabled = true;
let collapseComplex = DEFAULTS.collapseComplex;
let expandText = DEFAULTS.expandText;
let currentBlobUrl = null;
let requestId = 0;
let audioCtx = null;

function playLcarsChime(freq = 1046.5, duration = 0.065) {
  if (!chimeEnabled) return;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
    gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + duration);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + duration);
  } catch {
    // Ignore autoplay restriction errors.
  }
}

function setStatus(label, cssClass) {
  els.status.textContent = label;
  els.status.className = `status-pill ${cssClass}`;
}

function updateCharCount() {
  els.charCount.textContent = `${els.text.value.length} CHARS`;
}

function syncOutputs() {
  els.valSpeed.textContent = `${Number(els.optSpeed.value).toFixed(2)}x`;
  els.valVolume.textContent = `${Number(els.optVolume.value).toFixed(2)}x`;
  els.valNoiseScale.textContent = Number(els.optNoiseScale.value).toFixed(3);
  els.valNoiseW.textContent = Number(els.optNoiseW.value).toFixed(3);
  els.valSilence.textContent = `${Number(els.optSilence.value).toFixed(2)} s`;
  els.valSeed.textContent = String(els.optSeed.value || 0);
}

function syncToggles() {
  els.toggleCollapse.classList.toggle("active", collapseComplex);
  els.toggleCollapse.setAttribute("aria-pressed", String(collapseComplex));
  els.toggleCollapse.textContent = `COLLAPSE COMPLEX: ${collapseComplex ? "ON" : "OFF"}`;

  els.toggleExpand.classList.toggle("active", expandText);
  els.toggleExpand.setAttribute("aria-pressed", String(expandText));
  els.toggleExpand.textContent = `EXPAND TEXT: ${expandText ? "ON" : "OFF"}`;
}

function setButtonsEnabled(enabled) {
  els.synthBtn.disabled = !enabled;
  els.previewBtn.disabled = !enabled;
}

function drawIdleWaveform() {
  const ctx = els.waveform.getContext("2d");
  const { width, height } = els.waveform;
  ctx.fillStyle = "#040408";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#2b2740";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();
}

function drawWavWaveform(wavBytes) {
  const ctx = els.waveform.getContext("2d");
  const { width, height } = els.waveform;
  ctx.fillStyle = "#040408";
  ctx.fillRect(0, 0, width, height);

  // Skip 44-byte RIFF/WAV header to read signed 16-bit LE PCM samples.
  if (wavBytes.byteLength <= 44) return;
  const view = new DataView(wavBytes.buffer, wavBytes.byteOffset + 44, wavBytes.byteLength - 44);
  const sampleCount = Math.floor(view.byteLength / 2);
  if (sampleCount === 0) return;

  const bars = 150;
  const step = Math.max(1, Math.floor(sampleCount / bars));
  const barW = width / bars;
  const mid = height / 2;

  for (let b = 0; b < bars; b++) {
    let peak = 0;
    const start = b * step;
    const end = Math.min(sampleCount, start + step);
    for (let i = start; i < end; i++) {
      const mag = Math.abs(view.getInt16(i * 2, true)) / 32768;
      if (mag > peak) peak = mag;
    }
    const barH = Math.max(2, peak * (height - 14));
    ctx.fillStyle = peak > 0.72 ? "#eb943a" : peak > 0.35 ? "#ea9c72" : "#baa4e5";
    ctx.fillRect(b * barW + 1, mid - barH / 2, Math.max(2, barW - 2), barH);
  }
}

const worker = new Worker("./worker.js", { type: "module" });

worker.addEventListener("message", (event) => {
  const msg = event.data;

  if (msg.type === "ready") {
    engineReady = true;
    setStatus(`ONLINE · ${msg.sampleRate} HZ`, "status-ready");
    setButtonsEnabled(true);
    return;
  }

  if (msg.type === "preview") {
    els.preprocessedOut.textContent = msg.preprocessed || "—";
    els.phonemesOut.textContent = msg.ipa || "—";
    return;
  }

  if (msg.type === "synthesized") {
    busy = false;
    setButtonsEnabled(true);
    setStatus("ONLINE · READY", "status-ready");

    const wavBytes = new Uint8Array(msg.wavBuffer);
    const sampleRate = new DataView(wavBytes.buffer).getUint32(24, true);
    const dataBytes = Math.max(0, wavBytes.byteLength - 44);
    const durationSec = sampleRate > 0 ? dataBytes / (sampleRate * 2) : 0;
    const elapsedSec = msg.elapsedMs / 1000;
    const rtf = elapsedSec > 0 ? durationSec / elapsedSec : 0;

    els.preprocessedOut.textContent = msg.preprocessed || "—";
    els.phonemesOut.textContent = msg.ipa || "—";
    els.metaDuration.textContent = `${durationSec.toFixed(2)} s`;
    els.metaElapsed.textContent = `${elapsedSec.toFixed(2)} s`;
    els.metaRtf.textContent = `${rtf.toFixed(2)}x RT`;
    els.metaSize.textContent = `${(wavBytes.byteLength / 1024).toFixed(1)} KB`;

    drawWavWaveform(wavBytes);

    if (currentBlobUrl) {
      URL.revokeObjectURL(currentBlobUrl);
    }
    const blob = new Blob([wavBytes], { type: "audio/wav" });
    currentBlobUrl = URL.createObjectURL(blob);
    els.player.src = currentBlobUrl;
    els.player.play().catch(() => {});

    els.downloadLink.href = currentBlobUrl;
    els.downloadLink.classList.remove("disabled");
    els.downloadLink.setAttribute("aria-disabled", "false");
    playLcarsChime(1318.5, 0.055);
    return;
  }

  if (msg.type === "error") {
    busy = false;
    if (engineReady) setButtonsEnabled(true);
    setStatus(`FAULT: ${msg.message}`, "status-error");
  }
});

// Event listeners
els.text.addEventListener("input", updateCharCount);
[
  els.optSpeed,
  els.optVolume,
  els.optNoiseScale,
  els.optNoiseW,
  els.optSilence,
  els.optSeed,
].forEach((input) => input.addEventListener("input", syncOutputs));

els.clearBtn.addEventListener("click", () => {
  playLcarsChime(784, 0.05);
  els.text.value = "";
  updateCharCount();
  els.text.focus();
});

els.toggleCollapse.addEventListener("click", () => {
  playLcarsChime(987.8, 0.05);
  collapseComplex = !collapseComplex;
  syncToggles();
});

els.toggleExpand.addEventListener("click", () => {
  playLcarsChime(987.8, 0.05);
  expandText = !expandText;
  syncToggles();
});

els.chimeToggle.addEventListener("click", () => {
  chimeEnabled = !chimeEnabled;
  els.chimeToggle.setAttribute("aria-pressed", String(chimeEnabled));
  els.chimeToggle.innerHTML = `<span class="code">CHIME</span> ${chimeEnabled ? "ENABLED" : "MUTED"}`;
  if (chimeEnabled) playLcarsChime(1174.7, 0.06);
});

els.resetBtn.addEventListener("click", () => {
  playLcarsChime(880, 0.06);
  els.optSpeed.value = String(DEFAULTS.speed);
  els.optVolume.value = String(DEFAULTS.volume);
  els.optNoiseScale.value = String(DEFAULTS.noiseScale);
  els.optNoiseW.value = String(DEFAULTS.noiseW);
  els.optSilence.value = String(DEFAULTS.silence);
  els.optSeed.value = String(DEFAULTS.seed);
  collapseComplex = DEFAULTS.collapseComplex;
  expandText = DEFAULTS.expandText;
  syncOutputs();
  syncToggles();
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    playLcarsChime(1174.7, 0.05);
    const key = btn.getAttribute("data-preset");
    if (key && PRESETS[key]) {
      els.text.value = PRESETS[key];
      updateCharCount();
    }
  });
});

els.previewBtn.addEventListener("click", () => {
  if (!engineReady || busy) return;
  playLcarsChime(1046.5, 0.05);
  worker.postMessage({
    type: "preview",
    id: ++requestId,
    text: els.text.value,
    collapseComplex,
    expandText,
  });
});

els.synthBtn.addEventListener("click", () => {
  if (!engineReady || busy) return;
  const text = els.text.value.trim();
  if (!text) return;

  playLcarsChime(1046.5, 0.06);
  busy = true;
  setButtonsEnabled(false);
  setStatus("SYNTHESIZING...", "status-busy");

  worker.postMessage({
    type: "synthesize",
    id: ++requestId,
    text,
    speed: Number(els.optSpeed.value),
    volume: Number(els.optVolume.value),
    noiseScale: Number(els.optNoiseScale.value),
    noiseW: Number(els.optNoiseW.value),
    sentenceSilence: Number(els.optSilence.value),
    seed: Number(els.optSeed.value) || 0,
    collapseComplex,
    expandText,
  });
});

updateCharCount();
syncOutputs();
syncToggles();
drawIdleWaveform();
