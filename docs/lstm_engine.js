/**
 * CadenceAI In-Browser Neural Music Engine
 * Executes real PyTorch-trained MusicLSTM weights (dequantized from Int16),
 * builds Standard MIDI (.mid) binaries, and synthesizes stereo PCM (.wav) audio.
 */

const NOTE_SEMITONES = {
  C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, F: 5,
  "F#": 6, Gb: 6, G: 7, "G#": 8, Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11,
};
const PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export const SCALES = {
  "Free": { pcs: new Set([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), root: "C4" },
  "C Major": { pcs: new Set([0, 2, 4, 5, 7, 9, 11]), root: "C4" },
  "A Minor": { pcs: new Set([9, 11, 0, 2, 4, 5, 7]), root: "A4" },
  "G Major": { pcs: new Set([7, 9, 11, 0, 2, 4, 6]), root: "G4" },
  "D Dorian": { pcs: new Set([2, 4, 5, 7, 9, 11, 0]), root: "D4" },
  "F Major": { pcs: new Set([5, 7, 9, 10, 0, 2, 4]), root: "F4" },
  "E Minor": { pcs: new Set([4, 6, 7, 9, 11, 0, 2]), root: "E4" },
  "C Pentatonic": { pcs: new Set([0, 2, 4, 7, 9]), root: "C4" },
  "C Blues": { pcs: new Set([0, 3, 5, 6, 7, 10]), root: "C4" },
};

export function pitchNameToMidi(name) {
  const m = /^([A-Ga-g][#b]?)(-?\d+)$/.exec(name.trim());
  if (!m) return null;
  const base = m[1][0].toUpperCase() + m[1].slice(1);
  const semi = NOTE_SEMITONES[base];
  if (semi === undefined) return null;
  const oct = parseInt(m[2], 10);
  return (oct + 1) * 12 + semi;
}

export function midiToPitchName(midi) {
  const oct = Math.floor(midi / 12) - 1;
  return `${PITCH_NAMES[((midi % 12) + 12) % 12]}${oct}`;
}

function tokenPitchClasses(token) {
  if (!token || token === "<UNK>" || token.startsWith("R:")) return [];
  const head = token.split("|", 1)[0];
  if (head.startsWith("N:")) {
    const m = pitchNameToMidi(head.slice(2));
    return m !== null ? [((m % 12) + 12) % 12] : [];
  }
  if (head.startsWith("C:")) {
    const pcs = [];
    for (const p of head.slice(2).split(".")) {
      const m = pitchNameToMidi(p);
      if (m !== null) pcs.push(((m % 12) + 12) % 12);
    }
    return pcs;
  }
  return [];
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, x))));
}

export class BrowserMusicLSTM {
  constructor(bundle, weightsBuffer) {
    this.bundle = bundle;
    this.config = bundle.config;
    this.vocabSize = bundle.vocab_size;
    this.tokenToIdx = bundle.token_to_idx;
    this.idxToToken = bundle.idx_to_token;
    this.tensors = {};

    const view = new DataView(weightsBuffer);
    for (const [name, meta] of Object.entries(bundle.tensors)) {
      const arr = new Float32Array(meta.length);
      const scale = meta.scale;
      let off = meta.byteOffset;
      for (let i = 0; i < meta.length; i++, off += 2) {
        arr[i] = view.getInt16(off, true) * scale;
      }
      this.tensors[name] = { data: arr, shape: meta.shape };
    }
  }

  static async load(bundleUrl = "./demo_bundle.json", weightsUrl = "./model_weights.bin") {
    const [bRes, wRes] = await Promise.all([fetch(bundleUrl), fetch(weightsUrl)]);
    if (!bRes.ok || !wRes.ok) {
      throw new Error("Failed to load neural model bundle.");
    }
    const [bundle, weightsBuf] = await Promise.all([bRes.json(), wRes.arrayBuffer()]);
    return new BrowserMusicLSTM(bundle, weightsBuf);
  }

  createZeroStates() {
    const L = this.config.num_layers;
    const H = this.config.hidden_size;
    const h = [];
    const c = [];
    for (let l = 0; l < L; l++) {
      h.push(new Float32Array(H));
      c.push(new Float32Array(H));
    }
    return { h, c };
  }

  forwardStep(tokenIdx, states) {
    const E = this.config.embedding_dim;
    const H = this.config.hidden_size;
    const L = this.config.num_layers;

    const embTable = this.tensors["embedding.weight"].data;
    let layerIn = new Float32Array(E);
    const embOffset = tokenIdx * E;
    for (let i = 0; i < E; i++) layerIn[i] = embTable[embOffset + i];

    for (let l = 0; l < L; l++) {
      const wIh = this.tensors[`lstm.weight_ih_l${l}`].data;
      const wHh = this.tensors[`lstm.weight_hh_l${l}`].data;
      const bIh = this.tensors[`lstm.bias_ih_l${l}`].data;
      const bHh = this.tensors[`lstm.bias_hh_l${l}`].data;
      const inDim = l === 0 ? E : H;
      const hPrev = states.h[l];
      const cPrev = states.c[l];

      const gates = new Float32Array(4 * H);
      for (let row = 0; row < 4 * H; row++) {
        let sum = bIh[row] + bHh[row];
        const ihOff = row * inDim;
        for (let k = 0; k < inDim; k++) sum += wIh[ihOff + k] * layerIn[k];
        const hhOff = row * H;
        for (let k = 0; k < H; k++) sum += wHh[hhOff + k] * hPrev[k];
        gates[row] = sum;
      }

      const hNew = new Float32Array(H);
      const cNew = new Float32Array(H);
      for (let k = 0; k < H; k++) {
        const iGate = sigmoid(gates[k]);
        const fGate = sigmoid(gates[H + k]);
        const gGate = Math.tanh(gates[2 * H + k]);
        const oGate = sigmoid(gates[3 * H + k]);
        const cVal = fGate * cPrev[k] + iGate * gGate;
        cNew[k] = cVal;
        hNew[k] = oGate * Math.tanh(cVal);
      }
      states.h[l] = hNew;
      states.c[l] = cNew;
      layerIn = hNew;
    }

    // LayerNorm
    const gamma = this.tensors["norm.weight"].data;
    const beta = this.tensors["norm.bias"].data;
    let mean = 0;
    for (let k = 0; k < H; k++) mean += layerIn[k];
    mean /= H;
    let variance = 0;
    for (let k = 0; k < H; k++) {
      const d = layerIn[k] - mean;
      variance += d * d;
    }
    variance /= H;
    const invStd = 1.0 / Math.sqrt(variance + 1e-5);
    const normed = new Float32Array(H);
    for (let k = 0; k < H; k++) {
      normed[k] = (layerIn[k] - mean) * invStd * gamma[k] + beta[k];
    }

    // Linear head
    const fcW = this.tensors["fc.weight"].data;
    const fcB = this.tensors["fc.bias"].data;
    const logits = new Float32Array(this.vocabSize);
    for (let v = 0; v < this.vocabSize; v++) {
      let sum = fcB[v];
      const off = v * H;
      for (let k = 0; k < H; k++) sum += fcW[off + k] * normed[k];
      logits[v] = sum;
    }
    return logits;
  }

  buildScaleMask(scaleName) {
    if (!scaleName || scaleName === "Free" || !SCALES[scaleName]) return null;
    const allowedPcs = SCALES[scaleName].pcs;
    const mask = new Uint8Array(this.vocabSize);
    let count = 0;
    for (let idx = 1; idx < this.vocabSize; idx++) {
      const tok = this.idxToToken[String(idx)];
      if (!tok) continue;
      if (tok.startsWith("R:")) {
        mask[idx] = 1;
        continue;
      }
      const pcs = tokenPitchClasses(tok);
      if (pcs.length && pcs.every((pc) => allowedPcs.has(pc))) {
        mask[idx] = 1;
        count++;
      }
    }
    return count >= 8 ? mask : null;
  }

  resolveSeed(seedNotes, seedPiece) {
    if (seedNotes && seedNotes.trim()) {
      const matched = [];
      for (const raw of seedNotes.replace(/,/g, " ").split(/\s+/)) {
        const item = raw.trim();
        if (!item) continue;
        if (this.tokenToIdx[item] !== undefined) {
          matched.push(this.tokenToIdx[item]);
          continue;
        }
        const norm = item.replace("-", "b").toUpperCase();
        const found = Object.entries(this.tokenToIdx).find(
          ([tok]) => tok.toUpperCase().startsWith(`N:${norm}|`)
        );
        if (found) matched.push(found[1]);
      }
      if (matched.length) {
        return { indices: matched.slice(-this.config.seq_length), label: `Custom motif (${matched.length} tokens)` };
      }
    }

    const pieces = this.bundle.seed_pieces || [];
    let chosen = pieces.find((p) => p.file === seedPiece);
    if (!chosen && pieces.length) {
      chosen = pieces[Math.floor(Math.random() * pieces.length)];
    }
    if (chosen) {
      return { indices: chosen.seed_indices.slice(), label: `Corpus seed: ${chosen.file}` };
    }
    return { indices: [1, 2, 3, 4], label: "Vocabulary seed" };
  }

  sampleLogits(logits, recent, temperature, topK, topP, scaleMask) {
    const V = logits.length;
    const scores = new Float32Array(logits);
    scores[0] = -Infinity;

    for (const prev of recent.slice(-4)) {
      if (prev > 0) scores[prev] = scores[prev] > 0 ? scores[prev] / 1.18 : scores[prev] * 1.18;
    }
    if (scaleMask) {
      for (let i = 1; i < V; i++) {
        if (!scaleMask[i]) scores[i] = -Infinity;
      }
    }

    const temp = Math.max(0.2, Math.min(2.0, temperature));
    const candidates = [];
    for (let i = 1; i < V; i++) {
      if (Number.isFinite(scores[i])) {
        candidates.push({ idx: i, val: scores[i] / temp });
      }
    }
    if (!candidates.length) return 1;

    candidates.sort((a, b) => b.val - a.val);
    const kSlice = topK > 0 ? candidates.slice(0, Math.min(topK, candidates.length)) : candidates;

    const maxV = kSlice[0].val;
    let sumExp = 0;
    for (const c of kSlice) {
      c.p = Math.exp(c.val - maxV);
      sumExp += c.p;
    }
    for (const c of kSlice) c.p /= sumExp;

    // Top-P nucleus cutoff
    const nucleus = [];
    let cum = 0;
    for (const c of kSlice) {
      nucleus.push(c);
      cum += c.p;
      if (cum >= topP && nucleus.length >= 1) break;
    }

    let nSum = 0;
    for (const c of nucleus) nSum += c.p;
    let r = Math.random() * nSum;
    for (const c of nucleus) {
      r -= c.p;
      if (r <= 0) return c.idx;
    }
    return nucleus[0].idx;
  }

  generate({
    numTokens = 96,
    temperature = 0.85,
    topK = 16,
    topP = 0.92,
    tempoBpm = 108,
    scale = "Free",
    loopResolve = true,
    timbre = "acoustic_piano",
    seedNotes = "",
    seedPiece = "",
    title = "",
  } = {}) {
    const { indices: seedIndices, label: seedLabel } = this.resolveSeed(seedNotes, seedPiece);
    const scaleMask = this.buildScaleMask(scale);

    const states = this.createZeroStates();
    let logits = null;
    for (const idx of seedIndices) {
      logits = this.forwardStep(idx, states);
    }

    const generated = [];
    const recent = [...seedIndices];
    for (let step = 0; step < numTokens; step++) {
      const nextIdx = this.sampleLogits(logits, recent, temperature, topK, topP, scaleMask);
      generated.push(nextIdx);
      recent.push(nextIdx);
      logits = this.forwardStep(nextIdx, states);
    }

    const finalIndices = seedNotes.trim() ? [...seedIndices, ...generated] : generated;
    const tokens = finalIndices
      .map((i) => this.idxToToken[String(i)])
      .filter((t) => t && t !== "<UNK>");

    if (loopResolve && tokens.length) {
      const root = (SCALES[scale] || SCALES["Free"]).root;
      const cad = `N:${root}|2`;
      if (tokens[tokens.length - 1] !== cad) tokens.push(cad);
    }

    const pianoRoll = tokensToPianoRoll(tokens, tempoBpm);
    const totalSec = pianoRoll.length ? Math.max(...pianoRoll.map((n) => n.end)) : 1.0;
    const pitches = pianoRoll.map((n) => n.pitch);
    const pitchRange = pitches.length
      ? `${midiToPitchName(Math.min(...pitches))} - ${midiToPitchName(Math.max(...pitches))}`
      : "N/A";

    return {
      id: `live_${Date.now()}`,
      title: title.trim() || `${scale} ${timbre.replace(/_/g, " ")}`,
      seed_source: seedLabel,
      detected_key: scale === "Free" ? "Learned Corpus Harmony" : scale,
      pitch_range: pitchRange,
      duration_sec: Number((totalSec + 0.65).toFixed(2)),
      note_event_count: pianoRoll.length,
      tokens_preview: tokens.slice(0, 64),
      piano_roll: pianoRoll,
      tempo_bpm: tempoBpm,
      timbre,
    };
  }
}

export function tokensToPianoRoll(tokens, tempoBpm = 108) {
  const secPerBeat = 60.0 / Math.max(40, tempoBpm);
  let offsetBeats = 0.0;
  const events = [];

  for (const tok of tokens) {
    if (tok.startsWith("R:")) {
      const dur = parseFloat(tok.slice(2)) || 0.5;
      offsetBeats += dur;
      continue;
    }
    const parts = tok.split("|");
    if (parts.length !== 2) continue;
    const head = parts[0];
    const durBeats = parseFloat(parts[1]) || 0.5;
    const startSec = offsetBeats * secPerBeat;
    const durSec = Math.max(0.06, durBeats * secPerBeat);

    if (head.startsWith("N:")) {
      const midi = pitchNameToMidi(head.slice(2));
      if (midi !== null) {
        events.push({
          pitch: midi,
          name: midiToPitchName(midi),
          start: Number(startSec.toFixed(4)),
          end: Number((startSec + durSec).toFixed(4)),
          duration: Number(durSec.toFixed(4)),
          velocity: 86,
        });
      }
      offsetBeats += durBeats;
    } else if (head.startsWith("C:")) {
      for (const p of head.slice(2).split(".")) {
        const midi = pitchNameToMidi(p);
        if (midi !== null) {
          events.push({
            pitch: midi,
            name: midiToPitchName(midi),
            start: Number(startSec.toFixed(4)),
            end: Number((startSec + durSec).toFixed(4)),
            duration: Number(durSec.toFixed(4)),
            velocity: 78,
          });
        }
      }
      offsetBeats += durBeats;
    }
  }
  return events;
}

function writeVarLen(out, value) {
  let buffer = value & 0x7f;
  const bytes = [];
  while ((value >>= 7) > 0) {
    bytes.push((value & 0x7f) | 0x80);
  }
  bytes.reverse();
  for (const b of bytes) out.push(b);
  out.push(buffer);
}

export function buildMidiFileBytes(pianoRoll, tempoBpm = 108) {
  const ticksPerBeat = 480;
  const secPerBeat = 60.0 / Math.max(40, tempoBpm);
  const tempoUs = Math.round(secPerBeat * 1_000_000);

  const rawEvents = [];
  for (const ev of pianoRoll) {
    const startTick = Math.max(0, Math.round((ev.start / secPerBeat) * ticksPerBeat));
    const endTick = Math.max(startTick + 24, Math.round((ev.end / secPerBeat) * ticksPerBeat));
    rawEvents.push({ tick: startTick, type: 0x90, note: ev.pitch, vel: ev.velocity || 84 });
    rawEvents.push({ tick: endTick, type: 0x80, note: ev.pitch, vel: 0 });
  }
  rawEvents.sort((a, b) => a.tick - b.tick || a.type - b.type);

  const trackBytes = [];
  // Meta: Set Tempo
  writeVarLen(trackBytes, 0);
  trackBytes.push(0xff, 0x51, 0x03, (tempoUs >> 16) & 0xff, (tempoUs >> 8) & 0xff, tempoUs & 0xff);
  // Program Change: Acoustic Grand Piano (0)
  writeVarLen(trackBytes, 0);
  trackBytes.push(0xc0, 0x00);

  let lastTick = 0;
  for (const e of rawEvents) {
    const delta = Math.max(0, e.tick - lastTick);
    lastTick = e.tick;
    writeVarLen(trackBytes, delta);
    trackBytes.push(e.type, e.note & 0x7f, e.vel & 0x7f);
  }

  // End of Track
  writeVarLen(trackBytes, 0);
  trackBytes.push(0xff, 0x2f, 0x00);

  const header = [
    0x4d, 0x54, 0x68, 0x64, // MThd
    0x00, 0x00, 0x00, 0x06,
    0x00, 0x00, // Format 0
    0x00, 0x01, // 1 track
    (ticksPerBeat >> 8) & 0xff, ticksPerBeat & 0xff,
    0x4d, 0x54, 0x72, 0x6b, // MTrk
    (trackBytes.length >> 24) & 0xff,
    (trackBytes.length >> 16) & 0xff,
    (trackBytes.length >> 8) & 0xff,
    trackBytes.length & 0xff,
  ];
  return new Uint8Array([...header, ...trackBytes]);
}

export function synthesizeWavBlob(pianoRoll, timbre = "acoustic_piano", sampleRate = 22050) {
  const maxEnd = pianoRoll.length ? Math.max(...pianoRoll.map((n) => n.end)) : 1.0;
  const totalSec = maxEnd + 0.65;
  const totalSamples = Math.max(sampleRate, Math.ceil(totalSec * sampleRate));
  const left = new Float32Array(totalSamples);
  const right = new Float32Array(totalSamples);

  for (const ev of pianoRoll) {
    const freq = 440.0 * Math.pow(2, (ev.pitch - 69) / 12.0);
    const dur = Math.max(0.06, ev.duration);
    const release = timbre === "warm_pad" ? 0.4 : 0.22;
    const nSamples = Math.min(totalSamples, Math.ceil((dur + release) * sampleRate));
    const noteSamples = Math.ceil(dur * sampleRate);
    const amp = Math.pow((ev.velocity || 84) / 127.0, 1.25);

    const pan = Math.max(-0.45, Math.min(0.45, (ev.pitch - 60) / 36.0));
    const lGain = Math.sqrt(0.5 * (1.0 - pan)) * amp;
    const rGain = Math.sqrt(0.5 * (1.0 + pan)) * amp;
    const startIdx = Math.max(0, Math.floor(ev.start * sampleRate));

    const attackSec = timbre === "warm_pad" ? Math.min(0.14, dur * 0.35) : 0.006;
    const attackSamples = Math.max(1, Math.floor(attackSec * sampleRate));

    for (let i = 0; i < nSamples && startIdx + i < totalSamples; i++) {
      const t = i / sampleRate;
      let sig = 0;
      if (timbre === "electric_piano") {
        sig = (Math.sin(2 * Math.PI * freq * t) + 0.35 * Math.sin(4 * Math.PI * freq * t) * Math.exp(-3.2 * t)
          + 0.12 * Math.sin(14 * Math.PI * freq * t) * Math.exp(-15 * t)) * Math.exp(-1.5 * t);
      } else if (timbre === "pluck_harp") {
        sig = (0.85 * Math.sin(2 * Math.PI * freq * t) + 0.48 * Math.sin(4 * Math.PI * freq * t) * Math.exp(-4.5 * t)
          + 0.25 * Math.sin(6 * Math.PI * freq * t) * Math.exp(-8 * t)) * Math.exp(-2.6 * t);
      } else if (timbre === "warm_pad") {
        sig = (0.55 * Math.sin(2 * Math.PI * freq * t) + 0.45 * Math.sin(2 * Math.PI * freq * 1.0035 * t)
          + 0.2 * Math.sin(4 * Math.PI * freq * t)) * Math.exp(-0.4 * t);
      } else {
        sig = (Math.sin(2 * Math.PI * freq * t) + 0.42 * Math.sin(4 * Math.PI * freq * t) * Math.exp(-2.0 * t)
          + 0.22 * Math.sin(6 * Math.PI * freq * t) * Math.exp(-4.0 * t)
          + 0.1 * Math.sin(8 * Math.PI * freq * t) * Math.exp(-6.5 * t)) * Math.exp(-1.9 * t);
      }

      let env = 1.0;
      if (i < attackSamples) env = i / attackSamples;
      else if (i >= noteSamples) env = Math.pow(Math.max(0, 1.0 - (i - noteSamples) / (nSamples - noteSamples)), 1.6);

      const sampleVal = sig * env;
      left[startIdx + i] += sampleVal * lGain;
      right[startIdx + i] += sampleVal * rGain;
    }
  }

  // Peak normalize with soft tanh limiting
  let peak = 0;
  for (let i = 0; i < totalSamples; i++) {
    const a = Math.max(Math.abs(left[i]), Math.abs(right[i]));
    if (a > peak) peak = a;
  }
  const scale = peak > 1e-6 ? 0.88 / Math.tanh(1.15) / Math.max(peak, 1.0) : 1.0;

  const dataBytes = totalSamples * 4;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };

  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 2, true); // Stereo
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 4, true);
  dv.setUint16(32, 4, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataBytes, true);

  let pos = 44;
  for (let i = 0; i < totalSamples; i++, pos += 4) {
    const l = Math.max(-1, Math.min(1, Math.tanh(left[i] * scale * 1.15)));
    const r = Math.max(-1, Math.min(1, Math.tanh(right[i] * scale * 1.15)));
    dv.setInt16(pos, Math.round(l * 32767), true);
    dv.setInt16(pos + 2, Math.round(r * 32767), true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
