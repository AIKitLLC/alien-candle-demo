// web/app.js -- UI controller for the Pure-Alien WebAssembly LLM Inference Demo.
const $ = (id) => document.getElementById(id);

const worker = new Worker('./worker.js', { type: 'module' });
let reqSeq = 1;
const pending = new Map();
let refBench = null;
let loadedModel = null;

function callWorker(cmd, payload = {}, onEvent = null) {
  const id = reqSeq++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onEvent });
    worker.postMessage({ id, cmd, ...payload });
  });
}

worker.onmessage = (ev) => {
  const msg = ev.data;
  const slot = pending.get(msg.id);
  if (!slot) return;
  if (msg.stream || msg.progress) {
    if (slot.onEvent) slot.onEvent(msg);
    return;
  }
  pending.delete(msg.id);
  if (msg.ok) slot.resolve(msg.res);
  else slot.reject(new Error(msg.err));
};

function setStatus(state, text) {
  $('statusDot').className = `status-dot ${state}`;
  $('statusText').textContent = text;
}

function fmtBytes(b) {
  if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
  return `${b} B`;
}

// Built-in tiny GPT-2 ByteLevel BPE tokenizer for instant offline Tokenizer Lab testing.
function buildDemoTokenizerJson() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  const map = new Map();
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  }
  for (let i = 0; i < bs.length; i++) map.set(bs[i], String.fromCharCode(cs[i]));
  const vocab = {};
  for (let b = 0; b < 256; b++) vocab[map.get(b)] = b;
  let nextId = 256;
  const merges = [];
  const addWord = (word) => {
    let syms = Array.from(word, (ch) => map.get(ch.charCodeAt(0)));
    while (syms.length > 1) {
      const a = syms[0], b = syms[1];
      const merged = a + b;
      if (!(merged in vocab)) {
        merges.push(`${a} ${b}`);
        vocab[merged] = nextId++;
      }
      syms = [merged, ...syms.slice(2)];
    }
  };
  ['The', ' capital', ' of', ' France', ' is', ' Paris', 'Alien', ' WASM', ' SIMD', ' candle', 'hello', ' world'].forEach(addWord);
  vocab['<|im_start|>'] = nextId++;
  vocab['<|im_end|>'] = nextId++;
  return JSON.stringify({
    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
    decoder: { type: 'ByteLevel', add_prefix_space: true, trim_offsets: true, use_regex: true },
    model: { type: 'BPE', vocab, merges },
    added_tokens: [
      { id: vocab['<|im_start|>'], content: '<|im_start|>', special: true },
      { id: vocab['<|im_end|>'], content: '<|im_end|>', special: true },
    ],
  });
}

function updateModelCards(info) {
  loadedModel = info;
  if (!info || !info.loaded) {
    $('statModel').textContent = 'Unloaded';
    $('statWeights').textContent = '—';
    $('statKv').textContent = '0';
    return;
  }
  const qNames = ['F32', 'Q8_0', 'Q4_LUT', 'Q4_LUT+FWHT64', 'Ternary-1.58b'];
  $('statModel').textContent = `${info.layers}L · H=${info.hidden}`;
  $('statModelSub').textContent = `vocab=${info.vocab} · ${qNames[info.quant_mode] || info.quant_mode}`;
  $('statWeights').textContent = fmtBytes(info.weight_bytes);
  $('statWeightsSub').textContent = `total ${fmtBytes(info.total_bytes)}`;
  $('statKv').textContent = `${info.kv_seq_len} / ${info.max_seq}`;
  $('statTok').textContent = info.has_tokenizer ? 'HF BPE' : (info.has_gguf_vocab ? 'GGUF Vocab' : 'ID Fallback');
}

function parseFallbackIds(str) {
  const nums = str.split(/[\s,]+/).map((s) => parseInt(s, 10)).filter((n) => Number.isFinite(n) && n >= 0);
  return nums.length > 0 ? nums : [1, 2, 3, 4];
}

function svgBarChart(title, rows, maxVal, unit) {
  const W = 640;
  const rowH = 28;
  const padL = 165;
  const padR = 88;
  const H = 36 + rows.length * rowH;
  const plotW = W - padL - padR;
  const bars = rows.map((r, idx) => {
    const y = 30 + idx * rowH;
    const w = Math.max(2, (r.value / Math.max(0.0001, maxVal)) * plotW);
    const fill = r.color || '#38bdf8';
    return `<g>
      <text x="${padL - 10}" y="${y + 16}" fill="#cbd5e1" font-size="11.5" font-family="ui-monospace,monospace" text-anchor="end">${esc(r.label)}</text>
      <rect x="${padL}" y="${y + 4}" width="${plotW}" height="16" rx="4" fill="#1e293b"/>
      <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="16" rx="4" fill="${fill}"/>
      <text x="${padL + w + 8}" y="${y + 16}" fill="#e6edf7" font-size="11" font-family="ui-monospace,monospace">${esc(r.display || `${r.value} ${unit}`)}</text>
    </g>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(title)}">
    <text x="6" y="18" fill="#93a4bd" font-size="12" font-weight="600" font-family="sans-serif">${esc(title)}</text>
    ${bars}
  </svg>`;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// Tabs
document.querySelectorAll('nav.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav.tabs button').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    $(`tab-${btn.dataset.tab}`).classList.add('active');
  });
});

// Range readout sync
const bindRange = (id, outId, fmt = (v) => v) => {
  const el = $(id);
  const out = $(outId);
  const upd = () => { out.textContent = fmt(el.value); };
  el.addEventListener('input', upd);
  upd();
};
bindRange('slTemp', 'vTemp', (v) => Number(v).toFixed(2));
bindRange('slTopK', 'vTopK');
bindRange('slTopP', 'vTopP', (v) => Number(v).toFixed(2));
bindRange('slMinP', 'vMinP', (v) => Number(v).toFixed(2));
bindRange('slRepPen', 'vRepPen', (v) => Number(v).toFixed(2));
bindRange('slMaxTok', 'vMaxTok');

// Init SyntheticLlama
$('btnLoadSynth').addEventListener('click', async () => {
  try {
    setStatus('', 'Initializing SyntheticLlama in WASM...');
    const qm = parseInt($('selQuant').value, 10);
    const seed = parseInt($('inSeed').value, 10) || 42;
    const res = await callWorker('initSynthetic', {
      vocab: 2048, hidden: 128, inter: 256, layers: 2, heads: 4, kvHeads: 2, quantMode: qm, seed,
    });
    updateModelCards(res.info);
    setStatus('ready', `SyntheticLlama ready in ${res.loadMs} ms (0 host imports)`);
  } catch (err) {
    setStatus('err', `Error: ${err.message}`);
  }
});

// Generate streaming
$('btnGenerate').addEventListener('click', async () => {
  $('btnGenerate').disabled = true;
  $('btnSpec').disabled = true;
  $('genOut').textContent = '';
  const idsOut = [];
  try {
    setStatus('', 'Running pure-Alien WASM inference...');
    const res = await callWorker('generate', {
      promptText: $('inPrompt').value,
      fallbackIds: parseFallbackIds($('inFallbackIds').value),
      maxTokens: parseInt($('slMaxTok').value, 10),
      temp: parseFloat($('slTemp').value),
      topK: parseInt($('slTopK').value, 10),
      topP: parseFloat($('slTopP').value),
      minP: parseFloat($('slMinP').value),
      repeatPenalty: parseFloat($('slRepPen').value),
      seed: parseInt($('inSeed').value, 10) || 42,
    }, (ev) => {
      idsOut.push(ev.tok);
      $('genOut').textContent += ev.piece;
      $('genIds').textContent = `ids (${idsOut.length}): [${idsOut.join(', ')}]`;
      $('statSpeed').textContent = `${ev.decodeTokS || '—'} tok/s`;
      $('statSpeedSub').textContent = `prefill ${ev.prefillMs} ms`;
    });
    updateModelCards(res.info);
    $('statSpeed').textContent = `${res.decodeTokS} tok/s`;
    $('statSpeedSub').textContent = `e2e ${res.tokS} tok/s · prefill ${res.prefillMs} ms`;
    $('genIds').textContent = `prompt=[${res.promptIds.join(', ')}] → gen (${res.genIds.length})=[${res.genIds.join(', ')}]`;
    setStatus('ready', `Generated ${res.genIds.length} tokens in ${(res.prefillMs + res.decodeMs).toFixed(1)} ms (${res.decodeTokS} tok/s decode)`);
  } catch (err) {
    setStatus('err', `Generate error: ${err.message}`);
  } finally {
    $('btnGenerate').disabled = false;
    $('btnSpec').disabled = false;
  }
});

// Lossless Suffix N-gram Speculative Decode
$('btnSpec').addEventListener('click', async () => {
  $('btnGenerate').disabled = true;
  $('btnSpec').disabled = true;
  try {
    setStatus('', 'Running lossless Suffix N-gram SpecDecode...');
    const res = await callWorker('specDecode', {
      promptText: $('inPrompt').value,
      fallbackIds: parseFallbackIds($('inFallbackIds').value),
      maxNew: parseInt($('slMaxTok').value, 10),
      draftK: 4,
    });
    $('genOut').textContent = res.text;
    $('genIds').textContent = `SpecDecode: drafted=${res.drafted}, accepted=${res.accepted}, steps=${res.steps}/${res.tokens.length}, tokens=[${res.tokens.join(', ')}]`;
    $('statSpeed').textContent = `${res.tokS} tok/s`;
    $('statSpeedSub').textContent = `accepted ${res.accepted}/${res.drafted} · ${res.steps} target steps`;
    setStatus('ready', `SpecDecode done: ${res.tokens.length} tok in ${res.totalMs} ms (${res.accepted}/${res.drafted} accepted)`);
  } catch (err) {
    setStatus('err', `SpecDecode error: ${err.message}`);
  } finally {
    $('btnGenerate').disabled = false;
    $('btnSpec').disabled = false;
  }
});

// File drag-and-drop helpers
function wireDropzone(zoneId, inputId, onFile) {
  const z = $(zoneId);
  const inp = $(inputId);
  z.addEventListener('click', () => inp.click());
  inp.addEventListener('change', () => { if (inp.files[0]) onFile(inp.files[0]); });
  z.addEventListener('dragover', (ev) => { ev.preventDefault(); z.classList.add('drag'); });
  z.addEventListener('dragleave', () => z.classList.remove('drag'));
  z.addEventListener('drop', (ev) => {
    ev.preventDefault(); z.classList.remove('drag');
    if (ev.dataTransfer.files[0]) onFile(ev.dataTransfer.files[0]);
  });
}

wireDropzone('dzGguf', 'fileGguf', async (file) => {
  try {
    setStatus('', `Parsing ${file.name} (${fmtBytes(file.size)}) locally in WASM...`);
    const buf = await file.arrayBuffer();
    const qm = parseInt($('selQuant').value, 10);
    const res = await callWorker('loadGguf', { buffer: buf, quantMode: qm });
    updateModelCards(res.info);
    setStatus('ready', `Loaded GGUF ${file.name} in ${res.loadMs} ms (0 bytes uploaded)`);
  } catch (err) {
    setStatus('err', `GGUF load error: ${err.message}`);
  }
});

const loadTokFile = async (file) => {
  try {
    setStatus('', `Loading tokenizer ${file.name}...`);
    const buf = await file.arrayBuffer();
    const res = await callWorker('loadTokenizer', { buffer: buf });
    updateModelCards(res.info);
    $('tokStatus').textContent = `Loaded ${file.name}: vocab=${res.vocab} (${res.loadMs} ms)`;
    setStatus('ready', `Tokenizer loaded: ${res.vocab} tokens in ${res.loadMs} ms`);
    runTokenize();
  } catch (err) {
    setStatus('err', `Tokenizer error: ${err.message}`);
  }
};
wireDropzone('dzTok', 'fileTok', loadTokFile);
wireDropzone('dzTokLab', 'fileTokLab', loadTokFile);

// Tokenizer Lab
const chipColors = ['#1e3a5f', '#2f295c', '#1c443c', '#4a3518', '#4c1f35', '#25394f'];
async function runTokenize() {
  try {
    const text = $('inTokText').value;
    const res = await callWorker('tokenize', { text });
    $('tokMetrics').textContent = `${res.inputBytes} B → ${res.ids.length} tok · encode ${res.encMs} ms (${res.encMbS} MB/s) · decode ${res.decMs} ms (${res.decMtokS} Mtok/s) · roundtrip=${res.roundtripOk ? 'EXACT' : 'DIFF'}`;
    $('tokChips').innerHTML = res.pieces.map((p, i) => {
      const bg = chipColors[i % chipColors.length];
      const disp = p.text.replace(/ /g, '·').replace(/\n/g, '↵');
      return `<span class="chip" style="background:${bg}">${esc(disp)}<span class="id">${p.id}</span></span>`;
    }).join('');
  } catch (err) {
    $('tokMetrics').textContent = `Error: ${err.message}`;
  }
}
$('btnTokenize').addEventListener('click', runTokenize);
$('inTokText').addEventListener('input', () => { if (loadedModel?.has_tokenizer) runTokenize(); });

// Live Browser Benchmarks
$('btnRunBench').addEventListener('click', async () => {
  $('btnRunBench').disabled = true;
  $('benchProgressBar').style.width = '0%';
  try {
    setStatus('', 'Running live WASM v128 SIMD benchmarks in Web Worker...');
    const res = await callWorker('runBenchmarks', {}, (ev) => {
      $('benchProgressBar').style.width = `${ev.pct}%`;
      $('benchStatus').textContent = `${ev.pct}% — ${ev.label}`;
    });
    renderLiveBench(res);
    setStatus('ready', 'Live browser WASM benchmarks complete!');
  } catch (err) {
    $('benchStatus').textContent = `Error: ${err.message}`;
    setStatus('err', `Benchmark error: ${err.message}`);
  } finally {
    $('btnRunBench').disabled = false;
  }
});

function renderLiveBench(res) {
  const maxTokS = Math.max(...res.synthetic_llama.map((r) => r.tok_s));
  $('liveBenchChart').innerHTML = svgBarChart(
    'Your Browser WASM v128 SIMD — SyntheticLlama (tok/s, higher is better)',
    res.synthetic_llama.map((r) => ({
      label: r.mode,
      value: r.tok_s,
      color: r.mode === 'Q8_0' ? '#34d399' : '#38bdf8',
      display: `${r.tok_s} tok/s (${r.compression_x}×)`,
    })),
    maxTokS,
    'tok/s'
  );
  $('liveBenchSynth').innerHTML = res.synthetic_llama.map((r) => `
    <tr>
      <td>${esc(r.mode)}</td>
      <td class="num">${r.total_ms} ms</td>
      <td class="num accent">${r.tok_s}</td>
      <td class="num">${fmtBytes(r.weight_bytes)} (${r.compression_x}×)</td>
      <td class="num">${r.cos_vs_f32}</td>
    </tr>`).join('');
  $('liveBenchGguf').innerHTML = res.gguf_quants.map((r) => `
    <tr>
      <td>${esc(r.name)}</td>
      <td class="num">${r.bytes} B (${r.compression_x}×)</td>
      <td class="num">${r.rmse}</td>
      <td class="num">${r.matmul_max_diff}</td>
      <td class="num">${r.roundtrip_us} µs</td>
    </tr>`).join('');
  $('liveBenchKv').innerHTML = res.pvec_kv_scaling.map((r) => `
    <tr><td>${r.seq_len}</td><td class="num">${r.total_ms} ms</td><td class="num win">${r.us_per_tok} µs/tok</td></tr>`).join('');
  $('liveBenchSdpa').innerHTML = res.sdpa_scaling.map((r) => `
    <tr><td>${r.seq_len}</td><td class="num">${r.exact_ms} ms</td><td class="num">${r.window_ms} ms</td><td class="num win">${r.speedup_x}×</td></tr>`).join('');
  $('liveBenchTopk').innerHTML = res.topk_scaling.map((r) => `
    <tr><td>${r.k}</td><td class="num">${r.hist256_ms} ms</td><td class="num">${r.partial_select_ms} ms</td><td class="win">${esc(r.winner)}</td></tr>`).join('');
  $('liveBenchSpec').textContent = `SpecDecode (k=4, 32 tok): ${res.spec_decode.total_ms} ms · drafted=${res.spec_decode.drafted}, accepted=${res.spec_decode.accepted}, steps=${res.spec_decode.steps}, exact_match=${res.spec_decode.exact_match}`;
}

// Reference Cross-Platform Benchmarks from benchmarks.json
function renderReferenceBench(data) {
  refBench = data;
  const w = data.wasm;
  const n = data.native;
  $('badgeWasmSize').textContent = `WASM ${fmtBytes(w.environment.raw_bytes)} (${fmtBytes(w.environment.gzip_bytes)} gz)`;

  $('refEnvSummary').innerHTML = `
    <div class="stat"><div class="label">WASM Binary</div><div class="value">${(w.environment.gzip_bytes / 1024).toFixed(1)} KB</div><div class="sub">gzip (${(w.environment.raw_bytes / 1024).toFixed(1)} KB raw)</div></div>
    <div class="stat"><div class="label">Cold Init</div><div class="value">${w.environment.cold_init_ms} ms</div><div class="sub">0 host imports</div></div>
    <div class="stat"><div class="label">Formal & Graph</div><div class="value">${n.verification.lean_theorems} / ${n.verification.lean_sorry}</div><div class="sub">Lean4 sorry · 0 SCC · 0 cyc≥10</div></div>
    <div class="stat"><div class="label">HF Tok Diff</div><div class="value">${n.verification.hf_tokenizer_diff}</div><div class="sub">${n.verification.asan_ubsan}</div></div>`;

  $('refWasmSynth').innerHTML = w.synthetic_llama.map((r) => `
    <tr><td>${esc(r.mode)}</td><td class="num">${r.total_ms} ms</td><td class="num accent">${r.tok_s}</td><td class="num">${r.compression_x}×</td><td class="num">${r.cos_vs_f32}</td></tr>`).join('');

  $('refWasmSdpa').innerHTML = w.sdpa_scaling.map((r) => `
    <tr><td>${r.seq_len}</td><td class="num">${r.exact_ms} ms</td><td class="num">${r.window_ms} ms</td><td class="num win">${r.speedup_x}×</td></tr>`).join('');

  $('refMetal').innerHTML = n.metal_wave4.map((r) => `
    <tr><td>${esc(r.mode)}</td><td class="num">${r.before_tok_s ?? '—'}</td><td class="num accent">${r.tok_s}</td><td class="num win">${esc(r.speedup)}</td><td>${esc(r.quality)}</td></tr>`).join('');

  $('refCudaChart').innerHTML = svgBarChart(
    'NVIDIA Tesla T4 (sm_75) — Decode Throughput vs PyTorch StaticCache + torch.compile (tok/s)',
    n.cuda_t4_ladder.flatMap((m) => [
      { label: `${m.model} compile`, value: m.compile, color: '#64748b', display: `${m.compile} tok/s` },
      { label: `${m.model} Q4_0+FWHT`, value: m.q4_fwht, color: '#34d399', display: `${m.q4_fwht} tok/s (${(m.q4_fwht / m.compile).toFixed(2)}×)` },
    ]),
    Math.max(...n.cuda_t4_ladder.map((m) => m.q4_fwht)),
    'tok/s'
  );

  $('refCuda').innerHTML = n.cuda_t4_ladder.map((m) => `
    <tr>
      <td>${esc(m.model)}</td>
      <td class="num">${m.eager}</td>
      <td class="num">${m.compile}</td>
      <td class="num accent">${m.fp16}</td>
      <td class="num">${m.q4}</td>
      <td class="num win">${m.q4_fwht}</td>
    </tr>`).join('');

  if (w.tokenizer) {
    $('refWasmTok').textContent = `Real ${w.tokenizer.model} tokenizer.json (${w.tokenizer.vocab.toLocaleString()} vocab) in V8 WASM: load ${w.tokenizer.load_ms} ms · encode ${w.tokenizer.encode_mb_s} MB/s · decode ${w.tokenizer.decode_mtok_s} Mtok/s · roundtrip=${w.tokenizer.roundtrip_ok ? 'EXACT' : 'DIFF'}`;
  }
}

// Boot
async function boot() {
  try {
    const { wasmMeta, info } = await callWorker('init');
    $('badgeWasmSize').textContent = `WASM ${(wasmMeta.rawBytes / 1024).toFixed(1)} KB`;
    // Auto-load demo SyntheticLlama + demo BPE tokenizer for instant interactive experience
    const synth = await callWorker('initSynthetic', {
      vocab: 2048, hidden: 128, inter: 256, layers: 2, heads: 4, kvHeads: 2, quantMode: 1, seed: 42,
    });
    const tokBuf = new TextEncoder().encode(buildDemoTokenizerJson()).buffer;
    const tokRes = await callWorker('loadTokenizer', { buffer: tokBuf });
    updateModelCards(tokRes.info);
    runTokenize();
    setStatus('ready', `WASM ready in ${wasmMeta.coldMs} ms · 0 imports · SyntheticLlama Q8_0 (${synth.loadMs} ms) + Demo BPE loaded`);
  } catch (err) {
    setStatus('err', `Boot error: ${err.message}`);
  }
  try {
    const resp = await fetch('./benchmarks.json');
    if (resp.ok) renderReferenceBench(await resp.json());
  } catch { /* offline fallback */ }
}

boot();
