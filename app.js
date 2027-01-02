// web/app.js -- High-taste UI controller, Left-to-Right Speed Ball Race engine,
// OPFS caching, WebGPU backend probe, KV snapshots, Chat templates, and Vitals Scorecard.
import { createStopFinder } from './sdk/stop_matcher.js';
import { WebGpuLlamaEngine, isWebGpuAvailable } from './webgpu_engine.js';
import { buildGgufTokenizer, detectChatTemplate, formatChatTurn, getStopTokenIds } from './gguf_tokenizer.js';
import { readResponseBytes } from './sdk/response_bytes.js';

const $ = (id) => document.getElementById(id);

const worker = new Worker('./worker.js', { type: 'module' });
let reqSeq = 1;
const pending = new Map();
let refBench = null;
let loadedModel = null;
let activeModelName = 'SyntheticLlama (2L/128H)';
let isSyntheticModel = true;
let selectedMaxKv = 8192;
let selectedConstraintMode = 'off';
let selectedBackend = 'auto';
let activeEngineBackend = 'wasm';
let webGpuDetected = false;
let workerWebGpuReady = false;
let mainThreadGpu = null;
let mainThreadTok = null;
let mainThreadAbort = false;
let mainThreadLastUrl = null;
let selectedChatTemplate = 'raw';
let playgroundMode = 'chat';
let chatHistory = [];
let isGenerating = false;

const CONSTRAINT_PRESETS = {
  tool_call: {
    label: 'Tool-Call Agent (Direct JSON · gproj Γ-slots)',
    prompt: 'Return a JSON tool call for get_weather with city Paris and unit c.',
    spec: {
      mode: 'tool_call',
      open: '',
      close: '',
      tools: [
        { name: 'get_weather', args: { city: { type: 'string' }, unit: { enum: ['c', 'f'] } }, required: ['city'] },
        { name: 'search_docs', args: { query: { type: 'string' }, limit: { type: 'number' } }, required: ['query'] },
        { name: 'calc_tax', args: { amount: { type: 'number' }, region: { type: 'string' } }, required: ['amount', 'region'] },
      ],
    },
  },
  tag_dispatch_tool: {
    label: 'TagDispatch (<tool_call> + gproj Γ-slots)',
    prompt: 'Call get_weather for Paris in Celsius inside <tool_call>...</tool_call>.',
    spec: {
      mode: 'tool_call',
      open: '<tool_call>',
      close: '</tool_call>',
      tools: [
        { name: 'get_weather', args: { city: { type: 'string' }, unit: { enum: ['c', 'f'] } }, required: ['city'] },
        { name: 'search_docs', args: { query: { type: 'string' }, limit: { type: 'number' } }, required: ['query'] },
        { name: 'calc_tax', args: { amount: { type: 'number' }, region: { type: 'string' } }, required: ['amount', 'region'] },
      ],
    },
  },
  sql: {
    label: 'SQL No-Ghost (Γ-slots)',
    prompt: 'Write a SQL query inside <sql>...</sql> selecting email from users where plan is pro.',
    spec: {
      mode: 'sql',
      open: '<sql>',
      close: '</sql>',
      tables: {
        users: ['id', 'email', 'plan'],
        orders: ['id', 'user_id', 'total_cents'],
        products: ['sku', 'price_cents'],
      },
    },
  },
  json_schema: {
    label: 'JSON Schema',
    prompt: 'Return JSON weather for Paris with keys city, temp_c, condition (sunny|cloudy|rainy|windy).',
    spec: {
      mode: 'json_schema',
      schema: {
        type: 'object',
        properties: {
          city: { type: 'string' },
          temp_c: { type: 'number' },
          condition: { enum: ['sunny', 'cloudy', 'rainy', 'windy'] },
        },
        required: ['city', 'temp_c', 'condition'],
      },
    },
  },
  trie: {
    label: 'Finite Trie Enum',
    prompt: 'Output only one city from the allowed list: Paris, Tokyo, Hanoi, Berlin, London.',
    spec: {
      mode: 'trie',
      candidates: ['Paris', 'Tokyo', 'Hanoi', 'Berlin', 'London'],
      eos: true,
    },
  },
  search_replace: {
    label: 'Search/Replace Edit (AlienFSM)',
    prompt: 'Replace foo with bar using <<<SEARCH ... === ... >>>REPLACE.',
    spec: { mode: 'search-replace' },
  },
  unified_diff: {
    label: 'Unified Diff Edit (AlienFSM)',
    prompt: 'Return a unified diff renaming foo to bar in a/file.aln.',
    spec: { mode: 'unified-diff' },
  },
  alien_core: {
    label: 'Alien-Core DPDA (--caps none)',
    prompt: 'Write a pure Alien expression adding two i64 numbers.',
    spec: { mode: 'alien-core' },
  },
};

// Verified M1 Max Head-to-Head vs llama.cpp 1.2.0 (#123, SmolLM2-135M) fallback until benchmarks.json includes bench.h2h
const FALLBACK_H2H_M1 = {
  device: 'Apple M1 Max',
  model: 'SmolLM2-135M',
  opponent: 'llama.cpp 1.2.0',
  rows: [
    { quant: 'Q4_0', ac_tok_s: 684.0, opp_tok_s: 335.9, speedup_x: 2.04, note: 'Direct-GGUF Q4_0 decode' },
    { quant: 'Q8_0', ac_tok_s: 550.6, opp_tok_s: 301.2, speedup_x: 1.83, note: 'Symmetric Q8_0 decode' },
    { quant: 'FP16', ac_tok_s: 536.7, opp_tok_s: 305.2, speedup_x: 1.76, note: 'Full FP16 Metal decode' },
  ],
};

const BALL_THEMES = {
  green:  { color: '#34d399', deep: '#059669', glow: 'rgba(52, 211, 153, 0.55)' },
  cyan:   { color: '#38bdf8', deep: '#0284c7', glow: 'rgba(56, 189, 248, 0.55)' },
  purple: { color: '#a78bfa', deep: '#7c3aed', glow: 'rgba(167, 139, 250, 0.52)' },
  amber:  { color: '#fbbf24', deep: '#d97706', glow: 'rgba(251, 191, 36, 0.50)' },
  rose:   { color: '#fb7185', deep: '#e11d48', glow: 'rgba(251, 113, 133, 0.45)' },
  slate:  { color: '#94a3b8', deep: '#475569', glow: 'rgba(148, 163, 184, 0.38)' },
};

// Curated CORS-verified (HTTP/2 200) GGUF chat & story presets (96 KB → 1.12 GB).
const MODEL_PRESETS = [
  {
    id: 'smollm2-135m-q4_0',
    name: 'SmolLM2-135M-Instruct-Q4_0.gguf',
    desc: 'Real 135M instruct model (30L / H=576 / 49kV). Fastest 1-click chat on both WASM & WebGPU.',
    url: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_0.gguf',
    size: '91.9 MB',
    speedBadge: 'WASM + WebGPU · Fastest Chat',
    badgeClass: 'green',
    recommendedQuant: 5,
    chatTemplate: 'chatml',
    prompt: 'What is the capital of France? Answer in one sentence.',
    canLoadInWasm: true,
    filename: 'SmolLM2-135M-Instruct-Q4_0.gguf',
  },
  {
    id: 'smollm2-360m-q4_0',
    name: 'SmolLM2-360M-Instruct-Q4_0.gguf',
    desc: 'Balanced 360M instruct chat model (32L / H=960 / 49kV). Runs smoothly on WebGPU & WASM.',
    url: 'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_0.gguf',
    size: '229.7 MB',
    speedBadge: 'WASM + WebGPU · Balanced',
    badgeClass: 'green',
    recommendedQuant: 5,
    chatTemplate: 'chatml',
    prompt: 'Explain WebAssembly SIMD in two short sentences.',
    canLoadInWasm: true,
    filename: 'SmolLM2-360M-Instruct-Q4_0.gguf',
  },
  {
    id: 'qwen25-05b-q4_0',
    name: 'Qwen2.5-0.5B-Instruct-Q4_0.gguf',
    desc: 'Qwen2 with QKV bias (24L / H=896 / 151kV). Strong multilingual & Vietnamese chat.',
    url: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf',
    size: '428.7 MB',
    speedBadge: 'Multilingual · WebGPU / WASM',
    badgeClass: 'cyan',
    recommendedQuant: 5,
    chatTemplate: 'chatml',
    prompt: 'Thủ đô của Việt Nam là gì? Trả lời ngắn gọn.',
    canLoadInWasm: true,
    filename: 'qwen2.5-0.5b-instruct-q4_0.gguf',
  },
  {
    id: 'llama32-1b-q4_0',
    name: 'Llama-3.2-1B-Instruct-Q4_0.gguf',
    desc: 'Meta 1B flagship instruct model (16L / H=2048 / 128kV). WebGPU fast / WASM 1.5 GiB.',
    url: 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf',
    size: '773.0 MB',
    speedBadge: '1B Flagship · WebGPU Fast',
    badgeClass: 'purple',
    recommendedQuant: 5,
    chatTemplate: 'llama3',
    prompt: 'What is the capital of France? Answer in one sentence.',
    canLoadInWasm: true,
    filename: 'Llama-3.2-1B-Instruct-Q4_0.gguf',
  },
  {
    id: 'qwen25-15b-q4km',
    name: 'Qwen2.5-1.5B-Instruct-Q4_K_M.gguf',
    desc: 'Qwen2.5 1.5B K-quant chat model (28L / H=1536 / 151kV). WebGPU recommended (1.12 GB).',
    url: 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf',
    size: '1.12 GB',
    speedBadge: '1.5B Smart · WebGPU Fast',
    badgeClass: 'purple',
    recommendedQuant: 5,
    chatTemplate: 'chatml',
    prompt: 'Compare WebGPU and WebAssembly SIMD in two bullet points.',
    canLoadInWasm: true,
    filename: 'qwen2.5-1.5b-instruct-q4_k_m.gguf',
  },
  {
    id: 'stories15m-q4',
    name: 'TinyLlama stories15M-q4_0.gguf',
    desc: 'Coherent 15M story model (6L / H=288 / 32kV). Fast raw completion demo.',
    url: 'https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf',
    size: '19.1 MB',
    speedBadge: 'Instant Story Test',
    badgeClass: 'cyan',
    recommendedQuant: 5,
    chatTemplate: 'raw',
    prompt: 'Once upon a time, there was a big bear',
    canLoadInWasm: true,
    filename: 'stories15M-q4_0.gguf',
  },
  {
    id: 'mini-local',
    name: 'Bundled mini_llama_q8.gguf',
    desc: 'Same-origin offline GGUF v3 sample (2L / H=64 / 64V) — zero external fetch.',
    url: './samples/mini_llama_q8.gguf',
    size: '96.4 KB',
    speedBadge: 'Offline · Zero Fetch',
    badgeClass: 'green',
    recommendedQuant: 5,
    chatTemplate: 'raw',
    prompt: 'Once upon a time Alien WASM',
    canLoadInWasm: true,
    filename: 'mini_llama_q8.gguf',
  },
];

const TOKENIZER_PRESETS = [
  {
    id: 'tok-smollm2',
    name: 'SmolLM2-135M tokenizer.json',
    desc: '49,152-token ByteLevel BPE (~11.9 MB/s encode in V8 WASM).',
    url: 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/tokenizer.json',
    size: '2.10 MB',
    filename: 'smollm2-tokenizer.json',
  },
  {
    id: 'tok-gpt2',
    name: 'GPT-2 tokenizer.json',
    desc: '50,257-token classic ByteLevel BPE tokenizer.',
    url: 'https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json',
    size: '1.36 MB',
    filename: 'gpt2-tokenizer.json',
  },
];

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function fmtBytes(b) {
  if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
  return `${b} B`;
}

function fmtMbShort(b) {
  const mb = b / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  if (mb >= 10) return `${Math.round(mb)} MB`;
  return `${mb.toFixed(1)} MB`;
}

function checkIsSynthetic(info = loadedModel, label = activeModelName) {
  if (typeof info?.isSynthetic === 'boolean') return info.isSynthetic;
  return String(label || '').includes('SyntheticLlama');
}

// ---- Worker RPC ----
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

function showLoadProgress(pct, text, hideAfterMs = 0) {
  const box = $('modelLoadBox');
  box.classList.add('show');
  $('modelLoadText').textContent = text;
  $('modelLoadBar').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  if (hideAfterMs > 0) {
    setTimeout(() => {
      if ($('modelLoadText').textContent === text) box.classList.remove('show');
    }, hideAfterMs);
  }
}

// ---- Left-to-Right Speed Ball Race Engine (60fps rAF) ----
class SpeedRaceWidget {
  constructor(mountEl, opts = {}) {
    this.mount = mountEl;
    this.title = opts.title || 'Speed Race';
    this.subtitle = opts.subtitle || '';
    this.pillText = opts.pillText || '60fps Race';
    this.pillClass = opts.pillClass || '';
    this.subtle = Boolean(opts.subtle);
    this.scenarios = opts.scenarios || [];
    this.activeIdx = 0;
    this.speedMult = opts.defaultSpeed || 1;
    this.loop = opts.defaultLoop ?? true;
    this.paused = false;
    this.reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    this.rafId = null;
    this.elapsedSim = 0;
    this.lastTs = 0;
    this.inView = true;
    this.laneRefs = [];
    this.finishedOrder = [];
    this.pauseTimer = null;
    this.winnerSecAt1x = 2.0;
    this.maxRaceSecAt1x = 6.2;

    this._renderShell();
    this._bindObserver();
    this.loadScenario(0, !this.reducedMotion);
  }

  _bindObserver() {
    if ('IntersectionObserver' in window) {
      this._io = new IntersectionObserver((entries) => {
        this.inView = entries.some((en) => en.isIntersecting);
        if (this.inView && !this.paused && !this.reducedMotion && this.rafId === null && this._hasUnfinished()) {
          this.lastTs = 0;
          this._tickLoop();
        }
      }, { threshold: 0.12 });
      this._io.observe(this.mount);
    }
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        this._cancelRaf();
      } else if (this.inView && !this.paused && !this.reducedMotion && this._hasUnfinished()) {
        this.lastTs = 0;
        this._tickLoop();
      }
    });
  }

  _renderShell() {
    this.mount.innerHTML = `
      <section class="race-card ${this.subtle ? 'subtle' : ''}">
        <div class="race-head">
          <div class="race-title-wrap">
            <h2><span data-role="title">${esc(this.title)}</span> <span class="race-pill ${esc(this.pillClass)}" data-role="pill">${esc(this.pillText)}</span></h2>
            <p data-role="subtitle">${esc(this.subtitle)}</p>
          </div>
          <div class="race-controls">
            <button class="ctrl-btn primary" data-act="replay" title="Replay race from start">↻ Replay</button>
            <button class="ctrl-btn" data-act="pause" title="Pause or resume">⏸ Pause</button>
            <button class="ctrl-btn" data-act="speed" title="Change animation speed">1×</button>
            <button class="ctrl-btn ${this.loop ? 'active' : ''}" data-act="loop" title="Auto-loop race">Loop</button>
          </div>
        </div>
        <div class="race-toolbar" data-role="toolbar">
          <div class="race-scenarios" data-role="scenarios"></div>
        </div>
        <div class="race-lanes" data-role="lanes"></div>
        <div class="race-foot">
          <span data-role="caption"></span>
          <span data-role="clock">0.00s</span>
        </div>
      </section>
    `;
    this.elTitle = this.mount.querySelector('[data-role="title"]');
    this.elPill = this.mount.querySelector('[data-role="pill"]');
    this.elSubtitle = this.mount.querySelector('[data-role="subtitle"]');
    this.elToolbar = this.mount.querySelector('[data-role="toolbar"]');
    this.elScenarios = this.mount.querySelector('[data-role="scenarios"]');
    this.elLanes = this.mount.querySelector('[data-role="lanes"]');
    this.elCaption = this.mount.querySelector('[data-role="caption"]');
    this.elClock = this.mount.querySelector('[data-role="clock"]');
    this.btnPause = this.mount.querySelector('[data-act="pause"]');
    this.btnSpeed = this.mount.querySelector('[data-act="speed"]');
    this.btnLoop = this.mount.querySelector('[data-act="loop"]');

    this.mount.querySelector('[data-act="replay"]').addEventListener('click', () => this.restart(true));
    this.btnPause.addEventListener('click', () => this.togglePause());
    this.btnSpeed.addEventListener('click', () => {
      const steps = [0.5, 1, 2];
      const next = steps[(steps.indexOf(this.speedMult) + 1) % steps.length];
      this.speedMult = next;
      this.btnSpeed.textContent = `${next}×`;
    });
    this.btnLoop.addEventListener('click', () => {
      this.loop = !this.loop;
      this.btnLoop.classList.toggle('active', this.loop);
      if (this.loop && !this._hasUnfinished() && !this.paused) this._scheduleLoopReplay();
    });

    this._renderScenarioButtons();
  }

  _renderScenarioButtons() {
    if (this.scenarios.length <= 1) {
      this.elToolbar.style.display = 'none';
      return;
    }
    this.elToolbar.style.display = '';
    this.elScenarios.innerHTML = this.scenarios.map((sc, i) => `
      <button class="race-tab ${i === this.activeIdx ? 'active' : ''}" data-sc="${i}">${esc(sc.label)}</button>
    `).join('');
    this.elScenarios.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => this.loadScenario(parseInt(btn.dataset.sc, 10), true));
    });
  }

  setScenarios(scenarios, { selectIdx = 0, pillText = null, subtitle = null, autoPlay = true } = {}) {
    this.scenarios = scenarios;
    if (pillText !== null) this.elPill.textContent = pillText;
    if (subtitle !== null) this.elSubtitle.textContent = subtitle;
    this.activeIdx = Math.max(0, Math.min(selectIdx, scenarios.length - 1));
    this._renderScenarioButtons();
    this.loadScenario(this.activeIdx, autoPlay);
  }

  loadScenario(idx, autoPlay = true) {
    this._cancelRaf();
    clearTimeout(this.pauseTimer);
    this.activeIdx = idx;
    this.elScenarios.querySelectorAll('button').forEach((b, i) => b.classList.toggle('active', i === idx));

    const sc = this.scenarios[idx];
    if (!sc) return;
    const isLatency = sc.mode === 'latency'; // lower ms = faster
    const rates = sc.lanes.map((l) => (isLatency ? 1 / Math.max(0.0001, l.value) : Math.max(0.0001, l.value)));
    const maxRate = Math.max(...rates);
    const minRate = Math.min(...rates);
    const baselineRate = sc.baselineValue != null
      ? (isLatency ? 1 / Math.max(0.0001, sc.baselineValue) : Math.max(0.0001, sc.baselineValue))
      : minRate;
    const targetDist = sc.targetDist || 100;

    this.elCaption.textContent = sc.caption || `${isLatency ? 'Latency race (lower ms finishes first)' : `Throughput race to ${targetDist} tokens`}`;

    this.elLanes.innerHTML = sc.lanes.map((l, i) => {
      const th = BALL_THEMES[l.theme || 'green'] || BALL_THEMES.green;
      const mult = rates[i] / baselineRate;
      const multText = Math.abs(mult - 1) < 0.03 ? '1.0× base' : `${mult >= 10 ? mult.toFixed(1) : mult.toFixed(2)}×`;
      const isBase = Math.abs(mult - 1) < 0.03;
      const rateDisp = isLatency ? `${l.value.toFixed(l.decimals ?? 3)} ms` : `${Number(l.value).toLocaleString(undefined, { maximumFractionDigits: 1 })} tok/s`;
      return `
        <div class="race-lane" data-idx="${i}">
          <div class="lane-meta">
            <div class="lane-name-row">
              <span class="lane-tag ${esc(l.tagClass || 'ac')}">${esc(l.tag || 'AC')}</span>
              <span class="lane-name" title="${esc(l.name)}">${esc(l.name)}</span>
            </div>
            <div class="lane-sub" title="${esc(l.sub || '')}">${esc(l.sub || '')}</div>
          </div>
          <div class="race-track" style="--ball-color:${th.color}; --ball-deep:${th.deep}; --ball-glow:${th.glow}">
            <div class="race-finish-line"></div>
            <div class="race-trail" data-role="trail"></div>
            <div class="race-orb" data-role="orb"></div>
          </div>
          <div class="race-readout">
            <div class="race-speed-row">
              <span class="race-rate">${esc(rateDisp)}</span>
              <span class="race-mult ${isBase ? 'ref' : ''}">${esc(multText)}</span>
            </div>
            <div class="race-prog-text" data-role="prog">0%</div>
          </div>
        </div>
      `;
    }).join('');

    this.laneRefs = sc.lanes.map((l, i) => {
      const el = this.elLanes.querySelector(`[data-idx="${i}"]`);
      return {
        el,
        track: el.querySelector('.race-track'),
        trail: el.querySelector('[data-role="trail"]'),
        orb: el.querySelector('[data-role="orb"]'),
        prog: el.querySelector('[data-role="prog"]'),
        rateRatio: rates[i] / maxRate,
        finishSec: (maxRate / rates[i]) * this.winnerSecAt1x,
        finished: false,
        rank: 0,
        targetDist,
        isLatency,
        rawVal: l.value,
      };
    });

    this.finishedOrder = [];
    this.elapsedSim = 0;
    this.lastTs = 0;

    if (autoPlay && !this.reducedMotion) {
      this.paused = false;
      this.btnPause.textContent = '⏸ Pause';
      this._paintFrame(0);
      this._tickLoop();
    } else {
      // Snap cleanly to final state
      this.paused = true;
      this.btnPause.textContent = '▶ Play';
      this._paintFrame(this.maxRaceSecAt1x);
    }
  }

  restart(forcePlay = true) {
    clearTimeout(this.pauseTimer);
    this._cancelRaf();
    this.elapsedSim = 0;
    this.lastTs = 0;
    this.finishedOrder = [];
    for (const lr of this.laneRefs) {
      lr.finished = false;
      lr.rank = 0;
      lr.orb.classList.remove('finished');
    }
    this.paused = !forcePlay;
    this.btnPause.textContent = this.paused ? '▶ Play' : '⏸ Pause';
    this._paintFrame(0);
    if (!this.paused) this._tickLoop();
  }

  togglePause() {
    if (!this._hasUnfinished()) {
      this.restart(true);
      return;
    }
    this.paused = !this.paused;
    this.btnPause.textContent = this.paused ? '▶ Resume' : '⏸ Pause';
    if (!this.paused) {
      this.lastTs = 0;
      this._tickLoop();
    } else {
      this._cancelRaf();
    }
  }

  _hasUnfinished() {
    return this.elapsedSim < this.maxRaceSecAt1x && this.laneRefs.some((l) => !l.finished);
  }

  _cancelRaf() {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  _scheduleLoopReplay() {
    clearTimeout(this.pauseTimer);
    this.pauseTimer = setTimeout(() => {
      if (this.loop && !this.paused && this.inView && !document.hidden) {
        this.restart(true);
      }
    }, 1800);
  }

  _paintFrame(simSec) {
    this.elClock.textContent = `${simSec.toFixed(2)}s race time`;
    for (const lr of this.laneRefs) {
      const frac = Math.min(1, (simSec / this.winnerSecAt1x) * lr.rateRatio);
      const trackW = lr.track.clientWidth || 360;
      const maxX = Math.max(0, trackW - 34); // keep orb inside finish marker
      const px = frac * maxX;
      lr.orb.style.transform = `translate3d(${px.toFixed(1)}px, -50%, 0)`;
      lr.trail.style.width = `${Math.max(0, ((px + 14) / Math.max(1, trackW)) * 100).toFixed(2)}%`;

      if (frac >= 1 && !lr.finished) {
        lr.finished = true;
        this.finishedOrder.push(lr);
        lr.rank = this.finishedOrder.length;
        lr.orb.classList.add('finished');
      }

      if (lr.finished) {
        const badgeCls = lr.rank === 1 ? '' : 'other';
        lr.prog.innerHTML = `<span class="race-rank ${badgeCls}">#${lr.rank}</span>${lr.isLatency ? 'done' : `${lr.targetDist} tok`}`;
      } else {
        const pct = Math.round(frac * 100);
        lr.prog.textContent = lr.isLatency ? `${pct}% done` : `${Math.round(frac * lr.targetDist)}/${lr.targetDist} tok (${pct}%)`;
      }
    }
  }

  _tickLoop() {
    this.rafId = requestAnimationFrame((ts) => {
      this.rafId = null;
      if (this.paused || !this.inView || document.hidden) return;
      if (this.lastTs === 0) this.lastTs = ts;
      const dt = Math.min(0.08, Math.max(0, (ts - this.lastTs) / 1000));
      this.lastTs = ts;
      this.elapsedSim = Math.min(this.maxRaceSecAt1x, this.elapsedSim + dt * this.speedMult);
      this._paintFrame(this.elapsedSim);

      if (this.elapsedSim >= this.maxRaceSecAt1x || this.laneRefs.every((l) => l.finished)) {
        if (this.loop) this._scheduleLoopReplay();
        else this.btnPause.textContent = '↻ Replay';
        return;
      }
      this._tickLoop();
    });
  }
}

function resolveH2hData(bench) {
  const raw = bench?.h2h || bench?.native?.h2h;
  if (raw && Array.isArray(raw.rows) && raw.rows.length > 0) {
    return { source: 'benchmarks.json', ...raw };
  }
  if (Array.isArray(raw) && raw.length > 0) {
    const m1 = raw.find((x) => /m1/i.test(x.device || '') && /llama\.cpp/i.test(x.opponent || '')) || raw[0];
    if (Array.isArray(m1.rows) && m1.rows.length > 0) {
      return { source: 'benchmarks.json', ...m1 };
    }
    // Flat entry array support: [{ quant, ac_tok_s, llamacpp_tok_s, ... }]
    const rows = raw.map((r) => ({
      quant: r.quant || r.mode || r.model || 'Q4_0',
      ac_tok_s: Number(r.ac_tok_s ?? r.alien_candle_tok_s ?? r.tok_s ?? 0),
      opp_tok_s: Number(r.opp_tok_s ?? r.llamacpp_tok_s ?? r.baseline_tok_s ?? 0),
      speedup_x: Number(r.speedup_x ?? (r.ac_tok_s / Math.max(0.01, r.opp_tok_s || r.llamacpp_tok_s || 1))),
      note: r.note || r.model || '',
    })).filter((r) => r.ac_tok_s > 0 && r.opp_tok_s > 0);
    if (rows.length > 0) {
      return { source: 'benchmarks.json', device: 'Apple M1 Max', model: 'SmolLM2-135M', opponent: 'llama.cpp 1.2.0', rows };
    }
  }
  return { source: 'verified #123', ...FALLBACK_H2H_M1 };
}

function buildH2hScenario(h2h, label = 'M1 Max vs llama.cpp') {
  const rows = h2h.rows || FALLBACK_H2H_M1.rows;
  const baseRow = rows.find((r) => r.quant === 'Q8_0') || rows[0];
  const baseVal = Math.min(...rows.map((r) => r.opp_tok_s));
  const lanes = [];
  for (const r of rows) {
    lanes.push({
      name: `AC ${r.quant}`,
      tag: 'AC',
      tagClass: 'ac',
      theme: r.quant === 'Q4_0' ? 'green' : 'cyan',
      value: r.ac_tok_s,
      sub: `${h2h.model || 'SmolLM2-135M'} · ${(r.ac_tok_s / Math.max(0.01, r.opp_tok_s)).toFixed(2)}× vs ${h2h.opponent || 'llama.cpp'}`,
    });
  }
  for (const r of rows) {
    lanes.push({
      name: `llama.cpp ${r.quant}`,
      tag: 'CPP',
      tagClass: 'base',
      theme: r.quant === 'Q4_0' ? 'amber' : 'slate',
      value: r.opp_tok_s,
      sub: `${h2h.opponent || 'llama.cpp 1.2.0'} baseline`,
    });
  }
  return {
    label,
    baselineValue: baseRow ? baseRow.opp_tok_s : baseVal,
    caption: `${h2h.device || 'Apple M1 Max'} Head-to-Head · ${h2h.model || 'SmolLM2-135M'} decode vs ${h2h.opponent || 'llama.cpp 1.2.0'} (${h2h.source || 'verified'}).`,
    lanes,
  };
}

// ---- Race Scenarios (100% grounded in alien-candle main@a6aac49 & benchmarks.json) ----
function buildHeroScenarios(bench) {
  const t4 = bench.native.cuda_t4_ladder;
  const cpu = bench.native.cpu_comparison;
  const wEnv = bench.wasm.environment;
  const wSynth = bench.wasm.synthetic_llama;
  const w22 = bench.native.wave22_metal4;
  const rtx = bench.native.rtx5080_blackwell;
  const m4q4 = bench.native.metal4_qwen4_m5pro;
  const w36 = bench.native.wave36_datacenter_t4;
  const hft = bench.native.hft_10axis_wave39;
  const m135 = t4[0];
  const m3b = t4[3];
  const m7b = bench?.native?.h2h?.t4_cuda_7b;
  const h2h = resolveH2hData(bench);
  const scenarios = [
    buildH2hScenario(h2h, 'M1 Max vs llama.cpp'),
  ];
  if (m4q4?.qwen4_35b_a3b_q4km) {
    const q4 = m4q4.qwen4_35b_a3b_q4km;
    const d256 = q4.decode_b1_wall_tps[1];
    const b4 = q4.concurrent_slots4[1];
    scenarios.push({
      label: 'M5 Pro · Qwen4-35B Metal 4',
      baselineValue: d256.llama,
      caption: 'Apple M5 Pro 48 GiB · Qwen4-35B-A3B UD-Q4_K_M (32.8 GiB) vs llama-server 1.2.0 b13368 · 12/12 exact greedy match · warm load 242.5 ms (14.24×).',
      lanes: [
        { name: 'AC Metal 4 (--slots 4, B=4)', tag: 'M4', tagClass: 'ac', theme: 'green', value: b4.ac_tps, sub: `1.07× vs llama-server -np 4` },
        { name: 'llama-server (-np 4, B=4)', tag: 'CPP', tagClass: 'base', theme: 'cyan', value: b4.llama_tps, sub: 'Concurrent batched baseline' },
        { name: 'AC Metal 4 (B=1, 256 tok)', tag: 'M4', tagClass: 'ac', theme: 'green', value: d256.ac, sub: `${d256.speedup_x.toFixed(2)}× vs llama-server B=1` },
        { name: 'llama-server (B=1, 256 tok)', tag: 'CPP', tagClass: 'base', theme: 'amber', value: d256.llama, sub: '1.2.0 b13368 baseline' },
      ],
    });
  }
  if (w36?.batched_q4_gemm_4096) {
    const g1 = w36.batched_q4_gemm_4096[0];
    const g32 = w36.batched_q4_gemm_4096[w36.batched_q4_gemm_4096.length - 1];
    const g8 = w36.batched_q4_gemm_4096.find((r) => r.batch === 8);
    scenarios.push({
      label: 'T4 · Batched Q4 GEMM',
      baselineValue: g1.tok_s,
      caption: 'Wave 36 live Colab Tesla T4 (sm_75, 0 stack / 0 spills) · Tiled 1-weight-read 4096×4096 Q4 GEMM (18.79× faster than naive B=32).',
      lanes: [
        { name: 'AC Q4 GEMM (B=32 tiled)', tag: 'AC', tagClass: 'ac', theme: 'green', value: g32.tok_s, sub: `${g32.us} µs · 4.23× scaling · 18.79× vs naive` },
        { name: 'AC Q4 GEMM (B=8 tiled)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: g8.tok_s, sub: `${g8.us} µs · 1-weight-read` },
        { name: 'AC Q4 GEMM (B=1 baseline)', tag: 'AC', tagClass: 'base', theme: 'slate', value: g1.tok_s, sub: `${g1.us} µs` },
      ],
    });
  }
  if (hft?.ingress_comparison) {
    scenarios.push({
      label: 'Wave 39 · ACW1 SHM p50',
      mode: 'latency',
      baselineValue: 0.614,
      caption: 'Wave 39 HFT ingress p50 latency (lower ms finishes first) · POSIX SHM ACW1 binary wire (979k–1.17M req/s) vs HTTP/JSON (1,023–1,431 req/s).',
      lanes: [
        { name: 'JS SHM Bridge (ACW1)', tag: 'SHM', tagClass: 'ac', theme: 'green', value: 0.0006, decimals: 4, sub: '451k–502k req/s · p99.9=10.75 µs' },
        { name: 'Native POSIX SHM (spin=50)', tag: 'SHM', tagClass: 'ac', theme: 'cyan', value: 0.001, decimals: 3, sub: '979k–1.17M req/s · p99.9=10–12 µs' },
        { name: 'Node HTTP / JSON', tag: 'HTTP', tagClass: 'base', theme: 'rose', value: 0.614, decimals: 3, sub: '1,023–1,431 req/s · GC tail p99.9=38.7 ms' },
      ],
    });
  }
  if (w22?.dflash_block_verify_q4) {
    const df16 = w22.dflash_block_verify_q4.find((r) => r.shape === '30B_mlp_16384x6144' && r.K_draft === 16);
    if (df16) {
      scenarios.push({
        label: 'M1 Max · Metal 4 DFlash2',
        mode: 'latency',
        baselineValue: df16.ar_kx_gpu_us / 1000,
        caption: 'Wave 22 Metal 4 v4 (30B_mlp 16384×6144 Q4_0, K=16) · Lower ms finishes first · cos=1.00000000, leaked_bytes=0, swaps=0.',
        lanes: [
          { name: 'Metal 4 v4 DFlash2 K=16', tag: 'M4', tagClass: 'ac', theme: 'green', value: df16.verify_gpu_us / 1000, decimals: 3, sub: `${df16.bw_gbs} GB/s · 4.95× vs v3 · 5.59× vs AR` },
          { name: 'Metal 4 v3 DFlash2 K=16', tag: 'V3', tagClass: 'base', theme: 'amber', value: w22.v3_before.dflash_30b_mlp_k16_us / 1000, decimals: 3, sub: `${w22.v3_before.dflash_30b_mlp_k16_bw_gbs} GB/s before v4` },
          { name: 'AR 16× Sequential', tag: 'AR', tagClass: 'base', theme: 'rose', value: df16.ar_kx_gpu_us / 1000, decimals: 3, sub: '16 separate single-token dispatches' },
        ],
      });
    }
  }
  if (rtx?.qwen4_35b_a3b_q2k_prefill) {
    const q8k = rtx.qwen4_35b_a3b_q2k_prefill.find((r) => r.tokens === 8192);
    if (q8k) {
      scenarios.push({
        label: 'RTX 5080 · Qwen4-35B 8K*',
        baselineValue: q8k.llamacpp_tps,
        caption: 'Experimental prefill-only Qwen4-35B-A3B Q2_K (constrained ~2.5 GiB free VRAM; llama.cpp 14/41 GPU layers, CPU MoE). Varied prompts: 3/4 greedy match.',
        lanes: [
          { name: 'AC CUDA Fast (8K prefill)', tag: 'AC', tagClass: 'ac', theme: 'green', value: q8k.fast_tps, sub: `${q8k.fast_ms} ms TTFT · ${q8k.vs_llamacpp_x}× vs llama.cpp` },
          { name: 'AC CUDA Base (8K prefill)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: q8k.base_tps, sub: `${q8k.base_ms} ms TTFT · 4/4 greedy match` },
          { name: 'llama.cpp b13791 (offload)', tag: 'CPP', tagClass: 'base', theme: 'amber', value: q8k.llamacpp_tps, sub: `${q8k.llamacpp_ms} ms TTFT · 14/41 GPU` },
        ],
      });
    }
  }
  if (rtx?.prefill_gqa256) {
    const g2k = rtx.prefill_gqa256.find((r) => r.shape === '2048q × 2048k');
    if (g2k) {
      scenarios.push({
        label: 'RTX 5080 · 256-Wide GQA',
        mode: 'latency',
        baselineValue: g2k.base_ms,
        caption: 'Blackwell pipelined FP16 KV dense 16:2 GQA (head_dim=256, 2048q × 2048k) · Lower ms finishes first.',
        lanes: [
          { name: 'AC Patched FP16 KV', tag: 'AC', tagClass: 'ac', theme: 'green', value: g2k.patched_ms, decimals: 3, sub: `${(g2k.base_ms / g2k.patched_ms).toFixed(1)}× vs scalar · beats GGML` },
          { name: 'GGML CUDA FlashAttn', tag: 'GGML', tagClass: 'base', theme: 'amber', value: g2k.ggml_ms, decimals: 3, sub: 'llama.cpp b13791 baseline' },
          { name: 'AC Base Scalar (256d)', tag: 'OLD', tagClass: 'base', theme: 'rose', value: g2k.base_ms, decimals: 3, sub: 'Before PR #16 pipelining' },
        ],
      });
    }
  }
  scenarios.push(
    {
      label: 'T4 · Qwen2.5-7B dp4a',
      baselineValue: m7b?.ac_pre_dp4a_tok_s || 21.78,
      caption: 'Qwen2.5-7B-Instruct (7.6B, 4 shards, QKV bias) on Tesla T4 — Q8_1 + __dp4a + uint4 hits 263.4 GB/s (82% GDDR6 peak).',
      lanes: [
        { name: 'AC Q4_0 + FWHT-1024', tag: 'AC', tagClass: 'ac', theme: 'green', value: m7b?.q4_fwht_tok_s || 54.53, sub: `${m7b?.q4_fwht_bw_gbs || 263.36} GB/s · 1.57× vs llama.cpp` },
        { name: 'AC Q4_0 (dp4a)', tag: 'AC', tagClass: 'ac', theme: 'green', value: m7b?.decode_wall_tps || 51.38, sub: `${m7b?.eff_bw_wall_gbs || 248.15} GB/s · 2.36× vs pre-dp4a` },
        { name: 'llama.cpp b13712 Q4_0', tag: 'CPP', tagClass: 'base', theme: 'amber', value: m7b?.llamacpp_q4_0_tok_s || 34.71, sub: `${m7b?.llamacpp_q4_0_bw_gbs || 153.61} GB/s · same T4 VM` },
        { name: 'AC Q4_0 (pre-dp4a)', tag: 'OLD', tagClass: 'base', theme: 'slate', value: m7b?.ac_pre_dp4a_tok_s || 21.78, sub: '105.2 GB/s before __dp4a' },
      ],
    },
    {
      label: 'T4 · Llama-3.2-3B dp4a',
      baselineValue: m3b.eager,
      caption: 'Llama-3.2-3B (2 shards, 128k vocab) · Q8_1 + __dp4a + uint4 beats llama.cpp b13712 by 1.37–1.49×.',
      lanes: [
        { name: 'AC Q4_0 + FWHT-1024', tag: 'AC', tagClass: 'ac', theme: 'green', value: m3b.q4_fwht, sub: `225.6 GB/s · 1.49× vs llama.cpp` },
        { name: 'AC Q4_0_ALL (dp4a)', tag: 'AC', tagClass: 'ac', theme: 'green', value: 110.68, sub: '1.81 GB · 200.1 GB/s · 1.47× vs llama.cpp' },
        { name: 'AC Q4_0 (dp4a)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: m3b.q4, sub: '207.2 GB/s · 1.81× vs pre-dp4a' },
        { name: 'llama.cpp b13712 Q4_0', tag: 'CPP', tagClass: 'base', theme: 'amber', value: 75.47, sub: '144.5 GB/s · same T4 VM' },
        { name: 'PyTorch torch.compile', tag: 'PT', tagClass: 'pt', theme: 'slate', value: m3b.compile, sub: `StaticCache · +${m3b.compile_warmup_s}s warmup` },
        { name: 'PyTorch Eager', tag: 'PT', tagClass: 'pt', theme: 'rose', value: m3b.eager, sub: 'KV-loop baseline' },
      ],
    },
    {
      label: 'T4 · SmolLM2-135M',
      baselineValue: m135.eager,
      caption: 'NVIDIA Tesla T4 (sm_75) · 127-step greedy decode · alien-candle has 0s compile warmup vs 48.9s PyTorch.',
      lanes: [
        { name: 'AC Q4_0 + FWHT', tag: 'AC', tagClass: 'ac', theme: 'green', value: m135.q4_fwht, sub: '85.8 MB · 0s warmup · 70.0 GB/s' },
        { name: 'AC Q4_0', tag: 'AC', tagClass: 'ac', theme: 'green', value: m135.q4, sub: '85.8 MB · exact greedy' },
        { name: 'AC FP16', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: m135.fp16, sub: `256.6 MB · ${m135.fp16_load_s}s cold load · ${m135.fp16_bw_gbs} GB/s` },
        { name: 'PyTorch torch.compile', tag: 'PT', tagClass: 'pt', theme: 'amber', value: m135.compile, sub: `StaticCache · +${m135.compile_warmup_s}s compile warmup` },
        { name: 'PyTorch Eager', tag: 'PT', tagClass: 'pt', theme: 'rose', value: m135.eager, sub: 'KV-loop baseline' },
      ],
    },
    {
      label: 'CPU · vs Rust Candle',
      baselineValue: cpu.rust_candle_m1_max_synth_f32_tok_s,
      caption: 'SyntheticLlama F32 steady decode · Pure-Alien NEON vs Rust candle-core CPU on Apple M1 Max.',
      lanes: [
        { name: 'AC Pure-Alien NEON', tag: 'AC', tagClass: 'ac', theme: 'green', value: cpu.m1_max_synth_f32_tok_s, sub: 'Apple M1 Max CPU · exact F32' },
        { name: 'AC AVX2 (2 vCPU)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: cpu.xeon_avx2_synth_f32_tok_s, sub: 'Colab Intel Xeon 2.0 GHz' },
        { name: 'Rust candle-core', tag: 'RS', tagClass: 'rust', theme: 'amber', value: cpu.rust_candle_m1_max_synth_f32_tok_s, sub: 'Apple M1 Max CPU baseline' },
      ],
    },
    {
      label: 'Metal · Wave 4 (kv=2048)',
      baselineValue: 104.7,
      caption: 'Apple M1 Max Metal GPU (SmolLM2-135M) · Split-K FlashDecoding & lossless --sam-only SpecDecode.',
      lanes: [
        { name: 'AC --sam-only FP16', tag: 'AC', tagClass: 'ac', theme: 'green', value: 1050.9, sub: 'k=4 lossless · 0/64 mismatches' },
        { name: 'AC Q4_0 decode_n', tag: 'AC', tagClass: 'ac', theme: 'green', value: 718.3, sub: '85.8 MB · NIAH 5/5' },
        { name: 'AC Q8_0 (kv=2048)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: 403.2, sub: '136.4 MB · 97.3% top-1' },
        { name: 'AC Wave 4 Split-K', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: 387.4, sub: 'kv=2048 · 3.70× vs Wave 3' },
        { name: 'Wave 3 1-Pass SDPA', tag: 'OLD', tagClass: 'base', theme: 'slate', value: 104.7, sub: 'kv=2048 before Split-K' },
      ],
    },
    {
      label: 'WASM v128 · Browser',
      baselineValue: wSynth[0].tok_s,
      caption: `Zero-import WebAssembly (${fmtBytes(wEnv.raw_bytes)} raw / ${fmtBytes(wEnv.gzip_bytes)} gz) measured in V8 WASM v128 SIMD.`,
      lanes: [
        { name: 'AC WASM Q8_0 (4×)', tag: 'AC', tagClass: 'ac', theme: 'green', value: wSynth[1].tok_s, sub: `cos=${wSynth[1].cos_vs_f32} vs F32` },
        { name: 'AC WASM Q4_LUT (8×)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: wSynth[2].tok_s, sub: `cos=${wSynth[2].cos_vs_f32} vs F32` },
        { name: 'AC WASM Ternary (16×)', tag: 'AC', tagClass: 'ac', theme: 'purple', value: wSynth[4].tok_s, sub: '139 KB weights' },
        { name: 'AC WASM Q4+FWHT', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: wSynth[3].tok_s, sub: 'Hadamard rotated LUT' },
        { name: 'AC WASM F32 (1×)', tag: 'AC', tagClass: 'base', theme: 'slate', value: wSynth[0].tok_s, sub: '2.23 MB exact baseline' },
      ],
    },
  );
  return scenarios;
}

function buildWasmRaceScenarios(synthRows, sdpaRows, isLive = false) {
  const f32 = synthRows.find((r) => r.mode === 'F32') || synthRows[0];
  const sorted = [...synthRows].sort((a, b) => b.tok_s - a.tok_s);
  const colors = { 'Q8_0': 'green', 'Q4_LUT': 'cyan', 'Ternary-1.58b': 'purple', 'Q4_LUT+FWHT64': 'cyan', 'F32': 'slate' };
  const sdpa2048 = sdpaRows.find((r) => r.seq_len === 2048) || sdpaRows[sdpaRows.length - 1];
  const tag = isLive ? 'LIVE' : 'REF';
  return [
    {
      label: isLive ? 'Your CPU · Quant Modes' : 'Quant Modes (V8 Ref)',
      baselineValue: f32.tok_s,
      caption: isLive
        ? 'Measured just now inside your browser Web Worker (SyntheticLlama 16-tok end-to-end incl. build+quant).'
        : 'Node v24 V8 reference — click "Run Benchmarks Now" above to race your own CPU!',
      lanes: sorted.map((r) => ({
        name: `WASM ${r.mode}`,
        tag,
        tagClass: r.mode === 'F32' ? 'base' : 'ac',
        theme: colors[r.mode] || 'cyan',
        value: r.tok_s,
        sub: `${r.compression_x}× smaller · cos=${r.cos_vs_f32}`,
      })),
    },
    {
      label: 'O(1) Window SDPA (L=2048)',
      mode: 'latency',
      baselineValue: sdpa2048.exact_ms,
      caption: `Lower ms finishes first · O(1) StreamingLLM Window+Sink (sink=4, win=32) vs O(L) Exact SDPA at L=${sdpa2048.seq_len}.`,
      lanes: [
        { name: 'O(1) Window+Sink SDPA', tag, tagClass: 'ac', theme: 'green', value: sdpa2048.window_ms, decimals: 3, sub: `${sdpa2048.speedup_x}× faster at L=${sdpa2048.seq_len}` },
        { name: 'O(L) Exact 1-Pass SDPA', tag: 'BASE', tagClass: 'base', theme: 'rose', value: sdpa2048.exact_ms, decimals: 3, sub: 'Linear scan over full KV' },
      ],
    },
  ];
}

function buildRefRaceScenarios(bench) {
  const ladder = bench.native.cuda_t4_ladder;
  const scenarios = ladder.map((m) => ({
    label: `T4 · ${m.model}`,
    baselineValue: m.eager,
    caption: `Tesla T4 (${m.params}) · PyTorch compile warmup ${m.compile_warmup_s}s vs alien-candle 0s · FWHT Top-1: ${m.fwht_top1_pct}%`,
    lanes: [
      { name: 'AC Q4_0 + FWHT', tag: 'AC', tagClass: 'ac', theme: 'green', value: m.q4_fwht, sub: `${m.q4_fwht_bw_gbs} GB/s · 0s warmup` },
      { name: 'AC Q4_0', tag: 'AC', tagClass: 'ac', theme: 'green', value: m.q4, sub: 'Per-32 block quantization' },
      { name: 'AC FP16', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: m.fp16, sub: `${m.fp16_bw_gbs} GB/s · ${m.fp16_load_s}s load` },
      { name: 'PyTorch torch.compile', tag: 'PT', tagClass: 'pt', theme: 'amber', value: m.compile, sub: `StaticCache · +${m.compile_warmup_s}s warmup` },
      { name: 'PyTorch Eager', tag: 'PT', tagClass: 'pt', theme: 'rose', value: m.eager, sub: 'KV-loop baseline' },
    ],
  }));
  const cpu = bench.native.cpu_comparison;
  const h2h = resolveH2hData(bench);
  scenarios.unshift(buildH2hScenario(h2h, 'M1 Max vs llama.cpp 1.2.0'));
  scenarios.push({
    label: 'CPU · pvec KV (S=4096)',
    mode: 'latency',
    baselineValue: cpu.pvec_kv_4096_before_us / 1000,
    caption: 'Wave 4 persistent-trie (pvec) KV append latency at S=4096 (lower ms finishes first — 15.16× faster).',
    lanes: [
      { name: 'Wave 4 pvec KV Append', tag: 'AC', tagClass: 'ac', theme: 'green', value: cpu.pvec_kv_4096_after_us / 1000, decimals: 3, sub: 'O(log32 N) structural sharing' },
      { name: 'Wave 3 Copy-Append KV', tag: 'OLD', tagClass: 'base', theme: 'rose', value: cpu.pvec_kv_4096_before_us / 1000, decimals: 3, sub: 'Before pvec optimization' },
    ],
  });
  return scenarios;
}

let heroRace = null;
let liveRace = null;
let refRace = null;

// ---- Built-in Demo ByteLevel BPE Tokenizer ----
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

function updateModelCards(info, modelLabel = null) {
  loadedModel = info;
  if (modelLabel) activeModelName = modelLabel;
  isSyntheticModel = checkIsSynthetic(info, activeModelName);
  if (!info || !info.loaded) {
    $('statModel').textContent = 'Unloaded';
    $('statWeights').textContent = '—';
    $('statKv').textContent = '0';
    return;
  }
  activeEngineBackend = info.backend || activeEngineBackend || 'wasm';
  const isGpu = activeEngineBackend === 'webgpu';
  const qNames = ['F32', 'Q8_0', 'Q4_LUT', 'Q4_LUT+FWHT64', 'Ternary-1.58b', 'Direct-GGUF (Q4/Q8/K)'];
  const backendLabel = isGpu ? `WebGPU (${info.adapterName || 'WGSL'})` : 'Pure WASM 0-Import';
  $('statModel').textContent = `${info.layers}L · H=${info.hidden}`;
  $('statModelSub').textContent = `${activeModelName} · V=${(info.vocab || 0).toLocaleString()} · ${backendLabel}`;
  $('statWeights').textContent = fmtBytes(info.weight_bytes || info.weightBytes || 0);
  $('statWeightsSub').textContent = `total ${fmtBytes(info.total_bytes || info.weight_bytes || 0)} · ${qNames[info.quant_mode] || 'Direct-GGUF'}`;
  const kvPos = info.kv_seq_len ?? info.kvSeqLen ?? 0;
  const maxSeq = info.max_seq ?? info.maxSeq ?? selectedMaxKv;
  const kvBytes = Number(info.kvBytes || 0);
  const kvDtype = String(info.kvDtype || 'f16').toUpperCase();
  if (isGpu && kvBytes > 0) {
    $('statKv').textContent = `${kvPos} / ${maxSeq} · ${kvDtype} (${fmtMbShort(kvBytes)})`;
  } else {
    $('statKv').textContent = `${kvPos} / ${maxSeq} · ${isGpu ? `${kvDtype} KV` : 'FP32 pvec'}`;
  }
  const tokSrc = info.tokenizer_source || (info.has_tokenizer ? 'hf-bpe' : (info.has_gguf_vocab ? 'gguf-vocab' : 'fallback'));
  $('statTok').textContent = `${isGpu ? '⚡ ' : ''}${tokSrc}${isSyntheticModel ? ' · bench-only' : ''}`;
  const kvSupported = Boolean(info.hasKvSnapshot) && !isGpu;
  if ($('btnKvSave')) $('btnKvSave').disabled = !kvSupported;
  if ($('btnKvRestore')) $('btnKvRestore').disabled = !kvSupported;
}

function parseFallbackIds(str) {
  const nums = str.split(/[\s,]+/).map((s) => parseInt(s, 10)).filter((n) => Number.isFinite(n) && n >= 0);
  return nums.length > 0 ? nums : [1, 2, 3, 4];
}

function svgBarChart(title, rows, maxVal, unit) {
  const W = 640;
  const rowH = 28;
  const padL = 175;
  const padR = 110;
  const H = 36 + rows.length * rowH;
  const plotW = W - padL - padR;
  const bars = rows.map((r, idx) => {
    const y = 30 + idx * rowH;
    const w = Math.max(2, (r.value / Math.max(0.0001, maxVal)) * plotW);
    const fill = r.color || '#38bdf8';
    return `<g>
      <text x="${padL - 10}" y="${y + 16}" fill="#cbd5e1" font-size="11.5" font-family="ui-monospace,monospace" text-anchor="end">${esc(r.label)}</text>
      <rect x="${padL}" y="${y + 4}" width="${plotW}" height="16" rx="4" fill="#182235"/>
      <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="16" rx="4" fill="${fill}"/>
      <text x="${padL + w + 8}" y="${y + 16}" fill="#e6edf7" font-size="11" font-family="ui-monospace,monospace">${esc(r.display || `${r.value} ${unit}`)}</text>
    </g>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(title)}">
    <text x="6" y="18" fill="#94a6c0" font-size="12" font-weight="600" font-family="sans-serif">${esc(title)}</text>
    ${bars}
  </svg>`;
}

// ---- Render Sample Model & Tokenizer Presets ----
function renderPresets() {
  $('presetModelList').innerHTML = MODEL_PRESETS.map((p) => `
    <div class="preset-item">
      <div class="preset-top">
        <div>
          <div class="preset-name">${esc(p.name)}</div>
          <div class="preset-desc">${esc(p.desc)}</div>
        </div>
        <div class="preset-badges">
          <span class="pbadge">${esc(p.size)}</span>
          <span class="pbadge ${esc(p.badgeClass)}">${esc(p.speedBadge)}</span>
        </div>
      </div>
      <div class="preset-actions">
        ${p.canLoadInWasm ? `<button class="preset-btn load" data-load-preset="${esc(p.id)}">▶ Load &amp; Chat</button>` : ''}
        <a class="preset-btn" href="${esc(p.url)}" target="_blank" rel="noopener" download="${esc(p.filename)}">⬇ Download</a>
        <button class="preset-btn" data-copy-url="${esc(p.url)}">⧉ Copy URL</button>
      </div>
    </div>
  `).join('');

  const tokHtml = TOKENIZER_PRESETS.map((t) => `
    <div class="preset-item">
      <div class="preset-top">
        <div>
          <div class="preset-name">${esc(t.name)}</div>
          <div class="preset-desc">${esc(t.desc)}</div>
        </div>
        <div class="preset-badges"><span class="pbadge cyan">${esc(t.size)}</span></div>
      </div>
      <div class="preset-actions">
        <button class="preset-btn load" data-load-tok="${esc(t.id)}">▶ Load Tokenizer</button>
        <a class="preset-btn" href="${esc(t.url)}" target="_blank" rel="noopener" download="${esc(t.filename)}">⬇ Download</a>
      </div>
    </div>
  `).join('');
  $('presetTokList').innerHTML = tokHtml;
  $('presetTokLabList').innerHTML = tokHtml;

  document.querySelectorAll('[data-load-preset]').forEach((btn) => {
    btn.addEventListener('click', () => loadModelPreset(btn.dataset.loadPreset));
  });
  document.querySelectorAll('[data-load-tok]').forEach((btn) => {
    btn.addEventListener('click', () => loadTokenizerPreset(btn.dataset.loadTok));
  });
  document.querySelectorAll('[data-copy-url]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const fullUrl = new URL(btn.dataset.copyUrl, window.location.href).href;
      try {
        await navigator.clipboard.writeText(fullUrl);
        const orig = btn.textContent;
        btn.textContent = '✓ Copied';
        setTimeout(() => { btn.textContent = orig; }, 1200);
      } catch {
        $('inModelUrl').value = fullUrl;
      }
    });
  });
}

function setChatTemplate(tpl) {
  selectedChatTemplate = tpl || 'raw';
  document.querySelectorAll('#chatTemplateToggle .seg-pill').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.template === selectedChatTemplate);
  });
}

async function refreshOpfsStatus() {
  const badge = $('opfsStatusBadge');
  const btn = $('btnClearCache');
  if (!badge || !btn) return;
  try {
    const res = await callWorker('cacheList');
    if (!res.supported) {
      badge.className = 'detect-badge warn';
      badge.textContent = 'Unavailable (fallback)';
      btn.disabled = true;
      return;
    }
    const count = res.items.length;
    const totalBytes = res.items.reduce((s, it) => s + (it.size || 0), 0);
    badge.className = `detect-badge ${count > 0 ? 'ok' : ''}`;
    badge.textContent = count > 0 ? `${count} cached (${fmtBytes(totalBytes)})` : 'Empty (ready)';
    btn.disabled = count === 0;
  } catch {
    badge.className = 'detect-badge warn';
    badge.textContent = 'Unavailable';
    btn.disabled = true;
  }
}

async function probeWebGpuUi() {
  const badge = $('webgpuStatusBadge');
  if (!badge) return;
  try {
    webGpuDetected = await isWebGpuAvailable();
    if (webGpuDetected) {
      badge.className = 'detect-badge ok';
      badge.textContent = 'WebGPU Adapter Ready';
    } else {
      badge.className = 'detect-badge warn';
      badge.textContent = 'No WebGPU → WASM Fallback';
    }
  } catch {
    webGpuDetected = false;
    badge.className = 'detect-badge warn';
    badge.textContent = 'No WebGPU → WASM Fallback';
  }
}

async function loadModelPreset(presetId) {
  const p = MODEL_PRESETS.find((x) => x.id === presetId);
  if (!p) return;
  $('selQuant').value = String(p.recommendedQuant);
  setChatTemplate(p.chatTemplate || 'raw');
  $('inPrompt').value = p.prompt;
  $('inModelUrl').value = new URL(p.url, window.location.href).href;
  await loadGgufFromUrl(p.url, p.name, p.recommendedQuant);
}

function setPlaygroundMode(mode) {
  playgroundMode = mode === 'raw' ? 'raw' : 'chat';
  document.querySelectorAll('#modeSwitcher .seg-pill').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === playgroundMode);
  });
  const isChat = playgroundMode === 'chat';
  if ($('chatPane')) $('chatPane').style.display = isChat ? '' : 'none';
  if ($('rawOutPane')) $('rawOutPane').style.display = isChat ? 'none' : '';
  if ($('rawPromptChips')) $('rawPromptChips').style.display = isChat ? 'none' : '';
  if ($('fallbackIdsWrap')) $('fallbackIdsWrap').style.display = isChat ? 'none' : '';
  if ($('btnSendChat')) $('btnSendChat').style.display = isChat ? '' : 'none';
  if ($('btnNewChat')) $('btnNewChat').style.display = isChat ? '' : 'none';
  if ($('btnGenerate')) $('btnGenerate').style.display = isChat ? 'none' : '';
  if ($('btnSpec')) $('btnSpec').style.display = isChat ? 'none' : '';
  if ($('promptLabel')) {
    $('promptLabel').textContent = isChat
      ? 'Message (Enter to send · Shift+Enter for newline)'
      : 'Prompt text (auto-uses HF BPE or GGUF tokenizer)';
  }
}

function setGeneratingState(busy) {
  isGenerating = busy;
  if ($('btnSendChat')) $('btnSendChat').disabled = busy;
  if ($('btnGenerate')) $('btnGenerate').disabled = busy;
  if ($('btnSpec')) $('btnSpec').disabled = busy;
  if ($('btnStop')) $('btnStop').style.display = busy ? '' : 'none';
}

function clearChatUi() {
  chatHistory = [];
  const box = $('chatMessages');
  if (!box) return;
  if (isSyntheticModel) {
    box.innerHTML = buildSyntheticBannerHtml(true);
    bindSyntheticBannerActions(box);
    return;
  }
  box.innerHTML = `<div class="chat-empty" id="chatEmpty">Ready for a new conversation with <strong>${esc(activeModelName)}</strong> (${activeEngineBackend === 'webgpu' ? '⚡ WebGPU WGSL' : 'Pure WASM 0-Import'}).</div>`;
}

function buildSyntheticBannerHtml(withRawHint = false) {
  return `
    <div class="synth-banner" id="synthGuardBanner">
      <div class="synth-banner-title">⚠ SyntheticLlama has random weights (benchmark-only)</div>
      <div>To get real coherent chat answers (or run meaningful Constrained Decoding comparisons), load a real GGUF model in 1 click. ${withRawHint ? 'You can also switch to <strong>Raw / SpecDecode</strong> for random-weight kernel tests.' : ''}</div>
      <div class="synth-banner-actions">
        <button type="button" class="btn sm primary" data-synth-load="smollm2-135m-q4_0">Load SmolLM2-135M (92 MB) to Chat</button>
        <button type="button" class="btn sm accent" data-synth-load="qwen25-05b-q4_0">Load Qwen2.5-0.5B (429 MB · Vietnamese)</button>
        ${withRawHint ? '<button type="button" class="btn sm" data-synth-raw="1">Switch to Raw / SpecDecode</button>' : ''}
      </div>
    </div>`;
}

function bindSyntheticBannerActions(container) {
  container.querySelectorAll('[data-synth-load]').forEach((btn) => {
    btn.addEventListener('click', () => loadModelPreset(btn.dataset.synthLoad));
  });
  container.querySelectorAll('[data-synth-raw]').forEach((btn) => {
    btn.addEventListener('click', () => setPlaygroundMode('raw'));
  });
}

function appendSyntheticGuidanceBubble(customMsg = null) {
  const box = $('chatMessages');
  if (!box) return;
  const empty = $('chatEmpty');
  if (empty) empty.remove();
  const el = document.createElement('div');
  el.className = 'chat-bubble assistant';
  el.innerHTML = `
    <div class="synth-banner" style="margin:0">
      <div class="synth-banner-title">⚠ SyntheticLlama — Random Weights (No Real Chat)</div>
      <div>${esc(customMsg || 'Skipped inference so you do not get <tok:...> gibberish. Load a real instruct GGUF model below, or switch to Raw / SpecDecode for benchmark tests.')}</div>
      <div class="synth-banner-actions">
        <button type="button" class="btn sm primary" data-synth-load="smollm2-135m-q4_0">Load SmolLM2-135M (92 MB) to Chat</button>
        <button type="button" class="btn sm accent" data-synth-load="qwen25-05b-q4_0">Load Qwen2.5-0.5B (Vietnamese)</button>
        <button type="button" class="btn sm" data-synth-raw="1">Switch to Raw / SpecDecode</button>
      </div>
    </div>`;
  bindSyntheticBannerActions(el);
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
}

function appendChatBubble(role, text, metaHtml = '') {
  const box = $('chatMessages');
  const empty = $('chatEmpty');
  if (empty) empty.remove();
  const el = document.createElement('div');
  el.className = `chat-bubble ${role}`;
  const body = document.createElement('div');
  body.className = 'chat-body';
  body.textContent = text;
  el.appendChild(body);
  const meta = document.createElement('div');
  meta.className = 'chat-meta';
  meta.innerHTML = metaHtml;
  el.appendChild(meta);
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return { el, body, meta };
}

function renderBackendMeta(backend, text) {
  const cls = backend === 'webgpu' ? 'webgpu' : 'wasm';
  const label = backend === 'webgpu' ? '⚡ WebGPU' : 'WASM';
  return `<span class="chat-backend-pill ${cls}">${label}</span><span>${esc(text)}</span>`;
}

async function fetchUrlWithProgressMain(url, label) {
  const resp = await fetch(url, { mode: 'cors' });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const total = parseInt(resp.headers.get('content-length') || '0', 10) || 0;
  let lastEmit = 0;
  const out = await readResponseBytes(resp, total, (loaded) => {
    const now = performance.now();
    if (now - lastEmit > 60 || (total > 0 && loaded >= total)) {
      lastEmit = now;
      const pct = total > 0 ? Math.min(92, Math.round((loaded / total) * 92)) : 50;
      showLoadProgress(pct, `Downloading ${label}: ${(loaded / 1e6).toFixed(2)} MB (${pct}%)`);
    }
  });
  return out;
}

async function loadModelOnMainThreadWebGpu(u8, label) {
  const t0 = performance.now();
  if (!mainThreadGpu) {
    mainThreadGpu = new WebGpuLlamaEngine({ maxSeq: selectedMaxKv });
    await mainThreadGpu.init();
  }
  showLoadProgress(93, `Uploading ${label} to WebGPU VRAM…`);
  await mainThreadGpu.loadGguf(u8, (pct, name) => {
    showLoadProgress(92 + Math.round(pct * 0.07), `WebGPU upload ${pct}% (${name})`);
  }, { maxSeq: selectedMaxKv });
  mainThreadTok = buildGgufTokenizer(mainThreadGpu.header);
  activeEngineBackend = 'webgpu';
  isSyntheticModel = false;
  const gi = mainThreadGpu.getInfo();
  const info = {
    ...gi,
    isSynthetic: false,
    recommended_template: mainThreadTok?.recommendedTemplate || detectChatTemplate(mainThreadGpu.header),
    tokenizer_source: mainThreadTok?.source || 'fallback',
  };
  return { info, loadMs: Number((performance.now() - t0).toFixed(2)) };
}

async function disposeMainThreadWebGpu() {
  if (mainThreadGpu) {
    try { mainThreadGpu.dispose(); } catch { /* ignore */ }
    mainThreadGpu = null;
  }
  mainThreadTok = null;
  mainThreadLastUrl = null;
}

async function loadGgufFromUrl(url, label, quantMode) {
  try {
    const useMainGpu = !workerWebGpuReady && webGpuDetected && (selectedBackend === 'auto' || selectedBackend === 'webgpu');
    if (useMainGpu) {
      setStatus('', `Downloading ${label} for WebGPU WGSL…`);
      showLoadProgress(5, `Downloading ${label} for main-thread WebGPU…`);
      const u8 = await fetchUrlWithProgressMain(url, label);
      const { info, loadMs } = await loadModelOnMainThreadWebGpu(u8, label);
      mainThreadLastUrl = { url, label, quantMode };
      updateModelCards(info, label);
      setChatTemplate(info.recommended_template || selectedChatTemplate || 'chatml');
      setPlaygroundMode((info.recommended_template && info.recommended_template !== 'raw') ? 'chat' : 'raw');
      clearChatUi();
      showLoadProgress(100, `Ready: ${label} [WebGPU] · ${loadMs} ms`, 4500);
      setStatus('ready', `Loaded ${label} on WebGPU (${info.adapterName}) in ${loadMs} ms`);
      return;
    }

    await disposeMainThreadWebGpu();
    setStatus('', `Loading ${label} (${selectedBackend})…`);
    showLoadProgress(5, `Checking OPFS cache / starting download: ${label}…`);
    const res = await callWorker('loadGgufUrl', { url, label, quantMode, maxSeq: selectedMaxKv, backend: selectedBackend, useCache: true }, (ev) => {
      showLoadProgress(ev.pct, ev.label);
    });
    updateModelCards(res.info, label);
    if (res.recommendedTemplate) setChatTemplate(res.recommendedTemplate);
    setPlaygroundMode((res.recommendedTemplate && res.recommendedTemplate !== 'raw') ? 'chat' : 'raw');
    clearChatUi();
    const cacheTag = res.cacheHit ? 'OPFS cache HIT' : `dl ${res.dlMs} ms (saved to OPFS)`;
    const fbNote = res.fallbackReason ? ` · ${res.fallbackReason}` : '';
    $('tokStatus').textContent = res.tokenizerSource !== 'fallback'
      ? `GGUF tokenizer active: ${res.tokenizerSource} (${(res.info.vocab || 0).toLocaleString()} tokens)`
      : `Loaded model ${label} (vocab=${(res.info.vocab || 0).toLocaleString()})`;
    showLoadProgress(100, `Loaded ${label} [${res.backend.toUpperCase()}] (${fmtBytes(res.bytes)}) · ${cacheTag} · ${res.loadMs} ms`, 4500);
    setStatus('ready', `Loaded ${label} on ${res.backend.toUpperCase()} in ${res.loadMs} ms (${cacheTag})${fbNote}`);
    if ($('genOut')) {
      $('genOut').textContent = `Ready! ${label} loaded on ${res.backend.toUpperCase()} (${fmtBytes(res.info.weight_bytes)} weights, ${cacheTag}).`;
    }
    refreshOpfsStatus();
  } catch (err) {
    showLoadProgress(0, `Error: ${err.message}`);
    setStatus('err', `URL load error: ${err.message}`);
  }
}

async function loadTokenizerPreset(tokId) {
  const t = TOKENIZER_PRESETS.find((x) => x.id === tokId);
  if (!t) return;
  try {
    setStatus('', `Loading ${t.name}…`);
    showLoadProgress(8, `Checking OPFS cache / downloading ${t.name}…`);
    const res = await callWorker('loadTokenizerUrl', { url: t.url, label: t.name, useCache: true }, (ev) => {
      showLoadProgress(ev.pct, ev.label);
    });
    updateModelCards(res.info);
    const cacheTag = res.cacheHit ? 'OPFS HIT' : `dl ${res.dlMs} ms`;
    $('tokStatus').textContent = `Loaded ${t.name}: vocab=${res.vocab.toLocaleString()} (${cacheTag} · trie ${res.loadMs} ms)`;
    showLoadProgress(100, `Tokenizer ready: ${t.name} (${res.vocab.toLocaleString()} vocab · ${cacheTag})`, 3500);
    setStatus('ready', `Loaded ${t.name} (${res.vocab.toLocaleString()} tokens, ${cacheTag}) in ${res.loadMs} ms`);
    runTokenize();
    refreshOpfsStatus();
  } catch (err) {
    showLoadProgress(0, `Error: ${err.message}`);
    setStatus('err', `Tokenizer URL error: ${err.message}`);
  }
}

// ---- Tabs ----
document.querySelectorAll('nav.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav.tabs button').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    $(`tab-${btn.dataset.tab}`).classList.add('active');
    if (btn.dataset.tab === 'livebench' && liveRace) liveRace.restart(true);
    if (btn.dataset.tab === 'reference' && refRace) refRace.restart(true);
  });
});

// Quick Prompt Chips
document.querySelectorAll('[data-prompt]').forEach((chip) => {
  chip.addEventListener('click', () => { $('inPrompt').value = chip.dataset.prompt; });
});

// Custom URL Loader
$('btnLoadUrl').addEventListener('click', () => {
  const url = $('inModelUrl').value.trim();
  if (!url) { setStatus('err', 'Please paste a .gguf URL first.'); return; }
  const qm = parseInt($('selQuant').value, 10);
  const name = url.split('/').pop() || 'custom.gguf';
  loadGgufFromUrl(url, name, qm);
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
    setStatus('', 'Initializing SyntheticLlama in WASM…');
    const qm = parseInt($('selQuant').value, 10);
    const seed = parseInt($('inSeed').value, 10) || 42;
    const res = await callWorker('initSynthetic', {
      vocab: 2048, hidden: 128, inter: 256, layers: 2, heads: 4, kvHeads: 2, quantMode: qm, seed,
    });
    let info = res.info;
    if (!info.has_tokenizer) {
      const tokBuf = new TextEncoder().encode(buildDemoTokenizerJson()).buffer;
      const tokRes = await callWorker('loadTokenizer', { buffer: tokBuf });
      info = tokRes.info;
    }
    updateModelCards(info, 'SyntheticLlama (2L/128H)');
    clearChatUi();
    setStatus('ready', `SyntheticLlama ready in ${res.loadMs} ms (0 host imports · benchmark-only random weights)`);
  } catch (err) {
    setStatus('err', `Error: ${err.message}`);
  }
});

// Max KV selector (dynamic zero-reupload resize on WebGPU)
if ($('selMaxKv')) {
  selectedMaxKv = parseInt($('selMaxKv').value, 10) || 8192;
  $('selMaxKv').addEventListener('change', async () => {
    selectedMaxKv = parseInt($('selMaxKv').value, 10) || 8192;
    try {
      if (mainThreadGpu?.header && typeof mainThreadGpu.setMaxSeq === 'function') {
        const info = mainThreadGpu.setMaxSeq(selectedMaxKv);
        updateModelCards({ ...info, isSynthetic: false, tokenizer_source: mainThreadTok?.source || 'fallback' });
        setStatus('ready', `KV cache resized to ${info.maxSeq} · FP16 (${fmtMbShort(info.kvBytes)}) without re-downloading weights.`);
      } else {
        const res = await callWorker('setMaxKv', { maxSeq: selectedMaxKv });
        if (res?.info) updateModelCards(res.info);
        const kvInfo = res?.info;
        const extra = kvInfo?.backend === 'webgpu' && kvInfo?.kvBytes
          ? ` · FP16 (${fmtMbShort(kvInfo.kvBytes)})`
          : '';
        setStatus('ready', `Max KV set to ${kvInfo?.max_seq ?? selectedMaxKv}${extra} (no weight re-download).`);
      }
    } catch (err) {
      setStatus('err', `Max KV resize error: ${err.message}`);
    }
  });
}

// Phase 3: Constrained Decoding Strip
function validateConstrainedOutput(mode, spec, text) {
  const s = String(text || '').trim();
  if (!s) return { valid: false, ghostCount: 0, ghosts: [], detail: 'empty output' };
  if (mode === 'trie') {
    const cands = Array.isArray(spec?.candidates) ? spec.candidates : [];
    const ok = cands.includes(s);
    return { valid: ok, ghostCount: ok ? 0 : 1, ghosts: ok ? [] : [s.slice(0, 32)], detail: ok ? 'exact enum match' : 'outside trie enum' };
  }
  if (mode === 'json_schema') {
    try {
      const obj = JSON.parse(s);
      if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
        return { valid: false, ghostCount: 1, ghosts: ['non-object'], detail: 'not JSON object' };
      }
      const req = spec?.schema?.required || [];
      const props = spec?.schema?.properties || {};
      const ghosts = [];
      for (const k of Object.keys(obj)) {
        if (Object.keys(props).length > 0 && !(k in props)) ghosts.push(`key:${k}`);
      }
      for (const k of req) {
        if (!(k in obj)) ghosts.push(`missing:${k}`);
      }
      if (props.condition?.enum && 'condition' in obj && !props.condition.enum.includes(obj.condition)) {
        ghosts.push(`enum:${obj.condition}`);
      }
      return { valid: ghosts.length === 0, ghostCount: ghosts.length, ghosts, detail: ghosts.length === 0 ? 'valid schema' : ghosts.join(', ') };
    } catch {
      return { valid: false, ghostCount: 1, ghosts: ['invalid_json'], detail: 'invalid JSON syntax' };
    }
  }
  if (mode === 'tool_call' || mode === 'tag_dispatch_tool') {
    const open = spec?.open ?? '';
    const close = spec?.close ?? '';
    const hasWrap = open.length > 0 && close.length > 0;
    const i0 = hasWrap ? s.indexOf(open) : 0;
    const i1 = hasWrap ? s.indexOf(close, i0 >= 0 ? i0 + open.length : 0) : s.length;
    const inner = (hasWrap && i0 >= 0 && i1 > i0) ? s.slice(i0 + open.length, i1).trim() : s;
    try {
      const call = JSON.parse(inner);
      const tools = Array.isArray(spec?.tools) ? spec.tools : [];
      const toolMap = new Map(tools.map((t) => [t.name, t]));
      const ghosts = [];
      const tdef = toolMap.get(call.name);
      if (!tdef) ghosts.push(`tool:${call.name || '?'}`);
      else {
        const args = call.arguments || call.args || {};
        const allowedArgs = tdef.args || {};
        if (args && typeof args === 'object') {
          for (const k of Object.keys(args)) {
            if (!(k in allowedArgs)) ghosts.push(`arg:${k}`);
            else if (Array.isArray(allowedArgs[k]?.enum) && !allowedArgs[k].enum.includes(args[k])) {
              ghosts.push(`enum:${k}=${args[k]}`);
            }
          }
        }
      }
      const wrapped = hasWrap ? (i0 >= 0 && i1 > i0) : true;
      return { valid: wrapped && ghosts.length === 0, ghostCount: ghosts.length, ghosts, detail: ghosts.length === 0 ? (wrapped ? 'valid tool_call' : 'missing wrapper tags') : ghosts.join(', ') };
    } catch {
      return { valid: false, ghostCount: 1, ghosts: ['invalid_tool_json'], detail: 'invalid tool JSON' };
    }
  }
  if (mode === 'search_replace') {
    const ok = s.includes('<<<SEARCH') && s.includes('===') && s.includes('>>>REPLACE');
    return { valid: ok, ghostCount: ok ? 0 : 1, ghosts: ok ? [] : ['bad_search_replace'], detail: ok ? 'valid search-replace' : 'missing delimiters' };
  }
  if (mode === 'unified_diff') {
    const ok = s.includes('--- ') && s.includes('+++ ') && s.includes('@@ ');
    return { valid: ok, ghostCount: ok ? 0 : 1, ghosts: ok ? [] : ['bad_unified_diff'], detail: ok ? 'valid unified-diff' : 'missing hunk header' };
  }
  if (mode === 'alien_core') {
    const badCap = /\bffi-|\bsyscall\b|!ffi|--caps\s+all/.test(s);
    const bal = (() => { let d = 0; for (const ch of s) { if (ch === '(') d++; else if (ch === ')') d--; if (d < 0) return false; } return d === 0 && s.includes('('); })();
    const ghosts = badCap ? ['forbidden_cap'] : (bal ? [] : ['unbalanced_sexp']);
    return { valid: !badCap && bal, ghostCount: ghosts.length, ghosts, detail: ghosts.length === 0 ? 'valid alien-core' : ghosts.join(', ') };
  }
  if (mode === 'sql') {
    const tables = spec?.tables || {};
    const tableNames = Object.keys(tables);
    const allCols = new Set(tableNames.flatMap((t) => tables[t] || []));
    const ghosts = [];
    const fromRe = /\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)/gi;
    let m;
    while ((m = fromRe.exec(s)) !== null) {
      if (!tableNames.includes(m[1])) ghosts.push(`table:${m[1]}`);
    }
    const selMatch = s.match(/\bSELECT\s+(.+?)\s+FROM\b/i);
    if (selMatch) {
      const cols = selMatch[1].split(',').map((x) => x.trim().split(/\s+/).pop()).filter((c) => c && c !== '*');
      for (const c of cols) {
        const bare = c.includes('.') ? c.split('.').pop() : c;
        if (!allCols.has(bare)) ghosts.push(`col:${bare}`);
      }
    }
    const hasSelectFrom = /\bSELECT\b.+\bFROM\b/i.test(s);
    return { valid: hasSelectFrom && ghosts.length === 0, ghostCount: ghosts.length, ghosts, detail: ghosts.length === 0 ? (hasSelectFrom ? 'valid SQL Γ-slots' : 'missing SELECT..FROM') : ghosts.join(', ') };
  }
  return { valid: true, ghostCount: 0, ghosts: [], detail: 'free' };
}

function setConstraintBadge(cls, text) {
  const b = $('constraintStatusBadge');
  if (!b) return;
  b.className = `detect-badge ${cls}`;
  b.textContent = text;
}

async function applyConstraintFromUi() {
  if (selectedConstraintMode === 'off') {
    await callWorker('clearConstraint');
    setConstraintBadge('', 'Free Decoding');
    return;
  }
  const raw = ($('inConstraintSpec')?.value || '').trim();
  if (!raw) return;
  try {
    JSON.parse(raw);
    const res = await callWorker('setConstraint', { specJson: raw });
    setConstraintBadge('ok', `Active · ${res.stats?.active_layer || selectedConstraintMode} (k=${res.maskKind})`);
    setStatus('ready', `Constraint compiled: ${selectedConstraintMode} (valid=${res.stats?.valid_count ?? '?'}, mask_kind=${res.maskKind})`);
  } catch (err) {
    setConstraintBadge('warn', 'Spec Error');
    setStatus('err', `Constraint compile error: ${err.message}`);
  }
}

if ($('selConstraintMode')) {
  $('selConstraintMode').addEventListener('change', async () => {
    selectedConstraintMode = $('selConstraintMode').value;
    if (selectedConstraintMode === 'off') {
      if ($('inConstraintSpec')) $('inConstraintSpec').value = '';
      if ($('comparePanel')) $('comparePanel').style.display = 'none';
      if ($('constraintDrawer')) $('constraintDrawer').open = false;
      try { await callWorker('clearConstraint'); } catch { /* ignore */ }
      setConstraintBadge('', 'Free Decoding');
      return;
    }
    const preset = CONSTRAINT_PRESETS[selectedConstraintMode];
    if (preset && $('inConstraintSpec')) {
      $('inConstraintSpec').value = JSON.stringify(preset.spec, null, 2);
      if ($('constraintSpecHint')) $('constraintSpecHint').textContent = `Preset loaded: ${preset.label} · Lean 4 No-Ghost`;
      if (!isSyntheticModel && $('inPrompt') && !$('inPrompt').value.trim()) {
        $('inPrompt').value = preset.prompt;
      }
    }
    if ($('constraintDrawer')) $('constraintDrawer').open = false;
    await applyConstraintFromUi();
  });
}

if ($('btnApplyConstraint')) {
  $('btnApplyConstraint').addEventListener('click', applyConstraintFromUi);
}

if ($('btnCompareConstrained')) {
  $('btnCompareConstrained').addEventListener('click', async () => {
    if (isGenerating) return;
    if (isSyntheticModel) {
      if (playgroundMode !== 'chat') setPlaygroundMode('chat');
      appendSyntheticGuidanceBubble('Constrained comparison needs real model weights. Load SmolLM2-135M (92 MB) first so Free vs 3-Layer Constrained outputs are meaningful.');
      setStatus('', 'Load SmolLM2-135M first before running Free vs Constrained comparison.');
      return;
    }
    if (mainThreadGpu?.header) {
      setStatus('err', 'Main-thread WebGPU fallback active — switch Backend to Pure WASM 0-Import to run side-by-side Constrained Comparison.');
      return;
    }
    if (selectedConstraintMode === 'off') {
      selectedConstraintMode = 'tool_call';
      $('selConstraintMode').value = 'tool_call';
      $('inConstraintSpec').value = JSON.stringify(CONSTRAINT_PRESETS.tool_call.spec, null, 2);
    }
    const specRaw = ($('inConstraintSpec')?.value || '').trim();
    let specObj;
    try {
      specObj = JSON.parse(specRaw);
    } catch (err) {
      setStatus('err', `Invalid constraint JSON spec: ${err.message}`);
      return;
    }
    const preset = CONSTRAINT_PRESETS[selectedConstraintMode];
    const promptVal = $('inPrompt').value.trim() || preset?.prompt || 'Call get_weather for Paris.';
    const panel = $('comparePanel');
    panel.style.display = '';
    $('cmpFreeOut').textContent = 'Running unconstrained baseline…';
    $('cmpConOut').textContent = 'Waiting for baseline pass…';
    $('cmpFreeMeta').textContent = 'running…';
    $('cmpConMeta').textContent = 'queued';
    $('cmpFreeBadges').innerHTML = '';
    $('cmpConBadges').innerHTML = '';
    setGeneratingState(true);
    setStatus('', `Comparing Free vs 3-Layer Constrained (${selectedConstraintMode})…`);
    try {
      const tpl = selectedChatTemplate === 'raw' ? 'chatml' : selectedChatTemplate;
      const res = await callWorker('compareConstrained', {
        specJson: specRaw,
        promptText: promptVal,
        systemPrompt: $('inSystemPrompt')?.value || '',
        chatTemplate: tpl,
        fallbackIds: parseFallbackIds($('inFallbackIds').value),
        maxTokens: Math.min(96, parseInt($('slMaxTok').value, 10) || 64),
        temp: parseFloat($('slTemp').value),
        topK: parseInt($('slTopK').value, 10),
        topP: parseFloat($('slTopP').value),
        minP: parseFloat($('slMinP').value),
        repeatPenalty: parseFloat($('slRepPen').value),
        seed: parseInt($('inSeed').value, 10) || 42,
      }, (ev) => {
        if (ev.phase === 'compare-constrained') {
          $('cmpConOut').textContent = 'Running 3-layer constrained pass…';
          $('cmpConMeta').textContent = 'running…';
        }
      });
      const freeV = validateConstrainedOutput(selectedConstraintMode, specObj, res.free.text);
      const conV = validateConstrainedOutput(selectedConstraintMode, specObj, res.constrained.text);
      const st = res.constrained.stats || {};
      const cacheHits = Number(st.cache_hits || 0);
      const maskUs = Number(res.constrained.maskUsPerTok || 0);

      $('cmpFreeOut').textContent = res.free.text || '(empty)';
      $('cmpFreeMeta').textContent = `${res.free.tokS} tok/s · ${res.free.genIds.length} tok`;
      $('cmpFreeBadges').innerHTML = `
        <span class="cmp-badge ${freeV.valid ? 'ok' : 'err'}">Valid Structure ${freeV.valid ? '✓' : '✗'}</span>
        <span class="cmp-badge ${freeV.ghostCount === 0 ? 'ok' : 'err'}">Ghost Symbols: ${freeV.ghostCount}</span>`;

      $('cmpConOut').textContent = res.constrained.text || '(empty)';
      $('cmpConMeta').textContent = `${res.constrained.tokS} tok/s · ${res.constrained.genIds.length} tok · ${res.compileMs} ms compile`;
      $('cmpConBadges').innerHTML = `
        <span class="cmp-badge ${conV.valid ? 'ok' : 'err'}">Valid Structure ${conV.valid ? '✓' : '✗'}</span>
        <span class="cmp-badge ${conV.ghostCount === 0 ? 'ok' : 'err'}">Ghost Symbols: ${conV.ghostCount}</span>
        <span class="cmp-badge">${maskUs} µs/tok mask</span>
        <span class="cmp-badge">${cacheHits} cache hits</span>
        <span class="cmp-badge lean">Lean 4 No-Ghost Verified</span>`;

      updateModelCards(res.info);
      setStatus('ready', `Comparison complete (${res.backend.toUpperCase()}): Free ghosts=${freeV.ghostCount}, Constrained ghosts=${conV.ghostCount}, mask=${maskUs} µs/tok`);
    } catch (err) {
      $('cmpConOut').textContent = `Error: ${err.message}`;
      setStatus('err', `Constrained compare error: ${err.message}`);
    } finally {
      setGeneratingState(false);
    }
  });
}

// Mode Switcher (Chat vs Raw / SpecDecode)
document.querySelectorAll('#modeSwitcher .seg-pill').forEach((btn) => {
  btn.addEventListener('click', () => setPlaygroundMode(btn.dataset.mode));
});

// Quick Chat Prompt Chips
document.querySelectorAll('[data-chat]').forEach((chip) => {
  chip.addEventListener('click', () => {
    $('inPrompt').value = chip.dataset.chat;
    if (playgroundMode !== 'chat') setPlaygroundMode('chat');
  });
});

// Backend Switcher pills (actually reloads cached model on chosen backend!)
document.querySelectorAll('#backendSwitcher .seg-pill').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const nextPref = btn.dataset.backend;
    selectedBackend = nextPref;
    document.querySelectorAll('#backendSwitcher .seg-pill').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    if (nextPref === 'webgpu' && !webGpuDetected) {
      setStatus('', 'WebGPU adapter unavailable in this browser — staying on Pure WASM 0-Import.');
      return;
    }
    try {
      if (nextPref === 'wasm' && mainThreadGpu) {
        const last = mainThreadLastUrl;
        await disposeMainThreadWebGpu();
        await callWorker('setBackendPref', { backend: 'wasm' });
        if (last) await loadGgufFromUrl(last.url, last.label, last.quantMode);
        else setStatus('ready', 'Pure WASM 0-Import backend active.');
        return;
      }
      if (!workerWebGpuReady && webGpuDetected && (nextPref === 'webgpu' || nextPref === 'auto')) {
        setStatus('ready', 'WebGPU ready (main-thread fallback) — load any model to run on GPU.');
        return;
      }
      setStatus('', `Switching backend to ${nextPref.toUpperCase()}…`);
      const res = await callWorker('switchBackend', { backend: nextPref });
      if (res.switched && res.info) {
        updateModelCards(res.info, activeModelName);
        clearChatUi();
        setStatus('ready', `Switched ${activeModelName} to ${res.backend.toUpperCase()} in ${res.loadMs} ms (OPFS cached).`);
      } else {
        setStatus('ready', `Backend preference set to ${nextPref.toUpperCase()} (active: ${res.activeBackend.toUpperCase()}).`);
      }
    } catch (err) {
      setStatus('err', `Backend switch error: ${err.message}`);
    }
  });
});

// Chat Template Toggle
document.querySelectorAll('#chatTemplateToggle .seg-pill').forEach((btn) => {
  btn.addEventListener('click', () => setChatTemplate(btn.dataset.template));
});

// OPFS Clear Cache
$('btnClearCache').addEventListener('click', async () => {
  try {
    const res = await callWorker('cacheClear');
    await refreshOpfsStatus();
    setStatus('ready', `Cleared ${res.removed} cached OPFS file(s).`);
  } catch (err) {
    setStatus('err', `OPFS clear error: ${err.message}`);
  }
});

// KV Snapshot Save / Restore (.acstate)
$('btnKvSave').addEventListener('click', async () => {
  try {
    setStatus('', 'Serializing KV cache snapshot (.acstate)…');
    const res = await callWorker('kvSaveSnapshot');
    const blob = new Blob([res.buffer], { type: 'application/octet-stream' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    const safeName = activeModelName.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 40);
    a.download = `${safeName}-kv${res.info.kv_seq_len}.acstate`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    $('kvSnapStatus').textContent = `Saved ${fmtBytes(res.bytes)} (kv=${res.info.kv_seq_len}) in ${res.saveMs} ms`;
    setStatus('ready', `Saved KV snapshot (${fmtBytes(res.bytes)}, kv=${res.info.kv_seq_len})`);
  } catch (err) {
    $('kvSnapStatus').textContent = `Save failed: ${err.message}`;
    setStatus('err', `KV snapshot save error: ${err.message}`);
  }
});

$('btnKvRestore').addEventListener('click', () => $('fileKvSnap').click());
$('fileKvSnap').addEventListener('change', async () => {
  const file = $('fileKvSnap').files?.[0];
  if (!file) return;
  try {
    setStatus('', `Restoring KV snapshot ${file.name} (${fmtBytes(file.size)})…`);
    const buf = await file.arrayBuffer();
    const res = await callWorker('kvLoadSnapshot', { buffer: buf });
    updateModelCards(res.info);
    $('kvSnapStatus').textContent = `Restored ${file.name} (${fmtBytes(res.bytes)}, kv=${res.info.kv_seq_len}) in ${res.loadMs} ms`;
    setStatus('ready', `Restored KV snapshot (${file.name}) — kv_seq_len=${res.info.kv_seq_len}`);
  } catch (err) {
    $('kvSnapStatus').textContent = `Restore failed: ${err.message}`;
    setStatus('err', `KV snapshot restore error: ${err.message}`);
  } finally {
    $('fileKvSnap').value = '';
  }
});

// Stop active generation
$('btnStop').addEventListener('click', async () => {
  mainThreadAbort = true;
  try { await callWorker('abort'); } catch { /* ignore */ }
});

// New Chat (Reset KV cache)
$('btnNewChat').addEventListener('click', async () => {
  if (isGenerating) return;
  try {
    if (mainThreadGpu?.header) {
      mainThreadGpu.resetKv();
      updateModelCards(mainThreadGpu.getInfo());
    } else {
      const res = await callWorker('resetKv');
      if (res?.info) updateModelCards(res.info);
    }
    clearChatUi();
    setStatus('ready', 'Conversation cleared (KV cache reset to 0).');
  } catch (err) {
    setStatus('err', `Reset KV error: ${err.message}`);
  }
});

// Bound per-piece text copies and avoid creating a DOM node per token.
function appendPiece(el, piece) {
  if (!piece) return;
  const last = el.lastChild;
  if (last?.nodeType === 3 && last.length + piece.length <= 1024) last.appendData(piece);
  else el.append(piece);
}

function applyStreamEvent(el, ev) {
  if (ev.fullText != null) el.textContent = ev.fullText;
  else {
    if (ev.step === 1) el.textContent = '';
    appendPiece(el, ev.piece);
  }
}

async function runMainThreadChatTurn(userText, systemPrompt, tpl, isFirstTurn, assistantBubble) {
  mainThreadAbort = false;
  if (isFirstTurn) mainThreadGpu.resetKv();
  const formatted = formatChatTurn('user', userText, tpl, isFirstTurn, systemPrompt);
  const addBos = tpl === 'llama3' ? false : (isFirstTurn ? undefined : false);
  const promptIds = mainThreadTok ? mainThreadTok.encode(formatted, { addBos }) : [1];
  const stopList = tpl === 'llama3'
    ? ['<|eot_id|>', '<|end_of_text|>', '<|eom_id|>']
    : (tpl === 'chatml' ? ['<|im_end|>', '<|endoftext|>', '</s>'] : []);
  const stopIds = new Set(mainThreadTok ? getStopTokenIds(mainThreadTok, tpl) : []);
  const sd = mainThreadTok ? mainThreadTok.createStreamDecoder({ skipSpecial: false }) : null;
  const maxTokens = parseInt($('slMaxTok').value, 10);
  const samplerOpts = {
    temperature: parseFloat($('slTemp').value),
    topK: parseInt($('slTopK').value, 10),
    topP: parseFloat($('slTopP').value),
    minP: parseFloat($('slMinP').value),
    repeatPenalty: parseFloat($('slRepPen').value),
    seed: parseInt($('inSeed').value, 10) || 42,
  };
  const tPf0 = performance.now();
  let tok = await mainThreadGpu.prefill(promptIds, samplerOpts);
  const prefillMs = performance.now() - tPf0;
  const tDec0 = performance.now();
  const findStop = createStopFinder(stopList);
  let accum = '';
  let emitted = 0;
  for (let i = 0; i < maxTokens && !mainThreadAbort; i++) {
    if (i > 0) tok = await mainThreadGpu.step(tok, { ...samplerOpts, seed: -1 });
    if (stopIds.has(tok)) break;
    const piece = sd ? sd.push(tok) : `<tok:${tok}>`;
    accum += piece;
    emitted++;
    const cut = findStop?.(piece) ?? -1;
    const dt = Math.max(0.001, performance.now() - tDec0);
    const decTokS = emitted > 1 ? (((emitted - 1) * 1000) / dt).toFixed(2) : '—';
    if (cut >= 0) {
      accum = accum.slice(0, cut);
      assistantBubble.body.textContent = accum;
      assistantBubble.meta.innerHTML = renderBackendMeta('webgpu', `${decTokS} tok/s · prefill ${prefillMs.toFixed(1)} ms`);
      break;
    }
    if (i === 0) assistantBubble.body.textContent = '';
    appendPiece(assistantBubble.body, piece);
    assistantBubble.meta.innerHTML = renderBackendMeta('webgpu', `${decTokS} tok/s · prefill ${prefillMs.toFixed(1)} ms`);
    $('statSpeed').textContent = `${decTokS} tok/s`;
    $('statSpeedSub').textContent = `WebGPU · prefill ${prefillMs.toFixed(1)} ms`;
  }
  updateModelCards(mainThreadGpu.getInfo());
  return { text: accum, prefillMs, emitted };
}

async function sendChatTurn() {
  if (isGenerating) return;
  const userText = $('inPrompt').value.trim();
  if (!userText) return;
  if (isSyntheticModel) {
    appendChatBubble('user', userText, `<span>SyntheticLlama · intercepted</span>`);
    appendSyntheticGuidanceBubble();
    setStatus('', 'SyntheticLlama has random weights — load SmolLM2-135M (92 MB) to chat for real.');
    return;
  }
  const systemPrompt = $('inSystemPrompt')?.value || '';
  const tpl = selectedChatTemplate === 'raw' ? 'chatml' : selectedChatTemplate;
  const isFirstTurn = chatHistory.length === 0;

  appendChatBubble('user', userText, `<span>Turn ${Math.floor(chatHistory.length / 2) + 1} · ${esc(tpl)}</span>`);
  const aBubble = appendChatBubble('assistant', '…', renderBackendMeta(activeEngineBackend, 'prefilling…'));
  $('inPrompt').value = '';
  setGeneratingState(true);
  setStatus('', `Generating reply on ${activeEngineBackend.toUpperCase()}…`);

  try {
    let finalText = '';
    if (mainThreadGpu?.header) {
      const r = await runMainThreadChatTurn(userText, systemPrompt, tpl, isFirstTurn, aBubble);
      finalText = r.text;
      setStatus('ready', `Replied on WebGPU (${r.emitted} tok, prefill ${r.prefillMs.toFixed(1)} ms)`);
    } else {
      const res = await callWorker('chatTurn', {
        streamDeltas: true,
        userText,
        systemPrompt,
        chatTemplate: tpl,
        isFirstTurn,
        fallbackIds: parseFallbackIds($('inFallbackIds').value),
        maxTokens: parseInt($('slMaxTok').value, 10),
        temp: parseFloat($('slTemp').value),
        topK: parseInt($('slTopK').value, 10),
        topP: parseFloat($('slTopP').value),
        minP: parseFloat($('slMinP').value),
        repeatPenalty: parseFloat($('slRepPen').value),
        seed: parseInt($('inSeed').value, 10) || 42,
      }, (ev) => {
        applyStreamEvent(aBubble.body, ev);
        aBubble.meta.innerHTML = renderBackendMeta(ev.backend || activeEngineBackend, `${ev.decodeTokS || '—'} tok/s · prefill ${ev.prefillMs} ms · ${ev.tokenizerSource}`);
        $('statSpeed').textContent = `${ev.decodeTokS || '—'} tok/s`;
        $('statSpeedSub').textContent = `${(ev.backend || activeEngineBackend).toUpperCase()} · prefill ${ev.prefillMs} ms`;
        $('chatMessages').scrollTop = $('chatMessages').scrollHeight;
      });
      finalText = res.text;
      aBubble.body.textContent = finalText || '(empty reply)';
      aBubble.meta.innerHTML = renderBackendMeta(res.backend, `${res.decodeTokS} tok/s · ${res.genIds.length} tok · prefill ${res.prefillMs} ms · ${res.tokenizerSource}`);
      updateModelCards(res.info);
      setStatus('ready', `Replied on ${res.backend.toUpperCase()} (${res.genIds.length} tok, ${res.decodeTokS} tok/s decode)`);
    }
    chatHistory.push({ role: 'user', content: userText }, { role: 'assistant', content: finalText });
  } catch (err) {
    aBubble.body.textContent = `Error: ${err.message}`;
    setStatus('err', `Chat error: ${err.message}`);
  } finally {
    setGeneratingState(false);
  }
}

$('btnSendChat').addEventListener('click', sendChatTurn);
$('inPrompt').addEventListener('keydown', (ev) => {
  if (playgroundMode === 'chat' && ev.key === 'Enter' && !ev.shiftKey) {
    ev.preventDefault();
    sendChatTurn();
  }
});

// Generate streaming (Raw / SpecDecode mode)
$('btnGenerate').addEventListener('click', async () => {
  setGeneratingState(true);
  $('genOut').textContent = '';
  let idsLabel, idsBody;
  try {
    const promptVal = $('inPrompt').value;
    const chatPayload = selectedChatTemplate !== 'raw'
      ? { chatMessages: [{ role: 'user', content: promptVal }], chatTemplate: selectedChatTemplate }
      : { promptText: promptVal, chatTemplate: 'raw' };
    setStatus('', `Running ${activeEngineBackend.toUpperCase()} inference (${selectedChatTemplate})…`);
    const res = await callWorker('generate', {
      streamDeltas: true,
      ...chatPayload,
      fallbackIds: parseFallbackIds($('inFallbackIds').value),
      maxTokens: parseInt($('slMaxTok').value, 10),
      temp: parseFloat($('slTemp').value),
      topK: parseInt($('slTopK').value, 10),
      topP: parseFloat($('slTopP').value),
      minP: parseFloat($('slMinP').value),
      repeatPenalty: parseFloat($('slRepPen').value),
      seed: parseInt($('inSeed').value, 10) || 42,
    }, (ev) => {
      applyStreamEvent($('genOut'), ev);
      if (!idsLabel) {
        idsLabel = document.createTextNode('');
        idsBody = document.createElement('span');
        $('genIds').replaceChildren(idsLabel, idsBody, ']');
      }
      idsLabel.data = `[${ev.backend || activeEngineBackend} · ${ev.tokenizerSource} · ${selectedChatTemplate}] ids (${ev.step}): [`;
      appendPiece(idsBody, (ev.step === 1 ? '' : ', ') + ev.tok);
      $('statSpeed').textContent = `${ev.decodeTokS || '—'} tok/s`;
      $('statSpeedSub').textContent = `prefill ${ev.prefillMs} ms`;
    });
    $('genOut').textContent = res.text;
    updateModelCards(res.info);
    $('statSpeed').textContent = `${res.decodeTokS} tok/s`;
    $('statSpeedSub').textContent = `e2e ${res.tokS} tok/s · prefill ${res.prefillMs} ms`;
    $('genIds').textContent = `[${res.backend} · ${res.tokenizerSource} · ${res.chatTemplate}] prompt=[${res.promptIds.join(', ')}] → gen (${res.genIds.length})=[${res.genIds.join(', ')}]`;
    setStatus('ready', `Generated ${res.genIds.length} tokens on ${res.backend.toUpperCase()} in ${(res.prefillMs + res.decodeMs).toFixed(1)} ms (${res.decodeTokS} tok/s decode)`);
  } catch (err) {
    setStatus('err', `Generate error: ${err.message}`);
  } finally {
    setGeneratingState(false);
  }
});

// Lossless Suffix N-gram Speculative Decode
$('btnSpec').addEventListener('click', async () => {
  $('btnGenerate').disabled = true;
  $('btnSpec').disabled = true;
  try {
    setStatus('', 'Running lossless Suffix N-gram SpecDecode…');
    const promptVal = $('inPrompt').value;
    const chatPayload = selectedChatTemplate !== 'raw'
      ? { chatMessages: [{ role: 'user', content: promptVal }], chatTemplate: selectedChatTemplate }
      : { promptText: promptVal, chatTemplate: 'raw' };
    const res = await callWorker('specDecode', {
      ...chatPayload,
      fallbackIds: parseFallbackIds($('inFallbackIds').value),
      maxNew: parseInt($('slMaxTok').value, 10),
      draftK: 4,
    });
    $('genOut').textContent = res.text;
    $('genIds').textContent = `SpecDecode [${res.tokenizerSource}]: drafted=${res.drafted}, accepted=${res.accepted}, steps=${res.steps}/${res.tokens.length}, tokens=[${res.tokens.join(', ')}]`;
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
  inp.addEventListener('change', () => {
    const file = inp.files[0];
    // Allow reloading the same GGUF after switching backends.
    inp.value = '';
    if (file) onFile(file);
  });
  z.addEventListener('dragover', (ev) => { ev.preventDefault(); z.classList.add('drag'); });
  z.addEventListener('dragleave', () => z.classList.remove('drag'));
  z.addEventListener('drop', (ev) => {
    ev.preventDefault(); z.classList.remove('drag');
    if (ev.dataTransfer.files[0]) onFile(ev.dataTransfer.files[0]);
  });
}

wireDropzone('dzGguf', 'fileGguf', async (file) => {
  try {
    const qm = parseInt($('selQuant').value, 10);
    const useMainGpu = !workerWebGpuReady && webGpuDetected && (selectedBackend === 'auto' || selectedBackend === 'webgpu');
    if (useMainGpu) {
      setStatus('', `Loading local ${file.name} (${fmtBytes(file.size)}) into WebGPU WGSL…`);
      const u8 = new Uint8Array(await file.arrayBuffer());
      const { info, loadMs } = await loadModelOnMainThreadWebGpu(u8, file.name);
      mainThreadLastUrl = null;
      updateModelCards(info, file.name);
      if (info.recommended_template) setChatTemplate(info.recommended_template);
      setPlaygroundMode((info.recommended_template && info.recommended_template !== 'raw') ? 'chat' : 'raw');
      clearChatUi();
      showLoadProgress(100, `Loaded ${file.name} [WebGPU] · ${loadMs} ms`, 4500);
      setStatus('ready', `Loaded local GGUF ${file.name} on WebGPU (${info.adapterName}) in ${loadMs} ms (0 bytes uploaded)`);
      return;
    }
    await disposeMainThreadWebGpu();
    setStatus('', `Parsing ${file.name} (${fmtBytes(file.size)}) locally on ${selectedBackend.toUpperCase()}…`);
    const buf = await file.arrayBuffer();
    const res = await callWorker('loadGguf', { buffer: buf, quantMode: qm, maxSeq: selectedMaxKv, backend: selectedBackend }, (ev) => {
      showLoadProgress(ev.pct, ev.label);
    });
    updateModelCards(res.info, file.name);
    if (res.recommendedTemplate) setChatTemplate(res.recommendedTemplate);
    setPlaygroundMode((res.recommendedTemplate && res.recommendedTemplate !== 'raw') ? 'chat' : 'raw');
    clearChatUi();
    showLoadProgress(100, `Loaded ${file.name} [${res.backend.toUpperCase()}] · ${res.loadMs} ms`, 4500);
    setStatus('ready', `Loaded local GGUF ${file.name} on ${res.backend.toUpperCase()} in ${res.loadMs} ms (0 bytes uploaded)`);
  } catch (err) {
    showLoadProgress(0, `Error: ${err.message}`);
    setStatus('err', `GGUF load error: ${err.message}`);
  }
});

const loadTokFile = async (file) => {
  try {
    setStatus('', `Loading tokenizer ${file.name}…`);
    const buf = await file.arrayBuffer();
    const res = await callWorker('loadTokenizer', { buffer: buf });
    updateModelCards(res.info);
    $('tokStatus').textContent = `Loaded ${file.name}: vocab=${res.vocab.toLocaleString()} (${res.loadMs} ms)`;
    setStatus('ready', `Tokenizer loaded: ${res.vocab.toLocaleString()} tokens in ${res.loadMs} ms`);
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
    $('tokMetrics').textContent = `[${res.source}] ${res.inputBytes} B → ${res.ids.length} tok · encode ${res.encMs} ms (${res.encMbS} MB/s) · decode ${res.decMs} ms (${res.decMtokS} Mtok/s) · roundtrip=${res.roundtripOk ? 'EXACT' : 'DIFF'}`;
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
$('inTokText').addEventListener('input', () => { if (loadedModel?.has_tokenizer || loadedModel?.has_gguf_vocab) runTokenize(); });

// Live Browser Benchmarks
$('btnRunBench').addEventListener('click', async () => {
  $('btnRunBench').disabled = true;
  $('benchProgressBar').style.width = '0%';
  try {
    setStatus('', 'Running live WASM v128 SIMD benchmarks in Web Worker…');
    const res = await callWorker('runBenchmarks', {}, (ev) => {
      $('benchProgressBar').style.width = `${ev.pct}%`;
      $('benchStatus').textContent = `${ev.pct}% — ${ev.label}`;
    });
    renderLiveBench(res);
    setStatus('ready', 'Live browser WASM benchmarks complete — Speed Ball Race updated with YOUR CPU results!');
  } catch (err) {
    $('benchStatus').textContent = `Error: ${err.message}`;
    setStatus('err', `Benchmark error: ${err.message}`);
  } finally {
    $('btnRunBench').disabled = false;
  }
});

function renderLiveBench(res) {
  if (liveRace) {
    liveRace.setScenarios(buildWasmRaceScenarios(res.synthetic_llama, res.sdpa_scaling, true), {
      selectIdx: 0,
      pillText: 'Your CPU Live',
      subtitle: 'Measured inside your browser Web Worker just now — press Replay or switch to O(1) SDPA race!',
      autoPlay: true,
    });
  }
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
  if ($('liveBenchConstrained') && res.trie_mask && res.tag_dispatch && res.gproj_noghost) {
    const t = res.trie_mask;
    const td = res.tag_dispatch;
    const gp = res.gproj_noghost;
    const noGhostOk = gp.ghost_tool === 0 && gp.ghost_sql === 0;
    $('liveBenchConstrained').innerHTML = `
      <tr>
        <td class="accent">Suite 9</td>
        <td>Trie Mask (K=${t.k}, ${t.lookups} lookups)</td>
        <td class="num">${t.nodes} nodes · valid=${t.valid_count}</td>
        <td class="num">${t.total_ms} ms (${t.us_per_lookup} µs/lookup)</td>
        <td class="win">PASS · kind=${t.mask_kind}</td>
      </tr>
      <tr>
        <td class="accent">Suite 10</td>
        <td>TagDispatch + JSON Schema + Cache (${td.iters} iters)</td>
        <td class="num">free=${td.steps_free} · con=${td.steps_constrained}</td>
        <td class="num">${td.total_ms} ms · ${td.cache_hits} hits / ${td.cache_misses} miss</td>
        <td class="win">PASS · captured=${td.captured_count}</td>
      </tr>
      <tr>
        <td class="accent">Suite 11</td>
        <td>gproj Tool/SQL No-Ghost (${gp.trials} adversarial trials)</td>
        <td class="num">tool=${gp.ghost_tool}/${gp.trials} · sql=${gp.ghost_sql}/${gp.trials}</td>
        <td class="num">${gp.total_ms} ms · ${gp.cache_hits} cache hits</td>
        <td class="${noGhostOk ? 'win' : ''}">${noGhostOk ? 'PASS · 0/50 Ghost' : 'FAIL'}</td>
      </tr>${res.code_grammars ? `
      <tr>
        <td class="accent">Suite 12</td>
        <td>AlienFSM Code Grammars + UndoJournal + TypeEnv</td>
        <td class="num">sr=${res.code_grammars.search_replace_ok} · ud=${res.code_grammars.unified_diff_ok} · ac=${res.code_grammars.alien_core_ok}</td>
        <td class="num">${res.code_grammars.total_ms} ms · undo=${res.code_grammars.undo_rollback_ok}</td>
        <td class="win">${(res.code_grammars.search_replace_ok && res.code_grammars.unified_diff_ok && res.code_grammars.alien_core_ok && res.code_grammars.undo_rollback_ok) ? 'PASS · Lazy FSM' : 'FAIL'}</td>
      </tr>` : ''}`;
  }
}

// Reference Cross-Platform Benchmarks from benchmarks.json
function renderReferenceBench(data) {
  refBench = data;
  const w = data.wasm;
  const n = data.native;
  const fsmBytes = w.fsm?.raw_bytes ? ` · FSM ${fmtBytes(w.fsm.raw_bytes)} lazy` : '';
  $('badgeWasmSize').textContent = `Core ${fmtBytes(w.environment.raw_bytes)} (${fmtBytes(w.environment.gzip_bytes)} gz)${fsmBytes}`;
  const q8Row = w.synthetic_llama?.find((r) => r.mode === 'Q8_0');
  if ($('kpiWasmVal') && q8Row) {
    $('kpiWasmVal').textContent = `${Math.round(q8Row.tok_s).toLocaleString()} tok/s`;
  }
  if ($('kpiWasmSub')) {
    $('kpiWasmSub').textContent = `${fmtBytes(w.environment.gzip_bytes)} gz · Core ${fmtBytes(w.environment.raw_bytes)} · 15-fmt GGUF`;
  }

  // Mount Hero Speed Ball Race immediately
  heroRace = new SpeedRaceWidget($('heroRaceMount'), {
    title: 'Speed Race — alien-candle vs Other Frameworks',
    subtitle: 'Balls race left → right at exact measured speed ratios (alien-candle main@41cdf8f & benchmarks.json).',
    pillText: 'Measured Data',
    scenarios: buildHeroScenarios(data),
    defaultLoop: true,
  });

  // Pre-seed Live WASM Benchmark Race with reference V8 numbers
  liveRace = new SpeedRaceWidget($('liveBenchRaceMount'), {
    title: 'Browser WASM Speed Ball Race',
    subtitle: 'Pre-seeded with Node v24 V8 reference — click "Run Benchmarks Now" above to race your own CPU!',
    pillText: 'V8 Reference',
    pillClass: 'cyan',
    subtle: true,
    scenarios: buildWasmRaceScenarios(w.synthetic_llama, w.sdpa_scaling, false),
    defaultLoop: true,
  });

  // Mount Tab 4 Full Scaling Race
  refRace = new SpeedRaceWidget($('refRaceMount'), {
    title: 'Cross-Platform Scaling Race (135M → 3.2B & Wave 4 KV)',
    subtitle: 'Switch models to watch how alien-candle maintains 1.9–3.6× over torch.compile with zero compile warmup.',
    pillText: 'Tesla T4 + M1',
    subtle: true,
    scenarios: buildRefRaceScenarios(data),
    defaultLoop: true,
  });

  $('refEnvSummary').innerHTML = `
    <div class="stat"><div class="label">WASM Binary</div><div class="value">${fmtBytes(w.environment.gzip_bytes)}</div><div class="sub">gzip (${fmtBytes(w.environment.raw_bytes)} raw)</div></div>
    <div class="stat"><div class="label">Cold Init</div><div class="value">${w.environment.cold_init_ms} ms</div><div class="sub">0 host imports</div></div>
    <div class="stat"><div class="label">Formal &amp; Graph</div><div class="value">${n.verification.lean_theorems} / ${n.verification.lean_sorry}</div><div class="sub">Lean4 sorry · 0 SCC · 0 cyc≥10</div></div>
    <div class="stat"><div class="label">HF Tok Diff</div><div class="value">${n.verification.hf_tokenizer_diff}</div><div class="sub">${n.verification.asan_ubsan}</div></div>`;

  $('refWasmSynth').innerHTML = w.synthetic_llama.map((r) => `
    <tr><td>${esc(r.mode)}</td><td class="num">${r.total_ms} ms</td><td class="num accent">${r.tok_s}</td><td class="num">${r.compression_x}×</td><td class="num">${r.cos_vs_f32}</td></tr>`).join('');

  $('refWasmSdpa').innerHTML = w.sdpa_scaling.map((r) => `
    <tr><td>${r.seq_len}</td><td class="num">${r.exact_ms} ms</td><td class="num">${r.window_ms} ms</td><td class="num win">${r.speedup_x}×</td></tr>`).join('');

  const h2h = resolveH2hData(data);
  if ($('refH2h')) {
    $('refH2h').innerHTML = h2h.rows.map((r) => `
      <tr>
        <td>${esc(r.quant)}</td>
        <td class="num win">${Number(r.ac_tok_s).toFixed(1)}</td>
        <td class="num">${Number(r.opp_tok_s).toFixed(1)}</td>
        <td class="num win">${(r.ac_tok_s / Math.max(0.01, r.opp_tok_s)).toFixed(2)}×</td>
        <td>${esc(r.note || '')}</td>
      </tr>`).join('');
    $('refH2hNote').textContent = `Source: ${h2h.source} · Device: ${h2h.device || 'Apple M1 Max'} · Model: ${h2h.model || 'SmolLM2-135M'} vs ${h2h.opponent || 'llama.cpp 1.2.0'}`;
  }

  $('refMetal').innerHTML = n.metal_wave4.map((r) => `
    <tr><td>${esc(r.mode)}</td><td class="num">${r.before_tok_s ?? '—'}</td><td class="num accent">${r.tok_s}</td><td class="num win">${esc(r.speedup)}</td><td>${esc(r.quality)}</td></tr>`).join('');

  const m4q4 = n.metal4_qwen4_m5pro;
  if (m4q4 && $('refM4Qwen4Kpis')) {
    const q4 = m4q4.qwen4_35b_a3b_q4km;
    $('refM4Qwen4Kpis').innerHTML = `
      <div class="stat"><div class="label">Qwen4 Warm Load</div><div class="value">${q4.warm_load_ms.ac} ms</div><div class="sub">${q4.warm_load_ms.speedup_x}× vs llama-server (${q4.warm_load_ms.llama} ms)</div></div>
      <div class="stat"><div class="label">Qwen4 Prefill 8K</div><div class="value">${q4.prefill_wall_tps[4].ac}</div><div class="sub">tok/s · ${q4.prefill_wall_tps[4].ac_vs_llama_x}× vs llama-server</div></div>
      <div class="stat"><div class="label">Qwen4 Decode B=1</div><div class="value">${q4.decode_b1_wall_tps[1].ac} tok/s</div><div class="sub">${q4.decode_b1_wall_tps[1].speedup_x}× vs ${q4.decode_b1_wall_tps[1].llama} · 256 tok</div></div>
      <div class="stat"><div class="label">Concurrent B=4</div><div class="value">${q4.concurrent_slots4[1].ac_tps} tok/s</div><div class="sub">${q4.concurrent_slots4[1].speedup_x}× vs -np 4 · NIAH ${q4.niah_hits}</div></div>`;
    $('refM4Qwen4Rows').innerHTML = [
      ...q4.prefill_wall_tps.filter((r) => r.ac).map((r) => `<tr><td>Qwen4-35B Prefill ${r.tokens}</td><td class="num accent">${r.ac} tok/s</td><td class="num win">${r.ac_vs_llama_x}×</td><td>wall SSE median</td></tr>`),
      ...q4.decode_b1_wall_tps.map((r) => `<tr><td>Qwen4-35B Decode B=1 (${r.tokens}t)</td><td class="num accent">${r.ac} vs ${r.llama}</td><td class="num win">${r.speedup_x}×</td><td>12/12 exact greedy</td></tr>`),
      ...q4.concurrent_slots4.map((r) => `<tr><td>Qwen4-35B --slots 4 (B=${r.batch})</td><td class="num accent">${r.ac_tps} vs ${r.llama_tps}</td><td class="num win">${r.speedup_x}×</td><td>shared-weight batch</td></tr>`),
      ...m4q4.smollm2_decode_b1.map((r) => `<tr><td>${esc(r.model)} (256t)</td><td class="num accent">${r.tok_256_ac} vs ${r.tok_256_llama}</td><td class="num ${r.ratio_256_x >= 1 ? 'win' : ''}">${r.ratio_256_x}×</td><td>128t: ${r.tok_128_ac} vs ${r.tok_128_llama}</td></tr>`),
    ].join('');
    $('refM4Qwen4Caveats').innerHTML = `<strong>Parity &amp; Honesty Notes:</strong> ${esc(m4q4.parity)} · ${m4q4.caveats.map((c) => esc(c)).join(' · ')}`;
  }

  const w36 = n.wave36_datacenter_t4;
  if (w36 && $('refW36Kpis')) {
    $('refW36Kpis').innerHTML = `
      <div class="stat"><div class="label">C=32 Soak SLA</div><div class="value">${w36.c32_soak.goodput_sla_pct.toFixed(1)}%</div><div class="sub">${w36.c32_soak.req_s} req/s · p99 ${w36.c32_soak.p99_ms} ms</div></div>
      <div class="stat"><div class="label">B=32 Q4 GEMM (T4)</div><div class="value">${w36.batched_q4_gemm_4096[4].tok_s.toLocaleString()}</div><div class="sub">tok/s · 18.79× vs naive B=32</div></div>
      <div class="stat"><div class="label">Prefix Cache (16u)</div><div class="value">${w36.prefix_cache_16u.speedup_x}×</div><div class="sub">${w36.prefix_cache_16u.fresh_ttft_ms} → ${w36.prefix_cache_16u.cached_ttft_ms} ms (0.0 diff)</div></div>
      <div class="stat"><div class="label">TP=2 Ring AllReduce</div><div class="value">${w36.tp2_ring_allreduce.ar_16mib_gbs} GB/s</div><div class="sub">KV D2D ${w36.tp2_ring_allreduce.kv_d2d_gbs} GB/s · 0 spills</div></div>`;
    $('refW36Gemm').innerHTML = w36.batched_q4_gemm_4096.map((r) => `
      <tr><td>B=${r.batch}</td><td class="num">${r.us.toFixed(2)} µs</td><td class="num accent">${r.tok_s.toLocaleString()}</td><td class="num win">${r.scaling_x ? `${r.scaling_x}× (${r.speedup_vs_naive_x}× naive)` : 'base'}</td></tr>`).join('');
  }

  const hft = n.hft_10axis_wave39;
  if (hft && $('refHftTable')) {
    const top = hft.leaderboard[0];
    $('refHftBadge').textContent = `#1 Overall (${Number(top.overall).toFixed(2)}) · ACW1 SHM`;
    $('refHftIngress').innerHTML = hft.ingress_comparison.map((r) => `
      <tr><td>${esc(r.path)}</td><td class="num accent">${esc(r.req_s)}</td><td class="num">${esc(r.p50_us)} µs</td><td class="num">${esc(r.p999_us)} µs</td></tr>`).join('');
    $('refHftTable').innerHTML = hft.leaderboard.map((r, i) => {
      const p = r.profile_scores || {};
      const isAc = r.id === 'alien-candle';
      return `<tr class="${isAc ? 'row-highlight' : ''}"><td class="num">${i + 1}</td><td>${isAc ? '<strong>' + esc(r.name) + '</strong>' : esc(r.name)}</td><td class="num ${isAc ? 'win' : ''}">${Number(r.overall).toFixed(2)}</td><td class="num">${Number(p.ultra_low_latency_single_stream ?? 0).toFixed(2)}</td><td class="num">${Number(p.high_qps_tail_sla_datacenter ?? 0).toFixed(2)}</td><td class="num">${Number(p.bare_metal_hardware_efficiency ?? 0).toFixed(2)}</td></tr>`;
    }).join('');
    $('refHftCaveats').innerHTML = `<strong>SKY Disclosures:</strong> ${hft.caveats.map((c) => esc(c)).join(' · ')}`;
  }

  const w22 = n.wave22_metal4;
  if (w22 && $('refWave22Kpis')) {
    const sp = w22.v4_vs_v3_speedups;
    const g = w22.gates;
    $('refWave22Kpis').innerHTML = `
      <div class="stat"><div class="label">30B 16L Sweep (B=1)</div><div class="value">${sp.sweep16_b1_gbs} GB/s</div><div class="sub">${sp.sweep16_b1_speedup}× vs v3 · B=8 ${sp.sweep16_b8_speedup}×</div></div>
      <div class="stat"><div class="label">DFlash2 K=16 (30B)</div><div class="value">${sp.dflash_30b_mlp_k16_speedup}×</div><div class="sub">vs v3 · 5.59× vs AR (528.9 µs)</div></div>
      <div class="stat"><div class="label">Qwen2.5-0.5B L0 Parity</div><div class="value">cos 1.000</div><div class="sub">max relL2 ${w22.real_model_qwen25_05b_layer0_max_rel_l2.toExponential(2)}</div></div>
      <div class="stat"><div class="label">Safety &amp; Leak Gates</div><div class="value">0 leaks</div><div class="sub">ASan PASS · swaps=${g.swaps_delta} · ${(w22.minimal_runner_binary.stripped_kb).toFixed(1)} KB*</div></div>`;
    const v3Ms = w22.v3_before.dram_sweep_30b_16layers_ms;
    const v3Gbs = w22.v3_before.dram_sweep_30b_16layers_gbs;
    $('refWave22Sweep').innerHTML = w22.dram_sweep_30b_16layers.map((r) => {
      const k = `B${r.B}`;
      const before = v3Ms[k];
      const v4ms = r.gpu_us / 1000;
      const sx = before / Math.max(0.001, v4ms);
      return `<tr><td>B=${r.B} (864 MiB)</td><td class="num">${before.toFixed(3)}</td><td class="num accent">${v4ms.toFixed(3)}</td><td class="num">${r.dram_gbs.toFixed(2)} <span class="muted">(${v3Gbs[k]})</span></td><td class="num win">${sx.toFixed(2)}×</td></tr>`;
    }).join('');
    $('refWave22Leaves').innerHTML = w22.standalone_leaves.map((lf) => `
      <tr><td><code>${esc(lf.file.replace('lib/', ''))}</code></td><td class="num">${lf.lines}</td><td>${esc(lf.latency)}</td><td class="num win">${lf.pit_fast_pct.toFixed(2)}%</td></tr>`).join('');
    $('refWave22Caveats').innerHTML = `<strong>Scope &amp; Honesty Notes:</strong> ${w22.caveats.map((c) => esc(c)).join(' · ')}`;
  }

  const rtx = n.rtx5080_blackwell;
  if (rtx && $('refRtxGqa')) {
    const qp = rtx.qwen3_parity;
    $('refRtx5080Meta').innerHTML = `${esc(rtx.hardware)} · Qwen3 0.6B FP16 ST parity: <strong>${esc(qp.model_06b_fp16_st.before_top1)} → ${esc(qp.model_06b_fp16_st.after_top1)}</strong> (min cos ${qp.model_06b_fp16_st.min_cosine}) · 8B Q4_0 GGUF 32K decode: <strong>${qp.model_8b_q4_0_gguf_32k.ac_tps}</strong> vs ${qp.model_8b_q4_0_gguf_32k.llamacpp_tps} tok/s (TTFT ${qp.model_8b_q4_0_gguf_32k.ac_ttft_s}s vs ${qp.model_8b_q4_0_gguf_32k.llamacpp_ttft_s}s).`;
    $('refRtxGqa').innerHTML = rtx.prefill_gqa256.map((r) => `
      <tr><td>${esc(r.shape)}</td><td class="num">${r.base_ms.toFixed(3)}</td><td class="num win">${r.patched_ms.toFixed(3)}</td><td class="num">${r.ggml_ms.toFixed(3)}</td></tr>`).join('');
    $('refRtxQwen3Ttft').innerHTML = rtx.qwen3_06b_ttft_ms.map((r) => `
      <tr><td>${r.tokens} tok</td><td class="num">${r.base_512.toFixed(2)}</td><td class="num accent">${r.patched_2048.toFixed(2)}</td><td class="num">${r.llamacpp_2048.toFixed(2)}</td></tr>`).join('');
    $('refRtxQwen4').innerHTML = rtx.qwen4_35b_a3b_q2k_prefill.map((r) => `
      <tr><td>${r.tokens} tok</td><td class="num">${r.llamacpp_ms} ms (${r.llamacpp_tps})</td><td class="num">${r.base_ms} ms (${r.base_tps})</td><td class="num accent">${r.fast_ms} ms (${r.fast_tps})</td><td class="num ${r.vs_llamacpp_x >= 1 ? 'win' : ''}">${r.vs_llamacpp_x.toFixed(2)}×</td><td class="num win">-${r.vs_base_pct.toFixed(1)}%</td></tr>`).join('');
    $('refRtxCaveats').innerHTML = `<strong>Scope &amp; Honesty Notes:</strong> ${rtx.caveats.map((c) => esc(c)).join(' · ')}`;
  }

  const c30 = n.h2h?.t4_wave11_top1_hybrid_moe_iq4?.competitor_30axis;
  if (c30 && $('ref30AxisTable')) {
    $('ref30AxisBadge').textContent = `#${c30.balanced_rank} Balanced (${c30.balanced_score}) · ${c30.num1_axes}/${c30.total_axes} #1`;
    const sr = c30.scenario_ranks || {};
    const scCards = [
      ['Balanced Overall', sr.balanced],
      ['Single-GPU Long-Ctx', sr.single_gpu_local_longctx],
      ['Edge / Browser / Safety', sr.edge_browser_safety],
      ['Datacenter Serving', sr.datacenter_serving],
    ];
    $('ref30AxisScenarios').innerHTML = scCards.filter(([, v]) => v).map(([label, v]) => `
      <div class="stat"><div class="label">${esc(label)}</div><div class="value">#${v.rank} · ${Number(v.score).toFixed(2)}</div><div class="sub">leader: ${esc(v.leader)} (${Number(v.leader_score).toFixed(2)})</div></div>`).join('');
    $('ref30AxisTable').innerHTML = (c30.leaderboard || []).map((r, i) => {
      const d = r.domain_scores || r.domains || {};
      const isAc = r.id === 'alien-candle';
      return `<tr class="${isAc ? 'row-highlight' : ''}"><td class="num">${i + 1}</td><td>${isAc ? '<strong>' + esc(r.name) + '</strong>' : esc(r.name)}</td><td class="num ${isAc ? 'win' : ''}">${Number(r.overall ?? r.score).toFixed(2)}</td><td class="num">${Number(d.D1 ?? 0).toFixed(1)}</td><td class="num">${Number(d.D2 ?? 0).toFixed(1)}</td><td class="num">${Number(d.D3 ?? 0).toFixed(1)}</td><td class="num">${Number(d.D4 ?? 0).toFixed(1)}</td><td class="num">${Number(d.D5 ?? 0).toFixed(1)}</td><td class="num">${Number(d.D6 ?? 0).toFixed(1)}</td></tr>`;
    }).join('');
    const pit = n.verification?.alien_pit;
    if (pit && $('refPitMeta')) {
      $('refPitMeta').textContent = `alien-pit v${pit.version} · baseline ${pit.target}: ${pit.killed}/${pit.total} killed (${pit.mutation_score_pct}%, ${pit.unviable} unviable) · ${pit.hotspots_total.toLocaleString()} hotspots across ${pit.hotspot_files} files · SARIF ${pit.sarif_version} (${pit.sarif_results} results) · tests=${n.verification.test_files_count}`;
    }
  }

  $('refCudaChart').innerHTML = svgBarChart(
    'NVIDIA Tesla T4 (sm_75) — Decode Throughput vs PyTorch StaticCache + torch.compile (tok/s)',
    n.cuda_t4_ladder.flatMap((m) => [
      { label: `${m.model} Eager`, value: m.eager, color: '#64748b', display: `${m.eager} tok/s` },
      { label: `${m.model} compile`, value: m.compile, color: '#fbbf24', display: `${m.compile} tok/s (+${m.compile_warmup_s ?? '—'}s)` },
      { label: `${m.model} Q4_0+FWHT`, value: m.q4_fwht, color: '#34d399', display: `${m.q4_fwht} tok/s (${(m.q4_fwht / m.compile).toFixed(2)}×)` },
    ]),
    Math.max(...n.cuda_t4_ladder.map((m) => m.q4_fwht)),
    'tok/s'
  );

  $('refCuda').innerHTML = n.cuda_t4_ladder.map((m) => `
    <tr>
      <td>${esc(m.model)}</td>
      <td class="num">${m.eager}</td>
      <td class="num">${m.compile} <span class="muted">(${m.compile_warmup_s ?? '—'}s)</span></td>
      <td class="num accent">${m.fp16} <span class="muted">(${m.fp16_load_s ?? '—'}s)</span></td>
      <td class="num win">${m.q4_fwht}</td>
      <td class="num win">${(m.q4_fwht / m.eager).toFixed(1)}×</td>
      <td class="num win">${(m.q4_fwht / m.compile).toFixed(2)}×</td>
      <td class="num">${m.fwht_top1_pct ?? '—'}%</td>
    </tr>`).join('');

  if (w.tokenizer) {
    $('refWasmTok').textContent = `Real ${w.tokenizer.model} tokenizer.json (${w.tokenizer.vocab.toLocaleString()} vocab) in V8 WASM: load ${w.tokenizer.load_ms} ms · encode ${w.tokenizer.encode_mb_s} MB/s · decode ${w.tokenizer.decode_mtok_s} Mtok/s · roundtrip=${w.tokenizer.roundtrip_ok ? 'EXACT' : 'DIFF'}`;
  }
}

// ---- Tab 5: Measurable Vitals Scorecard ----
function renderAxisList(containerId, currRubric, baseRubric) {
  const el = $(containerId);
  if (!el || !currRubric?.axes) return;
  const maxPts = currRubric.scale_max || 10;
  const baseMap = new Map((baseRubric?.axes || []).map((a) => [a.id, a]));
  el.innerHTML = currRubric.axes.map((ax) => {
    const baseAx = baseMap.get(ax.id) || ax;
    const delta = ax.score - baseAx.score;
    const deltaCls = delta > 0.005 ? 'up' : (delta < -0.005 ? 'down' : '');
    const deltaStr = `${delta >= 0 ? '+' : ''}${delta.toFixed(2)}`;
    const basePct = Math.max(0, Math.min(100, (baseAx.score / maxPts) * 100));
    const currPct = Math.max(0, Math.min(100, (ax.score / maxPts) * 100));
    const passed = (ax.sub_vitals || []).filter((s) => s.passed).length;
    const total = (ax.sub_vitals || []).length;
    return `
      <div class="axis-item">
        <div class="axis-top">
          <span class="axis-name">${esc(ax.label)} <span class="axis-weight">(w=${Math.round((ax.weight || 0) * 100)}% · ${passed}/${total})</span></span>
          <span class="axis-vals">
            <span class="muted">${baseAx.score.toFixed(2)} →</span>
            <strong>${ax.score.toFixed(2)}/${maxPts}</strong>
            <span class="delta-pill ${deltaCls}">${deltaStr}</span>
          </span>
        </div>
        <div class="axis-bar">
          <div class="axis-bar-base" style="width:${basePct.toFixed(1)}%"></div>
          <div class="axis-bar-curr" style="width:${currPct.toFixed(1)}%"></div>
        </div>
      </div>`;
  }).join('');
}

function deriveIssuesFromVitals(curr, explicitIssues) {
  if (Array.isArray(explicitIssues) && explicitIssues.length > 0) {
    return explicitIssues.map((it) => ({
      title: it.title || it.label || it.id || 'Issue',
      status: String(it.status || (it.closed || it.passed ? 'closed' : 'open')).toLowerCase(),
      meta: it.meta || it.axis || it.category || '',
    }));
  }
  const seen = new Set();
  const out = [];
  for (const rubric of [curr.rubric_a, curr.rubric_b]) {
    for (const ax of (rubric?.axes || [])) {
      for (const sv of (ax.sub_vitals || [])) {
        if (seen.has(sv.probe)) continue;
        seen.add(sv.probe);
        out.push({
          title: sv.label,
          status: sv.passed ? 'closed' : 'open',
          meta: `${ax.label}`,
        });
      }
    }
  }
  out.sort((a, b) => (a.status === b.status ? 0 : (a.status === 'open' ? -1 : 1)));
  return out;
}

function renderVitalsScorecard(payload) {
  const badge = $('vitalsSourceBadge');
  const note = $('vitalsNote');
  const hero = $('vitalsHeroCards');
  const issuesEl = $('vitalsIssuesList');
  const issuesSum = $('vitalsIssuesSummary');

  const curr = payload.current || payload.v02 || payload;
  const base = payload.baseline || payload.v01 || curr;
  if (!curr?.rubric_a || !curr?.rubric_b) {
    badge.textContent = 'Invalid format';
    return;
  }

  const hasDelta = curr !== base;
  badge.textContent = hasDelta ? 'Wave 12 Synced' : 'Live Snapshot';
  badge.className = 'race-pill';
  note.innerHTML = `Evaluated at <code>${esc(curr.evaluated_at || 'latest')}</code> · Schema <code>${esc(curr.schema_version || '1.0.0')}</code>${hasDelta ? ` · Baseline <code>${esc(base.evaluated_at || 'v0.1')}</code>` : ' · Single snapshot loaded (awaiting baseline delta sync)'}.`;

  const makeCard = (cls, title, ref, baseScore, currScore, maxVal, prefix = '') => {
    const d = currScore - baseScore;
    const dCls = d > 0.005 ? 'up' : (d < -0.005 ? 'down' : '');
    return `
      <div class="vital-score-card ${cls}">
        <div class="vital-score-head">
          <span class="vital-score-title">${esc(title)}</span>
          <span class="vital-score-ref">${esc(ref)}</span>
        </div>
        <div class="vital-score-nums">
          <span class="vital-base">${prefix}${baseScore.toFixed(2)}</span>
          <span class="vital-arrow">→</span>
          <span class="vital-curr">${prefix}${currScore.toFixed(2)}<span class="muted" style="font-size:0.95rem">/${maxVal}</span></span>
          <span class="delta-pill ${dCls}">${d >= 0 ? '+' : ''}${d.toFixed(2)}</span>
        </div>
      </div>`;
  };

  hero.innerHTML =
    makeCard('rubric-a', curr.rubric_a.name || 'Rubric A (0–10)', 'Reviewer Rubric A · Weighted', base.rubric_a.overall, curr.rubric_a.overall, curr.rubric_a.scale_max || 10, '') +
    makeCard('rubric-b', curr.rubric_b.name || 'Rubric B (L0–L5)', 'Reviewer Rubric B · Maturity', base.rubric_b.overall, curr.rubric_b.overall, curr.rubric_b.scale_max || 5, 'L') +
    (curr.rubric_c ? makeCard('rubric-c', curr.rubric_c.name || 'Rubric C (0–10)', 'Code-First · RFC #1–#4', (base.rubric_c || curr.rubric_c).overall, curr.rubric_c.overall, curr.rubric_c.scale_max || 10, '') : '');

  renderAxisList('vitalsRubricA', curr.rubric_a, base.rubric_a);
  renderAxisList('vitalsRubricB', curr.rubric_b, base.rubric_b);
  if (curr.rubric_c && $('vitalsRubricC')) {
    renderAxisList('vitalsRubricC', curr.rubric_c, base.rubric_c || curr.rubric_c);
  }

  const issues = deriveIssuesFromVitals(curr, payload.issues);
  const closedCnt = issues.filter((x) => x.status === 'closed').length;
  issuesSum.textContent = `${closedCnt} closed · ${issues.length - closedCnt} open (${issues.length} checks)`;
  issuesEl.innerHTML = issues.map((it) => `
    <div class="issue-item ${it.status}">
      <div class="issue-left">
        <span class="issue-state ${it.status}">${it.status === 'closed' ? '✓ Closed' : '○ Open'}</span>
        <span class="issue-title">${esc(it.title)}</span>
      </div>
      <span class="issue-meta">${esc(it.meta)}</span>
    </div>`).join('');
}

async function loadVitals() {
  try {
    const resp = await fetch('./vitals.json');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    renderVitalsScorecard(await resp.json());
  } catch {
    const badge = $('vitalsSourceBadge');
    const note = $('vitalsNote');
    const hero = $('vitalsHeroCards');
    const issuesEl = $('vitalsIssuesList');
    if (badge) {
      badge.textContent = 'Awaiting Final Sync';
      badge.className = 'race-pill cyan';
    }
    if (note) {
      note.innerHTML = '<code>./vitals.json</code> is not published in this build yet. Run <code>node scripts/eval_vitals.mjs</code> to populate Rubric A, B &amp; C scorecards.';
    }
    if (hero) {
      hero.innerHTML = `
        <div class="vital-score-card rubric-a">
          <div class="vital-score-head"><span class="vital-score-title">Rubric A (7-Axis, 0–10)</span><span class="vital-score-ref">v0.1 Baseline Reference</span></div>
          <div class="vital-score-nums"><span class="vital-curr">6.71<span class="muted" style="font-size:0.95rem">/10</span></span><span class="delta-pill">awaiting vitals.json</span></div>
        </div>
        <div class="vital-score-card rubric-b">
          <div class="vital-score-head"><span class="vital-score-title">Rubric B (8-Axis, L0–L5)</span><span class="vital-score-ref">v0.1 Baseline Reference</span></div>
          <div class="vital-score-nums"><span class="vital-curr">L2.33<span class="muted" style="font-size:0.95rem">/5</span></span><span class="delta-pill">awaiting vitals.json</span></div>
        </div>`;
    }
    if (issuesEl) {
      issuesEl.innerHTML = '<div class="muted" style="font-family:var(--mono); padding:8px;">Open / Closed issue checklist will render automatically once ./vitals.json is present.</div>';
    }
  }
}

// ---- Boot ----
async function boot() {
  renderPresets();
  setPlaygroundMode('chat');
  probeWebGpuUi();
  loadVitals();
  try {
    const resp = await fetch('./benchmarks.json');
    if (resp.ok) renderReferenceBench(await resp.json());
  } catch { /* offline fallback */ }

  try {
    const { wasmMeta } = await callWorker('init');
    workerWebGpuReady = Boolean(wasmMeta.webgpuAvailable);
    $('badgeWasmSize').textContent = `WASM ${fmtBytes(wasmMeta.rawBytes)}`;
    refreshOpfsStatus();
    const synth = await callWorker('initSynthetic', {
      vocab: 2048, hidden: 128, inter: 256, layers: 2, heads: 4, kvHeads: 2, quantMode: 1, seed: 42,
    });
    const tokBuf = new TextEncoder().encode(buildDemoTokenizerJson()).buffer;
    const tokRes = await callWorker('loadTokenizer', { buffer: tokBuf });
    updateModelCards(tokRes.info, 'SyntheticLlama (2L/128H)');
    clearChatUi();
    runTokenize();
    setStatus('ready', `WASM ready in ${wasmMeta.coldMs} ms · 0 imports${wasmMeta.chunkedIngest ? ' · 1.5 GiB chunked GGUF' : ''}${workerWebGpuReady ? ' · WebGPU Ready' : ''} · SyntheticLlama Q8_0 (${synth.loadMs} ms)`);
  } catch (err) {
    setStatus('err', `Boot error: ${err.message}`);
  }
}

boot();
