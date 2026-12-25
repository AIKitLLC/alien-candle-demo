// web/app.js -- High-taste UI controller, Left-to-Right Speed Ball Race engine,
// and curated Hugging Face sample model loader for alien-candle WASM Demo.
const $ = (id) => document.getElementById(id);

const worker = new Worker('./worker.js', { type: 'module' });
let reqSeq = 1;
const pending = new Map();
let refBench = null;
let loadedModel = null;
let activeModelName = 'SyntheticLlama (2L/128H)';

const BALL_THEMES = {
  green:  { color: '#34d399', deep: '#059669', glow: 'rgba(52, 211, 153, 0.55)' },
  cyan:   { color: '#38bdf8', deep: '#0284c7', glow: 'rgba(56, 189, 248, 0.55)' },
  purple: { color: '#a78bfa', deep: '#7c3aed', glow: 'rgba(167, 139, 250, 0.52)' },
  amber:  { color: '#fbbf24', deep: '#d97706', glow: 'rgba(251, 191, 36, 0.50)' },
  rose:   { color: '#fb7185', deep: '#e11d48', glow: 'rgba(251, 113, 133, 0.45)' },
  slate:  { color: '#94a3b8', deep: '#475569', glow: 'rgba(148, 163, 184, 0.38)' },
};

// Curated CORS-verified GGUF sample models & HF tokenizers.
const MODEL_PRESETS = [
  {
    id: 'stories260k',
    name: 'TinyLlama stories260K.gguf',
    desc: 'Real pretrained English story model (5L / H=64 / 512V). Instant browser test!',
    url: 'https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories260K.gguf',
    size: '1.19 MB',
    speedBadge: '~900–1,200 tok/s',
    badgeClass: 'green',
    recommendedQuant: 0,
    prompt: 'Once upon a time, there was a little',
    canLoadInWasm: true,
    filename: 'stories260K.gguf',
  },
  {
    id: 'stories15m-q4',
    name: 'TinyLlama stories15M-q4_0.gguf',
    desc: 'Coherent 15M story model (6L / H=288 / 32kV). Best real-model WASM demo!',
    url: 'https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf',
    size: '19.1 MB',
    speedBadge: '~193 tok/s (Q8_0)',
    badgeClass: 'cyan',
    recommendedQuant: 1,
    prompt: 'Once upon a time, there was a big bear',
    canLoadInWasm: true,
    filename: 'stories15M-q4_0.gguf',
  },
  {
    id: 'stories15m-q8',
    name: 'TinyLlama stories15M-q8_0.gguf',
    desc: 'Higher-precision 15M GGUF weights (6L / H=288 / 32kV).',
    url: 'https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q8_0.gguf',
    size: '26.7 MB',
    speedBadge: '~155 tok/s (Q8_0)',
    badgeClass: 'cyan',
    recommendedQuant: 1,
    prompt: 'Once upon a time, a little girl named Lily',
    canLoadInWasm: true,
    filename: 'stories15M-q8_0.gguf',
  },
  {
    id: 'mini-local',
    name: 'Bundled mini_llama_q8.gguf',
    desc: 'Same-origin offline GGUF v3 sample (2L / H=64 / 64V) — zero external fetch.',
    url: './samples/mini_llama_q8.gguf',
    size: '96.4 KB',
    speedBadge: 'Offline · Instant',
    badgeClass: 'green',
    recommendedQuant: 1,
    prompt: 'Once upon a time Alien WASM',
    canLoadInWasm: true,
    filename: 'mini_llama_q8.gguf',
  },
  {
    id: 'smollm2-135m',
    name: 'SmolLM2-135M-Instruct Q4_K_M.gguf',
    desc: 'Full 135M model (30L / H=576 / 49kV). Download for native CLI or high-RAM test.',
    url: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf',
    size: '105.5 MB',
    speedBadge: 'Download Only',
    badgeClass: 'amber',
    recommendedQuant: 1,
    prompt: 'The capital of France is',
    canLoadInWasm: false,
    filename: 'SmolLM2-135M-Instruct-Q4_K_M.gguf',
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

// ---- Race Scenarios (100% grounded in docs/BENCHMARK_REPORT.md & web/benchmarks.json) ----
function buildHeroScenarios(bench) {
  const t4 = bench.native.cuda_t4_ladder;
  const cpu = bench.native.cpu_comparison;
  const wSynth = bench.wasm.synthetic_llama;
  const m135 = t4[0];
  const m3b = t4[3];
  return [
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
      label: 'T4 · Llama-3.2-3B',
      baselineValue: m3b.eager,
      caption: 'Llama-3.2-3B (2 shards, 128k vocab) · 1-bit FWHT-64 hits 100.0% Gate G1 top-1 (KL=0.0000).',
      lanes: [
        { name: 'AC Q4_0 + FWHT-1024', tag: 'AC', tagClass: 'ac', theme: 'green', value: m3b.q4_fwht, sub: '1.91 GB · 100% Gate G1 · 138.1 GB/s' },
        { name: 'AC Q4_0', tag: 'AC', tagClass: 'ac', theme: 'green', value: m3b.q4, sub: '1.91 GB · 0s compile warmup' },
        { name: 'AC FP16', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: m3b.fp16, sub: `6.13 GB · ${m3b.fp16_bw_gbs} GB/s GDDR6` },
        { name: 'PyTorch torch.compile', tag: 'PT', tagClass: 'pt', theme: 'amber', value: m3b.compile, sub: `StaticCache · +${m3b.compile_warmup_s}s compile warmup` },
        { name: 'PyTorch Eager', tag: 'PT', tagClass: 'pt', theme: 'rose', value: m3b.eager, sub: 'KV-loop baseline' },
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
      caption: 'Zero-import WebAssembly (808 KB raw / 290 KB gz) measured in V8 WASM v128 SIMD.',
      lanes: [
        { name: 'AC WASM Q8_0 (4×)', tag: 'AC', tagClass: 'ac', theme: 'green', value: wSynth[1].tok_s, sub: `cos=${wSynth[1].cos_vs_f32} vs F32` },
        { name: 'AC WASM Q4_LUT (8×)', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: wSynth[2].tok_s, sub: `cos=${wSynth[2].cos_vs_f32} vs F32` },
        { name: 'AC WASM Ternary (16×)', tag: 'AC', tagClass: 'ac', theme: 'purple', value: wSynth[4].tok_s, sub: '139 KB weights' },
        { name: 'AC WASM Q4+FWHT', tag: 'AC', tagClass: 'ac', theme: 'cyan', value: wSynth[3].tok_s, sub: 'Hadamard rotated LUT' },
        { name: 'AC WASM F32 (1×)', tag: 'AC', tagClass: 'base', theme: 'slate', value: wSynth[0].tok_s, sub: '2.23 MB exact baseline' },
      ],
    },
  ];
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
  if (!info || !info.loaded) {
    $('statModel').textContent = 'Unloaded';
    $('statWeights').textContent = '—';
    $('statKv').textContent = '0';
    return;
  }
  const qNames = ['F32', 'Q8_0', 'Q4_LUT', 'Q4_LUT+FWHT64', 'Ternary-1.58b'];
  $('statModel').textContent = `${info.layers}L · H=${info.hidden}`;
  $('statModelSub').textContent = `${activeModelName} · V=${info.vocab.toLocaleString()} · ${qNames[info.quant_mode] || info.quant_mode}`;
  $('statWeights').textContent = fmtBytes(info.weight_bytes);
  $('statWeightsSub').textContent = `total ${fmtBytes(info.total_bytes)}`;
  $('statKv').textContent = `${info.kv_seq_len} / ${info.max_seq}`;
  $('statTok').textContent = info.has_tokenizer ? 'HF BPE' : (info.has_gguf_vocab ? 'GGUF SentencePiece' : 'ID Fallback');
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
        ${p.canLoadInWasm ? `<button class="preset-btn load" data-load-preset="${esc(p.id)}">▶ Load in WASM</button>` : ''}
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

async function loadModelPreset(presetId) {
  const p = MODEL_PRESETS.find((x) => x.id === presetId);
  if (!p) return;
  $('selQuant').value = String(p.recommendedQuant);
  $('inPrompt').value = p.prompt;
  $('inModelUrl').value = new URL(p.url, window.location.href).href;
  await loadGgufFromUrl(p.url, p.name, p.recommendedQuant);
}

async function loadGgufFromUrl(url, label, quantMode) {
  try {
    setStatus('', `Streaming ${label} into WASM…`);
    showLoadProgress(5, `Starting download: ${label}…`);
    const res = await callWorker('loadGgufUrl', { url, label, quantMode }, (ev) => {
      showLoadProgress(ev.pct, ev.label);
    });
    updateModelCards(res.info, label);
    $('tokStatus').textContent = res.hasGgufSp
      ? `Embedded GGUF SentencePiece vocab active (${res.info.vocab.toLocaleString()} tokens)`
      : `Loaded model ${label} (vocab=${res.info.vocab.toLocaleString()})`;
    showLoadProgress(100, `Loaded ${label} (${fmtBytes(res.bytes)}) · dl ${res.dlMs} ms · parse ${res.loadMs} ms`, 4000);
    setStatus('ready', `Loaded ${label} in ${res.loadMs} ms (dl ${res.dlMs} ms) — click Generate (Stream)!`);
    $('genOut').textContent = `Ready! ${label} loaded (${fmtBytes(res.info.weight_bytes)} weights in WASM).\nClick "Generate (Stream)" to run inference on "${$('inPrompt').value}".`;
  } catch (err) {
    showLoadProgress(0, `Error: ${err.message}`);
    setStatus('err', `URL load error: ${err.message}`);
  }
}

async function loadTokenizerPreset(tokId) {
  const t = TOKENIZER_PRESETS.find((x) => x.id === tokId);
  if (!t) return;
  try {
    setStatus('', `Downloading ${t.name}…`);
    showLoadProgress(8, `Downloading ${t.name}…`);
    const res = await callWorker('loadTokenizerUrl', { url: t.url, label: t.name }, (ev) => {
      showLoadProgress(ev.pct, ev.label);
    });
    updateModelCards(res.info);
    $('tokStatus').textContent = `Loaded ${t.name}: vocab=${res.vocab.toLocaleString()} (dl ${res.dlMs} ms · trie ${res.loadMs} ms)`;
    showLoadProgress(100, `Tokenizer ready: ${t.name} (${res.vocab.toLocaleString()} vocab)`, 3500);
    setStatus('ready', `Loaded ${t.name} (${res.vocab.toLocaleString()} tokens) in ${res.loadMs} ms`);
    runTokenize();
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
    setStatus('', 'Running pure-Alien WASM inference…');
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
      $('genIds').textContent = `[${ev.tokenizerSource}] ids (${idsOut.length}): [${idsOut.join(', ')}]`;
      $('statSpeed').textContent = `${ev.decodeTokS || '—'} tok/s`;
      $('statSpeedSub').textContent = `prefill ${ev.prefillMs} ms`;
    });
    updateModelCards(res.info);
    $('statSpeed').textContent = `${res.decodeTokS} tok/s`;
    $('statSpeedSub').textContent = `e2e ${res.tokS} tok/s · prefill ${res.prefillMs} ms`;
    $('genIds').textContent = `[${res.tokenizerSource}] prompt=[${res.promptIds.join(', ')}] → gen (${res.genIds.length})=[${res.genIds.join(', ')}]`;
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
    setStatus('', 'Running lossless Suffix N-gram SpecDecode…');
    const res = await callWorker('specDecode', {
      promptText: $('inPrompt').value,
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
    setStatus('', `Parsing ${file.name} (${fmtBytes(file.size)}) locally in WASM…`);
    const buf = await file.arrayBuffer();
    const qm = parseInt($('selQuant').value, 10);
    const res = await callWorker('loadGguf', { buffer: buf, quantMode: qm });
    updateModelCards(res.info, file.name);
    setStatus('ready', `Loaded GGUF ${file.name} in ${res.loadMs} ms (0 bytes uploaded)`);
  } catch (err) {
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
}

// Reference Cross-Platform Benchmarks from benchmarks.json
function renderReferenceBench(data) {
  refBench = data;
  const w = data.wasm;
  const n = data.native;
  $('badgeWasmSize').textContent = `WASM ${fmtBytes(w.environment.raw_bytes)} (${fmtBytes(w.environment.gzip_bytes)} gz)`;

  // Mount Hero Speed Ball Race immediately
  heroRace = new SpeedRaceWidget($('heroRaceMount'), {
    title: 'Speed Race — alien-candle vs Other Frameworks',
    subtitle: 'Balls race left → right at exact measured speed ratios (all numbers from docs/BENCHMARK_REPORT.md & benchmarks.json).',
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
    <div class="stat"><div class="label">WASM Binary</div><div class="value">${(w.environment.gzip_bytes / 1024).toFixed(1)} KB</div><div class="sub">gzip (${(w.environment.raw_bytes / 1024).toFixed(1)} KB raw)</div></div>
    <div class="stat"><div class="label">Cold Init</div><div class="value">${w.environment.cold_init_ms} ms</div><div class="sub">0 host imports</div></div>
    <div class="stat"><div class="label">Formal &amp; Graph</div><div class="value">${n.verification.lean_theorems} / ${n.verification.lean_sorry}</div><div class="sub">Lean4 sorry · 0 SCC · 0 cyc≥10</div></div>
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
      { label: `${m.model} Eager`, value: m.eager, color: '#64748b', display: `${m.eager} tok/s` },
      { label: `${m.model} compile`, value: m.compile, color: '#fbbf24', display: `${m.compile} tok/s (+${m.compile_warmup_s}s)` },
      { label: `${m.model} Q4_0+FWHT`, value: m.q4_fwht, color: '#34d399', display: `${m.q4_fwht} tok/s (${(m.q4_fwht / m.compile).toFixed(2)}×)` },
    ]),
    Math.max(...n.cuda_t4_ladder.map((m) => m.q4_fwht)),
    'tok/s'
  );

  $('refCuda').innerHTML = n.cuda_t4_ladder.map((m) => `
    <tr>
      <td>${esc(m.model)}</td>
      <td class="num">${m.eager}</td>
      <td class="num">${m.compile} <span class="muted">(${m.compile_warmup_s}s)</span></td>
      <td class="num accent">${m.fp16} <span class="muted">(${m.fp16_load_s}s)</span></td>
      <td class="num win">${m.q4_fwht}</td>
      <td class="num win">${(m.q4_fwht / m.eager).toFixed(1)}×</td>
      <td class="num win">${(m.q4_fwht / m.compile).toFixed(2)}×</td>
      <td class="num">${m.fwht_top1_pct}%</td>
    </tr>`).join('');

  if (w.tokenizer) {
    $('refWasmTok').textContent = `Real ${w.tokenizer.model} tokenizer.json (${w.tokenizer.vocab.toLocaleString()} vocab) in V8 WASM: load ${w.tokenizer.load_ms} ms · encode ${w.tokenizer.encode_mb_s} MB/s · decode ${w.tokenizer.decode_mtok_s} Mtok/s · roundtrip=${w.tokenizer.roundtrip_ok ? 'EXACT' : 'DIFF'}`;
  }
}

// ---- Boot ----
async function boot() {
  renderPresets();
  try {
    const resp = await fetch('./benchmarks.json');
    if (resp.ok) renderReferenceBench(await resp.json());
  } catch { /* offline fallback */ }

  try {
    const { wasmMeta } = await callWorker('init');
    $('badgeWasmSize').textContent = `WASM ${(wasmMeta.rawBytes / 1024).toFixed(1)} KB`;
    const synth = await callWorker('initSynthetic', {
      vocab: 2048, hidden: 128, inter: 256, layers: 2, heads: 4, kvHeads: 2, quantMode: 1, seed: 42,
    });
    const tokBuf = new TextEncoder().encode(buildDemoTokenizerJson()).buffer;
    const tokRes = await callWorker('loadTokenizer', { buffer: tokBuf });
    updateModelCards(tokRes.info, 'SyntheticLlama (2L/128H)');
    runTokenize();
    setStatus('ready', `WASM ready in ${wasmMeta.coldMs} ms · 0 imports · SyntheticLlama Q8_0 (${synth.loadMs} ms) + Demo BPE loaded`);
  } catch (err) {
    setStatus('err', `Boot error: ${err.message}`);
  }
}

boot();
