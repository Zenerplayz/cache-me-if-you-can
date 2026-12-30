(() => {
  "use strict";

  const TERMINAL = new Set(["FINISHED", "CANCELLED", "REJECTED", "FAILED"]);
  const GIB = 1024 ** 3;
  const MIB = 2 ** 20;

  const PERSONAS = {
    U1: { name: "Quick Chatter", color: "#93958f" },   // pewter
    U2: { name: "Novelist", color: "#c46854" },        // terracotta
    U3: { name: "Prompt Bomber", color: "#c8a258" },   // ochre
    U4: { name: "RAG Reader", color: "#70928d" },      // verdigris
    U5: { name: "Roleplayer", color: "#b88754" },      // burnt ochre
    U10: { name: "Memory Hog", color: "#b85642" },     // deep terracotta
  };
  const FALLBACK_COLORS = [
    "#7a9e7e", "#c8a258", "#93958f", "#c46854", "#70928d",
    "#b88754", "#9b898c", "#a09e95", "#8f9e7a", "#b57e68",
  ];

  const STATE_META = {
    QUEUED: { label: "QUEUED", icon: "⏳", cls: "queued" },
    PREFILL: { label: "PREFILL", icon: "⚙", cls: "prefill" },
    DECODE: { label: "DECODE", icon: "▶", cls: "decode" },
    PREEMPTED_SWAPPED: { label: "SWAPPED", icon: "⏸", cls: "swapped" },
    PREEMPTED_RECOMPUTE: { label: "RECOMPUTE", icon: "⏸", cls: "recompute" },
    FINISHED: { label: "FINISHED", icon: "✓", cls: "finished" },
    CANCELLED: { label: "CANCELLED", icon: "✕", cls: "cancelled" },
    REJECTED: { label: "REJECTED", icon: "⛔", cls: "rejected" },
    FAILED: { label: "FAILED", icon: "✕", cls: "failed" },
  };

  const EVENT_TYPES = [
    "ARRIVE", "ADMIT", "PREFILL", "PREFILL_CHUNK", "FIRST_TOKEN", "DECODE",
    "PREEMPT", "SWAP_OUT", "SWAP_IN", "RECOMPUTE", "RESUME", "CANCEL",
    "REJECT", "KV_ALLOC", "KV_FREE", "PREFIX_HIT", "PREFIX_EVICT", "FINISH",
    "OOM", "CUDA_PROBE", "RECOVERY",
  ];

  const BADGE_KIND = {
    ARRIVE: "arrive",
    ADMIT: "admit",
    PREFILL: "prefill",
    PREFILL_CHUNK: "prefill",
    FIRST_TOKEN: "token",
    DECODE: "token",
    FINISH: "finish",
    PREEMPT: "preempt",
    SWAP_OUT: "preempt",
    SWAP_IN: "preempt",
    RECOMPUTE: "preempt",
    RESUME: "preempt",
    KV_ALLOC: "kv",
    KV_FREE: "kv",
    PREFIX_HIT: "kv",
    PREFIX_EVICT: "kv",
    CANCEL: "cancel",
    REJECT: "reject",
    OOM: "oom",
    CUDA_PROBE: "probe",
    RECOVERY: "recovery",
  };

  const el = {};
  const charts = [];

  const cache = {
    wfSig: null,
    evSig: null,
    chartSig: null,
    filterSig: null,
    kvSig: null,
    stageSig: null,
    tlLanes: 0,
  };

  // Raw data (sorted views over the ingested events and ticks).
  const D = {
    events: [],
    ticks: [],
    merged: [],
    outputTimes: [],
    arrivalTimes: [],
    admitTimes: [],
    maxT: 0,
    crashed: false,
  };

  // Folded state at the current clock.
  const S = {
    requests: new Map(),
    order: [],
    cursor: 0,
    clock: -Infinity,
    epoch: 0,
    vram: null,
    kv: null,
    kvMap: [],
    kvTotal: 0,
    preemptions: 0,
    oom: null,
    recovery: null,
  };

  const store = {
    mode: "boot",
    modeText: "…",
    summary: null,
    duration: 1,
    clock: 0,
    playing: false,
    speed: 1,
    pinned: null,
    filters: { type: "all", user: "all" },
    follow: true,
    cards: new Map(),
    live: null,
    usersView: "stage",
    stageZoom: 1,
  };
  const ZOOM_STEPS = [0.35, 0.5, 0.65, 0.8, 1.0, 1.25];

  // ---------- small helpers ----------

  const $ = (id) => document.getElementById(id);

  const ESC_MAP = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ESC_MAP[ch]);
  }

  function setText(node, text) {
    if (node && node.textContent !== text) node.textContent = text;
  }

  function fmtNum(value, digits) {
    return Number.isFinite(value) ? value.toFixed(digits) : "—";
  }

  function clampPct(value) {
    return Math.max(0, Math.min(100, value));
  }

  function truncate(text, max) {
    return text.length > max ? text.slice(0, max - 1) + "…" : text;
  }

  function persona(userId, userName) {
    if (userId && PERSONAS[userId]) return PERSONAS[userId];
    const key = String(userId || "?");
    let hash = 0;
    for (let i = 0; i < key.length; i++) hash = (hash * 31 + key.charCodeAt(i)) >>> 0;
    return { name: userName || key, color: FALLBACK_COLORS[hash % FALLBACK_COLORS.length] };
  }

  const byTSeq = (a, b) => (a.t - b.t) || ((Number(a.seq) || 0) - (Number(b.seq) || 0));

  function upperBound(arr, t) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid].t <= t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function upperBoundNums(arr, value) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] <= value) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  // ---------- data preparation ----------

  function rebuildDerived() {
    D.events.sort(byTSeq);
    D.ticks.sort(byTSeq);

    const merged = new Array(D.events.length + D.ticks.length);
    let k = 0;
    for (const e of D.events) merged[k++] = { kind: 0, t: e.t, seq: Number(e.seq) || 0, rec: e };
    for (const tk of D.ticks) merged[k++] = { kind: 1, t: tk.t, seq: Number(tk.seq) || 0, rec: tk };
    merged.sort((a, b) => (a.t - b.t) || (a.kind - b.kind) || (a.seq - b.seq));
    D.merged = merged;

    const arrivals = [];
    const admits = [];
    const outputs = [];
    let maxT = 0;
    let crashed = false;
    for (const e of D.events) {
      if (e.t > maxT) maxT = e.t;
      if (e.type === "ARRIVE") arrivals.push(e.t);
      else if (e.type === "ADMIT") admits.push(e.t);
      else if (e.type === "FIRST_TOKEN" || e.type === "DECODE") outputs.push(e.t);
      else if (e.type === "OOM") crashed = true;
    }
    D.crashed = crashed;
    for (const tk of D.ticks) if (tk.t > maxT) maxT = tk.t;
    arrivals.sort((a, b) => a - b);
    admits.sort((a, b) => a - b);
    outputs.sort((a, b) => a - b);
    D.arrivalTimes = arrivals;
    D.admitTimes = admits;
    D.outputTimes = outputs;
    D.maxT = maxT;

    for (const tk of D.ticks) {
      const t = tk.t;
      tk._batch = Array.isArray(tk.ran) ? tk.ran.length : 0;
      tk._queue = upperBoundNums(arrivals, t) - upperBoundNums(admits, t);
      const win = Math.min(1, t);
      if (win > 0.02) {
        const hi = upperBoundNums(outputs, t);
        const lo = upperBoundNums(outputs, t - win);
        tk._tps = (hi - lo) / win;
      } else {
        tk._tps = 0;
      }
    }
  }

  function ingest(events, ticks, reset) {
    const evs = (events || []).map((e) => ({ ...e, t: Number(e.t) || 0 }));
    const tks = (ticks || []).map((tk) => ({ ...tk, t: Number(tk.t) || 0 }));
    if (reset) {
      D.events = evs;
      D.ticks = tks;
    } else {
      D.events.push(...evs);
      D.ticks.push(...tks);
    }
    rebuildDerived();
    resetFold();
  }

  // ---------- reducer: events + ticks at clock -> request state ----------

  function resetFold() {
    S.requests = new Map();
    S.order = [];
    S.cursor = 0;
    S.clock = -Infinity;
    S.epoch += 1;
    S.vram = null;
    S.kv = null;
    S.kvMap = [];
    S.kvTotal = 0;
    S.preemptions = 0;
    S.oom = null;
    S.recovery = null;
  }

  function foldTo(clock) {
    if (clock < S.clock - 1e-12) resetFold();
    const items = D.merged;
    let i = S.cursor;
    while (i < items.length && items[i].t <= clock) {
      const item = items[i];
      if (item.kind === 0) applyEvent(item.rec);
      else applyTick(item.rec);
      i += 1;
    }
    S.cursor = i;
    S.clock = clock;
  }

  function newRequest(ev) {
    const d = ev.data || {};
    return {
      requestId: ev.request_id,
      userId: ev.user_id || "?",
      userName: typeof d.name === "string" ? d.name : null,
      arrivalT: ev.t,
      arrivalS: Number.isFinite(d.arrival_s) ? d.arrival_s : ev.t,
      promptPreview: typeof d.prompt_preview === "string" ? d.prompt_preview : "",
      promptChars: Number.isFinite(d.prompt_chars)
        ? d.prompt_chars
        : (typeof d.prompt_preview === "string" ? d.prompt_preview.length : 0),
      maxTokens: Number.isFinite(d.max_tokens) ? d.max_tokens : null,
      admitT: null,
      prefillT: null,
      promptTokens: null,
      chunk: null,
      chunksTotal: null,
      chunkTokens: null,
      chunkEnds: [],
      firstTokenT: null,
      lastTokenT: null,
      outputTokens: 0,
      tokenTimes: [],
      text: "",
      finishT: null,
      finishReason: null,
      finishText: null,
      ttft: null,
      tpot: null,
      latency: null,
      peakAllocMb: null,
      peakReservedMb: null,
      state: "QUEUED",
      stateSince: ev.t,
      blocks: null,
      preemptBlocks: null,
      preemptReason: null,
      freedBlocks: null,
      rejectReason: null,
      prefixHits: 0,
      queuePos: null,
      oomPhase: null,
      oomReason: null,
      oomAllocMb: null,
      oomReservedMb: null,
      oomLimitMb: null,
    };
  }

  function setReqState(req, state, t) {
    if (TERMINAL.has(req.state) && !TERMINAL.has(state)) return;
    if (req.state !== state) {
      req.state = state;
      req.stateSince = t;
    }
  }

  function getReq(ev) {
    if (!ev.request_id) return null;
    let req = S.requests.get(ev.request_id);
    if (!req) {
      req = newRequest({ request_id: ev.request_id, user_id: ev.user_id, t: ev.t, data: {} });
      S.requests.set(req.requestId, req);
      S.order.push(req.requestId);
    }
    return req;
  }

  function applyEvent(ev) {
    const t = ev.t;
    const d = ev.data || {};
    switch (ev.type) {
      case "ARRIVE": {
        if (!S.requests.has(ev.request_id)) {
          const req = newRequest(ev);
          S.requests.set(req.requestId, req);
          S.order.push(req.requestId);
        }
        return;
      }
      case "ADMIT": {
        const req = getReq(ev);
        if (!req) return;
        if (req.admitT == null) req.admitT = t;
        if (Number.isFinite(d.max_tokens)) req.maxTokens = d.max_tokens;
        setReqState(req, "PREFILL", t);
        return;
      }
      case "PREFILL": {
        const req = getReq(ev);
        if (!req) return;
        req.prefillT = t;
        if (Number.isFinite(d.prompt_tokens)) req.promptTokens = d.prompt_tokens;
        setReqState(req, "PREFILL", t);
        return;
      }
      case "PREFILL_CHUNK": {
        const req = getReq(ev);
        if (!req) return;
        if (Number.isFinite(d.chunk)) req.chunk = d.chunk;
        if (Number.isFinite(d.chunks_total)) req.chunksTotal = d.chunks_total;
        if (Number.isFinite(d.chunk_tokens)) req.chunkTokens = d.chunk_tokens;
        if (Number.isFinite(d.blocks)) req.blocks = d.blocks;
        req.chunkEnds.push(t);
        setReqState(req, "PREFILL", t);
        return;
      }
      case "FIRST_TOKEN":
      case "DECODE": {
        const req = getReq(ev);
        if (!req) return;
        const prev = req.outputTokens;
        const index = Number.isFinite(d.index) ? d.index : prev + 1;
        const next = Math.max(prev + 1, index);
        if (prev === 0 && req.firstTokenT == null) req.firstTokenT = t;
        req.outputTokens = next;
        req.lastTokenT = t;
        if (req.tokenTimes.length < next) req.tokenTimes.push(t);
        if (typeof d.piece === "string") req.text += d.piece;
        setReqState(req, "DECODE", t);
        return;
      }
      case "PREEMPT": {
        const req = getReq(ev);
        if (!req) return;
        const mode = d.mode === "swapped" || d.mode === "swap"
          ? "PREEMPTED_SWAPPED"
          : "PREEMPTED_RECOMPUTE";
        if (Number.isFinite(d.blocks)) req.preemptBlocks = d.blocks;
        if (typeof d.reason === "string") req.preemptReason = d.reason;
        setReqState(req, mode, t);
        return;
      }
      case "SWAP_OUT": {
        const req = getReq(ev);
        if (!req) return;
        if (Number.isFinite(d.blocks)) req.preemptBlocks = d.blocks;
        setReqState(req, "PREEMPTED_SWAPPED", t);
        return;
      }
      case "SWAP_IN": {
        const req = getReq(ev);
        if (!req) return;
        if (Number.isFinite(d.blocks)) req.blocks = d.blocks;
        setReqState(req, "DECODE", t);
        return;
      }
      case "RECOMPUTE": {
        const req = getReq(ev);
        if (!req) return;
        req.blocks = 0;
        setReqState(req, "PREFILL", t);
        return;
      }
      case "RESUME": {
        const req = getReq(ev);
        if (!req) return;
        setReqState(req, "DECODE", t);
        return;
      }
      case "CANCEL": {
        const req = getReq(ev);
        if (!req) return;
        if (!TERMINAL.has(req.state)) {
          req.finishT = t;
          req.state = "CANCELLED";
          req.stateSince = t;
        }
        if (Number.isFinite(d.freed_blocks)) req.freedBlocks = d.freed_blocks;
        req.blocks = 0;
        return;
      }
      case "REJECT": {
        const req = getReq(ev);
        if (!req) return;
        if (!TERMINAL.has(req.state)) {
          req.finishT = t;
          req.state = "REJECTED";
          req.stateSince = t;
        }
        if (typeof d.reason === "string") req.rejectReason = d.reason;
        return;
      }
      case "FINISH": {
        const req = getReq(ev);
        if (!req) return;
        if (!TERMINAL.has(req.state)) {
          req.finishT = t;
          req.state = "FINISHED";
          req.stateSince = t;
        }
        if (typeof d.finish_reason === "string") req.finishReason = d.finish_reason;
        if (Number.isFinite(d.prompt_tokens)) req.promptTokens = d.prompt_tokens;
        if (Number.isFinite(d.output_tokens)) req.outputTokens = Math.max(req.outputTokens, d.output_tokens);
        if (Number.isFinite(d.ttft_s)) req.ttft = d.ttft_s;
        if (d.tpot_s === null) req.tpot = null;
        else if (Number.isFinite(d.tpot_s)) req.tpot = d.tpot_s;
        if (Number.isFinite(d.latency_s)) req.latency = d.latency_s;
        if (Number.isFinite(d.peak_allocated_mb)) req.peakAllocMb = d.peak_allocated_mb;
        if (Number.isFinite(d.peak_reserved_mb)) req.peakReservedMb = d.peak_reserved_mb;
        if (typeof d.text === "string") req.finishText = d.text;
        return;
      }
      case "OOM": {
        const req = getReq(ev);
        if (req) {
          if (!TERMINAL.has(req.state)) {
            req.finishT = t;
            req.state = "FAILED";
            req.stateSince = t;
          }
          req.oomPhase = typeof d.phase === "string" ? d.phase : "forward";
          req.oomReason = typeof d.error === "string" ? d.error : "CUDA out of memory";
          if (Number.isFinite(d.allocated_mb)) req.oomAllocMb = d.allocated_mb;
          if (Number.isFinite(d.reserved_mb)) req.oomReservedMb = d.reserved_mb;
          if (Number.isFinite(d.limit_mb)) req.oomLimitMb = d.limit_mb;
        }
        S.oom = { t, ...d };
        if (Number.isFinite(d.allocated_mb) && Number.isFinite(d.reserved_mb) && Number.isFinite(d.total_mb)) {
          S.vram = {
            allocated: d.allocated_mb * MIB,
            reserved: d.reserved_mb * MIB,
            total: d.total_mb * MIB,
            free: Number.isFinite(d.free_mb) ? d.free_mb * MIB : 0,
            oom: true,
          };
          if (Number.isFinite(d.limit_mb)) S.vram.limit = d.limit_mb * MIB;
        }
        return;
      }
      case "CUDA_PROBE":
        return;
      case "RECOVERY":
        S.recovery = d;
        return;
      case "KV_ALLOC": {
        const req = ev.request_id ? getReq(ev) : null;
        if (Number.isFinite(d.total) && d.total > S.kvTotal) {
          while (S.kvMap.length < d.total) S.kvMap.push(null);
          S.kvTotal = d.total;
        }
        if (Array.isArray(d.block_ids)) {
          for (const bid of d.block_ids) {
            if (bid >= 0 && bid < S.kvMap.length) {
              S.kvMap[bid] = { requestId: ev.request_id || "", userId: ev.user_id || "?" };
            }
          }
        }
        if (req && Number.isFinite(d.blocks)) req.blocks = (req.blocks || 0) + d.blocks;
        if (Number.isFinite(d.used) && Number.isFinite(d.total)) {
          S.kv = {
            used: d.used,
            total: d.total,
            shared: Number.isFinite(d.shared) ? d.shared : 0,
            cached: Number.isFinite(d.cached) ? d.cached : 0,
          };
        }
        return;
      }
      case "KV_FREE": {
        const req = ev.request_id ? getReq(ev) : null;
        if (Array.isArray(d.freed_ids)) {
          for (const bid of d.freed_ids) {
            if (bid >= 0 && bid < S.kvMap.length) S.kvMap[bid] = null;
          }
        }
        if (req) req.blocks = Number.isFinite(d.remaining) ? d.remaining : 0;
        if (Number.isFinite(d.used) && Number.isFinite(d.total)) {
          S.kv = {
            used: d.used,
            total: d.total,
            shared: Number.isFinite(d.shared) ? d.shared : 0,
            cached: Number.isFinite(d.cached) ? d.cached : 0,
          };
        }
        return;
      }
      case "PREFIX_HIT": {
        const req = ev.request_id ? getReq(ev) : null;
        if (req) req.prefixHits += 1;
        return;
      }
      case "PREFIX_EVICT": {
        if (Array.isArray(d.freed_ids)) {
          for (const bid of d.freed_ids) {
            if (bid >= 0 && bid < S.kvMap.length) S.kvMap[bid] = null;
          }
        }
        return;
      }
      default:
        return;
    }
  }

  function applyTick(tk) {
    if (tk.vram && Number.isFinite(tk.vram.total)) S.vram = tk.vram;
    if (tk.kv && Number.isFinite(tk.kv.total)) S.kv = tk.kv;
    if (Number.isFinite(tk.preemptions)) S.preemptions = tk.preemptions;
  }

  function reqTpot(req) {
    if (req.tpot != null) return req.tpot;
    if (req.outputTokens > 1 && req.firstTokenT != null && req.lastTokenT != null) {
      return (req.lastTokenT - req.firstTokenT) / (req.outputTokens - 1);
    }
    return null;
  }

  // ---------- event summaries ----------

  function shortPiece(piece) {
    if (typeof piece !== "string") return "(no text)";
    const s = JSON.stringify(piece);
    return s.length > 30 ? s.slice(0, 27) + '…"' : s;
  }

  function summarizeEvent(ev) {
    const d = ev.data || {};
    switch (ev.type) {
      case "ARRIVE":
        return `arrival ${fmtNum(d.arrival_s, 2)} s · ${d.prompt_chars ?? "?"} chars · max ${d.max_tokens ?? "?"} tok`;
      case "ADMIT":
        return `server starts request · max ${d.max_tokens ?? "?"} tok`;
      case "PREFILL":
        return `prefill ${d.prompt_tokens ?? "?"} prompt tokens`;
      case "PREFILL_CHUNK":
        return `chunk ${d.chunk ?? "?"}/${d.chunks_total ?? "?"} · ${d.chunk_tokens ?? "?"} tok · ${d.blocks ?? "?"} blocks`;
      case "FIRST_TOKEN":
        return `first token #${d.index ?? 1}: ${shortPiece(d.piece)}`;
      case "DECODE":
        return `token #${d.index ?? "?"}: ${shortPiece(d.piece)}`;
      case "PREEMPT":
        return `preempted (${d.mode ?? "?"}) · ${d.blocks ?? "?"} blocks · ${d.reason ?? "no reason"}`;
      case "SWAP_OUT":
        return `swap out ${d.blocks ?? "?"} blocks to CPU`;
      case "SWAP_IN":
        return `swap in ${d.blocks ?? "?"} blocks from CPU`;
      case "RECOMPUTE":
        return "recompute KV from prompt";
      case "RESUME":
        return "resumed from preemption";
      case "CANCEL":
        return `cancelled · freed ${d.freed_blocks ?? "?"} blocks`;
      case "REJECT":
        return `rejected · ${d.reason ?? "admission"}${Number.isFinite(d.queue_depth) ? ` · queue ${d.queue_depth}` : ""}`;
      case "KV_ALLOC":
        return `alloc ${d.blocks ?? "?"} blocks · used ${d.used ?? "?"}/${d.total ?? "?"}`;
      case "KV_FREE":
        return `free ${d.blocks ?? "?"} blocks · used ${d.used ?? "?"}/${d.total ?? "?"}`;
      case "PREFIX_HIT":
        return `prefix hit · ${d.matched_blocks ?? "?"} blocks · refcount ${d.refcount ?? "?"}`;
      case "PREFIX_EVICT":
        return `prefix evict · ${d.evicted ?? "?"} blocks`;
      case "FINISH":
        return `finish (${d.finish_reason ?? "?"}) · ${d.output_tokens ?? "?"} tok · TTFT ${fmtNum(d.ttft_s, 3)} s · TPOT ${fmtNum(d.tpot_s, 4)} s · lat ${fmtNum(d.latency_s, 2)} s`;
      case "OOM":
        return `OOM in ${d.phase ?? "forward"} · ${d.prompt_tokens ?? "?"} tok prompt (+${fmtNum(d.prompt_kv_mb, 1)} MiB KV) · ` +
          `held ${d.held_requests ?? "?"} KV = ${fmtNum(d.held_kv_mb, 0)} MiB · alloc ${fmtNum(d.allocated_mb, 1)} / ${fmtNum(d.limit_mb, 1)} MiB · ${d.error ?? ""}`;
      case "CUDA_PROBE":
        return `${d.name ?? "probe"} · ${d.ok ? "ok" : "failed"} · ${d.detail ?? ""}`;
      case "RECOVERY":
        return d.message ?? "recovery completed";
      default: {
        const s = JSON.stringify(d);
        if (!s || s === "{}") return "(no data)";
        return s.length > 120 ? s.slice(0, 117) + "…" : s;
      }
    }
  }

  function badgeKind(type) {
    return BADGE_KIND[type] || "";
  }

  // ---------- header / HUD ----------

  function applyMeta(meta) {
    const parts = [];
    if (meta.act != null) parts.push(`Act ${meta.act}`);
    if (meta.name) parts.push(meta.name);
    if (meta.model_id) parts.push(meta.model_id);
    if (meta.dtype) parts.push(meta.dtype);
    if (meta.device) parts.push(String(meta.device).toUpperCase());
    if (meta.seed != null) parts.push(`seed ${meta.seed}`);
    if (meta.policy) parts.push(`${meta.policy} batching`);
    if (meta.mode === "full") parts.push("full prefill");
    else if (meta.chunk_size != null) parts.push(`chunk ${meta.chunk_size} tok`);
    if (meta.kv_mode === "paged") parts.push(`paged KV (B=${meta.block_size}, ${meta.total_blocks} blk)`);
    else if (meta.kv_mode === "contiguous") parts.push("contiguous padded KV");
    if (meta.preempt_mode) parts.push(`preempt=${meta.preempt_mode} (${meta.total_blocks} blk)`);
    if (meta.prefix_mode) parts.push(`prefix=${meta.prefix_mode} (${meta.total_blocks} blk)`);
    if (meta.admission_mode) parts.push(`admission=${meta.admission_mode} (${meta.total_blocks} blk)`);
    if (meta.unified) parts.push(`unified (B=${meta.block_size}, ${meta.total_blocks} blk, chunk=${meta.chunk_size})`);
    if (meta.vram_fraction != null) parts.push(`VRAM cap ${(meta.vram_fraction * 100).toFixed(0)}%`);
    setText(el.actSub, parts.length ? parts.join(" · ") : "unknown run");
  }

  function updateModeBadge() {
    const badge = el.modeBadge;
    if (store.mode === "live") {
      if (store.live && store.live.closed) {
        if (D.crashed) {
          badge.textContent = "CRASHED";
          badge.className = "mode-badge crashed";
        } else {
          badge.textContent = "COMPLETE";
          badge.className = "mode-badge complete";
        }
      } else {
        badge.textContent = "LIVE";
        badge.className = "mode-badge live";
      }
    } else if (D.crashed) {
      badge.textContent = `${store.modeText || "REPLAY"} · CRASHED`;
      badge.className = "mode-badge crashed";
    } else {
      badge.textContent = store.modeText || "REPLAY";
      badge.className = "mode-badge replay";
    }
  }

  function updatePlayButton() {
    setText(el.btnPlay, store.playing ? "⏸ Pause" : "▶ Play");
  }

  function configureControls(mode) {
    const live = mode === "live";
    el.btnPlay.disabled = live;
    el.btnStep.disabled = live;
    el.speedSel.disabled = live;
    el.scrub.disabled = live;
    el.controls.title = live ? "Live run: the clock is driven by the server" : "";
    if (!live) el.speedSel.value = String(store.speed);
  }

  function renderHeader(clock) {
    const liveOpen = store.mode === "live" && store.live && !store.live.closed;
    if (liveOpen) setText(el.clock, `t ${clock.toFixed(2)} s`);
    else setText(el.clock, `t ${clock.toFixed(2)} / ${store.duration.toFixed(2)} s`);
    if (store.mode === "replay") {
      if (Math.abs((parseFloat(el.scrub.value) || 0) - clock) > 0.004) {
        el.scrub.value = String(Math.min(clock, store.duration));
      }
    }
  }

  function renderHud(clock, visTk, counts) {
    const dead = S.oom != null;
    setText(el.hudActive, String(counts.active));
    setText(el.hudQueued, String(counts.queued));
    setText(el.hudActiveNote, dead ? "in flight at crash" : "prefill + decode");
    setText(el.hudQueuedNote, dead ? "waiting at crash" : "waiting to start");
    setText(el.hudPreempted, String(counts.preempted));
    setText(el.hudDone, `${counts.finished}/${counts.arrived}`);
    const exits = [];
    if (counts.cancelled) exits.push(`${counts.cancelled} cancelled`);
    if (counts.rejected) exits.push(`${counts.rejected} rejected`);
    if (counts.failed) exits.push(`${counts.failed} failed (OOM)`);
    setText(el.hudDoneNote, exits.length ? exits.join(" · ") : "arrived requests");

    if (S.kv && Number.isFinite(S.kv.total) && S.kv.total > 0) {
      const pct = (S.kv.used / S.kv.total) * 100;
      setText(el.hudKv, `${S.kv.used}/${S.kv.total}`);
      setText(el.hudKvNote, `${pct.toFixed(0)}% blocks in use`);
      el.hudKvBar.style.width = `${clampPct(pct)}%`;
    } else {
      setText(el.hudKv, "n/a");
      setText(el.hudKvNote, "no block pool before Act 4");
      el.hudKvBar.style.width = "0%";
    }

    if (S.vram && Number.isFinite(S.vram.total) && S.vram.total > 0) {
      const a = S.vram.allocated;
      const r = S.vram.reserved;
      const tot = S.vram.total;
      const hasLimit = Number.isFinite(S.vram.limit) && S.vram.limit > 0;
      const budget = hasLimit ? S.vram.limit : tot;
      setText(el.hudVram, `${(a / GIB).toFixed(2)} / ${(r / GIB).toFixed(2)} GiB`);
      let note;
      if (S.vram.oom) {
        note = `OOM here · budget ${(budget / GIB).toFixed(2)} GiB · ${((r / budget) * 100).toFixed(0)}% reserved`;
      } else if (hasLimit) {
        note = `alloc / reserved · budget ${(budget / GIB).toFixed(2)} GiB · ${((r / budget) * 100).toFixed(0)}% reserved`;
      } else {
        note = `alloc / reserved · of ${(tot / GIB).toFixed(2)} GiB · ${((r / tot) * 100).toFixed(0)}% reserved`;
      }
      setText(el.hudVramNote, note);
      if (el.hudVram.classList.contains("oom") !== !!S.vram.oom) {
        el.hudVram.classList.toggle("oom", !!S.vram.oom);
      }
      const wAlloc = `${clampPct((a / budget) * 100)}%`;
      const wRes = `${clampPct((r / budget) * 100)}%`;
      if (el.hudVramAlloc.style.width !== wAlloc) el.hudVramAlloc.style.width = wAlloc;
      if (el.hudVramReserved.style.width !== wRes) el.hudVramReserved.style.width = wRes;
    } else {
      const anyTicks = visTk > 0;
      setText(el.hudVram, anyTicks ? "n/a" : "waiting");
      setText(el.hudVramNote, anyTicks ? "no CUDA telemetry in ticks" : "allocated / reserved");
      el.hudVramAlloc.style.width = "0%";
      el.hudVramReserved.style.width = "0%";
    }

    const outCount = upperBoundNums(D.outputTimes, clock);
    const tps = clock > 0.05 ? outCount / clock : 0;
    setText(el.hudTps, tps.toFixed(1));
  }

  // ---------- user cards ----------

  function ensureCard(req) {
    let card = store.cards.get(req.requestId);
    if (card) return card;
    const per = persona(req.userId, req.userName);
    const node = document.createElement("article");
    node.className = "user-card state-queued";
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.dataset.user = req.userId;
    node.dataset.req = req.requestId;
    node.style.setProperty("--id-color", per.color);
    node.innerHTML = `
      <div class="card-top">
        <span class="ident-dot"></span>
        <span class="card-name"></span>
        <span class="card-req"></span>
        <span class="state-badge queued"><span class="state-icon"></span><span class="badge-text"></span></span>
      </div>
      <div class="card-line"><span class="card-label"></span><span class="card-queue"></span></div>
      <div class="bar"><div class="bar-fill"></div></div>
      <div class="card-metrics"></div>
      <div class="card-text"></div>
      <div class="card-foot">
        <span class="foot-left"><span class="decode-dots"><i></i><i></i><i></i></span><span class="foot-note"></span></span>
        <span class="kv-text"></span>
      </div>`;
    node.querySelector(".card-name").textContent = per.name;
    node.querySelector(".card-req").textContent = req.requestId;
    el.usersGrid.appendChild(node);
    card = {
      el: node,
      badge: node.querySelector(".state-badge"),
      icon: node.querySelector(".state-icon"),
      badgeText: node.querySelector(".badge-text"),
      label: node.querySelector(".card-label"),
      queue: node.querySelector(".card-queue"),
      bar: node.querySelector(".bar-fill"),
      metrics: node.querySelector(".card-metrics"),
      text: node.querySelector(".card-text"),
      footNote: node.querySelector(".foot-note"),
      kvText: node.querySelector(".kv-text"),
      cache: {},
    };
    node.addEventListener("click", () => togglePin(req.userId));
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        e.stopPropagation();
        togglePin(req.userId);
      }
    });
    store.cards.set(req.requestId, card);
    return card;
  }

  function cardView(req, clock) {
    const out = req.outputTokens;
    const max = req.maxTokens;
    const ttft = req.firstTokenT != null && req.admitT != null ? req.firstTokenT - req.admitT : null;
    const tpot = reqTpot(req);
    let label = "";
    let right = "";
    let metricsHtml = "";
    let text = "";
    let promptStyle = false;
    let indet = false;
    let progress = 0;
    let footNote = "";
    let kvText = "KV n/a";
    const kvSuffix = req.blocks != null ? `KV ${req.blocks} blk` : "KV n/a";
    const progressFor = () => (max ? Math.min(100, (out / max) * 100) : 0);

    switch (req.state) {
      case "QUEUED": {
        label = `waiting ${Math.max(0, clock - req.arrivalT).toFixed(2)} s`;
        right = req.queuePos ? `queue #${req.queuePos}` : "";
        metricsHtml = `<span>prompt <b>${req.promptChars}</b> chars</span><span>max <b>${max ?? "?"}</b> tok</span>`;
        text = req.promptPreview || "(no prompt preview)";
        promptStyle = true;
        footNote = `arrived t=${req.arrivalT.toFixed(2)} s`;
        break;
      }
      case "PREFILL": {
        label = "prefill";
        if (req.chunksTotal) {
          const chunk = req.chunk ?? 0;
          right = `chunk ${chunk}/${req.chunksTotal}`;
          progress = (chunk / req.chunksTotal) * 100;
          metricsHtml = `<span>chunk <b>${req.chunkTokens ?? "…"}</b> tok</span><span>prompt <b>${req.promptTokens ?? "…"}</b> tok</span>`;
        } else {
          right = req.promptTokens != null ? `${req.promptTokens} tok` : "tokenizing";
          indet = true;
          metricsHtml = `<span>prompt <b>${req.promptTokens ?? "…"}</b> tok</span><span>max <b>${max ?? "?"}</b> tok</span>`;
        }
        text = req.promptPreview || "(no prompt preview)";
        promptStyle = true;
        footNote = req.admitT != null ? `queue wait ${Math.max(0, req.admitT - req.arrivalT).toFixed(3)} s` : "";
        break;
      }
      case "DECODE": {
        label = `${out}/${max ?? "?"} tok`;
        right = ttft != null ? `TTFT ${ttft.toFixed(3)} s` : "";
        progress = progressFor();
        metricsHtml = `<span>TPOT <b>${tpot != null ? tpot.toFixed(4) : "…"}</b> s</span>` +
          (tpot ? `<span><b>${(1 / tpot).toFixed(1)}</b> tok/s</span>` : "");
        text = req.text || "…";
        footNote = `out ${out}/${max ?? "?"} tok`;
        kvText = kvSuffix;
        break;
      }
      case "PREEMPTED_SWAPPED": {
        label = "KV on CPU";
        right = req.preemptBlocks != null ? `${req.preemptBlocks} blocks` : "swapped out";
        progress = progressFor();
        metricsHtml = `<span>reason <b>${esc(req.preemptReason || "memory pressure")}</b></span><span>out <b>${out}</b> tok</span>`;
        text = req.text || req.promptPreview || "…";
        promptStyle = !req.text;
        footNote = `paused ${Math.max(0, clock - req.stateSince).toFixed(2)} s`;
        kvText = req.preemptBlocks != null ? `KV on CPU: ${req.preemptBlocks} blk` : "KV on CPU";
        break;
      }
      case "PREEMPTED_RECOMPUTE": {
        label = "KV discarded";
        right = "will recompute";
        progress = progressFor();
        metricsHtml = `<span>reason <b>${esc(req.preemptReason || "memory pressure")}</b></span><span>out <b>${out}</b> tok</span>`;
        text = req.text || req.promptPreview || "…";
        promptStyle = !req.text;
        footNote = `paused ${Math.max(0, clock - req.stateSince).toFixed(2)} s`;
        kvText = "KV discarded";
        break;
      }
      case "FINISHED": {
        label = `${req.finishReason || "finished"} · ${out} tok`;
        progress = max ? Math.min(100, (out / max) * 100) : 100;
        metricsHtml = `<span>TTFT <b>${fmtNum(req.ttft, 3)}</b> s</span>` +
          `<span>TPOT <b>${fmtNum(req.tpot, 4)}</b> s</span>` +
          `<span>lat <b>${fmtNum(req.latency, 2)}</b> s</span>`;
        text = req.finishText ?? req.text ?? "";
        if (!text) text = "(no text)";
        footNote = req.peakAllocMb != null
          ? `peak ${req.peakAllocMb.toFixed(1)} MiB`
          : `finished t=${req.finishT != null ? req.finishT.toFixed(2) : "?"} s`;
        kvText = kvSuffix;
        break;
      }
      case "CANCELLED": {
        label = `cancelled at ${req.finishT != null ? req.finishT.toFixed(2) : "—"} s`;
        progress = progressFor();
        metricsHtml = `<span>out <b>${out}</b> tok</span>` +
          (req.freedBlocks != null ? `<span>freed <b>${req.freedBlocks}</b> blk</span>` : "");
        text = req.text || req.promptPreview || "(cancelled before output)";
        promptStyle = !req.text;
        footNote = "client disconnected";
        kvText = req.freedBlocks != null ? `freed ${req.freedBlocks} blk` : "KV n/a";
        break;
      }
      case "REJECTED": {
        label = `rejected at ${req.finishT != null ? req.finishT.toFixed(2) : "—"} s`;
        metricsHtml = `<span>reason <b>${esc(req.rejectReason || "admission")}</b></span>`;
        text = req.promptPreview || "(no prompt preview)";
        promptStyle = true;
        footNote = "never admitted";
        kvText = "no KV allocated";
        break;
      }
      case "FAILED": {
        label = `failed at ${req.finishT != null ? req.finishT.toFixed(2) : "—"} s`;
        progress = progressFor();
        metricsHtml = `<span>phase <b>${esc(req.oomPhase || "forward")}</b></span>` +
          (req.oomLimitMb != null
            ? `<span>alloc <b>${fmtNum(req.oomAllocMb, 0)} / ${fmtNum(req.oomLimitMb, 0)}</b> MiB</span>`
            : "");
        text = req.text || req.promptPreview || "(failed before output)";
        promptStyle = !req.text;
        footNote = `OOM during ${req.oomPhase || "forward"}`;
        kvText = req.oomPhase === "decode" ? "KV cache lost" : "KV never allocated";
        break;
      }
      default:
        break;
    }
    return { label, right, metricsHtml, text, promptStyle, indet, progress, footNote, kvText };
  }

  function updateCard(card, req, clock) {
    const st = STATE_META[req.state] || STATE_META.QUEUED;
    const pinned = store.pinned === req.userId;
    const cls = `user-card state-${st.cls}${pinned ? " pinned" : ""}`;
    if (card.el.className !== cls) card.el.className = cls;
    const bcls = `state-badge ${st.cls}`;
    if (card.badge.className !== bcls) card.badge.className = bcls;
    setText(card.icon, st.icon);
    setText(card.badgeText, st.label);

    const v = cardView(req, clock);
    setText(card.label, v.label);
    setText(card.queue, v.right);
    if (v.indet) {
      if (card.bar.className !== "bar-fill indeterminate") card.bar.className = "bar-fill indeterminate";
    } else {
      if (card.bar.className !== "bar-fill") card.bar.className = "bar-fill";
      const bw = `${clampPct(v.progress).toFixed(1)}%`;
      if (card.bar.style.width !== bw) card.bar.style.width = bw;
    }
    if (card.cache.metrics !== v.metricsHtml) {
      card.metrics.innerHTML = v.metricsHtml;
      card.cache.metrics = v.metricsHtml;
    }
    const tcls = `card-text${v.promptStyle ? " prompt-preview" : ""}`;
    if (card.text.className !== tcls) card.text.className = tcls;
    if (card.cache.text !== v.text) {
      card.text.textContent = v.text;
      card.cache.text = v.text;
      if (!v.promptStyle) card.text.scrollTop = card.text.scrollHeight;
    }
    setText(card.footNote, v.footNote);
    setText(card.kvText, v.kvText);
  }

  const CHAR_STATE_FILE = {
    QUEUED: "queued",
    PREFILL: "prefill",
    DECODE: "decode",
    PREEMPTED_SWAPPED: "swapped",
    PREEMPTED_RECOMPUTE: "swapped",
    FINISHED: "finished",
    CANCELLED: "cancelled",
    REJECTED: "rejected",
    FAILED: "failed",
  };

  function charSrc(state) {
    const name = CHAR_STATE_FILE[state] || "queued";
    if (window.__CHAR_SPRITES__ && window.__CHAR_SPRITES__[name]) {
      return window.__CHAR_SPRITES__[name];
    }
    return `/characters/${name}.png`;
  }

  function renderUsers(clock) {
    const stageMode = store.usersView !== "grid";
    if (el.usersStageWrap) el.usersStageWrap.hidden = !stageMode;
    if (el.usersGrid) el.usersGrid.hidden = stageMode;

    if (!stageMode) {
      const liveIds = new Set();
      for (const id of S.order) {
        const req = S.requests.get(id);
        if (!req) continue;
        liveIds.add(id);
        const card = ensureCard(req);
        if (card.el.hidden) card.el.hidden = false;
        updateCard(card, req, clock);
      }
      for (const [id, card] of store.cards) {
        if (!liveIds.has(id) && !card.el.hidden) card.el.hidden = true;
      }
      if (el.usersEmpty) el.usersEmpty.hidden = S.order.length > 0;
      return;
    }

    // Active Stage: all live requests + FAILED (always visible, zero scroll!)
    // Dock: FINISHED, CANCELLED, REJECTED as compact 20px-avatar pills.
    const active = [];
    const exited = [];
    for (const id of S.order) {
      const req = S.requests.get(id);
      if (!req) continue;
      if (req.state === "FINISHED" || req.state === "CANCELLED" || req.state === "REJECTED") {
        exited.push(req);
      } else {
        active.push(req);
      }
    }

    if (!active.length && !exited.length) {
      el.usersStage.innerHTML = `<div class="empty">Waiting for requests…</div>`;
      el.usersDockHead.hidden = true;
      el.usersDock.hidden = true;
      return;
    }

    const activeHtml = active.map((req) => {
      const per = persona(req.userId, req.userName);
      const st = STATE_META[req.state] || STATE_META.QUEUED;
      const pinned = store.pinned === req.userId ? " pinned" : "";
      const v = cardView(req, clock);
      const barCls = v.indet ? "bar-fill indeterminate" : "bar-fill";
      const bw = v.indet ? 100 : clampPct(v.progress);
      const tpot = reqTpot(req);
      const lat = req.admitT != null ? Math.max(0, (req.finishT ?? clock) - req.admitT) : null;
      const maxStr = req.maxTokens != null ? `${req.outputTokens}/${req.maxTokens} tok` : `${req.outputTokens} tok`;
      const metricsLine =
        `<span>TTFT <b>${req.ttft != null ? req.ttft.toFixed(3) : (req.firstTokenT != null && req.admitT != null ? (req.firstTokenT - req.admitT).toFixed(3) : "—")}</b> s</span>` +
        `<span>TPOT <b>${tpot != null ? tpot.toFixed(4) : "—"}</b> s</span>` +
        `<span>lat <b>${lat != null ? lat.toFixed(2) : "—"}</b> s</span>`;
      const txtCls = v.promptStyle ? "stage-text prompt-preview" : "stage-text";
      const kvStr = req.blocks != null ? `KV ${req.blocks} blk` : "KV n/a";
      return `<article class="stage-card state-${st.cls}${pinned}" data-user="${esc(req.userId)}" style="--id-color:${per.color}">` +
        `<div class="stage-top">` +
          `<img class="stage-sprite" src="${charSrc(req.state)}" alt="${esc(st.label)}">` +
          `<div class="stage-info">` +
            `<div class="stage-meta"><span class="stage-name">${esc(per.name)}</span>` +
            `<span class="state-badge ${st.cls}">${esc(st.label)}</span></div>` +
            `<div class="stage-line">${esc(maxStr)}${v.right ? ` · ${esc(v.right)}` : ""}</div>` +
            `<div class="stage-metrics">${metricsLine}</div>` +
          `</div>` +
        `</div>` +
        `<div class="bar"><div class="${barCls}" style="width:${bw.toFixed(1)}%"></div></div>` +
        `<div class="${txtCls}">${esc(v.text)}</div>` +
        `<div class="stage-foot"><span>${esc(req.requestId)}</span><span>${esc(kvStr)}</span></div>` +
        `</article>`;
    }).join("");
    const dockHtml = exited.map((req) => {
      const per = persona(req.userId, req.userName);
      const st = STATE_META[req.state] || STATE_META.FINISHED;
      const pinned = store.pinned === req.userId ? " pinned" : "";
      const detail = req.state === "REJECTED"
        ? (req.rejectReason || "rejected")
        : `${req.outputTokens} tok`;
      return `<button class="dock-pill state-${st.cls}${pinned}" type="button" data-user="${esc(req.userId)}" style="--id-color:${per.color}" title="${esc(req.requestId)} · ${esc(st.label)} · ${esc(detail)}">` +
        `<img src="${charSrc(req.state)}" alt="">` +
        `<b>${esc(req.userId)}</b> ${esc(detail)}</button>`;
    }).join("");
    const nextSig = activeHtml + "||" + dockHtml;
    if (cache.stageSig === nextSig) return;
    cache.stageSig = nextSig;

    el.usersStage.innerHTML = activeHtml || `<div class="empty">All requests finished — click any pill below to inspect.</div>`;
    el.usersDockHead.hidden = exited.length === 0;
    el.usersDock.hidden = exited.length === 0;
    setText(el.usersDockHead, `Completed / Exited (${exited.length})`);
    if (exited.length) el.usersDock.innerHTML = dockHtml;
  }

  // ---------- inspector ----------

  function pinRank(r) {
    if (r.state === "FAILED") return 0;
    if (r.state === "PREFILL" || r.state === "DECODE") return 1;
    if (r.state === "PREEMPTED_SWAPPED" || r.state === "PREEMPTED_RECOMPUTE") return 2;
    if (r.state === "QUEUED") return 3;
    return 4;
  }

  function pickPinnedRequest() {
    const userId = store.pinned;
    if (!userId) return null;
    let best = null;
    let bestRank = Infinity;
    for (const id of S.order) {
      const r = S.requests.get(id);
      if (!r || r.userId !== userId) continue;
      const rank = pinRank(r);
      if (!best || rank < bestRank || (rank === bestRank && r.arrivalT >= best.arrivalT)) {
        best = r;
        bestRank = rank;
      }
    }
    return best;
  }

  function renderGaps(req, clock) {
    const failed = req.state === "FAILED";
    const key = req.firstTokenT == null
      ? `w:${req.requestId}:${req.admitT}:${failed ? "failed" : Math.floor(clock * 10)}`
      : `${req.requestId}:${req.outputTokens}:${req.firstTokenT}:${req.admitT}`;
    if (el.inspGaps._key === key) return;
    el.inspGaps._key = key;

    const times = req.tokenTimes;
    const gaps = [];
    for (let i = 1; i < times.length; i++) gaps.push(times[i] - times[i - 1]);
    const shown = gaps.slice(-96);

    let left;
    let right;
    if (req.firstTokenT == null) {
      if (failed) {
        left = "no tokens";
        right = `failed during ${req.oomPhase || "forward"}`;
      } else {
        left = "no tokens yet";
        right = req.admitT != null
          ? `prefilling ${Math.max(0, clock - req.admitT).toFixed(2)} s`
          : `waiting in queue ${Math.max(0, clock - req.arrivalT).toFixed(2)} s`;
      }
    } else {
      const ttftS = req.admitT != null ? req.firstTokenT - req.admitT : null;
      left = `TTFT ${ttftS != null ? ttftS.toFixed(3) : "—"} s · ${gaps.length} gap${gaps.length === 1 ? "" : "s"}`;
      if (gaps.length) {
        const mean = gaps.reduce((a, b) => a + b, 0) / gaps.length;
        const max = Math.max(...gaps);
        right = `mean ${(mean * 1000).toFixed(1)} · max ${(max * 1000).toFixed(1)} ms`;
      } else {
        right = "single token";
      }
    }

    let svg = "";
    if (shown.length) {
      const W = 200;
      const H = 30;
      const max = Math.max(...shown, 0.001);
      const scaleMax = max * 1.12;
      const mean = shown.reduce((a, b) => a + b, 0) / shown.length;
      const slow = Math.max(mean * 1.5, mean + 0.01);
      const bw = W / shown.length;
      const offset = gaps.length - shown.length;
      const bars = shown.map((g, i) => {
        const h = Math.max(1.2, (g / scaleMax) * (H - 2));
        const x = i * bw;
        const w = Math.max(0.8, bw - Math.min(1.2, bw * 0.25));
        const fill = g > slow ? "#c8a258" : "#7a9e7e";
        return `<rect x="${x.toFixed(2)}" y="${(H - h).toFixed(2)}" width="${w.toFixed(2)}" height="${h.toFixed(2)}" fill="${fill}">` +
          `<title>gap #${offset + i + 1}: ${(g * 1000).toFixed(1)} ms</title></rect>`;
      }).join("");
      svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">${bars}</svg>`;
    }
    el.inspGaps.innerHTML = `<div class="gap-summary"><span>${esc(left)}</span><span>${esc(right)}</span></div>${svg}`;
  }

  function renderInspEvents(req, visEv) {
    const key = `${S.epoch}:${visEv}:${req.requestId}`;
    if (el.inspEvents._key === key) return;
    el.inspEvents._key = key;
    const found = [];
    for (let i = visEv - 1; i >= 0 && found.length < 10; i--) {
      const ev = D.events[i];
      if (ev.request_id === req.requestId) found.push(ev);
    }
    if (!found.length) {
      el.inspEvents.innerHTML = `<div class="empty">No events yet.</div>`;
      return;
    }
    found.reverse();
    el.inspEvents.innerHTML = found.map((ev) => {
      const sum = summarizeEvent(ev);
      return `<div class="insp-ev">` +
        `<span class="t">${ev.t.toFixed(2)}</span>` +
        `<span class="ev-badge ${badgeKind(ev.type)}">${esc(ev.type)}</span>` +
        `<span class="sum" title="${esc(sum)}">${esc(sum)}</span>` +
        `</div>`;
    }).join("");
    el.inspEvents.scrollTop = el.inspEvents.scrollHeight;
  }

  function renderInspector(clock, visEv) {
    const req = pickPinnedRequest();
    const has = !!req;
    el.inspEmpty.hidden = has;
    el.inspBody.hidden = !has;
    if (!has) {
      let msg;
      if (store.pinned) msg = `Waiting for ${store.pinned} to arrive…`;
      else if (S.order.length) msg = "Click a user card or an event row to pin a request.";
      else msg = store.mode === "live" ? "Waiting for the first request to arrive…" : "No request has arrived yet.";
      setText(el.inspEmpty, msg);
      setText(el.inspHint, store.pinned ? `pinned ${store.pinned}` : "no user pinned");
      return;
    }

    const per = persona(req.userId, req.userName);
    const st = STATE_META[req.state] || STATE_META.QUEUED;
    el.inspDot.style.setProperty("--id-color", per.color);
    setText(el.inspName, per.name);
    setText(
      el.inspSub,
      `${req.userId} · ${req.requestId}${req.maxTokens != null ? ` · max ${req.maxTokens} tok` : ""}`,
    );
    const bcls = `state-badge ${st.cls}`;
    if (el.inspState.className !== bcls) el.inspState.className = bcls;
    setText(el.inspStateIcon, st.icon);
    setText(el.inspStateText, st.label);
    setText(el.inspHint, `pinned ${req.userId} · click the card again to unpin`);

    const ttft = req.firstTokenT != null && req.admitT != null ? req.firstTokenT - req.admitT : null;
    const tpot = reqTpot(req);
    const qWait = req.admitT != null ? req.admitT - req.arrivalT : null;
    const latency = req.finishT != null && req.admitT != null ? req.finishT - req.admitT : null;
    const terminalAt = TERMINAL.has(req.state) && req.finishT != null;
    const rows = [
      ["Queue wait", qWait != null ? `${qWait.toFixed(3)} s` : `${Math.max(0, clock - req.arrivalT).toFixed(2)} s so far`],
      ["TTFT", ttft != null ? `${ttft.toFixed(3)} s` : "—"],
      ["TPOT", tpot != null ? `${tpot.toFixed(4)} s` : "—"],
      ["Latency", latency != null
        ? `${latency.toFixed(3)} s`
        : (req.admitT != null ? `${Math.max(0, clock - req.admitT).toFixed(2)} s so far` : "—")],
      ["Prompt tokens", req.promptTokens != null ? `${req.promptTokens}` : `${req.promptChars} chars (untokenized)`],
      ["Output tokens", `${req.outputTokens} / ${req.maxTokens ?? "?"}`],
      ["Finish reason", req.finishReason ?? "—"],
      ["KV blocks", req.blocks != null ? `${req.blocks}` : "n/a (no pool before Act 4)"],
      ["Peak VRAM a / r", req.peakAllocMb != null
        ? `${req.peakAllocMb.toFixed(1)} / ${fmtNum(req.peakReservedMb, 1)} MiB`
        : "—"],
      ["Arrived / state", `${req.arrivalT.toFixed(2)} s · ${st.label} ` +
        (terminalAt ? `at ${req.finishT.toFixed(2)} s` : `for ${Math.max(0, clock - req.stateSince).toFixed(2)} s`)],
    ];
    if (req.state === "FAILED") {
      rows.push(["Failure phase", req.oomPhase || "forward"]);
      rows.push([
        "Allocator at OOM",
        `${fmtNum(req.oomAllocMb, 1)} / ${fmtNum(req.oomReservedMb, 1)} / ${fmtNum(req.oomLimitMb, 1)} MiB (alloc / reserved / limit)`,
      ]);
      rows.push(["CUDA error", req.oomReason || "CUDA out of memory"]);
    }
    const mhtml = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
    if (el.inspMetrics._html !== mhtml) {
      el.inspMetrics.innerHTML = mhtml;
      el.inspMetrics._html = mhtml;
    }

    setText(el.inspPrompt, req.promptPreview || "(no prompt preview captured)");

    const streaming = req.state === "DECODE";
    let outText = (req.finishText ?? req.text) || (req.firstTokenT == null ? "" : "…");
    if (req.state === "FAILED" && !outText) {
      outText = `(no output — request failed with CUDA out of memory during ${req.oomPhase || "forward"})`;
    }
    if (el.inspOutput._text !== outText) {
      el.inspOutput.textContent = outText;
      el.inspOutput._text = outText;
      if (streaming) el.inspOutput.scrollTop = el.inspOutput.scrollHeight;
    }
    const ocls = `insp-text output${streaming ? " streaming" : ""}`;
    if (el.inspOutput.className !== ocls) el.inspOutput.className = ocls;
    setText(
      el.inspOutNote,
      req.firstTokenT == null
        ? `0/${req.maxTokens ?? "?"} tok`
        : `${req.outputTokens}/${req.maxTokens ?? "?"} tok${terminalAt ? ` · ${req.finishReason ?? req.state}` : ""}`,
    );

    renderGaps(req, clock);
    renderInspEvents(req, visEv);
  }

  // ---------- timeline ----------

  function niceAxis(target) {
    const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200];
    const raw = Math.max(target, 0.5) / 5;
    let step = steps[steps.length - 1];
    for (const s of steps) {
      if (s >= raw) {
        step = s;
        break;
      }
    }
    const max = Math.max(step, Math.ceil(Math.max(target, 0.01) / step - 1e-9) * step);
    return { step, max };
  }

  function fmtAxis(value, step) {
    return step < 1 ? value.toFixed(1) : String(Math.round(value));
  }

  function renderTimeline(clock) {
    const lanes = [];
    for (const id of S.order) {
      const r = S.requests.get(id);
      if (r) lanes.push(r);
    }
    if (!lanes.length) {
      el.timeline.innerHTML = `<div class="empty">${esc(
        store.mode === "live" ? "Waiting for the first request to arrive…" : "No requests have arrived yet.",
      )}</div>`;
      return;
    }

    const W = 1000;
    const left = 112;
    const right = 14;
    const top = 18;
    const rowH = 28;
    const bottom = 12;
    const PREFILL_MIN_W = 5;
    const H = top + lanes.length * rowH + bottom;
    const liveOpen = store.mode === "live" && store.live && !store.live.closed;
    const target = liveOpen ? Math.max(clock, D.maxT, 0.5) : Math.max(store.duration, clock, 0.5);
    const axis = niceAxis(target);
    const axisMax = axis.max;
    const step = axis.step;
    const plotW = W - left - right;
    const x = (t) => left + (Math.min(Math.max(t, 0), axisMax) / axisMax) * plotW;
    const plotTop = top - 4;
    const plotBottom = top + lanes.length * rowH + 2;
    const parts = [];

    parts.push(
      `<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">` +
      `<rect width="6" height="6" fill="#121210"></rect>` +
      `<line x1="0" y1="0" x2="0" y2="6" stroke="#52534e" stroke-width="2"></line>` +
      `</pattern></defs>`,
    );

    for (let v = 0; v <= axisMax + 1e-9; v += step) {
      const gx = x(v);
      parts.push(`<line class="tl-grid" x1="${gx.toFixed(1)}" y1="${plotTop}" x2="${gx.toFixed(1)}" y2="${plotBottom}"></line>`);
      const anchor = gx > W - 40 ? "end" : (gx < left + 16 ? "start" : "middle");
      parts.push(`<text class="tl-grid-label" x="${gx.toFixed(1)}" y="${top - 7}" text-anchor="${anchor}">${fmtAxis(v, step)}s</text>`);
    }

    lanes.forEach((r, i) => {
      const y = top + i * rowH;
      const per = persona(r.userId, r.userName);
      const pinned = store.pinned === r.userId;
      parts.push(`<rect class="tl-row-bg${pinned ? " pinned" : ""}" x="0" y="${y + 2}" width="${W}" height="${rowH - 4}" rx="4"></rect>`);
      parts.push(`<text class="tl-label" x="8" y="${(y + 12.5).toFixed(1)}">${esc(truncate(per.name, 15))}</text>`);
      parts.push(`<text class="tl-label-sub" x="8" y="${(y + 22).toFixed(1)}">${esc(r.requestId)}</text>`);

      const qStart = r.arrivalT;
      const qEnd = Math.min(r.admitT ?? r.finishT ?? clock, clock);
      if (qEnd - qStart > 0.002) {
        const x1 = x(qStart);
        const x2 = x(qEnd);
        if (x2 - x1 >= 0.3) {
          parts.push(
            `<rect class="tl-queued" x="${x1.toFixed(1)}" y="${(y + 6).toFixed(1)}" width="${(x2 - x1).toFixed(1)}" height="16" rx="3">` +
            `<title>${esc(per.name)} queued ${qStart.toFixed(2)} → ${qEnd.toFixed(2)} s</title></rect>`,
          );
        }
      }

      if (r.admitT != null) {
        const pEnd = Math.min(r.firstTokenT ?? r.finishT ?? clock, clock);
        let segStart = r.admitT;
        const prefillRect = (a, b) => {
          const x1 = x(a);
          const x2 = x(b);
          const w = Math.max(x2 - x1, PREFILL_MIN_W);
          parts.push(
            `<rect class="tl-prefill" x="${x1.toFixed(1)}" y="${(y + 6).toFixed(1)}" width="${w.toFixed(1)}" height="16" rx="3">` +
            `<title>${esc(per.name)} prefill ${r.promptTokens ?? "?"} tok · ${a.toFixed(2)} → ${b.toFixed(2)} s (${(b - a).toFixed(3)} s)</title></rect>`,
          );
        };
        for (const ce of r.chunkEnds) {
          if (ce > clock || ce > pEnd + 1e-9) continue;
          prefillRect(segStart, ce);
          segStart = Math.max(segStart, ce);
        }
        if (pEnd - segStart > 0.002) prefillRect(segStart, pEnd);
      }

      if (r.firstTokenT != null && r.firstTokenT <= clock) {
        const dBegin = r.firstTokenT;
        const dEnd = Math.min(r.finishT ?? clock, clock);
        if (dEnd - dBegin > 0.002) {
          const x1 = x(dBegin);
          const x2 = x(dEnd);
          if (x2 - x1 >= 0.4) {
            parts.push(
              `<rect class="tl-decode-span" x="${x1.toFixed(1)}" y="${(y + 11).toFixed(1)}" width="${(x2 - x1).toFixed(1)}" height="6" rx="2">` +
              `<title>${esc(per.name)} decode ${r.outputTokens} tok · ${dBegin.toFixed(2)} → ${dEnd.toFixed(2)} s</title></rect>`,
            );
          }
        }
        for (const tt of r.tokenTimes) {
          if (tt > clock) break;
          const tx = x(tt);
          parts.push(
            `<rect class="tl-token" x="${(tx - 0.7).toFixed(1)}" y="${(y + 8.5).toFixed(1)}" width="1.4" height="11">` +
            `<title>token @ ${tt.toFixed(3)} s</title></rect>`,
          );
        }
      }

      if (r.finishT != null && r.finishT <= clock && TERMINAL.has(r.state)) {
        const fx = x(r.finishT);
        let markCls = "";
        if (r.state === "FAILED") markCls = " failed";
        else if (r.state === "CANCELLED" || r.state === "REJECTED") markCls = " cancelled";
        parts.push(
          `<line class="tl-finish${markCls}" x1="${fx.toFixed(1)}" y1="${(y + 5).toFixed(1)}" x2="${fx.toFixed(1)}" y2="${(y + rowH - 5).toFixed(1)}">` +
          `<title>${esc(stLabel(r.state))} at ${r.finishT.toFixed(3)} s</title></line>`,
        );
      }
    });

    const nx = x(clock);
    parts.push(`<line class="tl-now" x1="${nx.toFixed(1)}" y1="${plotTop}" x2="${nx.toFixed(1)}" y2="${plotBottom}"></line>`);
    const anchor = nx > W - 74 ? "end" : "start";
    const lx = anchor === "end" ? nx - 4 : nx + 4;
    parts.push(
      `<text class="tl-now-label" x="${lx.toFixed(1)}" y="${H - 2}" text-anchor="${anchor}">t=${clock.toFixed(2)}s</text>`,
    );

    const wasNearBottom =
      el.timeline.scrollHeight <= el.timeline.clientHeight + 4 ||
      el.timeline.scrollTop + el.timeline.clientHeight >= el.timeline.scrollHeight - 48;
    const laneAdded = lanes.length > cache.tlLanes;
    cache.tlLanes = lanes.length;
    el.timeline.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Request timeline">${parts.join("")}</svg>`;
    if (laneAdded || wasNearBottom) {
      el.timeline.scrollTop = el.timeline.scrollHeight;
    }
  }

  function stLabel(state) {
    const meta = STATE_META[state];
    return meta ? meta.label : state;
  }

  function renderKvPool() {
    if (!el.panelKvpool) return;
    if (!S.kv || !Number.isFinite(S.kv.total) || S.kv.total <= 0) {
      el.panelKvpool.hidden = true;
      return;
    }
    el.panelKvpool.hidden = false;
    const sig = `${S.epoch}:${S.cursor}:${store.pinned || ""}:${S.kv.used}/${S.kv.total}`;
    if (cache.kvSig === sig) return;
    cache.kvSig = sig;

    const total = S.kv.total;
    const used = S.kv.used || 0;
    setText(el.kvpoolHint, `${used}/${total} blocks occupied · ${total - used} free`);

    const owners = new Map();
    const cells = [];
    for (let i = 0; i < total; i++) {
      const owner = S.kvMap[i];
      if (owner) {
        const per = persona(owner.userId);
        owners.set(owner.userId, (owners.get(owner.userId) || 0) + 1);
        const pinned = store.pinned === owner.userId ? " pinned" : "";
        cells.push(
          `<div class="kv-blk used${pinned}" data-user="${esc(owner.userId)}" ` +
          `style="--id-color:${per.color}" title="Block #${i} · ${esc(owner.userId)} (${esc(owner.requestId)})"></div>`,
        );
      } else {
        cells.push(`<div class="kv-blk" title="Block #${i} · free"></div>`);
      }
    }
    el.kvpoolGrid.innerHTML = cells.join("");

    const lg = [];
    for (const [uid, cnt] of owners) {
      const per = persona(uid);
      lg.push(
        `<span class="kvpool-lg-item"><span class="kvpool-lg-swatch" style="background:${per.color}"></span>${esc(uid)} (${cnt})</span>`,
      );
    }
    lg.push(`<span class="kvpool-lg-item"><span class="kvpool-lg-swatch" style="background:#1b1b18"></span>free (${total - used})</span>`);
    el.kvpoolLegend.innerHTML = lg.join("");
  }

  // ---------- waterfall ----------

  function renderWaterfall(visTk) {
    const sig = `${S.epoch}:${visTk}`;
    if (cache.wfSig === sig) return;
    cache.wfSig = sig;
    const start = Math.max(0, visTk - 10);
    let html = "";
    for (let i = start; i < visTk; i++) {
      const tk = D.ticks[i];
      const step = tk.step != null ? tk.step : tk.seq;
      const ms = Number.isFinite(tk.step_ms) ? `${tk.step_ms.toFixed(1)} ms` : "—";
      const ran = Array.isArray(tk.ran) ? tk.ran : [];
      const slots = Number.isFinite(tk.slots) && tk.slots > 0 ? Math.floor(tk.slots) : 0;
      const idle = slots > ran.length ? slots - ran.length : 0;
      const chips = ran.map((entry) => {
        const phase = String(entry.phase || "?");
        const uid = entry.user_id || "?";
        const tokens = entry.tokens ?? "?";
        return `<span class="wf-chip phase-${esc(phase)}" title="${esc(entry.request_id || "")} · ${esc(phase)} ${esc(tokens)} tok">` +
          `${esc(uid)} ${esc(phase)}(${esc(tokens)} tok)</span>`;
      }).join("");
      const slotBadge = slots > 0
        ? `<span class="wf-slots${idle > 0 ? " has-idle" : ""}" title="${ran.length} active of ${slots} batch slots${idle > 0 ? ` (${idle} idle)` : ""}">${ran.length}/${slots}</span>`
        : "";
      const idleChips = idle > 0
        ? `<span class="wf-chip idle" title="${idle} idle slot${idle === 1 ? "" : "s"}">${"idle slot".concat(idle > 1 ? ` ×${idle}` : "")}</span>`
        : "";
      html += `<div class="wf-row">` +
        `<span class="wf-step">#${esc(String(step))}</span>` +
        `<span class="wf-ms">${ms}</span>` +
        `<span class="wf-ran">${slotBadge}${chips || '<span class="wf-chip">idle</span>'}${idleChips}</span>` +
        `</div>`;
    }
    if (!html) html = `<div class="empty">No GPU ticks yet.</div>`;
    el.waterfall.innerHTML = html;
    el.waterfall.scrollTop = el.waterfall.scrollHeight;
  }

  // ---------- telemetry charts ----------

  function initCharts() {
    const defs = [
      { key: "step", label: "Step time" },
      { key: "batch", label: "Batch size" },
      { key: "queue", label: "Queue depth" },
      { key: "vram", label: "VRAM alloc / reserved" },
      { key: "tps", label: "Output tok/s" },
      { key: "kv", label: "KV blocks used" },
    ];
    for (const def of defs) {
      const card = document.createElement("div");
      card.className = "chart-card";
      card.innerHTML = `<div class="chart-head"><span>${esc(def.label)}</span><strong>—</strong></div>` +
        `<svg viewBox="0 0 160 46" preserveAspectRatio="none" aria-hidden="true"></svg>` +
        `<div class="chart-foot"><span>—</span><span>—</span></div>`;
      el.telemetry.appendChild(card);
      charts.push({
        key: def.key,
        card,
        head: card.querySelector("strong"),
        svg: card.querySelector("svg"),
        footL: card.querySelector(".chart-foot span:first-child"),
        footR: card.querySelector(".chart-foot span:last-child"),
      });
    }
  }

  function setChartEmpty(c, msg) {
    c.svg.innerHTML = `<text class="spark-empty" x="4" y="27">${esc(msg)}</text>`;
    setText(c.head, "—");
    setText(c.footL, "—");
    setText(c.footR, "—");
  }

  function drawChart(svg, series, scaleMax) {
    const W = 160;
    const H = 46;
    const padT = 4;
    const padB = 4;
    let n = 0;
    for (const s of series) if (s.vals.length > n) n = s.vals.length;
    if (!n || !(scaleMax > 0)) return;
    const x = (i) => (n === 1 ? W - 3 : 2 + (i / (n - 1)) * (W - 6));
    const y = (v) => (H - padB) - (Math.min(Math.max(v, 0), scaleMax) / scaleMax) * (H - padT - padB);
    let out = "";
    for (const s of series) {
      if (!s.vals.length) continue;
      const pts = s.vals.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`);
      out += `<polyline class="spark-line" points="${pts.join(" ")}" stroke="${s.color}" vector-effect="non-scaling-stroke"></polyline>`;
      const li = s.vals.length - 1;
      out += `<circle class="spark-dot" cx="${x(li).toFixed(1)}" cy="${y(s.vals[li]).toFixed(1)}" r="2.4" fill="${s.color}"></circle>`;
    }
    svg.innerHTML = out;
  }

  function renderCharts(visTk) {
    const sig = `${S.epoch}:${visTk}:${S.oom ? S.oom.t : ""}`;
    if (cache.chartSig === sig) return;
    cache.chartSig = sig;
    const byKey = {};
    for (const c of charts) byKey[c.key] = c;
    const vis = D.ticks.slice(Math.max(0, visTk - 80), visTk);
    const emptyMsg = visTk === 0 ? "no ticks yet" : "no data in window";

    {
      const c = byKey.step;
      const vals = vis.map((tk) => Number(tk.step_ms) || 0);
      if (!vals.length) setChartEmpty(c, emptyMsg);
      else {
        const mx = Math.max(...vals);
        const mn = Math.min(...vals);
        drawChart(c.svg, [{ vals, color: "#c8a258" }], Math.max(mx * 1.08, 0.001));
        setText(c.head, `${vals[vals.length - 1].toFixed(1)} ms`);
        setText(c.footL, `min ${mn.toFixed(1)} ms`);
        setText(c.footR, `max ${mx.toFixed(1)} ms`);
      }
    }
    {
      const c = byKey.batch;
      const vals = vis.map((tk) => tk._batch ?? 0);
      if (!vals.length) setChartEmpty(c, emptyMsg);
      else {
        const mx = Math.max(...vals);
        drawChart(c.svg, [{ vals, color: "#7a9e7e" }], Math.max(mx * 1.1, 1));
        setText(c.head, `${vals[vals.length - 1]}`);
        setText(c.footL, `peak ${mx}`);
        setText(c.footR, "requests / tick");
      }
    }
    {
      const c = byKey.queue;
      const vals = vis.map((tk) => tk._queue ?? 0);
      if (!vals.length) setChartEmpty(c, emptyMsg);
      else {
        const mx = Math.max(...vals);
        drawChart(c.svg, [{ vals, color: "#93958f" }], Math.max(mx * 1.15, 1));
        setText(c.head, `${vals[vals.length - 1]}`);
        setText(c.footL, `peak ${mx}`);
        setText(c.footR, "waiting to start");
      }
    }
    {
      const c = byKey.tps;
      const vals = vis.map((tk) => tk._tps ?? 0);
      if (!vals.length) setChartEmpty(c, emptyMsg);
      else {
        const mx = Math.max(...vals);
        drawChart(c.svg, [{ vals, color: "#b88754" }], Math.max(mx * 1.08, 0.5));
        setText(c.head, `${vals[vals.length - 1].toFixed(1)} tok/s`);
        setText(c.footL, `peak ${mx.toFixed(1)} tok/s`);
        setText(c.footR, "rolling 1 s window");
      }
    }
    {
      const c = byKey.vram;
      const vt = vis.filter((tk) => tk.vram && Number.isFinite(tk.vram.total) && tk.vram.total > 0);
      if (!vt.length) setChartEmpty(c, visTk === 0 ? "no ticks yet" : "no CUDA telemetry");
      else {
        const alloc = vt.map((tk) => tk.vram.allocated / GIB);
        const res = vt.map((tk) => tk.vram.reserved / GIB);
        const total = vt[vt.length - 1].vram.total / GIB;
        const limit = S.vram && Number.isFinite(S.vram.limit) && S.vram.limit > 0
          ? S.vram.limit / GIB
          : null;
        const peakRes = Math.max(...res);
        const oom = S.oom && Number.isFinite(S.oom.reserved_mb) ? S.oom : null;
        const oomRes = oom ? oom.reserved_mb / 1024 : 0;
        let scaleMax = Math.max(peakRes * 1.12, 0.05);
        if (limit) scaleMax = Math.max(scaleMax, limit * 1.06);
        if (oom) scaleMax = Math.max(scaleMax, oomRes * 1.08);
        drawChart(
          c.svg,
          [{ vals: res, color: "#9e7e67" }, { vals: alloc, color: "#c8a258" }],
          scaleMax,
        );
        const W = 160;
        const H = 46;
        const n = vt.length;
        const sx = (i) => (n === 1 ? W - 3 : 2 + (i / (n - 1)) * (W - 6));
        const sy = (v) => (H - 4) - (Math.min(Math.max(v, 0), scaleMax) / scaleMax) * (H - 8);
        let overlay = "";
        if (limit) {
          const yl = sy(limit);
          overlay += `<line class="spark-limit" x1="2" y1="${yl.toFixed(1)}" x2="${W - 2}" y2="${yl.toFixed(1)}">` +
            `<title>allocator budget ${limit.toFixed(2)} GiB</title></line>`;
        }
        if (oom) {
          let k = 0;
          while (k < n && vt[k].t <= oom.t) k += 1;
          const ox = k <= 0 ? 2 : sx(Math.min(k - 1, n - 1));
          const oy = sy(oomRes);
          overlay += `<line class="spark-oom" x1="${ox.toFixed(1)}" y1="2" x2="${ox.toFixed(1)}" y2="${H - 2}"></line>` +
            `<circle class="spark-oom-dot" cx="${ox.toFixed(1)}" cy="${oy.toFixed(1)}" r="2.2">` +
            `<title>OOM at t=${oom.t.toFixed(2)} s · reserved ${oomRes.toFixed(2)} GiB · alloc ${(oom.allocated_mb / 1024).toFixed(2)} GiB</title></circle>`;
        }
        if (overlay) c.svg.innerHTML += overlay;
        const headAlloc = oom ? oom.allocated_mb / 1024 : alloc[alloc.length - 1];
        const headRes = oom ? oomRes : res[res.length - 1];
        setText(c.head, `${headAlloc.toFixed(2)} / ${headRes.toFixed(2)} GiB`);
        setText(c.footL, `reserved peak ${peakRes.toFixed(2)} GiB`);
        if (oom) setText(c.footR, `OOM at ${oom.t.toFixed(2)} s`);
        else if (limit) setText(c.footR, `budget ${limit.toFixed(2)} GiB`);
        else setText(c.footR, `of ${total.toFixed(2)} GiB total`);
      }
    }
    {
      const c = byKey.kv;
      const kt = vis.filter((tk) => tk.kv && Number.isFinite(tk.kv.used) && Number.isFinite(tk.kv.total));
      c.card.hidden = kt.length === 0;
      if (kt.length) {
        const vals = kt.map((tk) => tk.kv.used);
        const total = kt[kt.length - 1].kv.total;
        const mx = Math.max(...vals);
        const last = vals[vals.length - 1];
        drawChart(c.svg, [{ vals, color: "#70928d" }], Math.max(total, mx, 1));
        setText(c.head, `${last}/${total}`);
        setText(c.footL, `${total > 0 ? ((last / total) * 100).toFixed(0) : 0}% used`);
        setText(c.footR, `peak ${mx} blocks`);
      }
    }
  }

  // ---------- event stream ----------

  function populateFilters() {
    const types = [...EVENT_TYPES];
    for (const e of D.events) if (!types.includes(e.type)) types.push(e.type);
    const userIds = [];
    for (const e of D.events) if (e.user_id && !userIds.includes(e.user_id)) userIds.push(e.user_id);
    userIds.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const sig = `${types.join("|")}::${userIds.join("|")}`;
    if (cache.filterSig === sig) return;
    cache.filterSig = sig;

    const curType = el.filterType.value || "all";
    el.filterType.innerHTML = `<option value="all">All types</option>` +
      types.map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join("");
    el.filterType.value = types.includes(curType) ? curType : "all";
    store.filters.type = el.filterType.value;

    const curUser = el.filterUser.value || "all";
    el.filterUser.innerHTML = `<option value="all">All users</option>` +
      userIds.map((uid) => `<option value="${esc(uid)}">${esc(uid)} · ${esc(persona(uid).name)}</option>`).join("");
    el.filterUser.value = userIds.includes(curUser) ? curUser : "all";
    store.filters.user = el.filterUser.value;
    cache.evSig = null;
  }

  function renderEventStream(visEv) {
    const fType = store.filters.type;
    const fUser = store.filters.user;
    const sig = `${S.epoch}:${visEv}:${fType}:${fUser}:${store.pinned || ""}`;
    if (cache.evSig === sig) return;
    cache.evSig = sig;

    const picked = [];
    for (let i = visEv - 1; i >= 0 && picked.length < 60; i--) {
      const ev = D.events[i];
      if (fType !== "all" && ev.type !== fType) continue;
      const uid = ev.user_id || "";
      if (fUser !== "all" && uid !== fUser) continue;
      picked.push(ev);
    }
    picked.reverse();

    let html = "";
    for (const ev of picked) {
      const uid = ev.user_id || "";
      const per = persona(uid);
      const pinned = store.pinned && store.pinned === uid;
      const meta = `seq ${ev.seq}${ev.step != null ? ` · step ${ev.step}` : ""}`;
      html += `<button type="button" class="ev-row${pinned ? " pinned" : ""}" data-user="${esc(uid)}" title="${esc(meta)}">` +
        `<span class="ev-t">${ev.t.toFixed(2)} s</span>` +
        `<span class="ev-badge ${badgeKind(ev.type)}">${esc(ev.type)}</span>` +
        `<span class="ev-user" style="color:${per.color}">${esc(uid || "—")}</span>` +
        `<span class="ev-sum">${esc(summarizeEvent(ev))}</span>` +
        `</button>`;
    }
    if (!html) html = `<div class="empty">No events match the current filters yet.</div>`;
    el.eventList.innerHTML = html;
    if (store.follow) el.eventList.scrollTop = el.eventList.scrollHeight;
  }

  // ---------- main render ----------

  function render() {
    const clock = store.clock;
    const visEv = upperBound(D.events, clock);
    const visTk = upperBound(D.ticks, clock);

    const queued = [];
    let active = 0;
    let preempted = 0;
    let finished = 0;
    let cancelled = 0;
    let rejected = 0;
    let failed = 0;
    for (const id of S.order) {
      const r = S.requests.get(id);
      if (!r) continue;
      if (r.state === "QUEUED") {
        r.queuePos = 0;
        queued.push(r);
      } else {
        r.queuePos = null;
        if (r.state === "PREFILL" || r.state === "DECODE") active += 1;
        else if (r.state === "PREEMPTED_SWAPPED" || r.state === "PREEMPTED_RECOMPUTE") preempted += 1;
        else if (r.state === "FINISHED") finished += 1;
        else if (r.state === "CANCELLED") cancelled += 1;
        else if (r.state === "REJECTED") rejected += 1;
        else if (r.state === "FAILED") failed += 1;
      }
    }
    queued.sort((a, b) => (a.arrivalT - b.arrivalT) || (a.requestId < b.requestId ? -1 : 1));
    queued.forEach((r, i) => {
      r.queuePos = i + 1;
    });

    renderHeader(clock);
    renderHud(clock, visTk, {
      active,
      queued: queued.length,
      preempted,
      finished,
      cancelled,
      rejected,
      failed,
      arrived: S.order.length,
    });
    renderUsers(clock);
    renderInspector(clock, visEv);
    renderTimeline(clock);
    renderKvPool();
    renderWaterfall(visTk);
    renderCharts(visTk);
    renderEventStream(visEv);
  }

  // ---------- controls ----------

  function togglePin(userId) {
    if (!userId) return;
    store.pinned = store.pinned === userId ? null : userId;
    cache.evSig = null;
  }

  function togglePlay() {
    if (store.mode !== "replay") return;
    if (!store.playing && store.clock >= store.duration - 1e-6) store.clock = 0;
    store.playing = !store.playing;
    updatePlayButton();
  }

  function nextItemTime(clock) {
    const items = D.merged;
    let lo = 0;
    let hi = items.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (items[mid].t <= clock + 1e-9) lo = mid + 1;
      else hi = mid;
    }
    return lo < items.length ? items[lo].t : store.duration;
  }

  function stepReplay() {
    if (store.mode !== "replay") return;
    store.playing = false;
    updatePlayButton();
    store.clock = Math.min(store.duration, nextItemTime(store.clock));
  }

  function bindEvents() {
    el.btnPlay.addEventListener("click", () => {
      togglePlay();
      el.btnPlay.blur();
    });
    el.btnStep.addEventListener("click", () => {
      stepReplay();
      el.btnStep.blur();
    });
    el.speedSel.addEventListener("change", () => {
      store.speed = parseFloat(el.speedSel.value) || 1;
      el.speedSel.blur();
    });
    el.scrub.addEventListener("input", () => {
      if (store.mode !== "replay") return;
      store.playing = false;
      store.clock = Math.min(store.duration, Math.max(0, parseFloat(el.scrub.value) || 0));
      updatePlayButton();
    });
    el.scrub.addEventListener("pointerup", () => el.scrub.blur());
    el.filterType.addEventListener("change", () => {
      store.filters.type = el.filterType.value;
      cache.evSig = null;
      el.filterType.blur();
    });
    el.filterUser.addEventListener("change", () => {
      store.filters.user = el.filterUser.value;
      cache.evSig = null;
      el.filterUser.blur();
    });
    el.followTail.addEventListener("change", () => {
      store.follow = el.followTail.checked;
    });
    el.eventList.addEventListener("click", (e) => {
      const row = e.target && e.target.closest ? e.target.closest("button.ev-row") : null;
      if (!row) return;
      const uid = row.getAttribute("data-user");
      if (uid) togglePin(uid);
      if (row.blur) row.blur();
    });
    if (el.usersViewToggle) {
      el.usersViewToggle.addEventListener("click", (e) => {
        const btn = e.target && e.target.closest ? e.target.closest("button[data-view]") : null;
        if (!btn) return;
        store.usersView = btn.getAttribute("data-view") || "stage";
        for (const b of el.usersViewToggle.querySelectorAll("button[data-view]")) {
          b.classList.toggle("active", b === btn);
        }
        if (el.zoomControls) el.zoomControls.hidden = store.usersView === "grid";
      });
    }
    const applyZoom = (z) => {
      store.stageZoom = z;
      if (el.usersStage) el.usersStage.style.setProperty("--stage-zoom", String(z));
      if (el.zoomLabel) el.zoomLabel.textContent = `${Math.round(z * 100)}%`;
    };
    if (el.btnZoomOut) {
      el.btnZoomOut.addEventListener("click", () => {
        const idx = ZOOM_STEPS.findIndex((s) => s >= store.stageZoom - 1e-6);
        applyZoom(ZOOM_STEPS[Math.max(0, (idx === -1 ? ZOOM_STEPS.length - 1 : idx) - 1)]);
      });
    }
    if (el.btnZoomIn) {
      el.btnZoomIn.addEventListener("click", () => {
        const idx = ZOOM_STEPS.findIndex((s) => s >= store.stageZoom - 1e-6);
        applyZoom(ZOOM_STEPS[Math.min(ZOOM_STEPS.length - 1, (idx === -1 ? 0 : idx) + 1)]);
      });
    }
    if (el.btnZoomReset) {
      el.btnZoomReset.addEventListener("click", () => applyZoom(1.0));
    }
    if (el.usersStageWrap) {
      el.usersStageWrap.addEventListener("click", (e) => {
        const target = e.target && e.target.closest ? e.target.closest("[data-user]") : null;
        if (!target) return;
        const uid = target.getAttribute("data-user");
        if (uid) togglePin(uid);
      });
    }
    if (el.kvpoolGrid) {
      el.kvpoolGrid.addEventListener("click", (e) => {
        const cell = e.target && e.target.closest ? e.target.closest(".kv-blk.used") : null;
        if (!cell) return;
        const uid = cell.getAttribute("data-user");
        if (uid) togglePin(uid);
      });
    }
    if (el.injectBar) {
      el.injectBar.addEventListener("click", async (e) => {
        const resetBtn = e.target && e.target.closest ? e.target.closest("#btn-reset") : null;
        if (resetBtn) {
          try {
            const resp = await fetch("/api/reset", { method: "POST" });
            const data = await resp.json();
            if (resp.ok) setText(el.injectStatus, "reset to 0 users");
            else setText(el.injectStatus, `error: ${data.error || resp.status}`);
          } catch (err) {
            setText(el.injectStatus, `failed: ${err}`);
          }
          return;
        }
        const btn = e.target && e.target.closest ? e.target.closest("button[data-inject]") : null;
        if (!btn) return;
        const scenario = btn.getAttribute("data-inject");
        try {
          const resp = await fetch("/api/inject", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scenario }),
          });
          const data = await resp.json();
          if (resp.ok) setText(el.injectStatus, `injected +${data.added} (${data.scenario})`);
          else setText(el.injectStatus, `error: ${data.error || resp.status}`);
        } catch (err) {
          setText(el.injectStatus, `failed: ${err}`);
        }
      });
    }
    document.addEventListener("keydown", (e) => {
      if (store.mode !== "replay" || e.defaultPrevented) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target;
      const tag = target && target.tagName ? target.tagName.toUpperCase() : "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stepReplay();
      }
    });
  }

  // ---------- modes ----------

  function startReplay(payload, modeText) {
    store.mode = "replay";
    store.modeText = modeText || "REPLAY";
    store.summary = payload.summary || null;
    store.duration = Math.max(0.01, Number(payload.duration) || 0.01);
    applyMeta(payload.meta || payload.summary || {});
    ingest(payload.events || [], payload.ticks || [], true);
    populateFilters();

    let startAt = 0;
    let autoplay = true;
    const hash = window.location.hash || "";
    const match = /(?:^|[#&])t=([0-9]+(?:\.[0-9]+)?)/.exec(hash);
    if (match) {
      startAt = Math.min(store.duration, Math.max(0, parseFloat(match[1]) || 0));
      autoplay = false;
    }
    const userMatch = /(?:^|[#&])u=([^&]+)/.exec(hash);
    if (userMatch) {
      try {
        store.pinned = decodeURIComponent(userMatch[1]);
      } catch (err) {
        store.pinned = userMatch[1];
      }
    }
    store.clock = startAt;
    store.playing = autoplay;
    el.scrub.max = String(store.duration);
    el.scrub.value = String(startAt);
    configureControls("replay");
    updatePlayButton();
    updateModeBadge();
  }

  function applyLiveSnapshot(snap) {
    const lv = store.live;
    if (!lv) return;
    if (Number.isFinite(snap.reset_gen) && snap.reset_gen !== lv.resetGen) {
      lv.resetGen = snap.reset_gen;
      lv.afterEvent = 0;
      lv.afterTick = 0;
      lv.anchorElapsed = 0;
      lv.anchorLocal = performance.now();
      store.pinned = null;
      store.clock = 0;
      store.duration = 0.01;
      for (const card of store.cards.values()) card.el.remove();
      store.cards.clear();
      ingest([], [], true);
      populateFilters();
      cache.wfSig = null;
      cache.evSig = null;
      cache.chartSig = null;
      cache.kvSig = null;
    }
    const events = Array.isArray(snap.events) ? snap.events : [];
    const ticks = Array.isArray(snap.ticks) ? snap.ticks : [];
    let maxEv = lv.afterEvent;
    let maxTk = lv.afterTick;
    for (const e of events) if (Number(e.seq) > maxEv) maxEv = Number(e.seq);
    for (const tk of ticks) if (Number(tk.seq) > maxTk) maxTk = Number(tk.seq);
    if (events.length || ticks.length) {
      ingest(events, ticks, false);
      populateFilters();
    }
    lv.afterEvent = maxEv;
    lv.afterTick = maxTk;
    if (el.injectBar) el.injectBar.hidden = !snap.inject_enabled;
    if (snap.closed) {
      if (!lv.closed) {
        lv.closed = true;
        store.duration = Math.max(0.01, D.maxT);
        updateModeBadge();
      }
      el.scrub.max = String(store.duration);
    } else {
      lv.anchorElapsed = Number(snap.elapsed) || 0;
      lv.anchorLocal = performance.now();
    }
  }

  async function pollLoop() {
    const lv = store.live;
    while (store.mode === "live" && store.live === lv && !lv.closed) {
      try {
        const url = `/api/live?after_event=${lv.afterEvent}&after_tick=${lv.afterTick}`;
        const resp = await fetch(url, { cache: "no-store" });
        if (resp.ok) applyLiveSnapshot(await resp.json());
        else lv.errors = (lv.errors || 0) + 1;
      } catch (err) {
        lv.errors = (lv.errors || 0) + 1;
      }
      await new Promise((resolve) => setTimeout(resolve, 60));
    }
  }

  function startLive(firstSnap) {
    store.mode = "live";
    store.live = {
      afterEvent: 0,
      afterTick: 0,
      anchorElapsed: 0,
      anchorLocal: performance.now(),
      closed: false,
      errors: 0,
      resetGen: 0,
    };
    store.duration = 0.01;
    applyMeta(firstSnap.meta || {});
    ingest([], [], true);
    applyLiveSnapshot(firstSnap);
    configureControls("live");
    updateModeBadge();
    pollLoop();
  }

  let lastFrame = performance.now();

  function frame(now) {
    const dt = Math.min(0.25, Math.max(0, (now - lastFrame) / 1000));
    lastFrame = now;
    if (store.mode === "replay") {
      if (store.playing) {
        store.clock = Math.min(store.duration, store.clock + dt * store.speed);
        if (store.clock >= store.duration - 1e-9) {
          store.clock = store.duration;
          store.playing = false;
          updatePlayButton();
        }
      }
    } else if (store.mode === "live") {
      const lv = store.live;
      store.clock = lv.closed
        ? store.duration
        : lv.anchorElapsed + (performance.now() - lv.anchorLocal) / 1000;
    }
    foldTo(store.clock);
    render();
    requestAnimationFrame(frame);
  }

  // ---------- boot ----------

  function initDom() {
    const ids = [
      "act-title", "act-sub", "mode-badge", "clock-label", "controls", "btn-play", "btn-step",
      "inject-bar", "inject-status",
      "speed-select", "scrub", "hud-active", "hud-active-note", "hud-queued", "hud-queued-note",
      "hud-preempted", "hud-done", "hud-done-note", "hud-kv", "hud-kv-note", "hud-kv-bar",
      "hud-vram", "hud-vram-note", "hud-vram-alloc", "hud-vram-reserved", "hud-tps",
      "users-view-toggle", "zoom-controls", "btn-zoom-out", "zoom-label", "btn-zoom-in",
      "btn-zoom-reset", "users-stage-wrap", "users-stage", "users-dock-head", "users-dock", "users-grid",
      "insp-hint", "insp-empty", "insp-body", "insp-dot", "insp-name", "insp-sub", "insp-state",
      "insp-state-icon", "insp-state-text", "insp-metrics", "insp-prompt", "insp-output",
      "insp-out-note", "insp-gaps", "insp-events", "timeline", "panel-kvpool", "kvpool-hint",
      "kvpool-legend", "kvpool-grid", "waterfall", "telemetry", "filter-type", "filter-user",
      "follow-tail", "event-list",
    ];
    for (const id of ids) {
      el[id.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase())] = $(id);
    }
    el.clock = el.clockLabel;
    el.speedSel = el.speedSelect;
    el.usersEmpty = el.usersGrid.querySelector(".empty");
    initCharts();
    bindEvents();
  }

  async function boot() {
    if (window.__DASHBOARD_DATA__) {
      startReplay(window.__DASHBOARD_DATA__, "REPLAY · OFFLINE");
      requestAnimationFrame(frame);
      return;
    }
    let liveSnap = null;
    try {
      const resp = await fetch("/api/live?after_event=0&after_tick=0", { cache: "no-store" });
      if (resp.ok) liveSnap = await resp.json();
    } catch (err) {
      liveSnap = null;
    }
    if (liveSnap && Array.isArray(liveSnap.events)) {
      startLive(liveSnap);
      requestAnimationFrame(frame);
      return;
    }
    try {
      const resp = await fetch("/api/run", { cache: "no-store" });
      if (resp.ok) {
        startReplay(await resp.json(), "REPLAY");
        requestAnimationFrame(frame);
        return;
      }
    } catch (err) {
      // fall through to the error message below
    }
    el.modeBadge.textContent = "ERROR";
    el.modeBadge.className = "mode-badge";
    el.actSub.textContent = "Could not load run data (no embedded data, no live run, no /api/run).";
  }

  initDom();
  boot().catch((err) => {
    el.modeBadge.textContent = "ERROR";
    el.modeBadge.className = "mode-badge";
    el.actSub.textContent = `Dashboard error: ${err && err.message ? err.message : err}`;
  });
})();
