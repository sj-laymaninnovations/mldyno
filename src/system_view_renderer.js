/**
 * Model Dyno — System View Renderer (workstation innards style)
 *
 * Draws the target system as it would actually look: motherboard PCB,
 * CPU socket, DIMM slots, GPU card with die + VRAM ring + VRMs + power
 * connectors + PCIe fingers, traces between components. Live data rides
 * on top: chip glow = utilization, trace pulse = bandwidth fill,
 * red halo on the bottleneck.
 *
 * Public:  renderSystemView(canvas, spec) → { hitboxes }
 * Spec is produced by engine/systemView.js.
 */

// ── Palette ──────────────────────────────────────────────────────────────────

const PCB = {
  // Substrates
  mb_fill:      '#0a1f12',
  mb_edge:      '#1a3a22',
  mb_grid:      'rgba(255,255,255,0.025)',
  gpu_pcb:      '#0b0d12',
  gpu_pcb_edge: '#26272d',
  soc_pkg:      '#16161c',
  soc_pkg_edge: '#3a3a44',

  // Silicon
  silicon:        '#1f2230',
  silicon_top:    '#2a3146',
  silicon_edge:   '#414b66',
  die_label:      '#dfe6f0',
  die_label_dim:  '#90a0bc',

  // Memory
  vram_top:        '#13182a',
  vram_edge:       '#28344e',
  vram_active:     'rgba(96, 165, 250, 0.45)',
  vram_label:      '#9fb6d4',

  // Sockets / connectors
  socket_dark:     '#1a1d24',
  socket_pin:      'rgba(255,255,255,0.08)',
  pcie_slot:       '#06070a',
  pcie_finger:     '#b8932d',
  power_black:     '#0a0a0c',
  power_pin:       '#3a3a40',

  // Traces / components
  trace_gold:      'rgba(184, 147, 75, 0.85)',
  trace_gold_dim:  'rgba(184, 147, 75, 0.35)',
  trace_copper:    'rgba(200, 120, 70, 0.65)',
  trace_idle:      'rgba(80, 90, 110, 0.30)',
  cap_blue:        '#1c3556',
  cap_red:         '#5a1e1e',
  cap_top:         '#a0a8b8',

  // Silkscreen
  silk:            '#dde3ee',
  silk_dim:        '#7d8aa0',
  silk_warn:       '#f59e0b',
  silk_crit:       '#ef4444',

  // Glow
  heat_red:        'rgba(239,68,68,0.7)',
  heat_amber:      'rgba(245,158,11,0.6)',
  heat_blue:       'rgba(96,165,250,0.55)',
  bottleneck_halo: 'rgba(239,68,68,0.55)',

  // HUD reuse
  bg:              '#080c14',
  panel:           '#111927',
  border:          'rgba(255,255,255,0.08)',
  text:            '#f0f4ff',
  text_dim:        '#8fa3c0',
  text_mute:       '#4a6080',
  mono:            '#7dd3fc',
  green:           '#10b981',
  amber:           '#f59e0b',
  red:             '#ef4444',
  crit:            '#dc2626',
  blue:            '#3b82f6',
  violet:          '#8b5cf6',
};

const FONT = {
  hud_big:  '700 22px Inter, system-ui',
  hud_lbl:  '500 10px Inter, system-ui',
  silk_lg:  '700 13px JetBrains Mono, monospace',
  silk:     '600 10px JetBrains Mono, monospace',
  silk_xs:  '500 8px JetBrains Mono, monospace',
  body:     '500 11px Inter, system-ui',
  small:    '500 10px Inter, system-ui',
  mono_lg:  '600 13px JetBrains Mono, monospace',
  mono:     '500 11px JetBrains Mono, monospace',
  mono_sm:  '500 9px JetBrains Mono, monospace',
};

// ── Public ───────────────────────────────────────────────────────────────────

// Deterministic cell-lit noise so chip texture doesn't shimmer on every redraw.
let _noiseSeed = 0;
function noiseReset(seed) { _noiseSeed = seed | 0; }
function noiseNext() {
  // xorshift32
  let x = _noiseSeed | 0;
  x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
  _noiseSeed = x;
  return ((x >>> 0) % 10000) / 10000;
}
function hashSpec(spec) {
  const s = `${spec.hw.id}|${spec.config.heads}|${spec.config.layers}|${spec.config.d_model}|${spec.config.seq_len}|${spec.config.batch_size}|${spec.config.precision}`;
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return (h >>> 0) || 1;
}

export function renderSystemView(canvas, spec) {
  const dpr = window.devicePixelRatio || 1;
  const wCss = canvas.clientWidth;
  const hCss = canvas.clientHeight;
  canvas.width  = Math.floor(wCss * dpr);
  canvas.height = Math.floor(hCss * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = PCB.bg;
  ctx.fillRect(0, 0, wCss, hCss);

  noiseReset(hashSpec(spec));
  const hits = [];
  const PAD = 14;
  const HUD_H = 78;
  const RIBBON_H = 32;

  drawHUD(ctx, spec, PAD, PAD, wCss - PAD * 2, HUD_H, hits);
  drawModelRibbon(ctx, spec, PAD, PAD + HUD_H + 8, wCss - PAD * 2, RIBBON_H, hits);

  const wsY = PAD + HUD_H + 8 + RIBBON_H + 10;
  const wsH = hCss - wsY - PAD;
  drawWorkstation(ctx, spec, PAD, wsY, wCss - PAD * 2, wsH, hits);

  return { hitboxes: hits };
}

// ── HUD ──────────────────────────────────────────────────────────────────────

function drawHUD(ctx, spec, x, y, w, h, hits) {
  const { hw, performance: perf, bottleneck, roofline } = spec;
  roundRect(ctx, x, y, w, h, 12, PCB.panel, PCB.border);

  const cells = [
    {
      label: 'TARGET HARDWARE',
      value: hw.name,
      sub:   `${hw.vendor} · ${hw.architecture}`,
      color: PCB.text, accent: PCB.blue,
      hover: `${hw.fp16_tflops} TFLOPS FP16 · ${hw.memory_bandwidth_gbs} GB/s · ${hw.vram_gb} GB ${hw.vram_type}`,
    },
    {
      label: 'EFFECTIVE TOKENS / SEC',
      value: perf.tokens_per_sec.toLocaleString(),
      sub:   `compute-cap: ${perf.tps_compute_bound.toLocaleString()}/s · bw-cap: ${perf.tps_bandwidth_bound.toLocaleString()}/s`,
      color: PCB.green, accent: PCB.green,
      hover: `Single-stream estimate: lower of compute-bound and bandwidth-bound rates wins.`,
    },
    {
      label: 'BOUND BY',
      value: perf.bound_by,
      sub:   `AI ${roofline.arithmetic_intensity} F/B · ridge ${roofline.ridge_point} F/B`,
      color: perf.bound_by === 'COMPUTE' ? PCB.green : PCB.amber,
      accent: perf.bound_by === 'COMPUTE' ? PCB.green : PCB.amber,
      hover: `Arithmetic intensity ${roofline.arithmetic_intensity} F/B is ${perf.bound_by === 'COMPUTE' ? 'above' : 'below'} the ridge point ${roofline.ridge_point} F/B for this hardware.`,
    },
    {
      label: 'PRIMARY BOTTLENECK',
      value: bottleneck?.label ?? '—',
      sub:   bottleneck?.severity ? `severity: ${bottleneck.severity}` : '',
      color: severityColor(bottleneck?.severity), accent: severityColor(bottleneck?.severity),
      hover: bottleneck?.detail ?? '',
    },
  ];

  const cellPad = 14;
  const cellW = (w - cellPad * 2) / cells.length;
  cells.forEach((c, i) => {
    const cx = x + cellPad + i * cellW;
    const cy = y + 10;
    ctx.fillStyle = c.accent;
    ctx.fillRect(cx, cy + 4, 3, h - 28);
    ctx.font = FONT.hud_lbl;
    ctx.fillStyle = PCB.text_mute;
    ctx.textBaseline = 'top';
    ctx.fillText(c.label, cx + 12, cy + 6);
    ctx.font = FONT.hud_big;
    ctx.fillStyle = c.color;
    ctx.fillText(truncate(ctx, c.value, cellW - 28), cx + 12, cy + 22);
    if (c.sub) {
      ctx.font = FONT.mono_sm;
      ctx.fillStyle = PCB.text_mute;
      ctx.fillText(truncate(ctx, c.sub, cellW - 28), cx + 12, cy + 50);
    }
    hits.push({ x: cx, y: cy, w: cellW - 4, h: h - 20, title: c.label, body: c.hover });
  });
}

function drawModelRibbon(ctx, spec, x, y, w, h, hits) {
  const { config, model, pipeline } = spec;
  roundRect(ctx, x, y, w, h, 8, 'rgba(59,130,246,0.06)', 'rgba(96,165,250,0.25)');

  ctx.font = FONT.mono;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = PCB.blue;
  ctx.fillText('▶ MODEL', x + 12, y + h / 2);

  const parts = [
    `${config.heads}h × ${config.layers}L × ${config.d_model}d`,
    `${model.param_count_readable} params`,
    `${config.precision.toUpperCase()} (${model.bytes_per_param}B/p)`,
    `seq ${config.seq_len} · batch ${config.batch_size ?? 1}`,
    `${formatFlops(pipeline.flops_per_token)}/token`,
  ];
  ctx.font = FONT.mono_sm;
  ctx.fillStyle = PCB.text_dim;
  let cx = x + 78;
  parts.forEach((p, i) => {
    if (i > 0) {
      ctx.fillStyle = PCB.text_mute;
      ctx.fillText('·', cx, y + h / 2);
      cx += 10;
    }
    ctx.fillStyle = PCB.text_dim;
    ctx.fillText(p, cx, y + h / 2);
    cx += ctx.measureText(p).width + 10;
  });

  hits.push({ x, y, w, h, title: 'Model summary', body: `${parts.join(' · ')}\n\nThe model running on this hardware. Switch to Overview for full architecture report.` });
}

// ── Workstation dispatcher ───────────────────────────────────────────────────

function drawWorkstation(ctx, spec, x, y, w, h, hits) {
  switch (spec.template) {
    case 'discrete_gpu': return drawDiscreteWorkstation(ctx, spec, x, y, w, h, hits, 'nvidia');
    case 'rocm':         return drawDiscreteWorkstation(ctx, spec, x, y, w, h, hits, 'amd');
    case 'xmx':          return drawDiscreteWorkstation(ctx, spec, x, y, w, h, hits, 'intel');
    case 'apple_uma':    return drawAppleSoC          (ctx, spec, x, y, w, h, hits);
    case 'cpu':          return drawCPUOnly           (ctx, spec, x, y, w, h, hits);
    default:             return drawDiscreteWorkstation(ctx, spec, x, y, w, h, hits, 'nvidia');
  }
}

// ── Discrete GPU workstation (NVIDIA / AMD / Intel) ─────────────────────────

function drawDiscreteWorkstation(ctx, spec, x, y, w, h, hits, vendor) {
  drawMotherboardPCB(ctx, x, y, w, h);

  // Layout zones
  // Top band: CPU socket + DIMM row + caps
  // Middle: PCIe slot
  // Bottom band: GPU card

  const topBandH    = h * 0.36;
  const pcieY       = y + topBandH + 6;
  const pcieH       = 14;
  const gpuY        = pcieY + pcieH + 12;
  const gpuH        = (y + h - 16) - gpuY;

  // ── Top band ──
  const cpuSize = Math.min(topBandH - 30, w * 0.22, 200);
  const cpuX = x + 28;
  const cpuY = y + 22;
  drawCPUSocket(ctx, cpuX, cpuY, cpuSize, cpuSize, spec, hits);

  // 4 DIMM slots horizontally to the right of the CPU
  const dimmX = cpuX + cpuSize + 28;
  const dimmW = Math.min(w - (dimmX - x) - 36, w * 0.55);
  const dimmH = cpuSize;
  drawDIMMRow(ctx, dimmX, cpuY, dimmW, dimmH, 4, spec, hits);

  // Capacitor cluster + chipset between CPU and PCIe
  const chipsetX = cpuX + cpuSize / 2 - 22;
  const chipsetY = cpuY + cpuSize + 4;
  drawChipset(ctx, chipsetX, chipsetY, 44, Math.max(8, pcieY - chipsetY - 4), spec, hits);

  // VRM bank near CPU (top-left edge)
  drawCapCluster(ctx, cpuX - 16, cpuY, 12, cpuSize, 6);

  // ── Trace: CPU south edge → chipset → PCIe slot ──
  const pcieX = x + 60;
  const pcieW = w - 120;
  drawTrace(ctx, [
    { x: cpuX + cpuSize / 2, y: cpuY + cpuSize },
    { x: cpuX + cpuSize / 2, y: chipsetY + (pcieY - chipsetY) / 2 },
    { x: pcieX + pcieW * 0.18, y: chipsetY + (pcieY - chipsetY) / 2 },
    { x: pcieX + pcieW * 0.18, y: pcieY },
  ], spec.blocks.pcie?.util_pct ?? 0, spec.bottleneck?.target === 'pcie', 'PCIe traffic');

  // ── Trace: CPU east edge → DIMMs ──
  drawTrace(ctx, [
    { x: cpuX + cpuSize, y: cpuY + cpuSize / 2 },
    { x: dimmX,          y: cpuY + cpuSize / 2 },
  ], 8, false, 'DRAM bus');

  // ── PCIe slot ──
  drawPCIeSlot(ctx, pcieX, pcieY, pcieW, pcieH, spec, hits);

  // ── GPU card ──
  drawGPUCard(ctx, x + 24, gpuY, w - 48, gpuH, spec, hits, vendor, pcieX, pcieY, pcieW, pcieH);
}

// ── Motherboard PCB substrate ────────────────────────────────────────────────

function drawMotherboardPCB(ctx, x, y, w, h) {
  // Outer board
  roundRect(ctx, x, y, w, h, 14, PCB.mb_fill, PCB.mb_edge);

  // Inner subtle gradient for depth
  const g = ctx.createLinearGradient(0, y, 0, y + h);
  g.addColorStop(0, 'rgba(255,255,255,0.04)');
  g.addColorStop(1, 'rgba(0,0,0,0.20)');
  ctx.fillStyle = g;
  roundRectPath(ctx, x, y, w, h, 14);
  ctx.fill();

  // Mounting hole markers (corners + sides)
  const holes = [
    [x + 18, y + 18],
    [x + w - 18, y + 18],
    [x + 18, y + h - 18],
    [x + w - 18, y + h - 18],
  ];
  holes.forEach(([hx, hy]) => {
    ctx.fillStyle = '#000';
    ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.15)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.stroke();
  });

  // Subtle grid texture (vias / dot pattern)
  ctx.fillStyle = PCB.mb_grid;
  const step = 14;
  for (let gx = x + 30; gx < x + w - 30; gx += step) {
    for (let gy = y + 30; gy < y + h - 30; gy += step) {
      ctx.fillRect(gx, gy, 1, 1);
    }
  }

  // Silkscreen: board label
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textBaseline = 'top';
  ctx.fillText('MODEL DYNO · DEV BOARD R1', x + 18, y + h - 18);
  ctx.textAlign = 'right';
  ctx.fillText('▣ ▣ ▣', x + w - 18, y + h - 18);
  ctx.textAlign = 'left';
}

// ── CPU socket + heatsink + chip top ─────────────────────────────────────────

function drawCPUSocket(ctx, x, y, w, h, spec, hits) {
  // Socket frame (bracket)
  roundRect(ctx, x - 6, y - 6, w + 12, h + 12, 4, PCB.socket_dark, 'rgba(255,255,255,0.08)');

  // Heatsink fin pattern as backing
  ctx.fillStyle = '#22262e';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let i = 6; i < h - 4; i += 6) {
    ctx.beginPath();
    ctx.moveTo(x + 4, y + i);
    ctx.lineTo(x + w - 4, y + i);
    ctx.stroke();
  }

  // CPU IHS plate (silver square, integrated heat spreader)
  const pad = Math.max(10, w * 0.12);
  const ihsX = x + pad;
  const ihsY = y + pad;
  const ihsW = w - pad * 2;
  const ihsH = h - pad * 2;
  const ihsGrad = ctx.createLinearGradient(0, ihsY, 0, ihsY + ihsH);
  ihsGrad.addColorStop(0, '#3a3f4d');
  ihsGrad.addColorStop(1, '#1d2128');
  ctx.fillStyle = ihsGrad;
  roundRectPath(ctx, ihsX, ihsY, ihsW, ihsH, 4);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.18)';
  ctx.stroke();

  // Notch in corner (orientation marker)
  ctx.fillStyle = '#000';
  ctx.beginPath();
  ctx.moveTo(ihsX + 8, ihsY);
  ctx.lineTo(ihsX, ihsY);
  ctx.lineTo(ihsX, ihsY + 8);
  ctx.closePath();
  ctx.fill();

  // Silkscreen labels on IHS
  ctx.font = FONT.silk_lg;
  ctx.fillStyle = PCB.silk;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('HOST CPU', x + w / 2, ihsY + ihsH * 0.35);
  ctx.font = FONT.silk;
  ctx.fillStyle = PCB.silk_dim;
  ctx.fillText('orchestrates', x + w / 2, ihsY + ihsH * 0.55);
  ctx.font = FONT.silk_xs;
  ctx.fillText('feeds inputs · reads logits', x + w / 2, ihsY + ihsH * 0.72);
  ctx.textAlign = 'left';

  hits.push({
    x: x - 6, y: y - 6, w: w + 12, h: h + 12,
    title: 'Host CPU',
    body: 'The CPU prepares input batches, kicks off device kernels, and reads logits back. At small batch sizes its PCIe launch overhead can be the limiter, not raw throughput.',
  });
}

// ── DIMM row ─────────────────────────────────────────────────────────────────

function drawDIMMRow(ctx, x, y, w, h, count, spec, hits) {
  const slotGap = 4;
  const slotW = (w - slotGap * (count - 1)) / count;

  // Silkscreen header
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textBaseline = 'top';
  ctx.fillText(`SYSTEM RAM · DIMM A1–${String.fromCharCode(64 + count)}${count}`, x, y - 12);

  for (let i = 0; i < count; i++) {
    const sx = x + i * (slotW + slotGap);
    drawDIMM(ctx, sx, y, slotW, h, i);
  }

  hits.push({
    x, y: y - 12, w, h: h + 14,
    title: 'System DRAM',
    body: 'Holds model weights before they are uploaded to VRAM, plus input/output tensors. Not on the inference hot path once weights are resident on the GPU.\n\n~64 GB DDR5 · 76.8 GB/s peak (dual-channel)',
  });
}

function drawDIMM(ctx, x, y, w, h, idx) {
  // Slot
  ctx.fillStyle = PCB.socket_dark;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  // Stick PCB inside slot (slightly inset)
  const inset = 4;
  const stickX = x + inset;
  const stickY = y + inset;
  const stickW = w - inset * 2;
  const stickH = h - inset * 2;
  const grad = ctx.createLinearGradient(0, stickY, 0, stickY + stickH);
  grad.addColorStop(0, '#0d2818');
  grad.addColorStop(1, '#08160e');
  ctx.fillStyle = grad;
  ctx.fillRect(stickX, stickY, stickW, stickH);
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.strokeRect(stickX + 0.5, stickY + 0.5, stickW - 1, stickH - 1);

  // Memory chips on the stick (8 small black rectangles)
  const chipCount = 8;
  const chipPad = 4;
  const chipsAreaH = stickH - chipPad * 2;
  const chipH = (chipsAreaH - (chipCount - 1) * 2) / chipCount;
  const chipW = stickW - 8;
  const chipX = stickX + 4;
  for (let i = 0; i < chipCount; i++) {
    const cy = stickY + chipPad + i * (chipH + 2);
    ctx.fillStyle = '#101218';
    ctx.fillRect(chipX, cy, chipW, chipH);
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.strokeRect(chipX + 0.5, cy + 0.5, chipW - 1, chipH - 1);
  }

  // Notch (DIMM key)
  ctx.fillStyle = PCB.socket_dark;
  ctx.fillRect(stickX + stickW * 0.45, stickY + stickH - 1, stickW * 0.10, 1);

  // Tiny silkscreen label
  if (chipW > 24) {
    ctx.save();
    ctx.translate(stickX + stickW / 2, stickY + 8);
    ctx.font = FONT.silk_xs;
    ctx.fillStyle = PCB.silk_dim;
    ctx.textAlign = 'center';
    ctx.fillText(`DIMM ${idx + 1}`, 0, 0);
    ctx.restore();
  }
}

// ── Chipset / PCH ────────────────────────────────────────────────────────────

function drawChipset(ctx, x, y, w, h, spec, hits) {
  ctx.fillStyle = '#16191f';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  // Tiny heatsink hatch
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  for (let i = 4; i < h - 2; i += 4) {
    ctx.beginPath();
    ctx.moveTo(x + 2, y + i);
    ctx.lineTo(x + w - 2, y + i);
    ctx.stroke();
  }
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  if (h > 16) ctx.fillText('PCH', x + w / 2, y + h / 2);
  ctx.textAlign = 'left';

  hits.push({
    x, y, w, h,
    title: 'Platform Controller Hub',
    body: 'Routes I/O between CPU and PCIe / SATA / USB / chipset peripherals. Not on the inference hot path.',
  });
}

// ── Capacitor / VRM cluster ──────────────────────────────────────────────────

function drawCapCluster(ctx, x, y, w, h, count) {
  const gap = (h - count * 4) / (count - 1);
  for (let i = 0; i < count; i++) {
    const cy = y + i * (4 + gap);
    // Cap can (circle)
    ctx.fillStyle = i % 2 === 0 ? PCB.cap_blue : '#202836';
    ctx.beginPath(); ctx.arc(x + w / 2, cy + 4, Math.min(w / 2 - 1, 5), 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(x + w / 2, cy + 4, Math.min(w / 2 - 1, 5), 0, Math.PI * 2); ctx.stroke();
    // X mark on top
    ctx.beginPath();
    ctx.moveTo(x + w / 2 - 2, cy + 4); ctx.lineTo(x + w / 2 + 2, cy + 4);
    ctx.moveTo(x + w / 2, cy + 2); ctx.lineTo(x + w / 2, cy + 6);
    ctx.stroke();
  }
}

// ── PCIe slot ────────────────────────────────────────────────────────────────

function drawPCIeSlot(ctx, x, y, w, h, spec, hits) {
  // Slot body
  ctx.fillStyle = PCB.pcie_slot;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  // Pin teeth
  const teeth = 96;
  const tw = w / teeth;
  ctx.fillStyle = 'rgba(255,255,255,0.06)';
  for (let i = 1; i < teeth; i++) {
    ctx.fillRect(x + i * tw - 0.5, y + 2, 1, h - 4);
  }

  // Notch
  const nx = x + w * 0.07;
  ctx.fillStyle = PCB.mb_fill;
  ctx.fillRect(nx, y, 6, h);

  // Silk label
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textBaseline = 'bottom';
  ctx.fillText(`PCIe Gen ${spec.hw.pcie_gen ?? 4} ×${spec.hw.pcie_lanes ?? 16}  ·  ${spec.blocks.pcie?.peak_gbs ?? 0} GB/s peak`, x + 4, y - 2);

  hits.push({
    x, y: y - 12, w, h: h + 16,
    title: 'PCIe Slot',
    body: spec.blocks.pcie
      ? `Gen ${spec.hw.pcie_gen} ×${spec.hw.pcie_lanes} — ${spec.blocks.pcie.peak_gbs} GB/s peak\nCurrent load: ${spec.blocks.pcie.current_gbs} GB/s (${spec.blocks.pcie.util_pct.toFixed(1)}%)\n\nHost↔device link. At small batch sizes per-call overhead matters; in steady-state it's mostly idle.`
      : 'No PCIe link on this platform.',
  });
}

// ── GPU card (PCB + die + VRAM ring + VRMs + power) ─────────────────────────

function drawGPUCard(ctx, x, y, w, h, spec, hits, vendor, pcieX, pcieY, pcieW, pcieH) {
  const { hw, blocks, bottleneck } = spec;

  // PCB body
  const accent = vendor === 'amd'   ? '#a8312a'
              : vendor === 'intel' ? '#1f6fcc'
              :                       '#76b900';

  // Drop shadow
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.55)';
  ctx.shadowBlur = 14;
  ctx.shadowOffsetY = 4;
  roundRect(ctx, x, y, w, h, 8, PCB.gpu_pcb, PCB.gpu_pcb_edge);
  ctx.restore();

  // Top accent bar (vendor brand strip)
  ctx.fillStyle = accent;
  ctx.fillRect(x, y, w, 3);

  // PCIe golden fingers along bottom edge (visualized connection to slot above it)
  drawPCIeFingers(ctx, x + 60, y - 6, w - 200, 6);

  // Power connectors top-right (8-pin or 16-pin)
  const pwrW = 64;
  const pwrH = 14;
  const pwrX = x + w - pwrW - 14;
  const pwrY = y + 10;
  drawPowerConnector(ctx, pwrX, pwrY, pwrW, pwrH, hw.tdp_w >= 400 ? '12VHPWR' : '8-pin');

  // NVLink badge if present (top edge)
  if (blocks.nvlink) {
    const nvW = 70;
    const nvX = pwrX - nvW - 12;
    drawNVLink(ctx, nvX, pwrY, nvW, pwrH, blocks.nvlink, hits);
  }

  // VRAM modules in a ring around the die
  // Layout: 4 rows × 3 cols on each side of the die (or 4×2 depending on vram size)
  const padInner = 24;
  const innerX = x + padInner;
  const innerY = y + padInner;
  const innerW = w - padInner * 2;
  const innerH = h - padInner * 2;

  // Die in center, sized relative to card
  const dieSize = Math.min(innerW * 0.30, innerH * 0.62, 260);
  const dieX = innerX + (innerW - dieSize) / 2;
  const dieY = innerY + (innerH - dieSize) / 2;

  // VRAM clusters: left of die and right of die
  const vramAreaW = (dieX - innerX) - 12;
  drawVRAMCluster(ctx, innerX, innerY, vramAreaW, innerH, spec, hits, 'left');
  drawVRAMCluster(ctx, dieX + dieSize + 12, innerY, vramAreaW, innerH, spec, hits, 'right');

  // VRMs along bottom inside-edge of card
  const vrmY = innerY + innerH - 16;
  const vrmRowX = dieX;
  const vrmRowW = dieSize;
  drawVRMRow(ctx, vrmRowX, vrmY, vrmRowW, 12, 8);

  // Memory bus traces from die to VRAM clusters (short fat bundles)
  const bwUtil = blocks.bandwidth.util_pct;
  drawBusBundle(ctx, dieX, dieY + dieSize / 2, dieX - 18, dieY + dieSize / 2, bwUtil, false);
  drawBusBundle(ctx, dieX + dieSize, dieY + dieSize / 2, dieX + dieSize + 18, dieY + dieSize / 2, bwUtil, false);

  // Die itself (the GPU)
  drawGPUDie(ctx, dieX, dieY, dieSize, dieSize, spec, hits, vendor);

  // Card silkscreen labels
  ctx.font = FONT.silk_lg;
  ctx.fillStyle = accent;
  ctx.textBaseline = 'top';
  ctx.fillText(hw.name.toUpperCase(), x + 14, y + 12);
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.fillText(`${hw.architecture} · ${hw.tdp_w}W TDP · ${hw.vram_gb} GB ${hw.vram_type}`, x + 14, y + 28);

  // Bottleneck halo around the whole card if memory or compute is the limiter on the GPU
  if (bottleneck && (bottleneck.target === 'memory' || bottleneck.target === 'compute' || bottleneck.target === 'bandwidth')) {
    ctx.save();
    ctx.shadowColor = PCB.bottleneck_halo;
    ctx.shadowBlur = 22;
    ctx.strokeStyle = 'rgba(239,68,68,0.0)';
    ctx.lineWidth = 1;
    roundRectPath(ctx, x, y, w, h, 8);
    ctx.stroke();
    ctx.restore();
  }
}

function drawPCIeFingers(ctx, x, y, w, h) {
  // Golden contact fingers along the bottom edge of the GPU PCB
  ctx.fillStyle = PCB.pcie_finger;
  ctx.fillRect(x, y, w, h);
  // Vertical separations
  const fingers = 32;
  const fw = w / fingers;
  ctx.fillStyle = PCB.gpu_pcb;
  for (let i = 1; i < fingers; i++) {
    ctx.fillRect(x + i * fw - 0.5, y, 1, h);
  }
}

function drawPowerConnector(ctx, x, y, w, h, label) {
  ctx.fillStyle = PCB.power_black;
  roundRect(ctx, x, y, w, h, 2, PCB.power_black, 'rgba(255,255,255,0.18)');
  // Pin holes
  const pins = label === '12VHPWR' ? 12 : 8;
  const colCount = pins / 2;
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < colCount; c++) {
      const px = x + 4 + c * ((w - 8) / colCount);
      const py = y + 3 + r * 4;
      ctx.fillStyle = PCB.power_pin;
      ctx.fillRect(px, py, (w - 8) / colCount - 1, 3);
    }
  }
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textAlign = 'right';
  ctx.fillText(label, x + w, y - 2);
  ctx.textAlign = 'left';
}

function drawNVLink(ctx, x, y, w, h, nv, hits) {
  roundRect(ctx, x, y, w, h, 3, 'rgba(139,92,246,0.20)', PCB.violet);
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.violet;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillText(`NVLink ${nv.peak_gbs}GB/s`, x + w / 2, y + h / 2);
  ctx.textAlign = 'left';
  hits.push({
    x, y, w, h,
    title: 'NVLink',
    body: `${nv.peak_gbs} GB/s GPU↔GPU bridge bypassing PCIe. Used for multi-GPU tensor/pipeline parallelism. No effect on single-GPU inference.`,
  });
}

// ── GPU Die (the silicon chip in the middle of the card) ────────────────────

function drawGPUDie(ctx, x, y, w, h, spec, hits, vendor) {
  const { hw, blocks, bottleneck } = spec;
  const c = blocks.compute;

  // Outer package (substrate) — a slightly larger square under the die
  const subPad = Math.max(6, w * 0.04);
  const subX = x - subPad;
  const subY = y - subPad;
  const subW = w + subPad * 2;
  const subH = h + subPad * 2;
  const subGrad = ctx.createLinearGradient(0, subY, 0, subY + subH);
  subGrad.addColorStop(0, '#1d2030');
  subGrad.addColorStop(1, '#0a0d18');
  ctx.fillStyle = subGrad;
  roundRectPath(ctx, subX, subY, subW, subH, 6);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.stroke();

  // Heat glow tied to compute utilization
  const utilHeat = Math.min(1, c.util_pct / 100);
  if (utilHeat > 0.02) {
    ctx.save();
    const heatColor = utilHeat > 0.85 ? PCB.heat_red : utilHeat > 0.50 ? PCB.heat_amber : PCB.heat_blue;
    ctx.shadowColor = heatColor;
    ctx.shadowBlur = 24 * utilHeat + 6;
    roundRectPath(ctx, x, y, w, h, 4);
    ctx.fillStyle = 'rgba(0,0,0,0)';
    ctx.fill();
    ctx.restore();
  }

  // Die top surface
  const dieGrad = ctx.createLinearGradient(0, y, 0, y + h);
  dieGrad.addColorStop(0, PCB.silicon_top);
  dieGrad.addColorStop(1, PCB.silicon);
  ctx.fillStyle = dieGrad;
  roundRectPath(ctx, x, y, w, h, 4);
  ctx.fill();
  ctx.strokeStyle = PCB.silicon_edge;
  ctx.stroke();

  // Internal "SM grid" texture — small dots laid out as a regular array
  const cols = 12;
  const rows = 12;
  const inset = w * 0.08;
  const gw = w - inset * 2;
  const gh = h - inset * 2;
  const cellW = gw / cols;
  const cellH = gh / rows;
  for (let r = 0; r < rows; r++) {
    for (let cc = 0; cc < cols; cc++) {
      const cellX = x + inset + cc * cellW;
      const cellY = y + inset + r * cellH;
      // SM cell: tiny rect lit by util
      const lit = noiseNext() < (utilHeat * 0.7 + 0.05);
      ctx.fillStyle = lit
        ? `rgba(96,165,250,${0.20 + utilHeat * 0.5})`
        : 'rgba(255,255,255,0.025)';
      ctx.fillRect(cellX + 1, cellY + 1, cellW - 2, cellH - 2);
    }
  }

  // Center label panel (silkscreen lettering)
  const labelW = w * 0.78;
  const labelH = h * 0.34;
  const labelX = x + (w - labelW) / 2;
  const labelY = y + (h - labelH) / 2;

  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  roundRectPath(ctx, labelX, labelY, labelW, labelH, 3);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.stroke();

  ctx.font = FONT.silk_lg;
  ctx.fillStyle = PCB.die_label;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(c.label, x + w / 2, labelY + labelH * 0.32);
  ctx.font = FONT.silk;
  ctx.fillStyle = PCB.die_label_dim;
  ctx.fillText(`${c.theoretical_tflops} TFLOPS · ${c.eff_pct}% η`, x + w / 2, labelY + labelH * 0.6);
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = utilHeat > 0.5 ? PCB.heat_amber : PCB.silk_dim;
  ctx.fillText(`current load: ${c.util_pct.toFixed(1)}% of peak`, x + w / 2, labelY + labelH * 0.85);
  ctx.textAlign = 'left';

  // Compute utilization gauge as a thin ring along bottom of die
  const gaugeY = y + h - 14;
  const gaugeX = x + 10;
  const gaugeW = w - 20;
  const gaugeH = 4;
  ctx.fillStyle = 'rgba(255,255,255,0.08)';
  ctx.fillRect(gaugeX, gaugeY, gaugeW, gaugeH);
  ctx.fillStyle = utilHeat > 0.85 ? PCB.red : utilHeat > 0.50 ? PCB.amber : PCB.blue;
  ctx.fillRect(gaugeX, gaugeY, gaugeW * Math.min(1, utilHeat), gaugeH);
  // Effective ceiling tick
  const effFrac = c.effective_tflops / c.theoretical_tflops;
  if (effFrac < 1) {
    const tx = gaugeX + gaugeW * effFrac;
    ctx.strokeStyle = 'rgba(255,255,255,0.4)';
    ctx.beginPath();
    ctx.moveTo(tx, gaugeY - 1);
    ctx.lineTo(tx, gaugeY + gaugeH + 1);
    ctx.stroke();
  }

  // Bottleneck red halo if compute is the limiter
  if (bottleneck?.target === 'compute') {
    ctx.save();
    ctx.shadowColor = PCB.bottleneck_halo;
    ctx.shadowBlur = 28;
    ctx.strokeStyle = PCB.red;
    ctx.lineWidth = 2;
    roundRectPath(ctx, x - 2, y - 2, w + 4, h + 4, 4);
    ctx.stroke();
    ctx.restore();
  }

  hits.push({
    x: subX, y: subY, w: subW, h: subH,
    title: `${c.label} (${hw.name})`,
    body: `Theoretical: ${c.theoretical_tflops} TFLOPS\nEffective:   ${c.effective_tflops} TFLOPS  (after ${c.eff_pct}% efficiency)\nCurrent:     ${c.current_tflops} TFLOPS  (${c.util_pct.toFixed(1)}% of peak)\n\nThe heart of the card. Each tiny lit cell represents a streaming multiprocessor / matrix engine cluster — they fire in proportion to how much of the workload is matmul vs sequential.`,
  });
}

// ── VRAM cluster (modules ringing the die) ──────────────────────────────────

function drawVRAMCluster(ctx, x, y, w, h, spec, hits, side) {
  const m = spec.blocks.memory;
  const fillFrac = Math.min(1, m.used_pct / 100);

  // 4 modules vertically × 2 columns horizontally
  const cols = w > 80 ? 2 : 1;
  const rows = 4;
  const gap = 4;
  const modW = (w - gap * (cols - 1)) / cols;
  const modH = (h - gap * (rows - 1)) / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const mx = x + c * (modW + gap);
      const my = y + r * (modH + gap);
      drawVRAMModule(ctx, mx, my, modW, modH, fillFrac, m.kv_pct / 100, m.model_pct / 100, spec, side);
    }
  }

  // Hover hitbox over whole cluster
  hits.push({
    x, y, w, h,
    title: 'Video RAM',
    body: `${m.label} · ${m.sub_label}\n\nTotal: ${formatMB(m.theoretical_mb)}\nModel weights: ${formatMB(m.model_mb)} (${m.model_pct.toFixed(1)}%)\nKV cache:      ${formatMB(m.kv_mb)} (${m.kv_pct.toFixed(1)}%)\nUsed:          ${formatMB(m.used_mb)} (${m.used_pct.toFixed(1)}%)\nFree:          ${formatMB(Math.max(0, m.theoretical_mb - m.used_mb))}\n\nEach chip in this cluster represents one of the GDDR6X / HBM3 modules ringing the GPU die. Fill level shows how much of total VRAM the model + KV cache occupies.`,
  });

  // Bottleneck red glow if memory is the limiter
  if (spec.bottleneck?.target === 'memory') {
    ctx.save();
    ctx.shadowColor = PCB.bottleneck_halo;
    ctx.shadowBlur = 18;
    ctx.strokeStyle = PCB.red;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x - 2, y - 2, w + 4, h + 4);
    ctx.restore();
  }
}

function drawVRAMModule(ctx, x, y, w, h, fillFrac, kvFrac, modelFrac, spec, side) {
  // Module body
  ctx.fillStyle = PCB.vram_top;
  roundRectPath(ctx, x, y, w, h, 2);
  ctx.fill();
  ctx.strokeStyle = PCB.vram_edge;
  ctx.lineWidth = 1;
  ctx.stroke();

  // Inset fill region (model weights + KV stacked as colored bands)
  const fx = x + 2, fy = y + 2, fw = w - 4, fh = h - 4;
  // Background empty
  ctx.fillStyle = 'rgba(255,255,255,0.03)';
  ctx.fillRect(fx, fy, fw, fh);

  // Bottom-up fill: model weights (amber), then KV (cyan)
  const modelH = fh * Math.min(1, modelFrac);
  const kvH    = fh * Math.min(1 - Math.min(1, modelFrac), kvFrac);
  // Model band
  ctx.fillStyle = 'rgba(245, 158, 11, 0.55)';
  ctx.fillRect(fx, fy + fh - modelH, fw, modelH);
  // KV band stacked above
  ctx.fillStyle = 'rgba(6, 182, 212, 0.55)';
  ctx.fillRect(fx, fy + fh - modelH - kvH, fw, kvH);

  // Tiny ID label
  if (h > 18 && w > 22) {
    ctx.font = FONT.silk_xs;
    ctx.fillStyle = PCB.vram_label;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('GDDR', x + w / 2, y + 2);
    ctx.textAlign = 'left';
  }

  // Subtle border highlight if this VRAM cluster is the bottleneck
  if (spec.bottleneck?.target === 'memory') {
    ctx.strokeStyle = 'rgba(239,68,68,0.45)';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  }
}

// ── VRM row along the GPU PCB ───────────────────────────────────────────────

function drawVRMRow(ctx, x, y, w, h, count) {
  const gap = 3;
  const cw = (w - gap * (count - 1)) / count;
  for (let i = 0; i < count; i++) {
    const cx = x + i * (cw + gap);
    // Inductor: black square with a copper coil hint
    ctx.fillStyle = '#0a0a0a';
    ctx.fillRect(cx, y, cw, h);
    ctx.strokeStyle = 'rgba(200,120,70,0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx + 2, y + h / 2);
    ctx.lineTo(cx + cw - 2, y + h / 2);
    ctx.stroke();
  }
}

// ── Memory bus bundle (short multi-line trace) ──────────────────────────────

function drawBusBundle(ctx, x1, y1, x2, y2, utilPct, isBottleneck) {
  const lines = 4;
  const spread = 6;
  const u = Math.max(0.05, Math.min(1, utilPct / 100));
  const color = isBottleneck ? PCB.heat_red
              : u > 0.85     ? PCB.heat_amber
              : u > 0.20     ? PCB.heat_blue
              :                PCB.trace_idle;

  for (let i = 0; i < lines; i++) {
    const dy = (i - (lines - 1) / 2) * (spread / (lines - 1));
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4 * (0.5 + u * 0.8);
    ctx.beginPath();
    ctx.moveTo(x1, y1 + dy);
    ctx.lineTo(x2, y2 + dy);
    ctx.stroke();
  }
}

// ── PCB trace (multi-segment polyline, intensity by utilization) ────────────

function drawTrace(ctx, points, utilPct, isBottleneck, label) {
  if (!points.length) return;
  const u = Math.max(0.05, Math.min(1, utilPct / 100));
  const color = isBottleneck ? PCB.heat_red
              : u > 0.85     ? PCB.heat_amber
              : u > 0.20     ? PCB.trace_gold
              :                PCB.trace_gold_dim;

  // Underlay: dim rail
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  ctx.stroke();

  // Active trace
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6 + u * 1.2;
  if (u > 0.10) {
    ctx.shadowColor = color;
    ctx.shadowBlur = 6;
  }
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  ctx.stroke();
  ctx.shadowBlur = 0;
}

// ── Apple SoC (UMA) — package-on-package layout ─────────────────────────────

function drawAppleSoC(ctx, spec, x, y, w, h, hits) {
  const { hw, blocks, bottleneck } = spec;

  drawMotherboardPCB(ctx, x, y, w, h);

  // Logic-board silkscreen
  ctx.font = FONT.silk;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textBaseline = 'top';
  ctx.fillText(`LOGIC BOARD · ${hw.name.toUpperCase()}`, x + 18, y + 12);

  const innerPad = 30;
  const ix = x + innerPad;
  const iy = y + innerPad + 14;
  const iw = w - innerPad * 2;
  const ih = h - innerPad * 2 - 14;

  // Central SoC package
  const socW = Math.min(iw * 0.46, 480);
  const socH = Math.min(ih * 0.78, 380);
  const socX = ix + (iw - socW) / 2;
  const socY = iy + (ih - socH) / 2;

  // LPDDR memory chips — 4 on each side flanking the SoC (real Apple PoP layout)
  const memChipW = (socW * 0.28);
  const memChipGap = 8;
  const memColX_left  = socX - memChipW - 16;
  const memColX_right = socX + socW + 16;
  const memChipsCount = 4;
  const memChipH = (socH - memChipGap * (memChipsCount - 1)) / memChipsCount;

  // Draw left memory column
  for (let i = 0; i < memChipsCount; i++) {
    const my = socY + i * (memChipH + memChipGap);
    drawMemoryChip(ctx, memColX_left, my, memChipW, memChipH, spec, 'L', i);
  }
  // Right
  for (let i = 0; i < memChipsCount; i++) {
    const my = socY + i * (memChipH + memChipGap);
    drawMemoryChip(ctx, memColX_right, my, memChipW, memChipH, spec, 'R', i);
  }

  // UMA fabric traces between memory chips and SoC
  const fabricUtil = blocks.bandwidth.util_pct;
  for (let i = 0; i < memChipsCount; i++) {
    const ly = socY + i * (memChipH + memChipGap) + memChipH / 2;
    drawBusBundle(ctx, memColX_left + memChipW, ly, socX, ly, fabricUtil, bottleneck?.target === 'bandwidth');
    drawBusBundle(ctx, socX + socW, ly, memColX_right, ly, fabricUtil, bottleneck?.target === 'bandwidth');
  }

  // SoC package itself
  drawSoCPackage(ctx, socX, socY, socW, socH, spec, hits);

  // Hover hitbox over memory cluster (combined)
  hits.push({
    x: memColX_left, y: socY, w: memChipW, h: socH,
    title: 'Unified Memory (left bank)',
    body: socMemoryHover(blocks.memory),
  });
  hits.push({
    x: memColX_right, y: socY, w: memChipW, h: socH,
    title: 'Unified Memory (right bank)',
    body: socMemoryHover(blocks.memory),
  });

  // UMA fabric label below
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = bottleneck?.target === 'bandwidth' ? PCB.silk_warn : PCB.silk_dim;
  ctx.textAlign = 'center';
  ctx.fillText(
    `UMA fabric · ${blocks.bandwidth.peak_gbs} GB/s peak · current ${blocks.bandwidth.current_gbs} GB/s (${blocks.bandwidth.util_pct.toFixed(1)}%)  —  no PCIe, no separate VRAM`,
    x + w / 2, y + h - 22
  );
  ctx.textAlign = 'left';
}

function socMemoryHover(m) {
  return `${m.label} · ${m.sub_label}\n\nTotal: ${formatMB(m.theoretical_mb)}\nModel weights: ${formatMB(m.model_mb)} (${m.model_pct.toFixed(1)}%)\nKV cache:      ${formatMB(m.kv_mb)} (${m.kv_pct.toFixed(1)}%)\nFree:          ${formatMB(Math.max(0, m.theoretical_mb - m.used_mb))}\n\nLPDDR5 / 5X dies sitting beside the SoC die in the same package. CPU, GPU, and Neural Engine all read from this memory directly — no copies, no PCIe.`;
}

function drawMemoryChip(ctx, x, y, w, h, spec, side, idx) {
  const m = spec.blocks.memory;

  // Chip package
  ctx.fillStyle = '#0d0e14';
  roundRectPath(ctx, x, y, w, h, 4);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.stroke();

  // Inner top "die under epoxy" gradient
  const inset = 6;
  const dieGrad = ctx.createLinearGradient(0, y + inset, 0, y + h - inset);
  dieGrad.addColorStop(0, '#1a1d28');
  dieGrad.addColorStop(1, '#0a0c14');
  ctx.fillStyle = dieGrad;
  ctx.fillRect(x + inset, y + inset, w - inset * 2, h - inset * 2);

  // Fill bar showing the share of unified memory used (model + KV)
  const fillFrac = Math.min(1, m.used_pct / 100);
  const barX = x + inset + 2;
  const barY = y + h - inset - 6;
  const barW = w - inset * 2 - 4;
  ctx.fillStyle = 'rgba(255,255,255,0.06)';
  ctx.fillRect(barX, barY, barW, 4);
  // Stacked: model + kv
  const modelW = barW * Math.min(1, m.model_pct / 100);
  const kvW    = barW * Math.min(1, m.kv_pct / 100);
  ctx.fillStyle = 'rgba(245, 158, 11, 0.7)';
  ctx.fillRect(barX, barY, modelW, 4);
  ctx.fillStyle = 'rgba(6, 182, 212, 0.7)';
  ctx.fillRect(barX + modelW, barY, kvW, 4);

  // Silkscreen label
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  if (h > 32) ctx.fillText('LPDDR5', x + w / 2, y + 4);
  ctx.textAlign = 'left';
}

function drawSoCPackage(ctx, x, y, w, h, spec, hits) {
  const { hw, blocks, bottleneck } = spec;

  // Substrate (package)
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.6)';
  ctx.shadowBlur = 16;
  ctx.shadowOffsetY = 4;
  roundRect(ctx, x, y, w, h, 6, PCB.soc_pkg, PCB.soc_pkg_edge);
  ctx.restore();

  // Inner die surface
  const padInner = 14;
  const dx = x + padInner;
  const dy = y + padInner;
  const dw = w - padInner * 2;
  const dh = h - padInner * 2;
  const grad = ctx.createLinearGradient(0, dy, 0, dy + dh);
  grad.addColorStop(0, '#22283a');
  grad.addColorStop(1, '#0e1220');
  ctx.fillStyle = grad;
  roundRectPath(ctx, dx, dy, dw, dh, 4);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.stroke();

  // Logo / chip name silkscreen at top
  ctx.font = FONT.silk_lg;
  ctx.fillStyle = PCB.die_label;
  ctx.textBaseline = 'top';
  ctx.textAlign = 'center';
  ctx.fillText(hw.name.toUpperCase(), x + w / 2, dy + 8);
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.die_label_dim;
  ctx.fillText(hw.architecture, x + w / 2, dy + 26);
  ctx.textAlign = 'left';

  // Compute regions: CPU cluster (top-left), GPU cluster (right), Neural Engine (bottom-left)
  const regionPad = 12;
  const innerY = dy + 44;
  const innerH = dh - 56;
  const innerX = dx + regionPad;
  const innerW = dw - regionPad * 2;

  // CPU region — small
  const cpuW = innerW * 0.28;
  const cpuH = innerH * 0.45;
  const cpuX = innerX;
  const cpuY = innerY;
  drawSoCRegion(ctx, cpuX, cpuY, cpuW, cpuH, {
    title: 'CPU',
    cores: 10,
    palette: 'host',
    label: `${hw.fp32_tflops} TF FP32`,
    util: 0.10,
  }, hits, `CPU cores · feeds the model and runs Python/orchestration.`);

  // ANE region — bottom-left
  const aneY = cpuY + cpuH + 8;
  const aneH = innerH - cpuH - 8;
  const ne = blocks.neural_engine;
  drawSoCRegion(ctx, cpuX, aneY, cpuW, aneH, {
    title: 'Neural Engine',
    cores: 16,
    palette: 'ne',
    label: ne ? `${ne.tops} TOPS` : '—',
    util: 0.30,
  }, hits, ne ? `${ne.tops} TOPS dedicated NPU. MLX routes attention/FFN here when applicable.` : '');

  // GPU region — right side, larger
  const gpuX = innerX + cpuW + 12;
  const gpuW = innerW - cpuW - 12;
  const gpuYr = innerY;
  const gpuHr = innerH;
  const gpuUtil = blocks.compute.util_pct / 100;
  drawSoCRegion(ctx, gpuX, gpuYr, gpuW, gpuHr, {
    title: 'GPU',
    cores: 40,
    palette: 'compute',
    label: `${hw.fp16_tflops} TF FP16 · ${blocks.compute.util_pct.toFixed(1)}% load`,
    util: gpuUtil,
    big: true,
    bottleneck: bottleneck?.target === 'compute',
  }, hits, `${hw.fp16_tflops} TFLOPS FP16 · ${blocks.compute.eff_pct}% efficiency · current ${blocks.compute.current_tflops} TFLOPS load`);
}

function drawSoCRegion(ctx, x, y, w, h, opt, hits, hoverBody) {
  const palettes = {
    compute: { fill: 'rgba(59,130,246,0.10)', edge: 'rgba(96,165,250,0.5)',  cell: 'rgba(96,165,250,0.5)',   accent: PCB.blue },
    host:    { fill: 'rgba(255,255,255,0.04)', edge: 'rgba(255,255,255,0.20)', cell: 'rgba(255,255,255,0.18)', accent: PCB.text_dim },
    ne:      { fill: 'rgba(139,92,246,0.10)', edge: 'rgba(167,139,250,0.6)', cell: 'rgba(167,139,250,0.6)',  accent: PCB.violet },
  };
  const p = palettes[opt.palette];

  // Region body
  if (opt.bottleneck) {
    ctx.save();
    ctx.shadowColor = PCB.bottleneck_halo;
    ctx.shadowBlur = 20;
    roundRect(ctx, x, y, w, h, 4, p.fill, PCB.red);
    ctx.restore();
  } else {
    roundRect(ctx, x, y, w, h, 4, p.fill, p.edge);
  }

  // Title
  ctx.font = FONT.silk;
  ctx.fillStyle = p.accent;
  ctx.textBaseline = 'top';
  ctx.fillText(opt.title, x + 8, y + 6);
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textAlign = 'right';
  ctx.fillText(opt.label, x + w - 8, y + 8);
  ctx.textAlign = 'left';

  // Core grid lighting up by utilization
  const cols = opt.big ? 8 : 4;
  const rows = Math.ceil(opt.cores / cols);
  const padX = 8;
  const padY = 22;
  const cw = (w - padX * 2) / cols;
  const cheight = (h - padY - 8) / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (idx >= opt.cores) break;
      const cx = x + padX + c * cw;
      const cy = y + padY + r * cheight;
      const cellW = cw - 1.5;
      const cellH = cheight - 1.5;
      // Lit if random < util
      const lit = noiseNext() < opt.util * 0.85 + 0.05;
      ctx.fillStyle = lit ? p.cell : 'rgba(255,255,255,0.04)';
      ctx.fillRect(cx, cy, cellW, cellH);
    }
  }

  hits.push({ x, y, w, h, title: opt.title, body: hoverBody });
}

// ── CPU-only motherboard ────────────────────────────────────────────────────

function drawCPUOnly(ctx, spec, x, y, w, h, hits) {
  const { hw, blocks, bottleneck } = spec;
  drawMotherboardPCB(ctx, x, y, w, h);

  // Layout: CPU socket (large, left), DIMM bank (right), empty PCIe slot below
  const cpuSize = Math.min(h * 0.55, w * 0.35, 320);
  const cpuX = x + 36;
  const cpuY = y + 36;
  drawCPUSocket(ctx, cpuX, cpuY, cpuSize, cpuSize, spec, hits);

  // DIMM bank — 8 slots in 2 rows for a server-board look
  const dimmX = cpuX + cpuSize + 32;
  const dimmW = w - (dimmX - x) - 36;
  const dimmRowH = (cpuSize - 12) / 2;
  drawDIMMRow(ctx, dimmX, cpuY, dimmW, dimmRowH, 4, spec, hits);
  drawDIMMRow(ctx, dimmX, cpuY + dimmRowH + 12, dimmW, dimmRowH, 4, spec, hits);

  // VRMs on the left side of CPU
  drawCapCluster(ctx, cpuX - 18, cpuY, 14, cpuSize, 8);

  // Trace CPU → DIMMs (DRAM bus, this is the hot path for CPU inference)
  const busUtil = blocks.bandwidth.util_pct;
  drawTrace(ctx, [
    { x: cpuX + cpuSize, y: cpuY + cpuSize / 2 },
    { x: dimmX,          y: cpuY + cpuSize / 2 },
  ], busUtil, bottleneck?.target === 'bandwidth', 'DDR5 bus');

  // Empty PCIe slot below — to indicate "no GPU plugged in"
  const pcieY = cpuY + cpuSize + 32;
  const pcieX = x + 60;
  const pcieW = w - 120;
  ctx.fillStyle = PCB.pcie_slot;
  ctx.fillRect(pcieX, pcieY, pcieW, 12);
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.strokeRect(pcieX + 0.5, pcieY + 0.5, pcieW - 1, 11);
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.fillText('PCIe ×16  ·  empty (no discrete GPU)', pcieX + 6, pcieY - 4);
  hits.push({
    x: pcieX, y: pcieY - 10, w: pcieW, h: 28,
    title: 'PCIe slot · empty',
    body: 'No discrete GPU. The CPU and system RAM are doing all the inference work via AVX-512 / VNNI. Memory bandwidth is the ceiling.',
  });

  // Cache hierarchy strip below PCIe
  const cacheY = pcieY + 36;
  const cacheH = 60;
  const cacheX = x + 36;
  const cacheW = w - 72;
  drawCacheStripLowProfile(ctx, cacheX, cacheY, cacheW, cacheH, blocks.cache, hits);

  // DDR bus annotation
  ctx.font = FONT.silk_xs;
  ctx.fillStyle = bottleneck?.target === 'bandwidth' ? PCB.silk_warn : PCB.silk_dim;
  ctx.fillText(
    `DDR5 bus · ${blocks.bandwidth.peak_gbs} GB/s peak · current ${blocks.bandwidth.current_gbs} GB/s (${blocks.bandwidth.util_pct.toFixed(1)}%)`,
    cpuX + cpuSize + 32, cpuY + cpuSize + 14
  );
}

function drawCacheStripLowProfile(ctx, x, y, w, h, cache, hits) {
  // PCB-style cache strip — looks like a row of tiny chips
  ctx.fillStyle = 'rgba(255,255,255,0.02)';
  roundRectPath(ctx, x, y, w, h, 4);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.stroke();

  ctx.font = FONT.silk_xs;
  ctx.fillStyle = PCB.silk_dim;
  ctx.textBaseline = 'top';
  ctx.fillText('CACHE HIERARCHY (on-die)', x + 8, y + 6);

  const items = [];
  if (cache.l1_kb)  items.push({ label: 'L1', value: `${cache.l1_kb} KB`, hint: 'Per-core L1' });
  if (cache.l2_kb)  items.push({ label: 'L2', value: `${cache.l2_kb} KB`, hint: 'Per-core L2' });
  if (cache.l2_mb)  items.push({ label: 'L2', value: `${cache.l2_mb} MB`, hint: 'Shared L2' });
  if (cache.l3_mb)  items.push({ label: 'L3', value: `${cache.l3_mb} MB`, hint: 'CPU L3 shared' });
  if (cache.smem_kb) items.push({ label: 'SMEM', value: `${cache.smem_kb} KB`, hint: 'Per-SM shared memory' });
  if (cache.infinity_cache_mb) items.push({ label: 'IC', value: `${cache.infinity_cache_mb} MB`, hint: 'AMD Infinity Cache' });
  if (cache.slc_mb) items.push({ label: 'SLC', value: `${cache.slc_mb} MB`, hint: 'System Level Cache' });

  if (!items.length) return;
  const itemY = y + 22;
  const itemH = h - 30;
  const itemW = (w - 16) / items.length;
  items.forEach((it, i) => {
    const ix = x + 8 + i * itemW;
    // Chip rect
    ctx.fillStyle = '#101218';
    ctx.fillRect(ix, itemY, itemW - 4, itemH);
    ctx.strokeStyle = 'rgba(96,165,250,0.5)';
    ctx.strokeRect(ix + 0.5, itemY + 0.5, itemW - 5, itemH - 1);
    // Label
    ctx.font = FONT.silk_xs;
    ctx.fillStyle = PCB.mono;
    ctx.textBaseline = 'top';
    ctx.fillText(it.label, ix + 6, itemY + 4);
    ctx.font = FONT.mono;
    ctx.fillStyle = PCB.text;
    ctx.fillText(it.value, ix + 6, itemY + 18);

    hits.push({
      x: ix, y: itemY, w: itemW - 4, h: itemH,
      title: `${it.label} cache`,
      body: `${it.hint}\nSize: ${it.value}\n\nWeight tiles are staged in cache before flowing into the compute units. Cache misses fall back to DRAM at ~10× latency.`,
    });
  });
}

// ── Severity colour ─────────────────────────────────────────────────────────

function severityColor(s) {
  return ({
    CRITICAL: PCB.crit, HIGH: PCB.red, MEDIUM: PCB.amber, LOW: PCB.green, COMPUTE: PCB.blue,
  })[s] ?? PCB.text_dim;
}

// ── Drawing helpers ─────────────────────────────────────────────────────────

function roundRect(ctx, x, y, w, h, r, fill, stroke) {
  roundRectPath(ctx, x, y, w, h, r);
  if (fill)   { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
}

function roundRectPath(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}

function truncate(ctx, text, maxW) {
  if (!text) return '';
  if (ctx.measureText(text).width <= maxW) return text;
  let lo = 0, hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(text.slice(0, mid) + '…').width <= maxW) lo = mid;
    else hi = mid - 1;
  }
  return text.slice(0, lo) + '…';
}

// ── Number formatting ───────────────────────────────────────────────────────

function formatNum(n) {
  if (n == null || isNaN(n)) return '—';
  if (n >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 1 });
  if (n >= 100)  return n.toFixed(0);
  if (n >= 10)   return n.toFixed(1);
  if (n >= 1)    return n.toFixed(2);
  if (n > 0)     return n.toFixed(3);
  return '0';
}

function formatMB(mb) {
  if (mb == null || isNaN(mb)) return '—';
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  if (mb >= 1)    return `${mb.toFixed(0)} MB`;
  if (mb > 0)     return `${(mb * 1024).toFixed(0)} KB`;
  return '0';
}

function formatFlops(n) {
  if (n == null || isNaN(n) || n === 0) return '—';
  if (n >= 1e15) return `${(n / 1e15).toFixed(2)} PF`;
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TF`;
  if (n >= 1e9)  return `${(n / 1e9).toFixed(2)} GF`;
  if (n >= 1e6)  return `${(n / 1e6).toFixed(2)} MF`;
  if (n >= 1e3)  return `${(n / 1e3).toFixed(1)} KF`;
  return `${n.toFixed(0)} F`;
}
