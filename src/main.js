import './style.css';
import { modelCeilingReport } from './engine/modelCeiling.js';
import { rooflineReport } from './engine/roofline.js';
import { simdProfile } from './engine/simdProfile.js';
import { classifyBottlenecks, tuningRecommendations, nitrousStackAnalysis } from './engine/bottleneckClassifier.js';
import { systemViewSpec } from './engine/systemView.js';
import { renderSystemView } from './system_view_renderer.js';
import { renderLabView, wireLabTelemetry } from './labView.js';

let HW_DATABASE = {};
let HW_CATEGORIES = {};
let LAB_CONFIG = null;

let currentResults = null;
let selectedRecs = new Set();

function getConfig() {
  return {
    heads: parseInt(document.getElementById('cfg-heads').value) || 8,
    layers: parseInt(document.getElementById('cfg-layers').value) || 6,
    d_model: parseInt(document.getElementById('cfg-dmodel').value) || 256,
    ff_ratio: parseFloat(document.getElementById('cfg-ffratio').value) || 4,
    vocab_size: parseInt(document.getElementById('cfg-vocab').value) || 32000,
    precision: document.getElementById('cfg-precision').value || 'fp16',
    seq_len: parseInt(document.getElementById('cfg-seqlen').value) || 512,
    batch_size: parseInt(document.getElementById('cfg-batch').value) || 1,
  };
}

function getHW() {
  const id = document.getElementById('cfg-hardware').value;
  return HW_DATABASE[id] || Object.values(HW_DATABASE)[0];
}

function runDyno() {
  const config = getConfig();
  const hw = getHW();
  const model = modelCeilingReport(config, hw);
  const roofline = rooflineReport(config, hw);
  const simd = simdProfile(config, hw);
  const bottlenecks = classifyBottlenecks(config, hw, model, roofline, simd);
  const recs = tuningRecommendations(config, hw, model, roofline, simd, bottlenecks);
  const systemSpec = systemViewSpec(config, hw, model, roofline, simd, bottlenecks);
  currentResults = { config, hw, model, roofline, simd, bottlenecks, recs, systemSpec };
  selectedRecs.clear();
  renderResults();
}

function colorForPct(pct) {
  if (pct < 30) return 'red';
  if (pct < 60) return 'amber';
  if (pct < 85) return 'blue';
  return 'green';
}

function severityColor(s) {
  return { CRITICAL: '#dc2626', HIGH: '#ef4444', MEDIUM: '#f59e0b', LOW: '#10b981', COMPUTE: '#3b82f6' }[s] || '#8fa3c0';
}

function drawKVChart(curve, vram_gb) {
  const canvas = document.getElementById('kv-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.offsetWidth; const H = canvas.offsetHeight;
  canvas.width = W; canvas.height = H;
  ctx.clearRect(0, 0, W, H);
  const vram_mb = vram_gb * 1024;
  const maxY = Math.max(vram_mb, curve[curve.length - 1].kv_cache_mb * 1.1);
  const pad = { t: 10, r: 10, b: 28, l: 52 };
  const cw = W - pad.l - pad.r; const ch = H - pad.t - pad.b;
  const toX = i => pad.l + (i / (curve.length - 1)) * cw;
  const toY = v => pad.t + ch - (v / maxY) * ch;

  // VRAM ceiling line
  if (vram_gb > 0) {
    const cy = toY(vram_mb);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(239,68,68,0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, cy); ctx.lineTo(W - pad.r, cy); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#f87171'; ctx.font = '10px JetBrains Mono';
    ctx.fillText(`VRAM ${vram_gb}GB`, W - pad.r - 60, cy - 4);
  }

  // KV curve fill
  const grad = ctx.createLinearGradient(0, pad.t, 0, H - pad.b);
  grad.addColorStop(0, 'rgba(59,130,246,0.3)');
  grad.addColorStop(1, 'rgba(59,130,246,0.02)');
  ctx.beginPath();
  ctx.moveTo(toX(0), H - pad.b);
  curve.forEach((pt, i) => ctx.lineTo(toX(i), toY(pt.kv_cache_mb)));
  ctx.lineTo(toX(curve.length - 1), H - pad.b);
  ctx.closePath(); ctx.fillStyle = grad; ctx.fill();

  // KV line
  ctx.beginPath();
  ctx.strokeStyle = '#3b82f6'; ctx.lineWidth = 2;
  curve.forEach((pt, i) => i === 0 ? ctx.moveTo(toX(i), toY(pt.kv_cache_mb)) : ctx.lineTo(toX(i), toY(pt.kv_cache_mb)));
  ctx.stroke();

  // X axis labels
  ctx.fillStyle = '#4a6080'; ctx.font = '9px Inter'; ctx.textAlign = 'center';
  curve.forEach((pt, i) => {
    if (i % 2 === 0) ctx.fillText(pt.seq_len, toX(i), H - 6);
  });
  ctx.textAlign = 'right'; ctx.font = '9px JetBrains Mono';
  [0, 0.25, 0.5, 0.75, 1].forEach(f => {
    const v = maxY * f; const y = toY(v);
    ctx.fillStyle = '#4a6080';
    ctx.fillText(v >= 1024 ? `${(v/1024).toFixed(1)}G` : `${v.toFixed(0)}M`, pad.l - 4, y + 3);
  });
}

function renderResults() {
  const area = document.getElementById('results');
  if (!currentResults) { area.innerHTML = emptyState(); return; }
  const { config, hw, model, roofline, simd, bottlenecks, recs } = currentResults;

  const primary = bottlenecks[0] || {};
  const secondary = bottlenecks.slice(1);

  area.innerHTML = `
    ${tabs()}
    <div id="tab-overview" class="tab-pane">
      ${archPanel(model, config, hw)}
      ${rooflinePanel(roofline, hw)}
      ${bottleneckPanel(primary, secondary, roofline)}
    </div>
    <div id="tab-system" class="tab-pane" style="display:none">${systemViewPanel()}</div>
    <div id="tab-simd" class="tab-pane" style="display:none">${simdPanel(simd)}</div>
    <div id="tab-tuning" class="tab-pane" style="display:none">${tuningPanel(recs)}</div>
    <div id="tab-circuits" class="tab-pane" style="display:none">${circuitPanel(model)}</div>
    <div id="tab-lab" class="tab-pane" style="display:none"><div id="lab-view-wrap" style="padding:4px 0">${renderLabView(LAB_CONFIG, HW_DATABASE)}</div></div>
  `;

  // wire tabs
  area.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      area.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      area.querySelectorAll('.tab-pane').forEach(p => p.style.display = 'none');
      btn.classList.add('active');
      document.getElementById('tab-' + btn.dataset.tab).style.display = '';
      if (btn.dataset.tab === 'system') {
        requestAnimationFrame(() => paintSystemView());
      }
      if (btn.dataset.tab === 'lab') {
        const labWrap = document.getElementById('lab-view-wrap');
        if (labWrap) wireLabTelemetry(labWrap);
      }
    });
  });

  // wire rec cards
  area.querySelectorAll('.rec-card').forEach(card => {
    card.addEventListener('click', () => {
      const id = card.dataset.id;
      if (selectedRecs.has(id)) selectedRecs.delete(id);
      else selectedRecs.add(id);
      card.classList.toggle('selected');
      renderNitrous();
    });
  });

  requestAnimationFrame(() => {
    if (model.kv_curve) drawKVChart(model.kv_curve, hw.vram_gb);
  });
}

function renderNitrous() {
  const wrap = document.getElementById('nitrous-wrap');
  if (!wrap || !currentResults) return;
  const sel = currentResults.recs.filter(r => selectedRecs.has(r.id));
  if (!sel.length) { wrap.innerHTML = ''; return; }
  const strains = nitrousStackAnalysis(sel, currentResults.config, currentResults.hw, currentResults.model);
  wrap.innerHTML = strains.length
    ? `<div style="margin-top:12px"><div class="section-title" style="color:#f87171">⚡ Nitrous Stack — Strain Analysis</div>${strains.map(s => `<div class="nitrous-strain ${s.level}"><div class="nitrous-label">${s.label}</div>${s.detail}</div>`).join('')}</div>`
    : `<div style="margin-top:10px;padding:10px;border-radius:6px;background:rgba(16,185,129,0.06);border:1px solid rgba(16,185,129,0.2);font-size:12px;color:#6ee7b7">✓ No critical strain interactions detected for the selected combination.</div>`;
}

function tabs() {
  return `<div class="tab-bar">
    ${[['overview','Overview'],['system','System View'],['simd','SIMD'],['tuning','Tuning'],['circuits','Circuits'],['lab','🔬 My Lab']].map(([t,l],i) =>
      `<button class="tab-btn${i===0?' active':''}" data-tab="${t}">${l}</button>`).join('')}
  </div>`;
}

function emptyState() {
  return `<div class="empty-state">
    <div class="empty-icon">⚡</div>
    <div class="empty-title">Configure your model and hardware</div>
    <div class="empty-sub">Set your architecture parameters and select your hardware, then click Run Dyno to see first-principles analysis — no guesswork, no folklore.</div>
  </div>`;
}

function statCard(label, value, sub='', cls='') {
  return `<div class="stat-card ${cls}"><div class="stat-card-label">${label}</div><div class="stat-card-value">${value}</div>${sub?`<div class="stat-card-sub">${sub}</div>`:''}</div>`;
}

function progressRow(label, pct, color='blue') {
  return `<div class="progress-row"><span class="progress-label">${label}</span><div class="progress-bar-wrap"><div class="progress-bar-fill ${color}" style="width:${Math.min(100,pct)}%"></div></div><span class="progress-val">${pct}%</span></div>`;
}

function archPanel(model, config, hw) {
  const a = model.tensor_core_alignment;
  const alignBlock = a ? (a.aligned
    ? `<div class="alignment-ok">✓ ${a.note}</div>`
    : `<div class="alignment-warning">⚠ ${a.note}</div>`) : '';

  return `<div class="panel" style="margin-bottom:16px">
    <div class="panel-header"><span class="panel-icon">🏗</span><span class="panel-title">Architecture</span>
    <span class="panel-badge badge-info">${model.param_count_readable}</span></div>
    <div class="panel-body">
      <div class="stat-grid stat-grid-3" style="margin-bottom:12px">
        ${statCard('Parameters', model.param_count_readable, '', 'stat-card-accent')}
        ${statCard('Model RAM', model.model_mem_mb + ' MB', config.precision.toUpperCase())}
        ${statCard('KV Cache', model.kv_cache_mb + ' MB', `seq ${config.seq_len}`)}
      </div>
      <div class="stat-grid stat-grid-3" style="margin-bottom:12px">
        ${statCard('Total Memory', model.total_mem_mb + ' MB', hw.vram_gb>0?`of ${hw.vram_gb*1024}MB VRAM`:'')}
        ${statCard('FLOPs/token', model.flops_per_token_readable, 'forward pass')}
        ${statCard('d_head', (config.d_model/config.heads).toFixed(1)+'d', `${config.heads}h × this`)}
      </div>
      ${alignBlock}
      <div class="section-title" style="margin-top:14px">KV Cache Growth (MB vs Sequence Length)</div>
      <div class="kv-chart-wrap"><canvas id="kv-canvas" class="kv-chart"></canvas></div>
    </div>
  </div>`;
}

function rooflinePanel(r, hw) {
  const utilColor = colorForPct(r.compute_utilization_pct);
  const bwColor = r.bound_by === 'BANDWIDTH' ? 'amber' : 'blue';
  return `<div class="panel" style="margin-bottom:16px">
    <div class="panel-header"><span class="panel-icon">📐</span><span class="panel-title">Roofline</span>
    <span class="panel-badge ${r.bound_by==='COMPUTE'?'badge-ok':'badge-warn'}">${r.bound_by} BOUND</span></div>
    <div class="panel-body">
      <div class="stat-grid" style="margin-bottom:12px">
        ${statCard('Arith. Intensity', r.arithmetic_intensity + ' F/B', `ridge: ${r.ridge_point} F/B`)}
        ${statCard('Compute Util', r.compute_utilization_pct + '%', `of ${hw.fp16_tflops} TFLOPS`, r.compute_utilization_pct<30?'stat-card-warn':'')}
      </div>
      ${progressRow('Compute Utilization', r.compute_utilization_pct, utilColor)}
      ${progressRow('HW Efficiency', r.hardware_efficiency_pct, 'blue')}
      <div class="divider"></div>
      <div class="stat-card-label" style="margin-bottom:6px">Thermal Signature Prediction</div>
      <div style="font-size:12px;color:var(--text-secondary);line-height:1.6">${r.thermal_signature.explanation}</div>
      <div class="thermal-tell">🌡 ${r.thermal_signature.thermal_tell}</div>
    </div>
  </div>`;
}

function bottleneckPanel(primary, secondary, roofline) {
  const sc = primary.severity === 'COMPUTE' ? 'COMPUTE' : primary.severity;
  return `<div class="panel">
    <div class="panel-header"><span class="panel-icon">🔍</span><span class="panel-title">Bottleneck — The Reveal</span></div>
    <div class="panel-body">
      ${primary.label ? `
      <div class="bottleneck-primary ${sc}">
        <div class="bottleneck-type-label" style="color:${severityColor(sc)}">${primary.severity} · ${primary.type}</div>
        <div class="bottleneck-name">${primary.label}</div>
        <div class="bottleneck-detail">${primary.detail}</div>
      </div>` : '<div class="bottleneck-detail">Run Dyno to see analysis.</div>'}
      ${secondary.map(b => `<div class="bottleneck-secondary"><div class="bottleneck-secondary-label" style="color:${severityColor(b.severity)}">${b.severity} — ${b.label}</div><div class="bottleneck-secondary-detail">${b.detail.substring(0,120)}…</div></div>`).join('')}
      <div class="thermal-tell" style="margin-top:12px">🌡 ${roofline.thermal_signature?.thermal_tell || ''}</div>
    </div>
  </div>`;
}

function simdPanel(simd) {
  const getClass = g => g >= 10 ? 'simd-gain-high' : g >= 5 ? 'simd-gain-medium' : 'simd-gain-low';
  return `<div class="panel">
    <div class="panel-header"><span class="panel-icon">⚡</span><span class="panel-title">SIMD Parallelism Profile</span>
    <span class="panel-badge badge-info">${simd.composite_speedup}× composite</span></div>
    <div class="panel-body">
      <div class="stat-grid" style="margin-bottom:14px">
        ${statCard('Composite Speedup', simd.composite_speedup + '×', `vs ${simd.theoretical_max_speedup}× theoretical`)}
        ${statCard('SIMD Efficiency', simd.simd_efficiency_pct + '%', 'Amdahl ceiling')}
      </div>
      <table class="simd-table">
        <thead><tr><th>Operation</th><th>% FLOPs</th><th>SIMD Gain</th><th>Parallel</th><th>Note</th></tr></thead>
        <tbody>
          ${simd.operations.map(op => `<tr>
            <td>${op.label}</td>
            <td class="mono">${op.flop_fraction}%</td>
            <td><span class="simd-gain-pill ${getClass(op.simd_gain)}">${op.simd_gain}×</span></td>
            <td>${op.parallelizable ? '✓' : '<span class="not-parallel">Sequential</span>'}</td>
            <td style="font-size:11px;color:var(--text-muted)">${op.note.substring(0,80)}…</td>
          </tr>`).join('')}
        </tbody>
      </table>
      ${simd.sequential_bottleneck ? `
      <div class="divider"></div>
      <div class="bottleneck-secondary">
        <div class="bottleneck-secondary-label" style="color:var(--warning)">Sequential Bottleneck: ${simd.sequential_bottleneck.label}</div>
        <div class="bottleneck-secondary-detail">${simd.sequential_bottleneck.note}</div>
      </div>` : ''}
      ${simd.flash_attention_recommendation ? `
      <div style="margin-top:10px;padding:12px;border-radius:8px;background:rgba(59,130,246,0.06);border:1px solid rgba(59,130,246,0.2)">
        <div style="font-size:12px;font-weight:700;color:var(--accent);margin-bottom:4px">Flash Attention Recommendation</div>
        <div style="font-size:12px;color:var(--text-secondary)">${simd.flash_attention_recommendation.reason}</div>
      </div>` : ''}
    </div>
  </div>`;
}

function tuningPanel(recs) {
  return `<div class="panel">
    <div class="panel-header"><span class="panel-icon">🔧</span><span class="panel-title">Tuning Recommendations</span>
    <span class="panel-badge badge-info">Click to stack</span></div>
    <div class="panel-body">
      <div style="font-size:12px;color:var(--text-muted);margin-bottom:12px">Select multiple to run Nitrous Stack analysis — predicts strain before you apply.</div>
      ${recs.map(r => `
      <div class="rec-card priority-${r.priority}${r.must_do_first?' must-first':''}" data-id="${r.id}">
        <div class="rec-header">
          <div class="rec-name">${r.must_do_first ? '🚨 ' : ''}${r.label}</div>
          <span class="rec-priority ${r.priority}">${r.priority}</span>
        </div>
        <div class="rec-gain">↑ ${r.predicted_gain}</div>
        <div class="rec-detail">${r.detail}</div>
        <div class="rec-meta">
          <div class="rec-meta-item"><strong>Circuit impact:</strong> ${r.circuit_impact}</div>
          <div class="rec-meta-item"><strong>Component:</strong> ${r.component_stressed}</div>
        </div>
        <div class="rec-risk ${r.failure_risk.split(' ')[0]}">⚠ Risk: ${r.failure_risk}</div>
      </div>`).join('')}
      <div id="nitrous-wrap"></div>
    </div>
  </div>`;
}

function circuitPanel(model) {
  const c = model.circuit_capacity;
  if (!c) return '<div class="panel"><div class="panel-body">No circuit data.</div></div>';
  return `<div class="panel">
    <div class="panel-header"><span class="panel-icon">🧠</span><span class="panel-title">Circuit Capacity (Heuristic)</span>
    <span class="panel-badge badge-warn">Theoretical estimates</span></div>
    <div class="panel-body">
      <div class="stat-grid stat-grid-3" style="margin-bottom:14px">
        ${statCard('d_head', c.d_head + 'd', 'per head dimension')}
        ${statCard('Rel. Types/Layer', '~' + c.rel_types_per_layer, 'heuristic max')}
        ${statCard('Reasoning Hops', c.reasoning_hops, 'layer depth')}
      </div>
      <div class="stat-grid" style="margin-bottom:14px">
        ${statCard('FFN Capacity', c.ffn_capacity_label, 'intermediate feature space')}
        ${statCard('Interpretability', c.interpretability, 'mechanistic analysis')}
      </div>
      <div class="section-title">Notes</div>
      ${c.notes.map(n => `<div class="circuit-note">${n}</div>`).join('')}
      <div class="circuit-disclaimer">⚠ ${c.disclaimer}</div>
    </div>
  </div>`;
}

function systemViewPanel() {
  return `<div class="panel system-view-panel">
    <div class="panel-header">
      <span class="panel-icon">🛠</span>
      <span class="panel-title">System View — Pipeline · Topology · Bandwidth</span>
      <span class="panel-badge badge-info">live · click any block</span>
    </div>
    <div class="panel-body" style="padding:0">
      <div class="system-view-wrap">
        <canvas id="system-canvas" class="system-canvas"></canvas>
        <div id="system-tooltip" class="system-tooltip" style="display:none"></div>
      </div>
      <div class="system-view-legend">
        <span class="legend-dot" style="background:#3b82f6"></span> compute
        <span class="legend-dot" style="background:#f59e0b"></span> memory
        <span class="legend-dot" style="background:#06b6d4"></span> cache
        <span class="legend-dot" style="background:#8b5cf6"></span> neural engine
        <span style="margin-left:auto;color:var(--text-mute);font-size:11px">
          Bars: <span style="color:var(--text-dim)">theoretical</span> ·
          <span style="color:#3b82f6">effective</span> ·
          <span style="color:#10b981">current load</span>
        </span>
      </div>
    </div>
  </div>`;
}

let _systemHitboxes = [];
let _systemResizeObserver = null;

function paintSystemView() {
  if (!currentResults?.systemSpec) return;
  const canvas = document.getElementById('system-canvas');
  if (!canvas) return;
  const { hitboxes } = renderSystemView(canvas, currentResults.systemSpec);
  _systemHitboxes = hitboxes;
  attachSystemViewInteractions(canvas);
}

function attachSystemViewInteractions(canvas) {
  if (canvas._dynoWired) return;
  canvas._dynoWired = true;

  const tooltip = document.getElementById('system-tooltip');
  const wrap = canvas.parentElement;

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    // Iterate from end (most-specific drawn last) to find smallest containing box
    let hit = null;
    for (let i = _systemHitboxes.length - 1; i >= 0; i--) {
      const b = _systemHitboxes[i];
      if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
        if (!hit || (b.w * b.h) < (hit.w * hit.h)) hit = b;
      }
    }
    if (hit && (hit.title || hit.body)) {
      tooltip.style.display = 'block';
      tooltip.innerHTML =
        `<div class="tt-title">${escapeHtml(hit.title || '')}</div>` +
        (hit.body ? `<div class="tt-body">${escapeHtml(hit.body).replace(/\n/g, '<br>')}</div>` : '');
      const wRect = wrap.getBoundingClientRect();
      let tx = e.clientX - wRect.left + 14;
      let ty = e.clientY - wRect.top + 14;
      const ttW = tooltip.offsetWidth;
      const ttH = tooltip.offsetHeight;
      if (tx + ttW > wRect.width - 8)  tx = e.clientX - wRect.left - ttW - 14;
      if (ty + ttH > wRect.height - 8) ty = e.clientY - wRect.top  - ttH - 14;
      tooltip.style.left = tx + 'px';
      tooltip.style.top  = ty + 'px';
    } else {
      tooltip.style.display = 'none';
    }
  });
  canvas.addEventListener('mouseleave', () => { tooltip.style.display = 'none'; });

  // Re-render on container resize
  if (_systemResizeObserver) _systemResizeObserver.disconnect();
  _systemResizeObserver = new ResizeObserver(() => paintSystemView());
  _systemResizeObserver.observe(canvas.parentElement);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

function buildHWOptions() {
  const sel = document.getElementById('cfg-hardware');
  // Group by category
  const grouped = {};
  Object.values(HW_DATABASE).forEach(hw => {
    if (!grouped[hw.category]) grouped[hw.category] = [];
    grouped[hw.category].push(hw);
  });
  const catOrder = ['consumer','prosumer','datacenter','cpu'];
  catOrder.forEach(cat => {
    if (!grouped[cat]) return;
    const grp = document.createElement('optgroup');
    grp.label = HW_CATEGORIES[cat] || cat;
    grouped[cat].forEach(hw => {
      const opt = document.createElement('option');
      opt.value = hw.id;
      opt.textContent = hw.name;
      if (hw.id.includes('3090') && !hw.id.includes('ti')) opt.selected = true;
      grp.appendChild(opt);
    });
    sel.appendChild(grp);
  });
}

function initSliders() {
  [['cfg-seqlen','seqlen-val'],['cfg-batch','batch-val']].forEach(([sid, vid]) => {
    const s = document.getElementById(sid);
    const v = document.getElementById(vid);
    if (s && v) s.addEventListener('input', () => { v.textContent = s.value; });
  });
}

async function mount() {
  document.getElementById('app').innerHTML = `
    <header class="hero">
      <div class="hero-inner">
        <a class="logo" href="#">
          <div class="logo-icon">⚡</div>
          <div class="logo-text">
            <span class="logo-name">Model Dyno</span>
            <span class="logo-sub">ML Hardware Diagnostic</span>
          </div>
        </a>
        <span class="hero-tagline">Stop guessing. Start knowing.</span>
      </div>
    </header>
    <div class="main-layout">
      <aside class="sidebar">
        <div class="panel">
          <div class="panel-header"><span class="panel-icon">🏗</span><span class="panel-title">Architecture</span></div>
          <div class="panel-body">
            <div class="section-title">Model Config</div>
            <div class="form-row">
              <div class="form-group">
                <label class="form-label" for="cfg-heads">Heads</label>
                <input type="number" id="cfg-heads" value="8" min="1" max="128" />
              </div>
              <div class="form-group">
                <label class="form-label" for="cfg-layers">Layers</label>
                <input type="number" id="cfg-layers" value="6" min="1" max="128" />
              </div>
            </div>
            <div class="form-row">
              <div class="form-group">
                <label class="form-label" for="cfg-dmodel">d_model</label>
                <input type="number" id="cfg-dmodel" value="256" min="32" max="16384" step="32" />
              </div>
              <div class="form-group">
                <label class="form-label" for="cfg-ffratio">FF Ratio</label>
                <input type="number" id="cfg-ffratio" value="4" min="1" max="16" step="0.5" />
              </div>
            </div>
            <div class="form-group">
              <label class="form-label" for="cfg-vocab">Vocab Size</label>
              <input type="number" id="cfg-vocab" value="32000" min="256" max="256000" step="1000" />
            </div>
            <div class="section-title">Precision &amp; Runtime</div>
            <div class="form-group">
              <label class="form-label" for="cfg-precision">Precision</label>
              <select id="cfg-precision">
                <option value="fp32">FP32 (4 bytes)</option>
                <option value="fp16" selected>FP16 (2 bytes)</option>
                <option value="bf16">BF16 (2 bytes)</option>
                <option value="int8">INT8 (1 byte)</option>
                <option value="int4">INT4 (0.5 byte)</option>
              </select>
            </div>
            <div class="form-group">
              <label class="form-label">Sequence Length</label>
              <div class="slider-wrap">
                <input type="range" id="cfg-seqlen" min="64" max="8192" step="64" value="512" />
                <span class="slider-val" id="seqlen-val">512</span>
              </div>
            </div>
            <div class="form-group">
              <label class="form-label">Batch Size</label>
              <div class="slider-wrap">
                <input type="range" id="cfg-batch" min="1" max="64" step="1" value="1" />
                <span class="slider-val" id="batch-val">1</span>
              </div>
            </div>
            <div class="section-title">Hardware</div>
            <div class="form-group">
              <label class="form-label" for="cfg-hardware">Target Hardware</label>
              <select id="cfg-hardware"></select>
            </div>
            <button class="btn-run" id="run-btn">⚡ Run Dyno</button>
          </div>
        </div>
      </aside>
      <main class="results-area" id="results">${emptyState()}</main>
    </div>`;

  buildHWOptions();
  initSliders();
  document.getElementById('run-btn').addEventListener('click', runDyno);
  // Auto-run with defaults
  runDyno();
}

// Bootstrap
(async () => {
  try {
    const [hwRes, labRes] = await Promise.all([
      fetch('/hw_database.json'),
      fetch('/lab_config.json'),
    ]);
    const hwData = await hwRes.json();
    HW_DATABASE = hwData.hardware;
    HW_CATEGORIES = hwData.categories;
    LAB_CONFIG = await labRes.json();
  } catch(e) {
    console.warn('Failed to load data files:', e);
  }
  await mount();
})();
