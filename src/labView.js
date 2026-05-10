/**
 * Model Dyno — Lab View
 * Renders a fleet-level view of a real ML lab, applying
 * full Dyno analysis to each station's current workload.
 *
 * Each node card shows:
 * - Hardware identity + health status (active / stalled / degraded)
 * - Current workload and model config
 * - Full Model Dyno analysis (param count, bottleneck, utilization)
 * - Key insight: "what Model Dyno reveals about this station"
 */

import { modelCeilingReport } from './engine/modelCeiling.js';
import { rooflineReport } from './engine/roofline.js';
import { simdProfile } from './engine/simdProfile.js';
import { classifyBottlenecks, tuningRecommendations } from './engine/bottleneckClassifier.js';
import { systemViewSpec } from './engine/systemView.js';
import { renderSystemView } from './system_view_renderer.js';

// Stored per-node system specs for deferred canvas rendering after DOM insert
export let _labNodeSpecs = {};

const STATUS_META = {
  active:   { label: 'Active',    color: '#10b981', dot: '🟢' },
  stalled:  { label: 'Stalled',   color: '#ef4444', dot: '🔴' },
  degraded: { label: 'Degraded',  color: '#f59e0b', dot: '🟡' },
  idle:     { label: 'Idle',      color: '#4a6080', dot: '⚪' },
};

const ROLE_META = {
  lead_agent:      { label: 'Lead Orchestrator', icon: '👑' },
  compute_worker:  { label: 'GPU Trainer',       icon: '⚡' },
  inference_server:{ label: 'Inference Server',  icon: '🔮' },
  storage:         { label: 'Storage / Comms',   icon: '🗄️' },
};

const VENDOR_COLOR = {
  NVIDIA: '#76b900',
  Apple:  '#aaaaaa',
  AMD:    '#ed1c24',
  Intel:  '#0071c5',
  CPU:    '#8b5cf6',
};

function vendorBadgeStyle(vendor) {
  const c = VENDOR_COLOR[vendor] || '#666';
  return `background:rgba(${hexToRgb(c)},0.15);color:${c};border:1px solid rgba(${hexToRgb(c)},0.3)`;
}

function hexToRgb(hex) {
  const r = parseInt(hex.slice(1,3),16);
  const g = parseInt(hex.slice(3,5),16);
  const b = parseInt(hex.slice(5,7),16);
  return `${r},${g},${b}`;
}

function progressBar(pct, color='#3b82f6', height=6) {
  const grad = {
    '#3b82f6': 'linear-gradient(90deg,#3b82f6,#06b6d4)',
    '#10b981': 'linear-gradient(90deg,#10b981,#34d399)',
    '#f59e0b': 'linear-gradient(90deg,#f59e0b,#fcd34d)',
    '#ef4444': 'linear-gradient(90deg,#ef4444,#f87171)',
  }[color] || `linear-gradient(90deg,${color},${color})`;
  return `<div style="height:${height}px;background:rgba(255,255,255,0.05);border-radius:${height/2}px;overflow:hidden;margin-top:4px">
    <div style="height:100%;width:${Math.min(100,pct)}%;background:${grad};border-radius:${height/2}px;transition:width 0.8s ease"></div>
  </div>`;
}

function utilizationColor(pct) {
  if (pct < 30) return '#ef4444';
  if (pct < 60) return '#f59e0b';
  return '#10b981';
}

function boundBadge(bound_by) {
  return bound_by === 'COMPUTE'
    ? `<span style="font-size:10px;font-weight:700;padding:2px 7px;border-radius:99px;background:rgba(16,185,129,0.15);color:#10b981">COMPUTE BOUND</span>`
    : `<span style="font-size:10px;font-weight:700;padding:2px 7px;border-radius:99px;background:rgba(245,158,11,0.15);color:#f59e0b">BANDWIDTH BOUND</span>`;
}

function miniMeter(label, value, unit, max, color='#3b82f6') {
  const pct = Math.min(100, (value / max) * 100);
  return `<div style="margin-bottom:8px">
    <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--text-secondary,#8fa3c0);margin-bottom:2px">
      <span>${label}</span>
      <span style="font-family:'JetBrains Mono',monospace;color:#f0f4ff">${value} ${unit}</span>
    </div>
    ${progressBar(pct, color, 4)}
  </div>`;
}

/**
 * Run full Dyno analysis on a node's current model config + hardware.
 */
function analyzeNode(node, hw) {
  if (!node.current_workload?.model_config || !hw) return null;
  const config = node.current_workload.model_config;
  try {
    const model = modelCeilingReport(config, hw);
    const roofline = rooflineReport(config, hw);
    const simd = simdProfile(config, hw);
    const bottlenecks = classifyBottlenecks(config, hw, model, roofline, simd);
    const recs = tuningRecommendations(config, hw, model, roofline, simd, bottlenecks);
    const sysSpec = systemViewSpec(config, hw, model, roofline, simd, bottlenecks);
    return { model, roofline, simd, bottlenecks, recs, sysSpec };
  } catch(e) {
    console.warn('analyzeNode error', e);
    return null;
  }
}

/**
 * Generate the key "reveal" insight for a node — the most important thing
 * Model Dyno surfaces about this specific station.
 */
function keyInsight(node, hw, analysis) {
  if (!analysis) {
    if (node.status === 'stalled') return `🔴 Node offline — ${node.notes?.split('.')[0] || 'unreachable'}.`;
    if (node.status === 'degraded') return `🟡 ${node.notes?.split('.')[0] || 'Degraded state'}.`;
    return 'No model workload — storage/comms node.';
  }
  const { roofline, simd, bottlenecks, model } = analysis;
  const primary = bottlenecks[0];
  const phase = node.current_workload?.phase || '';

  // Training-specific insight
  if (phase === 'training') {
    const util = roofline.compute_utilization_pct;
    if (roofline.bound_by === 'BANDWIDTH') {
      return `Training is memory bandwidth bound (${util}% compute util). Tensor cores are ${(100-util).toFixed(0)}% idle waiting for data. Batch size ${node.current_workload.model_config.batch_size} leaves significant throughput on the table — increase to 32+ to close the gap.`;
    }
    return `Excellent compute utilization at ${util}% — ${hw.name} is well-matched to this training workload. Primary opportunity: ${recs[0]?.label || 'Flash Attention'} for further gains.`;
  }

  // Inference-specific
  if (phase === 'inference') {
    if (hw.unified_memory) {
      return `UMA advantage: no CPU→GPU transfer overhead. ${hw.name} at batch_size=1 is disproportionately fast vs discrete GPUs — this is the right hardware for low-latency inference.`;
    }
  }

  // Stalled
  if (node.status === 'stalled') {
    const potential = analysis ? `At this model config, ${hw.name} could deliver ~${(hw.fp16_tflops * hw.efficiency_coefficient * 0.3).toFixed(0)} effective TFLOPS when unblocked.` : '';
    return `Node stalled — capacity wasted. ${potential}`;
  }

  // General bottleneck reveal
  if (primary) {
    return `${primary.severity}: ${primary.label}. ${primary.detail?.substring(0, 120)}…`;
  }

  return `${model.param_count_readable} model on ${hw.name} — ${roofline.compute_utilization_pct}% theoretical utilization.`;
}

function renderNodeCard(node, hw, analysis) {
  const status = STATUS_META[node.status] || STATUS_META.idle;
  const role = ROLE_META[node.role] || { label: node.role, icon: '🖥' };
  const workload = node.current_workload;
  const hasAnalysis = !!analysis;
  const insight = keyInsight(node, hw, analysis);

  // Dyno numbers
  let dynoBlock = '';
  if (hasAnalysis) {
    const { model, roofline, simd } = analysis;
    const primary = analysis.bottlenecks[0];
    const utilColor = utilizationColor(roofline.compute_utilization_pct);
    const topRec = analysis.recs[0];

    dynoBlock = `
      <div style="border-top:1px solid rgba(255,255,255,0.06);margin-top:14px;padding-top:14px">
        <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#4a6080;margin-bottom:10px">⚡ Dyno Analysis</div>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:12px">
          <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:8px;padding:8px 10px">
            <div style="font-size:9px;color:#4a6080;text-transform:uppercase;letter-spacing:0.07em">Params</div>
            <div style="font-size:16px;font-weight:800;font-family:'JetBrains Mono',monospace;color:#f0f4ff">${model.param_count_readable}</div>
          </div>
          <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:8px;padding:8px 10px">
            <div style="font-size:9px;color:#4a6080;text-transform:uppercase;letter-spacing:0.07em">Compute</div>
            <div style="font-size:16px;font-weight:800;font-family:'JetBrains Mono',monospace;color:${utilColor}">${roofline.compute_utilization_pct}%</div>
          </div>
          <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:8px;padding:8px 10px">
            <div style="font-size:9px;color:#4a6080;text-transform:uppercase;letter-spacing:0.07em">SIMD</div>
            <div style="font-size:16px;font-weight:800;font-family:'JetBrains Mono',monospace;color:#7dd3fc">${simd.composite_speedup}×</div>
          </div>
        </div>
        ${miniMeter('Compute util', roofline.compute_utilization_pct, '%', 100, utilColor)}
        ${miniMeter('VRAM used', model.total_mem_mb.toFixed(0), 'MB', hw.vram_gb > 0 ? hw.vram_gb * 1024 : 65536, '#8b5cf6')}
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px">
          ${boundBadge(roofline.bound_by)}
          <span style="font-size:11px;color:#4a6080">AI: ${roofline.arithmetic_intensity} F/B</span>
        </div>
        ${primary ? `
        <div style="padding:8px 10px;border-radius:6px;border:1px solid rgba(255,255,255,0.06);background:rgba(0,0,0,0.2);font-size:11px;color:#8fa3c0;margin-bottom:8px">
          <span style="font-weight:700;color:#f0f4ff">Primary bottleneck:</span> ${primary.label}
        </div>` : ''}
        ${topRec ? `
        <div style="padding:8px 10px;border-radius:6px;background:rgba(59,130,246,0.06);border:1px solid rgba(59,130,246,0.15);font-size:11px;color:#7dd3fc">
          <span style="font-weight:700">Top rec:</span> ${topRec.label} — <span style="color:#10b981">${topRec.predicted_gain}</span>
        </div>` : ''}
      </div>`;
  } else if (node.status === 'stalled' || node.status === 'degraded') {
    dynoBlock = `
      <div style="border-top:1px solid rgba(255,255,255,0.06);margin-top:14px;padding-top:12px">
        <div style="padding:10px 12px;border-radius:6px;background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.2);font-size:12px;color:#fca5a5">
          ${node.status === 'stalled' ? '🔴 Node unreachable — capacity offline' : '🟡 Node degraded — partial function'}
          <div style="margin-top:6px;font-size:11px;color:#8fa3c0">${node.notes}</div>
        </div>
      </div>`;
  }

  // Workload config mini-display
  let configBlock = '';
  if (workload?.model_config) {
    const c = workload.model_config;
    configBlock = `
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px">
        ${[
          [`${c.heads}h`, 'Heads'],
          [`${c.layers}L`, 'Layers'],
          [`${c.d_model}d`, 'd_model'],
          [`×${c.ff_ratio}`, 'FF'],
          [c.precision?.toUpperCase(), 'Prec'],
          [`seq${c.seq_len}`, 'Seq'],
          [`bs${c.batch_size}`, 'Batch'],
        ].map(([val, lbl]) => `
          <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:5px;padding:3px 8px;text-align:center">
            <div style="font-size:12px;font-weight:700;font-family:'JetBrains Mono',monospace;color:#7dd3fc">${val}</div>
            <div style="font-size:9px;color:#4a6080;text-transform:uppercase;letter-spacing:0.06em">${lbl}</div>
          </div>`).join('')}
      </div>`;
  }

  const hwBlock = hw ? `
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px">
      <span style="font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;${vendorBadgeStyle(hw.vendor)}">${hw.vendor}</span>
      <span style="font-size:13px;font-weight:600;color:#f0f4ff">${hw.name}</span>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:12px;font-size:11px;color:#8fa3c0">
      <div>VRAM: <span style="color:#f0f4ff;font-family:'JetBrains Mono',monospace">${hw.vram_gb > 0 ? hw.vram_gb + 'GB' : 'Unified'}</span></div>
      <div>BW: <span style="color:#f0f4ff;font-family:'JetBrains Mono',monospace">${hw.memory_bandwidth_gbs} GB/s</span></div>
      <div>FP16: <span style="color:#f0f4ff;font-family:'JetBrains Mono',monospace">${hw.fp16_tflops} TFLOPS</span></div>
      <div>TDP: <span style="color:#f0f4ff;font-family:'JetBrains Mono',monospace">${hw.tdp_w}W</span></div>
    </div>` : `<div style="font-size:12px;color:#4a6080;margin-bottom:12px">Hardware profile not in database</div>`;

  // Secondary GPU block
  const secondaryGPU = node.secondary_gpu;
  const aggregate = node.aggregate;
  const secondaryBlock = secondaryGPU ? `
    <div style="margin-bottom:12px">
      <div style="font-size:9px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#4a6080;margin-bottom:6px">+ Secondary GPU</div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
        <span style="font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;${vendorBadgeStyle('NVIDIA')}">NVIDIA</span>
        <span style="font-size:13px;font-weight:600;color:#c0cce0">${secondaryGPU.name}</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;font-size:11px;color:#8fa3c0">
        <div>VRAM: <span style="color:#c0cce0;font-family:'JetBrains Mono',monospace">${secondaryGPU.vram_gb}GB GDDR6X</span></div>
        <div>BW: <span style="color:#c0cce0;font-family:'JetBrains Mono',monospace">${secondaryGPU.memory_bandwidth_gbs} GB/s</span></div>
        <div>FP16: <span style="color:#c0cce0;font-family:'JetBrains Mono',monospace">${secondaryGPU.fp16_tflops} TFLOPS</span></div>
        <div>Role: <span style="color:#c0cce0">eval / parallel</span></div>
      </div>
      ${aggregate ? `
      <div style="background:rgba(139,92,246,0.07);border:1px solid rgba(139,92,246,0.2);border-radius:8px;padding:8px 10px">
        <div style="font-size:9px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#8b5cf6;margin-bottom:6px">Aggregate Capacity</div>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;font-size:11px;color:#8fa3c0">
          <div>VRAM<br><span style="color:#c4b5fd;font-family:'JetBrains Mono',monospace;font-weight:700">${aggregate.total_vram_gb}GB</span></div>
          <div>FP16<br><span style="color:#c4b5fd;font-family:'JetBrains Mono',monospace;font-weight:700">${aggregate.total_fp16_tflops}T</span></div>
          <div>BW<br><span style="color:#c4b5fd;font-family:'JetBrains Mono',monospace;font-weight:700">${aggregate.total_bandwidth_gbs}GB/s</span></div>
        </div>
        <div style="margin-top:6px;font-size:10px;color:#6d5a9a">
          🔗 ${aggregate.inter_gpu_link} · Best use: independent parallel runs (no comms overhead)
        </div>
      </div>` : ''}
    </div>` : '';

  // Token Telemetry — inline System View canvas (collapsed by default)
  const hasTelemetry = hasAnalysis && !!analysis.sysSpec;
  if (hasTelemetry) {
    _labNodeSpecs[node.node_id] = analysis.sysSpec;
  }
  const telemetryBtn = hasTelemetry ? `
    <div style="border-top:1px solid rgba(255,255,255,0.06);margin-top:14px;padding-top:12px">
      <button class="lab-telemetry-btn" data-node-id="${node.node_id}"
        style="width:100%;padding:9px 12px;background:rgba(59,130,246,0.07);border:1px solid rgba(59,130,246,0.2);border-radius:8px;color:#7dd3fc;font-family:'Inter',sans-serif;font-size:12px;font-weight:600;cursor:pointer;text-align:left;display:flex;align-items:center;gap:8px;transition:background 0.15s">
        <span>🖥</span>
        <span>Token Telemetry — Hardware Diagram</span>
        <span class="lab-chevron-${node.node_id}" style="margin-left:auto;transition:transform 0.2s">▶</span>
      </button>
      <div class="lab-telemetry-panel" data-node-id="${node.node_id}"
        style="display:none;margin-top:10px;border-radius:10px;overflow:hidden;border:1px solid rgba(255,255,255,0.07)">
        <canvas class="lab-telemetry-canvas" data-node-id="${node.node_id}"
          style="width:100%;height:300px;display:block;background:#080c14"></canvas>
        <div style="padding:6px 12px;font-size:10px;color:#4a6080;background:#080c14;border-top:1px solid rgba(255,255,255,0.04)">
          Hover any block for details &nbsp;·&nbsp; Glow = utilization &nbsp;·&nbsp; Red halo = primary bottleneck &nbsp;·&nbsp; ${node.display_name}
        </div>
      </div>
    </div>` : '';

  return `<div style="background:#111927;border:1px solid rgba(255,255,255,${node.status === 'active' ? '0.08' : '0.05'});border-radius:16px;padding:18px;position:relative;${node.status === 'stalled' ? 'opacity:0.7' : ''}">
    <div style="position:absolute;top:14px;right:14px;display:flex;align-items:center;gap:5px">
      <span style="font-size:11px;font-weight:700;color:${status.color}">${status.dot} ${status.label}</span>
    </div>
    <div style="margin-bottom:8px"><span style="font-size:11px;color:#4a6080">${role.icon} ${role.label}</span></div>
    <div style="font-size:17px;font-weight:800;color:#f0f4ff;margin-bottom:4px;padding-right:80px">${node.display_name}</div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#4a6080;margin-bottom:14px">${node.node_id}</div>
    ${hwBlock}
    ${secondaryBlock}
    ${workload ? `
      <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#4a6080;margin-bottom:6px">Current Task</div>
      <div style="font-size:13px;font-weight:600;color:#7dd3fc;margin-bottom:4px">${workload.task_label}</div>
      <div style="font-size:12px;color:#8fa3c0;margin-bottom:10px;line-height:1.5">${workload.description}</div>
      ${workload.framework ? `<div style="font-size:11px;color:#4a6080;margin-bottom:10px">Framework: <span style="color:#8fa3c0">${workload.framework}</span> · Phase: <span style="color:#8fa3c0">${workload.phase}</span></div>` : ''}
    ` : ''}
    ${configBlock}
    <div style="padding:10px 12px;border-radius:8px;background:rgba(59,130,246,0.05);border:1px solid rgba(59,130,246,0.15);font-size:12px;color:#8fa3c0;line-height:1.6">
      <span style="font-weight:700;color:#3b82f6">Model Dyno says: </span>${insight}
    </div>
    ${dynoBlock}
    ${telemetryBtn}
  </div>`;
}


function renderTopologyBar(lab) {
  const t = lab.lab_topology;
  return `<div style="background:#0d1420;border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:14px 18px;margin-bottom:20px;display:flex;gap:24px;flex-wrap:wrap">
    <div style="font-size:11px;color:#4a6080"><span style="color:#8fa3c0;font-weight:600">Transport:</span> ${t.shared_filesystem}</div>
    <div style="font-size:11px;color:#4a6080"><span style="color:#8fa3c0;font-weight:600">Command bus:</span> ${t.command_bus}</div>
    <div style="font-size:11px;color:#4a6080"><span style="color:#8fa3c0;font-weight:600">Loop:</span> ${t.training_loop}</div>
  </div>`;
}

export function renderLabView(lab, hw_database) {
  if (!lab) return `<div style="padding:40px;text-align:center;color:#4a6080">Lab config not loaded.</div>`;

  const activeCount = lab.nodes.filter(n => n.status === 'active').length;
  const stalledCount = lab.nodes.filter(n => n.status === 'stalled' || n.status === 'degraded').length;

  const nodeCards = lab.nodes.map(node => {
    const hw = hw_database[node.hw_id] || null;
    const analysis = (hw && node.current_workload?.model_config && node.status !== 'stalled' && node.current_workload.phase !== 'idle' && node.current_workload.phase !== 'serving')
      ? analyzeNode(node, hw)
      : null;
    return renderNodeCard(node, hw, analysis);
  });

  return `
    <div style="margin-bottom:20px">
      <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:8px">
        <div>
          <div style="font-size:20px;font-weight:800;color:#f0f4ff;margin-bottom:4px">${lab.lab_name}</div>
          <div style="font-size:13px;color:#8fa3c0">${lab.description}</div>
        </div>
        <div style="display:flex;gap:10px">
          <div style="background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.25);border-radius:8px;padding:6px 14px;text-align:center">
            <div style="font-size:20px;font-weight:800;color:#10b981">${activeCount}</div>
            <div style="font-size:10px;color:#4a6080;text-transform:uppercase;letter-spacing:0.07em">Active</div>
          </div>
          <div style="background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.2);border-radius:8px;padding:6px 14px;text-align:center">
            <div style="font-size:20px;font-weight:800;color:#ef4444">${stalledCount}</div>
            <div style="font-size:10px;color:#4a6080;text-transform:uppercase;letter-spacing:0.07em">Blocked</div>
          </div>
          <div style="background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.2);border-radius:8px;padding:6px 14px;text-align:center">
            <div style="font-size:20px;font-weight:800;color:#3b82f6">${lab.nodes.length}</div>
            <div style="font-size:10px;color:#4a6080;text-transform:uppercase;letter-spacing:0.07em">Nodes</div>
          </div>
        </div>
      </div>
    </div>

    ${renderTopologyBar(lab)}

    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px">
      ${nodeCards.join('')}
    </div>

    <div style="margin-top:16px;padding:12px 16px;border-radius:8px;background:rgba(245,158,11,0.05);border:1px solid rgba(245,158,11,0.15);font-size:12px;color:#8fa3c0;line-height:1.6">
      <span style="font-weight:700;color:#f59e0b">💡 Lab config:</span>
      Edit <code style="background:rgba(255,255,255,0.07);padding:1px 5px;border-radius:3px;font-family:'JetBrains Mono',monospace">public/lab_config.json</code>
      to add stations, update workloads, or connect real nvidia-smi output. Each node's
      <code style="background:rgba(255,255,255,0.07);padding:1px 5px;border-radius:3px;font-family:'JetBrains Mono',monospace">hw_id</code>
      maps to <code style="background:rgba(255,255,255,0.07);padding:1px 5px;border-radius:3px;font-family:'JetBrains Mono',monospace">public/hw_database.json</code> for automatic Dyno analysis.
    </div>
  `;
}

/**
 * Call after renderLabView() HTML has been inserted into the DOM.
 * Wires the click-to-expand Token Telemetry buttons and canvas painting.
 */
export function wireLabTelemetry(container) {
  container.querySelectorAll('.lab-telemetry-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const nodeId = btn.dataset.nodeId;
      const panel = container.querySelector(`.lab-telemetry-panel[data-node-id="${nodeId}"]`);
      const chevron = btn.querySelector(`[class*="lab-chevron"]`);
      if (!panel) return;
      const open = panel.style.display !== 'none';
      panel.style.display = open ? 'none' : 'block';
      if (chevron) chevron.style.transform = open ? '' : 'rotate(90deg)';
      btn.style.background = open ? 'rgba(59,130,246,0.07)' : 'rgba(59,130,246,0.14)';
      if (!open) {
        // Paint canvas on first open
        requestAnimationFrame(() => {
          const canvas = panel.querySelector('.lab-telemetry-canvas');
          const spec = _labNodeSpecs[nodeId];
          if (canvas && spec) {
            const { hitboxes } = renderSystemView(canvas, spec);
            wireLabTooltip(canvas, panel, hitboxes);
          }
        });
      }
    });
  });
}

function wireLabTooltip(canvas, panel, hitboxes) {
  if (canvas._labWired) return;
  canvas._labWired = true;

  // Create tooltip
  let tt = panel.querySelector('.lab-tt');
  if (!tt) {
    tt = document.createElement('div');
    tt.className = 'lab-tt';
    tt.style.cssText = 'display:none;position:absolute;z-index:20;background:#0d1b2e;border:1px solid rgba(59,130,246,0.35);border-radius:8px;padding:8px 12px;font-family:Inter,sans-serif;font-size:12px;color:#f0f4ff;pointer-events:none;max-width:280px;line-height:1.5;box-shadow:0 8px 24px rgba(0,0,0,0.5)';
    panel.style.position = 'relative';
    panel.appendChild(tt);
  }

  canvas.addEventListener('mousemove', e => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let hit = null;
    for (let i = hitboxes.length - 1; i >= 0; i--) {
      const b = hitboxes[i];
      if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
        if (!hit || b.w * b.h < hit.w * hit.h) hit = b;
      }
    }
    if (hit && (hit.title || hit.body)) {
      tt.style.display = 'block';
      tt.innerHTML = `<div style="font-weight:700;margin-bottom:4px;color:#7dd3fc">${hit.title || ''}</div>` +
        (hit.body ? `<div style="font-size:11px;color:#8fa3c0">${hit.body.replace(/\n/g,'<br>')}</div>` : '');
      const pRect = panel.getBoundingClientRect();
      let tx = e.clientX - pRect.left + 12;
      let ty = e.clientY - pRect.top + 12;
      if (tx + 280 > pRect.width - 8) tx = e.clientX - pRect.left - 292;
      tt.style.left = tx + 'px';
      tt.style.top = ty + 'px';
    } else {
      tt.style.display = 'none';
    }
  });
  canvas.addEventListener('mouseleave', () => { tt.style.display = 'none'; });
}
