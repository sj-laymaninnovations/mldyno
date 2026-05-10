/**
 * Model Dyno — System View Spec Builder
 * Derives a unified topology specification (transformer pipeline + hardware
 * blocks + pathways + per-component utilization) from existing engine reports.
 *
 * The renderer consumes this spec and is otherwise data-agnostic.
 */

import { bytesPerParam } from './modelCeiling.js';

const SIMD_TYPE_TO_TEMPLATE = {
  cuda_tensor:         'discrete_gpu',
  metal_neural_engine: 'apple_uma',
  rocm_ai_acc:         'rocm',
  xmx:                 'xmx',
  avx512:              'cpu',
};

export function systemViewSpec(config, hw, model, roofline, simd, bottlenecks) {
  const performance = derivePerformance(config, hw, model, roofline);
  const pipeline    = buildPipeline(config, hw, model, simd);
  const blocks      = deriveBlocks(config, hw, model, performance);
  const bottleneck  = mapBottleneck(bottlenecks);

  return {
    template: SIMD_TYPE_TO_TEMPLATE[hw.simd_type] ?? 'discrete_gpu',
    hw, config, model, roofline, simd,
    pipeline,
    performance,
    blocks,
    bottleneck,
  };
}

// ─── Performance estimation ──────────────────────────────────────────────────

function derivePerformance(config, hw, model, roofline) {
  const eff_factor = hw.efficiency_coefficient ?? 0.72;
  const eff_tflops = hw.fp16_tflops * eff_factor;

  const flops_per_tok = model.flops_per_token;
  const ai            = Math.max(roofline.arithmetic_intensity, 0.0001);
  const bytes_per_tok = flops_per_tok / ai;

  // Single-stream tokens/sec capped by min(compute, bandwidth).
  const tps_compute = (eff_tflops * 1e12) / flops_per_tok;
  const tps_bw      = (hw.memory_bandwidth_gbs * 1e9) / bytes_per_tok;
  const tps         = Math.min(tps_compute, tps_bw) * (config.batch_size ?? 1);

  // Current load on each component, given that effective rate.
  const current_tflops = (flops_per_tok * tps) / 1e12;
  const current_bw_gbs = (bytes_per_tok * tps) / 1e9;

  // Steady-state PCIe traffic: only logits readback + small overhead.
  const bpp = bytesPerParam(config.precision);
  const pcie_load_gbs = hw.pcie_bw_gbs > 0
    ? ((config.vocab_size ?? 32000) * bpp * tps) / 1e9 + 0.4
    : 0;

  return {
    tokens_per_sec:        Math.round(tps),
    tps_compute_bound:     Math.round(tps_compute),
    tps_bandwidth_bound:   Math.round(tps_bw),
    bound_by:              roofline.bound_by,
    eff_factor,
    eff_tflops,
    current_tflops:        round2(current_tflops),
    current_bw_gbs:        round2(current_bw_gbs),
    pcie_load_gbs:         round2(pcie_load_gbs),
    arithmetic_intensity:  round2(ai),
  };
}

// ─── Pipeline stages ─────────────────────────────────────────────────────────

function buildPipeline(config, hw, model, simd) {
  const { d_model, ff_ratio = 4, seq_len, heads, layers, vocab_size = 32000, precision } = config;
  const d_ff = d_model * ff_ratio;
  const d_head = d_model / heads;
  const bpp = bytesPerParam(precision);

  // Lookup SIMD gain by op family from the SIMD profile.
  const gainBy = {};
  simd.operations.forEach(op => { gainBy[op.key] = op.simd_gain; });
  const matmulGain = gainBy.qkv_projection ?? 10;
  const ffnGain    = gainBy.ffn_projection ?? matmulGain;
  const normGain   = gainBy.layer_norm ?? 5;
  const sfuGain    = gainBy.softmax_attention ?? 3;
  const sampleGain = gainBy.output_sampling ?? 1.2;

  const head = {
    id: 'embed',
    label: 'Token Embedding',
    family: 'lookup',
    detail: `Lookup ${(vocab_size).toLocaleString()} × ${d_model}`,
    flops_per_layer: 0,
    bytes:  seq_len * d_model * bpp * (config.batch_size ?? 1),
    simd_gain: 1.0,
    in_layer: false,
  };

  const layerOps = [
    { id: 'ln1',      label: 'LayerNorm',          family: 'norm',   detail: 'Pre-attention norm',
      flops: 6 * seq_len * d_model,
      bytes: 2 * seq_len * d_model * bpp,
      simd_gain: normGain },
    { id: 'qkv',      label: 'QKV Projection',     family: 'matmul', detail: `(${seq_len} × ${d_model}) → 3 × (${seq_len} × ${d_model})`,
      flops: 3 * 2 * seq_len * d_model * d_model,
      bytes: 3 * d_model * d_model * bpp + seq_len * d_model * bpp,
      simd_gain: matmulGain },
    { id: 'scores',   label: 'Attention Scores',   family: 'matmul', detail: `${heads} × Q·Kᵀ — O(seq²)`,
      flops: 2 * seq_len * seq_len * d_model,
      bytes: 2 * seq_len * d_model * bpp + seq_len * seq_len * heads * bpp,
      simd_gain: matmulGain * 0.7,
      annotation: `O(seq²)` },
    { id: 'softmax',  label: 'Softmax',            family: 'pointwise', detail: `${heads} heads × ${seq_len}² SFU exp()`,
      flops: 5 * seq_len * seq_len * heads,
      bytes: 2 * seq_len * seq_len * heads * bpp,
      simd_gain: sfuGain,
      annotation: 'sequential' },
    { id: 'attn_out', label: 'Attention · V',      family: 'matmul', detail: `Apply scores to values`,
      flops: 2 * seq_len * seq_len * d_model,
      bytes: seq_len * seq_len * heads * bpp + seq_len * d_model * bpp,
      simd_gain: matmulGain * 0.7 },
    { id: 'o_proj',   label: 'Output Projection',  family: 'matmul', detail: `(${seq_len} × ${d_model}) · (${d_model}²)`,
      flops: 2 * seq_len * d_model * d_model,
      bytes: d_model * d_model * bpp + seq_len * d_model * bpp,
      simd_gain: matmulGain },
    { id: 'ln2',      label: 'LayerNorm',          family: 'norm',   detail: 'Pre-FFN norm',
      flops: 6 * seq_len * d_model,
      bytes: 2 * seq_len * d_model * bpp,
      simd_gain: normGain },
    { id: 'ffn_up',   label: 'FFN Up',             family: 'matmul', detail: `(${seq_len} × ${d_model}) · (${d_model} × ${d_ff})`,
      flops: 2 * seq_len * d_model * d_ff,
      bytes: d_model * d_ff * bpp + seq_len * d_model * bpp,
      simd_gain: ffnGain,
      annotation: 'largest matmul' },
    { id: 'gelu',     label: 'GELU',               family: 'pointwise', detail: `${seq_len} × ${d_ff} activation`,
      flops: 8 * seq_len * d_ff,
      bytes: 2 * seq_len * d_ff * bpp,
      simd_gain: normGain },
    { id: 'ffn_down', label: 'FFN Down',           family: 'matmul', detail: `(${seq_len} × ${d_ff}) · (${d_ff} × ${d_model})`,
      flops: 2 * seq_len * d_ff * d_model,
      bytes: d_ff * d_model * bpp + seq_len * d_ff * bpp,
      simd_gain: ffnGain },
  ].map(s => ({ ...s, flops_per_layer: s.flops, in_layer: true }));

  const tail = [
    { id: 'final_ln', label: 'Final LayerNorm',     family: 'norm',
      detail: 'Output norm before LM head',
      flops_per_layer: 6 * seq_len * d_model,
      bytes: 2 * seq_len * d_model * bpp,
      simd_gain: normGain,
      in_layer: false },
    { id: 'lm_head',  label: 'LM Head',             family: 'matmul',
      detail: `(${seq_len} × ${d_model}) · (${d_model} × ${vocab_size.toLocaleString()})`,
      flops_per_layer: 2 * seq_len * d_model * vocab_size,
      bytes: d_model * vocab_size * bpp,
      simd_gain: matmulGain,
      in_layer: false,
      annotation: 'big readout' },
    { id: 'sample',   label: 'Sampling',            family: 'sample',
      detail: 'argmax / top-k / nucleus',
      flops_per_layer: vocab_size * 5,
      bytes: vocab_size * bpp,
      simd_gain: sampleGain,
      annotation: 'sequential',
      in_layer: false },
  ];

  const stages = [head, ...layerOps, ...tail];

  // Heat colour: log-scaled FLOP fraction (per *whole forward pass*).
  stages.forEach(s => {
    s.flops_total = s.in_layer ? s.flops_per_layer * layers : s.flops_per_layer;
  });
  const total_flops = stages.reduce((a, s) => a + s.flops_total, 0);
  stages.forEach(s => {
    s.flops_fraction = total_flops > 0 ? s.flops_total / total_flops : 0;
    s.heat = Math.min(1, Math.pow(s.flops_fraction, 0.35));
  });

  // Per-block subtotal for the "× N Layers" annotation.
  const per_block_flops = layerOps.reduce((a, s) => a + s.flops_per_layer, 0);

  return {
    head,
    layer_ops: layerOps,
    tail,
    layers,
    per_block_flops,
    total_flops,
    flops_per_token: model.flops_per_token,
  };
}

// ─── Hardware blocks ─────────────────────────────────────────────────────────

function deriveBlocks(config, hw, model, perf) {
  const ram_total_mb =
    hw.vram_gb > 0 ? hw.vram_gb * 1024
    : (hw.system_ram_gb ?? 64) * 1024;

  const bpp = bytesPerParam(config.precision);
  const eff_factor = hw.efficiency_coefficient ?? 0.72;

  return {
    compute: {
      label:
        hw.simd_type === 'cuda_tensor'         ? 'Tensor Cores'
      : hw.simd_type === 'metal_neural_engine' ? 'GPU + Neural Engine'
      : hw.simd_type === 'rocm_ai_acc'         ? 'AI Accelerators'
      : hw.simd_type === 'xmx'                 ? 'XMX Engines'
      :                                          'AVX-512 Vector Units',
      sub_label: hw.architecture,
      theoretical_tflops: hw.fp16_tflops,
      effective_tflops:   round1(hw.fp16_tflops * eff_factor),
      current_tflops:     perf.current_tflops,
      util_pct:           clampPct(perf.current_tflops / hw.fp16_tflops * 100),
      eff_pct:            clampPct(eff_factor * 100),
      tdp_w:              hw.tdp_w,
    },
    memory: {
      label:    hw.unified_memory ? 'Unified Memory'
              : hw.vram_gb > 0    ? 'VRAM'
              :                     'System RAM',
      sub_label: hw.vram_type ?? 'DDR5',
      theoretical_mb: ram_total_mb,
      model_mb:       model.model_mem_mb,
      kv_mb:          model.kv_cache_mb,
      used_mb:        model.total_mem_mb,
      used_pct:       clampPct((model.total_mem_mb / ram_total_mb) * 100),
      model_pct:      clampPct((model.model_mem_mb / ram_total_mb) * 100),
      kv_pct:         clampPct((model.kv_cache_mb  / ram_total_mb) * 100),
    },
    bandwidth: {
      label:      hw.unified_memory ? 'UMA Fabric'
                : hw.vram_gb > 0    ? 'Memory Bus'
                :                     'DDR Bus',
      sub_label:  `${hw.memory_bus_bits ?? '—'}-bit`,
      peak_gbs:   hw.memory_bandwidth_gbs,
      current_gbs: perf.current_bw_gbs,
      util_pct:   clampPct(perf.current_bw_gbs / hw.memory_bandwidth_gbs * 100),
    },
    pcie: hw.pcie_bw_gbs > 0 ? {
      label:      `PCIe Gen ${hw.pcie_gen} ×${hw.pcie_lanes}`,
      peak_gbs:   hw.pcie_bw_gbs,
      current_gbs: perf.pcie_load_gbs,
      util_pct:   clampPct(perf.pcie_load_gbs / hw.pcie_bw_gbs * 100),
    } : null,
    nvlink: hw.has_nvlink ? {
      label:    'NVLink',
      peak_gbs: hw.nvlink_bw_gbs,
    } : null,
    neural_engine: hw.neural_engine_tops > 0 ? {
      label: 'Neural Engine',
      tops:  hw.neural_engine_tops,
    } : null,
    cache: cacheProfile(hw),
    host:  hw.pcie_bw_gbs > 0 ? {
      label:  'Host CPU + System RAM',
      ram_gb: 64,
    } : null,
    int_compute: {
      // For INT-precision modes, surface int8 capacity on hardware that has it.
      int8_tops: hw.int8_tops ?? 0,
      fp8_tflops: hw.fp8_tflops ?? 0,
    },
  };
}

function cacheProfile(hw) {
  const profiles = {
    'nvidia-rtx-3060':   { l2_mb: 3,  smem_kb: 128 },
    'nvidia-rtx-3080':   { l2_mb: 5,  smem_kb: 128 },
    'nvidia-rtx-3090':   { l2_mb: 6,  smem_kb: 128 },
    'nvidia-rtx-4080':   { l2_mb: 64, smem_kb: 128 },
    'nvidia-rtx-4090':   { l2_mb: 72, smem_kb: 128 },
    'nvidia-a100-80gb':  { l2_mb: 40, smem_kb: 192 },
    'nvidia-h100-sxm':   { l2_mb: 50, smem_kb: 228 },
    'amd-rx-7900-xtx':   { l2_mb: 6,  smem_kb: 128, infinity_cache_mb: 96  },
    'amd-mi300x':        { l2_mb: 4,  smem_kb: 64,  infinity_cache_mb: 256 },
    'intel-arc-a770':    { l2_mb: 16, smem_kb: 192 },
    'apple-m1-pro':      { l2_mb: 24, slc_mb: 24 },
    'apple-m2-pro':      { l2_mb: 24, slc_mb: 24 },
    'apple-m3-pro':      { l2_mb: 24, slc_mb: 24 },
    'apple-m4-pro':      { l2_mb: 32, slc_mb: 32 },
    'apple-m4-max':      { l2_mb: 48, slc_mb: 48 },
    'cpu-avx512':        { l1_kb: 32, l2_kb: 1024, l3_mb: 32 },
  };
  return profiles[hw.id] ?? { l2_mb: 4 };
}

// ─── Bottleneck mapping ──────────────────────────────────────────────────────

function mapBottleneck(bottlenecks) {
  if (!bottlenecks?.length) return null;
  const primary = bottlenecks[0];
  const targetMap = {
    VRAM_CAPACITY: 'memory',
    BANDWIDTH:     'bandwidth',
    COMPUTE:       'compute',
    ATTENTION:     'memory',
    TRANSFER:      'pcie',
    ALIGNMENT:     'compute',
    PRECISION:     null,
  };
  return {
    target:   targetMap[primary.type] ?? null,
    type:     primary.type,
    severity: primary.severity,
    label:    primary.label,
    detail:   primary.detail,
    util_pct: primary.utilization_pct ?? null,
  };
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

function round1(n) { return parseFloat(n.toFixed(1)); }
function round2(n) { return parseFloat(n.toFixed(2)); }
function clampPct(n) { return parseFloat(Math.max(0, Math.min(100, n)).toFixed(1)); }
