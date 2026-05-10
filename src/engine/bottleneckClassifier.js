/**
 * Model Dyno — Bottleneck Classifier & Tuning Recommender
 * Takes roofline + SIMD data and produces named bottlenecks,
 * ranked tuning recommendations with predicted impact ranges,
 * and "nitrous stack" failure risk analysis.
 */

import { bytesPerParam } from './modelCeiling.js';

// ─── BOTTLENECK CLASSIFICATION ────────────────────────────────────────────────

export const BOTTLENECK_TYPES = {
  BANDWIDTH:      'Memory Bandwidth Bound',
  COMPUTE:        'Compute Bound',
  ATTENTION:      'Attention / KV Cache Bound',
  TRANSFER:       'PCIe Transfer Bound',
  VRAM_CAPACITY:  'VRAM Capacity Limited',
  PRECISION:      'Precision Boundary Risk',
  ALIGNMENT:      'Tensor Core Alignment Tax',
};

/**
 * Classify the primary bottleneck(s) given full engine output.
 */
export function classifyBottlenecks(config, hw, modelReport, rooflineReport, simdReport) {
  const bottlenecks = [];
  const { seq_len, batch_size = 1, precision } = config;

  // 1. VRAM capacity check (highest priority — if model doesn't fit, nothing else matters)
  const vram_used_mb = modelReport.total_mem_mb;
  const vram_available_mb = hw.vram_gb * 1024;
  const vram_utilization = vram_used_mb / vram_available_mb;

  if (vram_utilization > 0.95) {
    bottlenecks.push({
      type: 'VRAM_CAPACITY',
      severity: 'CRITICAL',
      label: 'VRAM Capacity Exceeded',
      utilization_pct: parseFloat((vram_utilization * 100).toFixed(1)),
      detail: `Model requires ~${vram_used_mb.toFixed(0)}MB but ${hw.name} has ${hw.vram_gb * 1024}MB VRAM. Will spill to system RAM (10–20× slowdown) or fail to load. Quantize to INT8 or INT4 to fit.`,
      primary: true,
    });
  } else if (vram_utilization > 0.80) {
    bottlenecks.push({
      type: 'VRAM_CAPACITY',
      severity: 'HIGH',
      label: 'VRAM Pressure High',
      utilization_pct: parseFloat((vram_utilization * 100).toFixed(1)),
      detail: `Using ${(vram_utilization * 100).toFixed(0)}% of VRAM. Limited headroom for batch size increases or context expansion. KV cache growth at longer sequences may overflow.`,
      primary: false,
    });
  }

  // 2. Roofline bound
  if (rooflineReport.bound_by === 'BANDWIDTH') {
    bottlenecks.push({
      type: 'BANDWIDTH',
      severity: rooflineReport.compute_utilization_pct < 30 ? 'HIGH' : 'MEDIUM',
      label: 'Memory Bandwidth Bound',
      utilization_pct: rooflineReport.compute_utilization_pct,
      detail: rooflineReport.gap_explanation,
      primary: bottlenecks.length === 0,
    });
  } else if (rooflineReport.bound_by === 'COMPUTE') {
    bottlenecks.push({
      type: 'COMPUTE',
      severity: 'LOW', // Compute bound = good! Low severity for the engineer.
      label: 'Compute Bound (Good Utilization)',
      utilization_pct: rooflineReport.compute_utilization_pct,
      detail: rooflineReport.gap_explanation,
      primary: bottlenecks.length === 0,
    });
  }

  // 3. Attention / KV cache growth
  const kv_frac_of_vram = modelReport.kv_cache_mb / (hw.vram_gb * 1024);
  if (kv_frac_of_vram > 0.3) {
    bottlenecks.push({
      type: 'ATTENTION',
      severity: kv_frac_of_vram > 0.5 ? 'HIGH' : 'MEDIUM',
      label: 'KV Cache Dominating VRAM',
      utilization_pct: parseFloat((kv_frac_of_vram * 100).toFixed(1)),
      detail: `KV cache at seq_len=${seq_len} occupies ${modelReport.kv_cache_mb.toFixed(0)}MB — ${(kv_frac_of_vram * 100).toFixed(0)}% of VRAM. At longer sequences this grows quadratically. Flash Attention, Multi-Query Attention, or sliding window attention will compress this significantly.`,
      primary: false,
    });
  }

  // 4. Tensor core alignment tax
  if (modelReport.tensor_core_alignment && !modelReport.tensor_core_alignment.aligned && hw.tensor_core_tile > 0) {
    const waste = modelReport.tensor_core_alignment.padding_waste_pct;
    bottlenecks.push({
      type: 'ALIGNMENT',
      severity: waste > 15 ? 'HIGH' : waste > 8 ? 'MEDIUM' : 'LOW',
      label: `Tensor Core Alignment Tax (${waste}% waste)`,
      utilization_pct: 100 - waste,
      detail: modelReport.tensor_core_alignment.note,
      primary: false,
    });
  }

  // 5. Precision risks
  modelReport.precision_risks?.forEach(risk => {
    bottlenecks.push({
      type: 'PRECISION',
      severity: risk.level,
      label: risk.label,
      utilization_pct: null,
      detail: risk.detail,
      primary: false,
    });
  });

  // 6. PCIe transfer (discrete GPU, small batch, frequent calls)
  if (hw.pcie_bw_gbs > 0 && batch_size <= 2) {
    bottlenecks.push({
      type: 'TRANSFER',
      severity: 'LOW',
      label: 'PCIe Transfer Overhead',
      utilization_pct: null,
      detail: `Discrete GPU requires CPU→GPU data transfer via PCIe. At batch_size=${batch_size}, per-call overhead is a measurable fraction of total latency. Increase batch size or use CUDA graphs to amortize launch overhead.`,
      primary: false,
    });
  }

  // Sort: critical first, then by primary flag, then severity
  const severityOrder = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3 };
  bottlenecks.sort((a, b) => {
    if (a.primary !== b.primary) return a.primary ? -1 : 1;
    return (severityOrder[a.severity] ?? 4) - (severityOrder[b.severity] ?? 4);
  });

  return bottlenecks;
}

// ─── TUNING RECOMMENDER ───────────────────────────────────────────────────────

/**
 * Generate ranked tuning recommendations.
 * Each recommendation includes: predicted gain range, circuit impact, failure risks.
 */
export function tuningRecommendations(config, hw, modelReport, rooflineReport, simdReport, bottlenecks) {
  const recs = [];
  const { precision, batch_size = 1, seq_len, heads, d_model } = config;
  const bpp = bytesPerParam(precision);
  const vram_mb = hw.vram_gb * 1024;
  const has_cuda = hw.simd_type === 'cuda_tensor';
  const is_apple = hw.simd_type === 'metal_neural_engine';

  // ── Flash Attention ──────────────────────────────────────────────────────
  if (has_cuda || is_apple) {
    const kv_frac = modelReport.kv_cache_mb / vram_mb;
    const attn_is_bottleneck = simdReport.sequential_bottleneck?.key === 'softmax_attention';
    if (seq_len > 256 || kv_frac > 0.2 || attn_is_bottleneck) {
      recs.push({
        id: 'flash_attention_2',
        label: 'Flash Attention 2',
        category: 'Attention Optimization',
        priority: attn_is_bottleneck ? 'HIGH' : 'MEDIUM',
        predicted_gain: seq_len > 1024 ? '30–55%' : '10–25%',
        predicted_vram_reduction: seq_len > 1024 ? '40–60%' : '20–35%',
        circuit_impact: 'None — weights unchanged, circuit behavior preserved.',
        failure_risk: has_cuda ? 'LOW — mature implementation, well-tested' : 'MEDIUM — Metal implementation less optimized',
        detail: `Recomputes attention instead of materializing the full attention matrix. Reduces KV memory from O(n²) to O(n). At seq_len=${seq_len}, saves ~${(modelReport.kv_cache_mb * 0.45).toFixed(0)}MB of VRAM.`,
        component_stressed: 'SFU load increases (more exp() calls) — monitor Special Function Units.',
        apply_order: 1,
      });
    }
  }

  // ── Batch Size Increase ──────────────────────────────────────────────────
  if (rooflineReport.bound_by === 'BANDWIDTH' && batch_size < 8) {
    const suggested_batch = batch_size <= 1 ? 8 : batch_size * 4;
    recs.push({
      id: 'increase_batch_size',
      label: `Increase Batch Size (→ ${suggested_batch})`,
      category: 'Scheduling',
      priority: 'HIGH',
      predicted_gain: '20–60% throughput increase',
      predicted_vram_reduction: 'N/A (VRAM increases proportionally)',
      circuit_impact: 'None — batch size does not affect weights or circuit behavior.',
      failure_risk: `LOW — but VRAM usage increases by ~${(modelReport.model_mem_mb * (suggested_batch / batch_size - 1)).toFixed(0)}MB`,
      detail: `You are bandwidth-bound at batch_size=${batch_size}. Arithmetic intensity increases with batch size, moving you toward the compute-bound regime where ${hw.name} is better utilized. The single most impactful change for throughput.`,
      component_stressed: 'VRAM capacity — verify headroom before increasing.',
      apply_order: 2,
    });
  }

  // ── Quantization: FP16 → INT8 ────────────────────────────────────────────
  if (precision === 'fp16' || precision === 'bf16') {
    const vram_reduction = modelReport.model_mem_mb * 0.5;
    recs.push({
      id: 'quantize_int8',
      label: 'Quantize to INT8',
      category: 'Quantization',
      priority: modelReport.total_mem_mb > vram_mb * 0.7 ? 'HIGH' : 'MEDIUM',
      predicted_gain: '30–50% throughput, 50% VRAM reduction',
      predicted_vram_reduction: `~${vram_reduction.toFixed(0)}MB`,
      circuit_impact: 'LOW — minor precision loss on outlier activations. Use LLM.int8() or bitsandbytes which handle outliers explicitly.',
      failure_risk: 'MEDIUM — naive INT8 can fail on activation outliers. Use calibrated quantization.',
      detail: `Reduces model weight precision from ${precision.toUpperCase()} to INT8. Halves model memory and bandwidth requirements. Throughput increases because the memory bandwidth bottleneck is partially relieved.`,
      component_stressed: 'Precision boundary (head gasket) — monitor for quality degradation on complex reasoning tasks.',
      apply_order: 3,
    });
  }

  // ── Quantization: FP16 → INT4 ────────────────────────────────────────────
  if (precision === 'fp16' || precision === 'bf16' || precision === 'int8') {
    const vram_reduction = modelReport.model_mem_mb * (precision === 'int8' ? 0.5 : 0.75);
    recs.push({
      id: 'quantize_int4',
      label: 'Quantize to INT4 (GPTQ / AWQ)',
      category: 'Quantization',
      priority: modelReport.total_mem_mb > vram_mb * 0.85 ? 'HIGH' : 'LOW',
      predicted_gain: '60–80% VRAM reduction, 40–60% throughput',
      predicted_vram_reduction: `~${vram_reduction.toFixed(0)}MB`,
      circuit_impact: 'MEDIUM — quality loss on fine-grained reasoning. Circuit behavior changes at low precision. Use GPTQ or AWQ which calibrate per-layer quantization.',
      failure_risk: 'HIGH for naive INT4. LOW with GPTQ/AWQ. Precision gasket risk at seq_len > 2048.',
      detail: 'Most aggressive quantization. Enables running much larger models. Requires calibration data and careful implementation to avoid quality collapse.',
      component_stressed: 'Precision boundary — especially at long sequences. Fix head alignment before applying if tensor cores are used.',
      apply_order: 4,
    });
  }

  // ── Tensor Core Alignment Fix ────────────────────────────────────────────
  if (modelReport.tensor_core_alignment && !modelReport.tensor_core_alignment.aligned && hw.tensor_core_tile > 0) {
    const waste = modelReport.tensor_core_alignment.padding_waste_pct;
    recs.push({
      id: 'fix_head_alignment',
      label: `Fix Head Alignment (${heads} → aligned count)`,
      category: 'Architecture',
      priority: waste > 10 ? 'HIGH' : 'MEDIUM',
      predicted_gain: `${waste.toFixed(0)}% compute recovered (alignment tax eliminated)`,
      predicted_vram_reduction: 'Minimal',
      circuit_impact: 'MEDIUM — changing head count changes the number of relationship types each layer can express. Different heads = different circuit formation potential.',
      failure_risk: 'LOW if done before training. HIGH if done post-training (requires full retraining).',
      detail: modelReport.tensor_core_alignment.note,
      component_stressed: 'None — this is a fix, not a stress. Eliminates existing waste.',
      apply_order: 0, // Do this FIRST
      must_do_first: true,
    });
  }

  // ── torch.compile ────────────────────────────────────────────────────────
  if (has_cuda) {
    recs.push({
      id: 'torch_compile',
      label: 'torch.compile (PyTorch 2.0+)',
      category: 'Kernel Optimization',
      priority: 'MEDIUM',
      predicted_gain: '15–40% latency reduction',
      predicted_vram_reduction: 'Minimal',
      circuit_impact: 'None — same computation, fused kernel execution.',
      failure_risk: 'LOW — but compilation takes 1–3 minutes on first run. Some dynamic shapes cause recompilation.',
      detail: 'Fuses multiple CUDA kernels into single launches. Reduces kernel launch overhead and improves memory access patterns. Free win for standard architectures.',
      component_stressed: 'None.',
      apply_order: 5,
    });
  }

  // ── BF16 for long sequences ──────────────────────────────────────────────
  if (precision === 'fp16' && seq_len > 1024) {
    recs.push({
      id: 'switch_bf16',
      label: 'Switch to BF16',
      category: 'Precision',
      priority: seq_len > 2048 ? 'HIGH' : 'MEDIUM',
      predicted_gain: 'Precision stability (not throughput)',
      predicted_vram_reduction: 'None (same byte width)',
      circuit_impact: 'BENEFICIAL — BF16 dynamic range = FP32, eliminating overflow risk without precision loss.',
      failure_risk: 'VERY LOW — BF16 is a strict improvement over FP16 at long sequences.',
      detail: `At seq_len=${seq_len}, FP16 attention logits approach overflow territory. BF16 has the same 2-byte width but FP32's dynamic range — it is the correct precision for long-context transformers. No throughput cost.`,
      component_stressed: 'Head gasket risk eliminated rather than stressed.',
      apply_order: 2, // Do before quantization
    });
  }

  // ── Speculative Decoding ─────────────────────────────────────────────────
  recs.push({
    id: 'speculative_decoding',
    label: 'Speculative Decoding',
    category: 'Scheduling',
    priority: 'LOW',
    predicted_gain: '2–3× latency reduction for generation tasks',
    predicted_vram_reduction: 'N/A (requires additional draft model VRAM)',
    circuit_impact: 'None on main model. Draft model must be architecture-compatible.',
    failure_risk: 'MEDIUM — requires a small draft model. Hardware must fit both.',
    detail: 'A small draft model generates candidate tokens; the main model verifies in parallel. Reduces auto-regressive latency dramatically for generation workloads. Not useful for classification or embedding tasks.',
    component_stressed: 'PCIe/memory bus — two models in VRAM simultaneously. VRAM headroom required.',
    apply_order: 6,
  });

  // Sort by priority, then apply_order
  const priorityOrder = { HIGH: 0, MEDIUM: 1, LOW: 2 };
  recs.sort((a, b) => {
    if (a.must_do_first && !b.must_do_first) return -1;
    if (!a.must_do_first && b.must_do_first) return 1;
    return (priorityOrder[a.priority] ?? 3) - (priorityOrder[b.priority] ?? 3);
  });

  return recs;
}

/**
 * Nitrous stack analysis: what strains when combining multiple optimizations.
 */
export function nitrousStackAnalysis(selectedRecs, config, hw, modelReport) {
  const strains = [];
  const ids = selectedRecs.map(r => r.id);

  // INT4 + FP16 at long seq = gasket risk
  if (ids.includes('quantize_int4') && config.precision === 'fp16' && config.seq_len > 2048) {
    strains.push({
      level: 'CRITICAL',
      label: 'FP16 + INT4 at seq > 2048',
      detail: 'INT4 quantization of FP16 weights at long sequences creates compounding precision risk. The FP16 overflow risk at long sequences combines with INT4 quantization noise. Switch to BF16 BEFORE applying INT4.',
    });
  }

  // Misaligned heads + TensorRT/INT4
  if (ids.includes('quantize_int4') && modelReport.tensor_core_alignment && !modelReport.tensor_core_alignment.aligned) {
    strains.push({
      level: 'WARNING',
      label: 'INT4 on misaligned heads',
      detail: `Head misalignment (${modelReport.tensor_core_alignment.d_head}d) compounds INT4 padding waste. Fix alignment FIRST — applying INT4 quantization before alignment fix wastes quantization budget on padded zeros.`,
    });
  }

  // Flash Attention + very large batch = SFU pressure
  if (ids.includes('flash_attention_2') && config.batch_size > 16) {
    strains.push({
      level: 'CAUTION',
      label: 'Flash Attention at large batch',
      detail: 'Flash Attention 2 recomputes attention scores during backward pass, increasing SFU (exp() function) calls. At batch_size > 16, SFU saturation is possible — monitor utilization.',
    });
  }

  return strains;
}
