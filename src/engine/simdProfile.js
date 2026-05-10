/**
 * Model Dyno — SIMD Parallelism Profile
 * Per-operation SIMD breakdown for transformer forward pass.
 * Applies Amdahl's Law to derive composite speedup and identify
 * sequential bottlenecks.
 *
 * Key insight: SIMD acceleration is NOT uniform across the forward pass.
 * Each operation type has different parallelism characteristics.
 */

/**
 * SIMD gain coefficients by operation and hardware type.
 * Values represent approximate speedup vs scalar baseline.
 * Derived from hardware documentation and published benchmarks.
 */
const SIMD_GAINS = {
  // NVIDIA CUDA with Tensor Cores (Ampere/Ada)
  cuda_tensor: {
    qkv_projection:    { gain: 14.2, parallelizable: true,  note: 'Dense matmul — Tensor Cores fully utilized. Near peak hardware efficiency.' },
    ffn_projection:    { gain: 13.8, parallelizable: true,  note: 'Largest operation by FLOP count. Tensor Cores dominate. Best SIMD target.' },
    layer_norm:        { gain: 11.1, parallelizable: true,  note: 'Element-wise, independent per token. High SIMD efficiency.' },
    softmax_attention: { gain: 3.1,  parallelizable: false, note: 'Sequential dependency across sequence dimension. SFU (Special Function Units) handle exp(). Limited parallelism.' },
    positional_enc:    { gain: 15.0, parallelizable: true,  note: 'Pure arithmetic, fully independent. Best SIMD target in the model.' },
    output_sampling:   { gain: 1.2,  parallelizable: false, note: 'Sequential: argmax/top-k sampling. Branching prevents vectorization.' },
    kv_cache_rw:       { gain: 1.8,  parallelizable: false, note: 'Memory-bound, not compute-bound. SIMD cannot help bandwidth.' },
  },

  // Apple Metal + Neural Engine
  metal_neural_engine: {
    qkv_projection:    { gain: 8.5,  parallelizable: true,  note: 'AMX (Apple Matrix Extensions) handles matmul. Not as optimized as CUDA Tensor Cores for transformers yet.' },
    ffn_projection:    { gain: 9.2,  parallelizable: true,  note: 'Neural Engine routes this automatically via MLX. Efficient.' },
    layer_norm:        { gain: 7.8,  parallelizable: true,  note: 'Element-wise on Neural Engine. High efficiency.' },
    softmax_attention: { gain: 4.2,  parallelizable: false, note: 'Metal implementation handles softmax reasonably. Neural Engine accelerates where possible.' },
    positional_enc:    { gain: 9.0,  parallelizable: true,  note: 'Efficient on Neural Engine.' },
    output_sampling:   { gain: 1.5,  parallelizable: false, note: 'Sequential — same constraint as CUDA.' },
    kv_cache_rw:       { gain: 3.2,  parallelizable: false, note: 'UMA eliminates transfer cost but bandwidth is still the ceiling.' },
  },

  // AMD ROCm (consumer RDNA 3)
  rocm_ai_acc: {
    qkv_projection:    { gain: 11.0, parallelizable: true,  note: 'RDNA 3 AI accelerators handle matmul. ROCm HIP adds ~15% overhead vs native CUDA.' },
    ffn_projection:    { gain: 10.8, parallelizable: true,  note: 'Similar overhead. Improving with each ROCm release.' },
    layer_norm:        { gain: 9.2,  parallelizable: true,  note: 'Element-wise. ROCm overhead smaller here.' },
    softmax_attention: { gain: 2.8,  parallelizable: false, note: 'Flash Attention ROCm port not fully optimized. Larger gap vs CUDA here.' },
    positional_enc:    { gain: 12.0, parallelizable: true,  note: 'Arithmetic ops — good SIMD efficiency.' },
    output_sampling:   { gain: 1.1,  parallelizable: false, note: 'Sequential.' },
    kv_cache_rw:       { gain: 1.6,  parallelizable: false, note: 'Bandwidth bound.' },
  },

  // Intel Arc XMX engines
  xmx: {
    qkv_projection:    { gain: 8.0,  parallelizable: true,  note: 'XMX engines handle INT8/FP16 matmul. Driver routing to XMX not always optimal.' },
    ffn_projection:    { gain: 7.8,  parallelizable: true,  note: 'XMX theoretically competitive. oneAPI path improves this.' },
    layer_norm:        { gain: 6.5,  parallelizable: true,  note: 'SIMD vector units handle element-wise. Solid.' },
    softmax_attention: { gain: 2.2,  parallelizable: false, note: 'Limited Flash Attention support on Arc. Major weakness.' },
    positional_enc:    { gain: 9.5,  parallelizable: true,  note: 'Good vector performance here.' },
    output_sampling:   { gain: 1.0,  parallelizable: false, note: 'Sequential.' },
    kv_cache_rw:       { gain: 1.4,  parallelizable: false, note: 'Bandwidth bound.' },
  },

  // CPU AVX-512
  avx512: {
    qkv_projection:    { gain: 6.5,  parallelizable: true,  note: 'AVX-512 VNNI handles INT8 matmul efficiently. FP16 less optimized on most CPUs.' },
    ffn_projection:    { gain: 6.2,  parallelizable: true,  note: 'llama.cpp GGML kernels are well-optimized for this.' },
    layer_norm:        { gain: 5.8,  parallelizable: true,  note: 'Vector element-wise.' },
    softmax_attention: { gain: 3.5,  parallelizable: false, note: 'Sequential. CPU can pipeline some of this.' },
    positional_enc:    { gain: 7.0,  parallelizable: true,  note: 'Arithmetic. Good.' },
    output_sampling:   { gain: 2.0,  parallelizable: false, note: 'CPU sequential penalty less severe than GPU.' },
    kv_cache_rw:       { gain: 2.2,  parallelizable: false, note: 'System RAM bandwidth is the ceiling.' },
  },
};

/**
 * Operation FLOP percentages for a typical transformer forward pass.
 * These are approximate fractions of total FLOPs.
 * Ratios shift with sequence length and model shape.
 */
function operationFlopFractions(config) {
  const { d_model, ff_ratio = 4, seq_len } = config;
  const d_ff = d_model * ff_ratio;

  // QKV projection: 3 × 2 × seq × d_model² per layer
  const qkv = 3 * 2 * seq_len * d_model * d_model;
  // Attention scores: 2 × seq² × d_model per layer
  const attn = 2 * seq_len * seq_len * d_model;
  // Output projection: 2 × seq × d_model² per layer
  const out_proj = 2 * seq_len * d_model * d_model;
  // FFN: 2 passes × 2 × seq × d_model × d_ff
  const ffn = 2 * 2 * seq_len * d_model * d_ff;
  // LayerNorm: ~6 × seq × d_model (small)
  const ln = 6 * seq_len * d_model;
  // Positional enc: negligible but present
  const pos = seq_len * d_model;
  // Sampling: small constant
  const sampling = d_model * 10;

  const total = qkv + attn + out_proj + ffn + ln + pos + sampling;

  return {
    qkv_projection:    qkv / total,
    softmax_attention: attn / total,
    output_proj:       out_proj / total,
    ffn_projection:    ffn / total,
    layer_norm:        ln / total,
    positional_enc:    pos / total,
    output_sampling:   sampling / total,
    kv_cache_rw:       0.05, // approximate memory overhead
  };
}

/**
 * Compute per-operation SIMD profile for a given model + hardware pair.
 */
export function simdProfile(config, hw) {
  const simd_type = hw.simd_type ?? 'cuda_tensor';
  const gains = SIMD_GAINS[simd_type] ?? SIMD_GAINS.cuda_tensor;
  const fractions = operationFlopFractions(config);

  const operations = [
    { key: 'qkv_projection',    label: 'QKV Projection',      fraction: fractions.qkv_projection },
    { key: 'ffn_projection',    label: 'FFN Up/Down',          fraction: fractions.ffn_projection + fractions.output_proj },
    { key: 'layer_norm',        label: 'LayerNorm',            fraction: fractions.layer_norm },
    { key: 'softmax_attention', label: 'Softmax / Attention',  fraction: fractions.softmax_attention },
    { key: 'positional_enc',    label: 'Positional Encoding',  fraction: fractions.positional_enc },
    { key: 'output_sampling',   label: 'Sampling / Output',    fraction: fractions.output_sampling },
    { key: 'kv_cache_rw',       label: 'KV Cache R/W',         fraction: fractions.kv_cache_rw },
  ];

  // Normalize fractions to sum to 1
  const total_frac = operations.reduce((s, o) => s + o.fraction, 0);

  const profile = operations.map(op => {
    const gain_info = gains[op.key] ?? { gain: 1.0, parallelizable: false, note: 'Unknown' };
    const norm_frac = op.fraction / total_frac;
    return {
      key: op.key,
      label: op.label,
      flop_fraction: parseFloat((norm_frac * 100).toFixed(1)),
      simd_gain: gain_info.gain,
      parallelizable: gain_info.parallelizable,
      effective_contribution: parseFloat((norm_frac * gain_info.gain).toFixed(3)),
      note: gain_info.note,
    };
  });

  // Composite SIMD speedup via Amdahl's Law
  // Speedup = 1 / (sum of fraction/gain for each op)
  const amdahl_denominator = profile.reduce((sum, op) => {
    return sum + (op.flop_fraction / 100) / op.simd_gain;
  }, 0);
  const composite_speedup = 1 / amdahl_denominator;

  // Theoretical max if all ops were perfectly parallel
  const max_speedup = Math.max(...profile.map(op => op.simd_gain));
  const simd_efficiency_pct = (composite_speedup / max_speedup) * 100;

  // Identify the sequential bottleneck
  const bottleneck_op = profile
    .filter(op => !op.parallelizable)
    .sort((a, b) => b.flop_fraction - a.flop_fraction)[0];

  return {
    hw_simd_type: simd_type,
    operations: profile,
    composite_speedup: parseFloat(composite_speedup.toFixed(2)),
    theoretical_max_speedup: parseFloat(max_speedup.toFixed(2)),
    simd_efficiency_pct: parseFloat(simd_efficiency_pct.toFixed(1)),
    sequential_bottleneck: bottleneck_op,
    flash_attention_recommendation: shouldRecommendFlashAttention(config, bottleneck_op),
  };
}

function shouldRecommendFlashAttention(config, bottleneck) {
  if (!bottleneck || bottleneck.key !== 'softmax_attention') return null;
  const { seq_len } = config;
  const reduction = seq_len > 512 ? '40–60%' : '20–30%';
  return {
    recommended: true,
    reason: `Softmax/Attention is your primary sequential bottleneck at ${bottleneck.flop_fraction}% of FLOPs. Flash Attention 2 reduces attention memory exposure by ${reduction} by recomputing rather than storing full attention matrices. This directly targets your bottleneck.`,
    expected_gain_pct: seq_len > 512 ? '25–40' : '10–20',
  };
}
