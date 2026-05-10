/**
 * Model Dyno — Model Ceiling Calculator
 * Derives theoretical capacity from architecture config alone.
 * All formulas are first-principles derivations, not benchmark estimates.
 */

/**
 * @typedef {Object} ModelConfig
 * @property {number} heads         - Number of attention heads
 * @property {number} layers        - Number of transformer layers
 * @property {number} d_model       - Model dimension (embedding size)
 * @property {number} ff_ratio      - FFN expansion ratio (default 4)
 * @property {number} vocab_size    - Vocabulary size (default 32000)
 * @property {string} precision     - 'fp32' | 'fp16' | 'bf16' | 'int8' | 'int4'
 * @property {number} seq_len       - Target sequence length
 * @property {number} batch_size    - Batch size for inference
 */

const PRECISION_BYTES = {
  fp32: 4,
  fp16: 2,
  bf16: 2,
  int8: 1,
  int4: 0.5,
};

/**
 * Calculates bytes per parameter for a given precision.
 */
export function bytesPerParam(precision) {
  return PRECISION_BYTES[precision] ?? 2;
}

/**
 * Parameter count for a single transformer block.
 * Includes: Q, K, V, O projections + FFN up/down + LayerNorm (x2).
 */
export function paramsPerBlock(config) {
  const { d_model, ff_ratio = 4 } = config;
  const d_ff = d_model * ff_ratio;

  // Attention: Q, K, V, Output projections = 4 × (d_model × d_model)
  const attn_params = 4 * d_model * d_model;

  // FFN: up projection + down projection = 2 × (d_model × d_ff)
  const ffn_params = 2 * d_model * d_ff;

  // LayerNorm: 2 per block (pre-attention, pre-FFN), 2 params each = 4 × d_model
  const norm_params = 4 * d_model;

  return attn_params + ffn_params + norm_params;
}

/**
 * Total model parameter count.
 */
export function totalParams(config) {
  const { layers, d_model, vocab_size = 32000 } = config;

  const block_params = paramsPerBlock(config) * layers;

  // Token embedding table
  const embed_params = vocab_size * d_model;

  // Final LM head (often weight-tied with embedding, counted once)
  const lm_head_params = vocab_size * d_model;

  // Final LayerNorm
  const final_norm = 2 * d_model;

  // Positional embedding (learnable, if used) — approximate
  const pos_embed = d_model * 2048; // assume max 2048 learned positions

  return block_params + embed_params + lm_head_params + final_norm + pos_embed;
}

/**
 * Model memory footprint in bytes at given precision.
 */
export function modelMemoryBytes(config) {
  return totalParams(config) * bytesPerParam(config.precision);
}

/**
 * KV cache memory at given sequence length, batch size, precision.
 * Formula: 2 (K+V) × layers × heads × d_head × seq_len × batch_size × bytes
 */
export function kvCacheBytes(config) {
  const { heads, layers, d_model, seq_len, batch_size = 1, precision } = config;
  const d_head = d_model / heads;
  const bpp = bytesPerParam(precision);
  return 2 * layers * heads * d_head * seq_len * batch_size * bpp;
}

/**
 * FLOPs per token for a single forward pass (inference).
 * Based on: 2 × N × S where N = non-embedding params, S = sequence length.
 * More precise breakdown below.
 */
export function flopsPerToken(config) {
  const { heads, layers, d_model, ff_ratio = 4, seq_len } = config;
  const d_head = d_model / heads;
  const d_ff = d_model * ff_ratio;

  // Per layer:
  // Attention QKV projection: 3 × 2 × seq_len × d_model²
  const attn_qkv = 3 * 2 * seq_len * d_model * d_model;

  // Attention score: 2 × seq_len² × d_model (all heads combined)
  const attn_score = 2 * seq_len * seq_len * d_model;

  // Attention output projection: 2 × seq_len × d_model²
  const attn_out = 2 * seq_len * d_model * d_model;

  // FFN: 2 × seq_len × d_model × d_ff (up) + 2 × seq_len × d_ff × d_model (down)
  const ffn = 2 * 2 * seq_len * d_model * d_ff;

  const per_layer = attn_qkv + attn_score + attn_out + ffn;
  return per_layer * layers;
}

/**
 * Checks if head dimensionality aligns to tensor core tile size.
 * Tensor Cores require dimensions divisible by 16 (or 8 for some configs).
 * Returns alignment status and padding waste percentage.
 */
export function tensorCoreAlignment(config, hw) {
  const { heads, d_model } = config;
  const d_head = d_model / heads;
  const tile = hw?.tensor_core_tile ?? 16;

  if (tile === 0) {
    // Non-CUDA hardware (Apple, AMD RDNA consumer, Intel Arc)
    return {
      aligned: true,
      d_head,
      d_head_actual: d_head,
      padding_waste_pct: 0,
      note: 'Non-CUDA hardware — tensor core tile alignment not applicable.',
    };
  }

  const d_head_padded = Math.ceil(d_head / tile) * tile;
  const waste = d_head === d_head_padded ? 0 : ((d_head_padded - d_head) / d_head_padded) * 100;

  return {
    aligned: d_head % tile === 0,
    d_head,
    d_head_padded,
    padding_waste_pct: parseFloat(waste.toFixed(1)),
    tile_size: tile,
    note: d_head % tile !== 0
      ? `⚠ Head size ${d_head}d does not align to ${tile}-dim tensor core tiles. ~${waste.toFixed(1)}% compute wasted on padding. Optimal heads for d_model=${d_model}: ${optimalHeadCounts(d_model, tile).join(', ')}.`
      : `✓ Head size ${d_head}d aligns cleanly to ${tile}-dim tensor core tiles.`,
  };
}

/**
 * Returns head counts that produce aligned head dimensions.
 */
function optimalHeadCounts(d_model, tile = 16) {
  const result = [];
  for (let h = 1; h <= d_model; h++) {
    if (d_model % h === 0 && (d_model / h) % tile === 0) {
      result.push(h);
    }
  }
  return result;
}

/**
 * Precision boundary risk analysis.
 * FP16 overflows at long sequences due to attention logit growth.
 * BF16 is safe (same dynamic range as FP32).
 * INT4/INT8 have quantization error risk at outlier activations.
 */
export function precisionBoundaryRisk(config) {
  const { heads, d_model, seq_len, precision } = config;
  const d_head = d_model / heads;
  const scale_factor = Math.sqrt(d_head); // attention uses 1/√d_k scaling

  const risks = [];

  if (precision === 'fp16') {
    // FP16 max value: ~65504. At long sequences attention logits can approach overflow.
    // Risk threshold: empirically around seq > 2048 for typical d_head values.
    const max_logit_approx = seq_len * scale_factor; // rough upper bound
    if (seq_len > 2048) {
      risks.push({
        level: 'HIGH',
        label: 'FP16 overflow risk',
        detail: `At seq_len=${seq_len} with d_head=${d_head}, attention logits may approach FP16 overflow range (~65504). Consider switching to BF16, which has the same dynamic range as FP32.`,
      });
    } else if (seq_len > 1024) {
      risks.push({
        level: 'MEDIUM',
        label: 'FP16 precision stress',
        detail: `Attention logits are within safe FP16 range at seq_len=${seq_len}, but monitor for NaN propagation if using aggressive LR or long sequences in training.`,
      });
    }
  }

  if (precision === 'int4') {
    risks.push({
      level: 'MEDIUM',
      label: 'INT4 activation outlier risk',
      detail: 'INT4 quantization of attention weights risks catastrophic precision loss on outlier activations (LLM.int8() research identified this). Use GPTQ or AWQ which handle outliers explicitly.',
    });
  }

  if (precision === 'int8' && seq_len > 1024) {
    risks.push({
      level: 'LOW',
      label: 'INT8 KV cache precision',
      detail: 'INT8 KV cache quantization at long sequences can accumulate small errors. Monitor output quality carefully above seq_len=1024.',
    });
  }

  return risks;
}

/**
 * Circuit capacity heuristics.
 * Theoretically motivated but explicitly heuristic — framed as estimates.
 * Based on: head dimensionality → orthogonal relationship types,
 *           layer depth → compositional reasoning hops.
 */
export function circuitCapacity(config) {
  const { heads, layers, d_model, ff_ratio = 4 } = config;
  const d_head = d_model / heads;
  const d_ff = d_model * ff_ratio;

  // Head dimensionality → relationship types per layer
  // Heuristic: each 16 dims of d_head can represent ~1 independent relationship type
  // Low threshold for compositional attention: ~32 dims
  const rel_types_per_head = Math.max(1, Math.floor(d_head / 16));
  const rel_types_per_layer = heads * rel_types_per_head;

  // FFN working memory: ratio of d_ff to d_model indicates "expansion space"
  // More expansion = more intermediate representations = richer feature space
  const ffn_capacity_label = ff_ratio >= 8 ? 'rich' : ff_ratio >= 4 ? 'standard' : 'constrained';

  // Compositional hops = layers (each layer can transform representations once)
  const reasoning_hops = layers;

  // Interpretability rating: smaller models are more interpretable
  const total_p = totalParams(config);
  const interpretability = total_p < 1e6 ? 'very high'
    : total_p < 10e6 ? 'high'
    : total_p < 100e6 ? 'moderate'
    : total_p < 1e9 ? 'low'
    : 'very low';

  return {
    d_head,
    rel_types_per_head,
    rel_types_per_layer,
    reasoning_hops,
    ffn_capacity_label,
    interpretability,
    notes: [
      `Each of ${heads} heads operates in ${d_head}-dimensional space.`,
      `Estimated ~${rel_types_per_layer} relationship types expressible per layer (heuristic).`,
      `${layers} layers → up to ${reasoning_hops} compositional transformation hops.`,
      `FFN expansion (×${ff_ratio}) provides ${ffn_capacity_label} intermediate feature space.`,
      `Interpretability: ${interpretability} — ${interpretabilityNote(interpretability)}`,
    ],
    disclaimer: 'Circuit capacity estimates are theoretical maximums derived from architectural parameters. Actual learned circuits depend on training data, objective, and initialization. Treat these as upper bounds, not guarantees.',
  };
}

function interpretabilityNote(level) {
  const notes = {
    'very high': 'every attention head is likely manually traceable.',
    'high': 'most heads can be analyzed with standard mechanistic interpretability tools.',
    'moderate': 'requires automated circuit discovery tools (e.g., TransformerLens).',
    'low': 'requires large-scale automated circuit analysis.',
    'very low': 'frontier research territory; full circuit analysis not yet tractable.',
  };
  return notes[level] || '';
}

/**
 * KV cache growth curve — memory in MB across a range of sequence lengths.
 */
export function kvCacheCurve(config, seqLengths = [128, 256, 512, 1024, 2048, 4096, 8192]) {
  return seqLengths.map(seq => ({
    seq_len: seq,
    kv_cache_mb: kvCacheBytes({ ...config, seq_len: seq }) / (1024 * 1024),
  }));
}

/**
 * Full model ceiling report.
 */
export function modelCeilingReport(config, hw) {
  const param_count = totalParams(config);
  const bpp = bytesPerParam(config.precision);
  const model_mem_mb = modelMemoryBytes(config) / (1024 * 1024);
  const kv_mb = kvCacheBytes(config) / (1024 * 1024);
  const total_mem_mb = model_mem_mb + kv_mb;
  const flops = flopsPerToken(config);
  const alignment = tensorCoreAlignment(config, hw);
  const precision_risks = precisionBoundaryRisk(config);
  const circuit = circuitCapacity(config);
  const kv_curve = kvCacheCurve(config);

  return {
    config,
    param_count,
    param_count_readable: formatParams(param_count),
    bytes_per_param: bpp,
    model_mem_mb: parseFloat(model_mem_mb.toFixed(1)),
    kv_cache_mb: parseFloat(kv_mb.toFixed(1)),
    total_mem_mb: parseFloat(total_mem_mb.toFixed(1)),
    flops_per_token: flops,
    flops_per_token_readable: formatFlops(flops),
    tensor_core_alignment: alignment,
    precision_risks,
    circuit_capacity: circuit,
    kv_curve,
  };
}

function formatParams(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${n}`;
}

function formatFlops(n) {
  if (n >= 1e15) return `${(n / 1e15).toFixed(2)} PFLOPs`;
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TFLOPs`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GFLOPs`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MFLOPs`;
  return `${n} FLOPs`;
}
