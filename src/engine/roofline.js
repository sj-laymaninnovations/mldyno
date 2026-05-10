/**
 * Model Dyno — Roofline Calculator
 * Identifies whether a given model-hardware pair is compute-bound or
 * memory-bandwidth-bound, and calculates the effective utilization.
 *
 * The Roofline Model (Williams et al., 2009):
 *   Performance (FLOP/s) = min(peak_flops, bandwidth × arithmetic_intensity)
 *   Arithmetic Intensity (AI) = FLOPs / Bytes moved
 */

import { flopsPerToken, totalParams, bytesPerParam, kvCacheBytes } from './modelCeiling.js';

/**
 * Calculates bytes moved per token during inference.
 * Includes: weight reads + KV cache reads/writes + activations.
 */
function bytesMovedPerToken(config, hw) {
  const { layers, d_model, ff_ratio = 4, seq_len, batch_size = 1, precision } = config;
  const bpp = bytesPerParam(precision);
  const d_ff = d_model * ff_ratio;

  // Weight bytes per layer (must be read from VRAM each forward pass)
  // Attention: Q, K, V, O = 4 × d_model²
  const attn_weight_bytes = 4 * d_model * d_model * bpp;
  // FFN: up + down = 2 × d_model × d_ff
  const ffn_weight_bytes = 2 * d_model * d_ff * bpp;
  const layer_weight_bytes = attn_weight_bytes + ffn_weight_bytes;

  // Activation bytes (intermediate tensors in attention)
  // Q, K, V tensors: 3 × seq_len × d_model × bpp
  const activation_bytes = 3 * seq_len * d_model * bpp;

  // KV cache read per token (reading existing KV for attention)
  const kv_read_bytes = kvCacheBytes(config) / seq_len; // per token

  const total_per_layer = layer_weight_bytes + activation_bytes + kv_read_bytes;
  return total_per_layer * layers * batch_size;
}

/**
 * Arithmetic Intensity: FLOPs per byte of memory traffic.
 * This is the key roofline metric.
 */
export function arithmeticIntensity(config, hw) {
  const flops = flopsPerToken(config);
  const bytes = bytesMovedPerToken(config, hw);
  return flops / bytes;
}

/**
 * Roofline ceiling: performance limit given hardware.
 * Returns the bottleneck performance in FLOP/s.
 */
export function rooflineCeiling(config, hw) {
  const ai = arithmeticIntensity(config, hw);
  const bw_ceiling = hw.memory_bandwidth_gbs * 1e9 * ai; // FLOPs/s if bandwidth-bound
  const compute_ceiling = hw.fp16_tflops * 1e12;           // FLOPs/s if compute-bound

  const bound_by = ai < ridgePoint(hw) ? 'BANDWIDTH' : 'COMPUTE';
  const effective_ceiling = Math.min(bw_ceiling, compute_ceiling);

  return {
    arithmetic_intensity: parseFloat(ai.toFixed(3)),
    ridge_point: parseFloat(ridgePoint(hw).toFixed(3)),
    bandwidth_ceiling_tflops: parseFloat((bw_ceiling / 1e12).toFixed(2)),
    compute_ceiling_tflops: parseFloat((compute_ceiling / 1e12).toFixed(2)),
    effective_ceiling_tflops: parseFloat((effective_ceiling / 1e12).toFixed(2)),
    bound_by,
  };
}

/**
 * Ridge point: the AI at which a system transitions from bandwidth-bound
 * to compute-bound. Below this = bandwidth bottleneck; above = compute bottleneck.
 * Ridge Point = Peak FLOPs / Peak Bandwidth
 */
export function ridgePoint(hw) {
  return (hw.fp16_tflops * 1e12) / (hw.memory_bandwidth_gbs * 1e9);
}

/**
 * Effective utilization: what fraction of theoretical peak FLOP/s is achievable.
 * Accounts for hardware efficiency coefficient (empirical overhead).
 */
export function effectiveUtilization(config, hw) {
  const roof = rooflineCeiling(config, hw);
  const theoretical_peak = hw.fp16_tflops * 1e12;
  const hardware_efficiency = hw.efficiency_coefficient ?? 0.72;

  // Practical ceiling = roofline ceiling × hardware efficiency
  const practical_ceiling = roof.effective_ceiling_tflops * hardware_efficiency;
  const utilization_pct = (practical_ceiling / (hw.fp16_tflops * hardware_efficiency)) * 100;

  return {
    practical_ceiling_tflops: parseFloat(practical_ceiling.toFixed(2)),
    theoretical_peak_tflops: parseFloat((theoretical_peak / 1e12).toFixed(2)),
    hardware_efficiency_pct: parseFloat((hardware_efficiency * 100).toFixed(1)),
    compute_utilization_pct: parseFloat(Math.min(100, utilization_pct).toFixed(1)),
  };
}

/**
 * Thermal signature prediction based on bottleneck type.
 * Heat is a tell — different bottlenecks produce different thermal patterns.
 */
export function thermalSignaturePrediction(bound_by, hw) {
  const signatures = {
    BANDWIDTH: {
      label: 'Memory bandwidth bound',
      vram_temp: 'HIGH',
      compute_temp: 'MODERATE',
      vrm_temp: 'MODERATE',
      explanation: 'VRAM is being hammered — data is moving continuously but compute cores are often idle waiting. Expect VRAM junction temp elevated relative to GPU die temp.',
      thermal_tell: 'VRAM hot / Compute moderate — classic bandwidth-bound signature.',
    },
    COMPUTE: {
      label: 'Compute bound',
      vram_temp: 'MODERATE',
      compute_temp: 'HIGH',
      vrm_temp: 'HIGH',
      explanation: 'Tensor cores are at or near saturation. VRMs (voltage regulators) will run hot since sustained max compute draws near TDP. This is good utilization — the hardware is working.',
      thermal_tell: 'Compute hot / VRM hot / VRAM moderate — compute-bound signature.',
    },
    TRANSFER: {
      label: 'PCIe transfer bound',
      vram_temp: 'LOW',
      compute_temp: 'LOW',
      vrm_temp: 'LOW',
      explanation: 'Both VRAM and compute are underutilized because data is not arriving fast enough from CPU RAM via PCIe. Everything runs cool but performance is poor. Common with very small batch sizes and frequent CPU↔GPU transfers.',
      thermal_tell: 'Everything cool, low throughput — data starvation signature.',
    },
  };

  // Apple UMA — no transfer overhead, different signature
  if (hw.simd_type === 'metal_neural_engine') {
    return {
      label: 'Unified memory — no transfer overhead',
      vram_temp: 'N/A',
      compute_temp: 'MODERATE',
      vrm_temp: 'LOW',
      explanation: 'Apple Silicon shares memory between CPU, GPU, and Neural Engine. No PCIe transfer. SoC thermal behavior is integrated — the whole chip runs warm rather than hot spots.',
      thermal_tell: 'Uniform moderate SoC warmth. No VRAM/compute split — unified thermal.',
    };
  }

  return signatures[bound_by] || signatures.BANDWIDTH;
}

/**
 * Full roofline report.
 */
export function rooflineReport(config, hw) {
  const ceiling = rooflineCeiling(config, hw);
  const utilization = effectiveUtilization(config, hw);
  const thermal = thermalSignaturePrediction(ceiling.bound_by, hw);

  // The gap: what is being "lost"
  const gap_pct = 100 - utilization.compute_utilization_pct;
  const gap_explanation = gapExplanation(ceiling.bound_by, config, hw, gap_pct);

  return {
    ...ceiling,
    ...utilization,
    thermal_signature: thermal,
    gap_pct: parseFloat(gap_pct.toFixed(1)),
    gap_explanation,
  };
}

function gapExplanation(bound_by, config, hw, gap_pct) {
  const hw_name = hw.name;
  const { batch_size = 1, seq_len } = config;

  if (bound_by === 'BANDWIDTH') {
    return `Your ${hw_name} is memory bandwidth bound at this configuration. ${gap_pct.toFixed(0)}% of theoretical compute capacity is idle — tensor cores are waiting for data. `
      + `At batch_size=${batch_size}, data is not arriving fast enough to keep compute busy. `
      + (batch_size < 8 ? `Increasing batch size to 8–16 is the single most effective change — it increases arithmetic intensity and moves you toward the compute-bound regime.` : `You're already at a reasonable batch size; consider Flash Attention or KV cache optimization to reduce bandwidth pressure.`);
  }

  if (bound_by === 'COMPUTE') {
    return `Your ${hw_name} is compute bound — excellent utilization. ${(100 - gap_pct).toFixed(0)}% of theoretical compute is being used. `
      + `The remaining ${gap_pct.toFixed(0)}% gap represents hardware efficiency overhead (kernel launch latency, scheduling, etc.) which is unavoidable at the current software stack level.`;
  }

  return `Performance gap of ${gap_pct.toFixed(0)}% detected. Review data pipeline and batch construction — potential CPU-GPU transfer bottleneck.`;
}
