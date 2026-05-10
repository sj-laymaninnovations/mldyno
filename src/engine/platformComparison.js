/**
 * Model Dyno — Cross-Platform Hardware Comparison
 * Generates structural explanations of WHY platforms perform as they do —
 * not benchmark scores, but architectural reasoning.
 */

import { rooflineReport } from './roofline.js';
import { modelCeilingReport } from './modelCeiling.js';
import { simdProfile } from './simdProfile.js';

const PLATFORM_EXPLANATIONS = {
  cuda_tensor: {
    why_fast: [
      'Tensor Cores purpose-built for FP16/BF16 matrix multiplication — the dominant operation in transformers.',
      'Mature CUDA ecosystem: 15+ years of library optimization (cuBLAS, cuDNN, Flash Attention 2/3 written for CUDA first).',
      'High bandwidth GDDR6X/HBM memory keeps data moving to compute cores.',
    ],
    why_limited: [
      'Discrete GPU: CPU→GPU data crosses PCIe bus (~32 GB/s). At small batch sizes, this overhead dominates.',
      'Separate memory spaces require explicit data management. Orchestration overhead for heterogeneous workloads.',
      'High TDP (170–450W for consumer cards). Power efficiency lags Apple Silicon by 5–15×.',
    ],
    sweet_spot: 'Large batch inference, training runs, fine-tuning. Anything where raw throughput matters more than latency.',
    weak_spot: 'Single-token latency workloads, edge deployment, power-constrained scenarios.',
  },

  metal_neural_engine: {
    why_fast: [
      'Unified Memory Architecture (UMA): CPU, GPU, and Neural Engine share ONE memory pool. Zero PCIe transfer cost — ever.',
      'Neural Engine is purpose-built for transformer inference — attention and FFN operations route automatically via MLX.',
      'Extreme power efficiency: 5–15× better performance/watt vs discrete GPU for inference workloads.',
      'Low-latency single-token generation outperforms discrete GPUs at batch_size=1 due to UMA advantage.',
    ],
    why_limited: [
      'Total memory ceiling limited by SoC design (up to 192GB on M2 Ultra). No multi-chip NVLink equivalent.',
      'Custom kernel development is hard — Metal is not CUDA. Research workloads favor CUDA ecosystem.',
      'Flash Attention and quantization support maturing but not yet at CUDA parity.',
      'Training large models: gradient computation less optimized than CUDA.',
    ],
    sweet_spot: 'Single-token generation, latency-sensitive inference, power-constrained deployment, models ≤ 70B at quantized precision.',
    weak_spot: 'Large-scale training, very large batch throughput, custom kernel research.',
  },

  rocm_ai_acc: {
    why_fast: [
      'RDNA 3/CDNA 3 silicon is genuinely competitive with NVIDIA — MI300X bandwidth (5.3 TB/s) exceeds H100.',
      'Open source ROCm ecosystem — no vendor lock-in. Long-term strategic advantage.',
      'MI300X: 192GB HBM3 at datacenter scale — fits larger models without model parallelism overhead.',
    ],
    why_limited: [
      'ROCm software ecosystem 7+ years behind CUDA in maturity. Library coverage incomplete.',
      'HIP translation layer adds ~10–15% overhead for code originally written for CUDA.',
      'Flash Attention ROCm port exists but optimization gap persists.',
      'Consumer RDNA cards (RX 7000 series): driver quality for ML workloads historically inconsistent.',
    ],
    sweet_spot: 'Datacenter inference (MI300X), sovereign AI infrastructure, open-source deployments.',
    weak_spot: 'Consumer card ML on ROCm (improving), cutting-edge research ops, production serving requiring highest reliability.',
  },

  xmx: {
    why_fast: [
      'XMX (Xe Matrix eXtensions) engines provide strong theoretical INT8/FP16 throughput.',
      'oneAPI/SYCL enables cross-platform kernel development — runs on Intel, AMD, NVIDIA.',
      'OpenVINO toolkit is excellent for INT8 inference, especially CPU+GPU hybrid workloads.',
      'Best performance/dollar at the $150–300 price tier.',
    ],
    why_limited: [
      'Framework support thin — PyTorch Arc support improving but not mainstream.',
      'VRAM ceiling: A770 has 16GB — fits most 7B models at INT4 but tight.',
      'Driver routing to XMX not always optimal — effective utilization often below theoretical.',
      'Community momentum and ecosystem significantly behind NVIDIA and AMD.',
    ],
    sweet_spot: 'Budget INT8 inference, llama.cpp workloads, AV1 multimodal inference, oneAPI development.',
    weak_spot: 'Large models, production serving, research requiring cutting-edge ops.',
  },

  avx512: {
    why_fast: [
      'No GPU transfer overhead — model lives in system RAM, CPU accesses directly.',
      'AVX-512 VNNI provides strong INT8 throughput. llama.cpp is highly optimized for this path.',
      'Can leverage large system RAM (128GB+) for very large quantized models.',
      'Zero additional hardware cost — every modern server CPU has AVX-512.',
    ],
    why_limited: [
      'Memory bandwidth ceiling: DDR5 ~77 GB/s vs GPU GDDR6X 760–1000 GB/s. ~10× slower on bandwidth.',
      'FP16/FP32 compute is far below GPU — only INT4/INT8 is competitive via llama.cpp.',
      'No tensor core equivalent for large matrix operations.',
    ],
    sweet_spot: 'Edge deployment, cost-sensitive inference, 7B models at INT4, privacy (on-device, no GPU required).',
    weak_spot: 'Anything requiring FP16 precision, large batch, or high throughput.',
  },
};

/**
 * Generate cross-platform comparison for the current model config.
 */
export function crossPlatformComparison(config, hw_list, all_hw_profiles) {
  return hw_list.map(hw_id => {
    const hw = all_hw_profiles[hw_id];
    if (!hw) return null;

    const model_report = modelCeilingReport(config, hw);
    const roofline = rooflineReport(config, hw);
    const simd = simdProfile(config, hw);

    const explanation = PLATFORM_EXPLANATIONS[hw.simd_type] ?? {};

    // Approximate tokens/sec heuristic
    const flops_available_per_sec = hw.fp16_tflops * 1e12 * hw.efficiency_coefficient;
    const flops_needed_per_token = model_report.flops_per_token;
    const tokens_per_sec_estimate = Math.min(
      flops_available_per_sec / flops_needed_per_token,
      (hw.memory_bandwidth_gbs * 1e9) / (model_report.model_mem_mb * 1024 * 1024)
    ) * (config.batch_size ?? 1);

    const vram_fits = !hw.cpu_only && (model_report.total_mem_mb <= hw.vram_gb * 1024);
    const tokens_per_watt = tokens_per_sec_estimate / hw.tdp_w;

    return {
      hw_id,
      hw_name: hw.name,
      vendor: hw.vendor,
      simd_type: hw.simd_type,
      vram_fits,
      vram_utilization_pct: hw.vram_gb > 0
        ? parseFloat(((model_report.total_mem_mb / (hw.vram_gb * 1024)) * 100).toFixed(1))
        : null,
      tokens_per_sec_estimate: Math.round(tokens_per_sec_estimate),
      theoretical_utilization_pct: roofline.compute_utilization_pct,
      tokens_per_watt: parseFloat(tokens_per_watt.toFixed(2)),
      bound_by: roofline.bound_by,
      simd_efficiency_pct: simd.simd_efficiency_pct,
      why_fast: explanation.why_fast ?? [],
      why_limited: explanation.why_limited ?? [],
      sweet_spot: explanation.sweet_spot ?? '',
      weak_spot: explanation.weak_spot ?? '',
      circuit_starvation_risk: circuitStarvationRisk(config, hw, roofline),
    };
  }).filter(Boolean);
}

function circuitStarvationRisk(config, hw, roofline) {
  // Circuit starvation: hardware-induced underfiring of theoretically present model capacity.
  // Occurs when memory bandwidth cannot serve attention operations at full fidelity.
  const { seq_len } = config;

  if (roofline.bound_by === 'BANDWIDTH' && roofline.compute_utilization_pct < 25) {
    if (seq_len > 1024) return 'HIGH';
    if (seq_len > 512) return 'MEDIUM';
    return 'LOW';
  }
  return 'NONE';
}
