#!/usr/bin/env python3
"""
Model Dyno — Hardware Database Generator
Pulls real GPU specs from TechPowerUp via the dbgpu library (MIT licensed)
and outputs a structured JSON file consumed by the web app.

Run: python3 scripts/generate_hw_db.py
Output: public/hw_database.json
"""

import json, sys, math
from pathlib import Path
from dbgpu import GPUDatabase

# ─── GPU TARGETS ─────────────────────────────────────────────────────────────
# Canonical TechPowerUp names to pull.
# Curated list covering consumer → datacenter, all major vendors.
# Keys use manufacturer_prefixed_name_map format from dbgpu
TARGETS = [
    # NVIDIA Consumer/Prosumer
    ("nvidia-geforce-rtx-3060-12gb",  "consumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-3060-ti",    "consumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-3070",       "consumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-3080",       "consumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-3080-ti",    "consumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-3090",       "prosumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-3090-ti",    "prosumer",  "cuda_tensor", 3, 16),
    ("nvidia-geforce-rtx-4060",       "consumer",  "cuda_tensor", 4, 16),
    ("nvidia-geforce-rtx-4060-ti",    "consumer",  "cuda_tensor", 4, 16),
    ("nvidia-geforce-rtx-4070",       "consumer",  "cuda_tensor", 4, 16),
    ("nvidia-geforce-rtx-4070-ti",    "consumer",  "cuda_tensor", 4, 16),
    ("nvidia-geforce-rtx-4080",       "prosumer",  "cuda_tensor", 4, 16),
    ("nvidia-geforce-rtx-4090",       "prosumer",  "cuda_tensor", 4, 16),
    # AMD Consumer
    ("amd-radeon-rx-6800-xt",         "consumer",  "rocm_ai_acc", 0, 0),
    ("amd-radeon-rx-7900-xt",         "consumer",  "rocm_ai_acc", 0, 0),
    ("amd-radeon-rx-7900-xtx",        "consumer",  "rocm_ai_acc", 0, 0),
    ("amd-radeon-rx-9070",            "consumer",  "rocm_ai_acc", 0, 0),
    ("amd-radeon-rx-9070-xt",         "consumer",  "rocm_ai_acc", 0, 0),
    # Intel Arc
    ("intel-arc-a770",                "consumer",  "xmx",         0, 0),
    ("intel-arc-a750",                "consumer",  "xmx",         0, 0),
    ("intel-arc-b580",                "consumer",  "xmx",         0, 0),
]

# Manual overrides for datacenter cards not in TechPowerUp with full ML specs
DATACENTER_OVERRIDES = [
    {
        "id": "nvidia-a100-80gb",
        "name": "NVIDIA A100 (80GB SXM)",
        "vendor": "NVIDIA",
        "category": "datacenter",
        "architecture": "Ampere",
        "vram_gb": 80,
        "vram_type": "HBM2e",
        "memory_bandwidth_gbs": 2039,
        "memory_bus_bits": 5120,
        "fp16_tflops": 312.0,
        "fp32_tflops": 77.4,
        "int8_tops": 624,
        "tensor_core_gen": 3,
        "tensor_core_tile": 16,
        "tdp_w": 400,
        "pcie_gen": 4,
        "has_nvlink": True,
        "nvlink_bw_gbs": 600,
        "simd_type": "cuda_tensor",
        "efficiency_coefficient": 0.78,
        "source": "manual",
        "notes": "HBM2e delivers 2x+ bandwidth vs GDDR6X. NVLink enables multi-GPU without PCIe bottleneck.",
    },
    {
        "id": "nvidia-h100-sxm",
        "name": "NVIDIA H100 SXM (80GB)",
        "vendor": "NVIDIA",
        "category": "datacenter",
        "architecture": "Hopper",
        "vram_gb": 80,
        "vram_type": "HBM3",
        "memory_bandwidth_gbs": 3350,
        "memory_bus_bits": 5120,
        "fp16_tflops": 989.4,
        "fp32_tflops": 66.9,
        "int8_tops": 1978,
        "tensor_core_gen": 4,
        "tensor_core_tile": 16,
        "tdp_w": 700,
        "pcie_gen": 5,
        "has_nvlink": True,
        "nvlink_bw_gbs": 900,
        "simd_type": "cuda_tensor",
        "efficiency_coefficient": 0.80,
        "source": "manual",
        "notes": "HBM3 at 3.35 TB/s. Native FP8 training. Transformer Engine with dynamic precision switching.",
    },
    {
        "id": "amd-mi300x",
        "name": "AMD MI300X (192GB)",
        "vendor": "AMD",
        "category": "datacenter",
        "architecture": "CDNA 3",
        "vram_gb": 192,
        "vram_type": "HBM3",
        "memory_bandwidth_gbs": 5300,
        "memory_bus_bits": 8192,
        "fp16_tflops": 1307.0,
        "fp32_tflops": 163.0,
        "int8_tops": 2614,
        "tensor_core_gen": 0,
        "tensor_core_tile": 0,
        "tdp_w": 750,
        "pcie_gen": 5,
        "has_nvlink": False,
        "simd_type": "rocm_ai_acc",
        "efficiency_coefficient": 0.70,
        "source": "manual",
        "notes": "192GB HBM3. 5.3 TB/s bandwidth. Fits 70B+ models in full FP16. Competitive with H100.",
    },
    # Apple Silicon — no TechPowerUp equivalents
    {
        "id": "apple-m3-pro",
        "name": "Apple M3 Pro",
        "vendor": "Apple",
        "category": "consumer",
        "architecture": "M3 Pro",
        "vram_gb": 36,
        "vram_type": "Unified (LPDDR5)",
        "memory_bandwidth_gbs": 150,
        "memory_bus_bits": 192,
        "fp16_tflops": 22.0,
        "fp32_tflops": 11.0,
        "int8_tops": 18,
        "neural_engine_tops": 18,
        "tensor_core_gen": 0,
        "tensor_core_tile": 0,
        "tdp_w": 30,
        "pcie_gen": 0,
        "has_nvlink": False,
        "simd_type": "metal_neural_engine",
        "unified_memory": True,
        "efficiency_coefficient": 0.82,
        "source": "manual",
        "notes": "UMA eliminates CPU→GPU transfer. M3 Pro has slightly lower BW than M2 Pro but better per-watt.",
    },
    {
        "id": "apple-m4-pro",
        "name": "Apple M4 Pro",
        "vendor": "Apple",
        "category": "consumer",
        "architecture": "M4 Pro",
        "vram_gb": 48,
        "vram_type": "Unified (LPDDR5X)",
        "memory_bandwidth_gbs": 273,
        "memory_bus_bits": 256,
        "fp16_tflops": 54.4,
        "fp32_tflops": 27.2,
        "int8_tops": 38,
        "neural_engine_tops": 38,
        "tensor_core_gen": 0,
        "tensor_core_tile": 0,
        "tdp_w": 40,
        "pcie_gen": 0,
        "has_nvlink": False,
        "simd_type": "metal_neural_engine",
        "unified_memory": True,
        "efficiency_coefficient": 0.85,
        "source": "manual",
        "notes": "38 TOPS Neural Engine + 273 GB/s UMA. Strong inference at low power. On Sean's Mac Mini.",
    },
    {
        "id": "apple-m4-max",
        "name": "Apple M4 Max",
        "vendor": "Apple",
        "category": "prosumer",
        "architecture": "M4 Max",
        "vram_gb": 128,
        "vram_type": "Unified (LPDDR5X)",
        "memory_bandwidth_gbs": 546,
        "memory_bus_bits": 512,
        "fp16_tflops": 109.0,
        "fp32_tflops": 54.5,
        "int8_tops": 38,
        "neural_engine_tops": 38,
        "tensor_core_gen": 0,
        "tensor_core_tile": 0,
        "tdp_w": 92,
        "pcie_gen": 0,
        "has_nvlink": False,
        "simd_type": "metal_neural_engine",
        "unified_memory": True,
        "efficiency_coefficient": 0.86,
        "source": "manual",
        "notes": "128GB unified memory. Can run 70B at Q4. 546 GB/s bandwidth.",
    },
    {
        "id": "cpu-avx512",
        "name": "CPU Only (AVX-512, DDR5)",
        "vendor": "CPU",
        "category": "cpu",
        "architecture": "x86 AVX-512",
        "vram_gb": 0,
        "vram_type": "System RAM (DDR5)",
        "memory_bandwidth_gbs": 76.8,
        "memory_bus_bits": 128,
        "fp16_tflops": 2.0,
        "fp32_tflops": 1.0,
        "int8_tops": 8,
        "tensor_core_gen": 0,
        "tensor_core_tile": 0,
        "tdp_w": 125,
        "pcie_gen": 0,
        "has_nvlink": False,
        "simd_type": "avx512",
        "efficiency_coefficient": 0.90,
        "source": "manual",
        "notes": "llama.cpp INT4/INT8 on CPU is viable for 7B models. Memory bandwidth is the ceiling.",
    },
]

# Efficiency coefficients by architecture (empirical throughput vs theoretical)
EFFICIENCY_BY_ARCH = {
    "Ampere": 0.71,
    "Ada Lovelace": 0.74,
    "Hopper": 0.80,
    "RDNA 2": 0.60,
    "RDNA 3": 0.63,
    "RDNA 4": 0.66,
    "Alchemist": 0.52,
    "Battlemage": 0.58,
}

# PCIe gen by bus_interface string
def parse_pcie_gen(bus_str):
    if not bus_str:
        return 4
    for gen in [5, 4, 3, 2, 1]:
        if f"{gen}.0" in bus_str or f"PCIe {gen}" in bus_str:
            return gen
    return 4

def normalize_vendor(manufacturer):
    m = (manufacturer or "").upper()
    if "NVIDIA" in m: return "NVIDIA"
    if "AMD" in m or "ATI" in m: return "AMD"
    if "INTEL" in m: return "Intel"
    return manufacturer

def vendor_badge(vendor):
    return {"NVIDIA": "nvidia", "AMD": "amd", "Intel": "intel"}.get(vendor, "other")

def slugify(name):
    return name.lower().replace(" ", "-").replace("/", "-").replace("(", "").replace(")", "").replace(".", "")

def build_gpu_entry(gpu, category, simd_type, tensor_gen, tensor_tile):
    vendor = normalize_vendor(gpu.manufacturer)
    fp16 = (gpu.half_float_performance_gflop_s or 0) / 1000  # TFLOPS
    fp32 = (gpu.single_float_performance_gflop_s or 0) / 1000
    bw = gpu.memory_bandwidth_gb_s or 0
    vram = gpu.memory_size_gb or 0
    tdp = gpu.thermal_design_power_w or 0
    arch = gpu.architecture or ""
    eff = EFFICIENCY_BY_ARCH.get(arch, 0.70)
    pcie = parse_pcie_gen(gpu.bus_interface)
    hw_id = f"{vendor_badge(vendor)}-{slugify(gpu.name)}"

    return {
        "id": hw_id,
        "name": gpu.name,
        "vendor": vendor,
        "category": category,
        "architecture": arch,
        "vram_gb": float(vram),
        "vram_type": gpu.memory_type or "GDDR6",
        "memory_bandwidth_gbs": float(round(bw, 1)),
        "memory_bus_bits": gpu.memory_bus_bits or 0,
        "fp16_tflops": float(round(fp16, 1)),
        "fp32_tflops": float(round(fp32, 1)),
        "int8_tops": float(round(fp16 * 2, 0)),  # approximate; INT8 ~ 2x FP16
        "tensor_core_gen": tensor_gen,
        "tensor_core_tile": tensor_tile,
        "tdp_w": int(tdp),
        "pcie_gen": pcie,
        "has_nvlink": False,
        "simd_type": simd_type,
        "efficiency_coefficient": eff,
        "source": "techpowerup",
        "tpu_url": gpu.tpu_url,
        "release_date": gpu.release_date.isoformat() if gpu.release_date else None,
        "shading_units": gpu.shading_units,
        "tensor_cores": gpu.tensor_cores,
        "streaming_multiprocessors": gpu.streaming_multiprocessors,
        "notes": f"Data from TechPowerUp ({gpu.tpu_url}). Architecture: {arch}.",
    }

def main():
    out_dir = Path(__file__).parent.parent / "public"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "hw_database.json"

    print("Loading TechPowerUp database via dbgpu...")
    db = GPUDatabase.default()

    entries = {}
    errors = []

    # manufacturer_prefixed_name_map: prefixed_key -> spec_key -> specifications[spec_key]
    prefixed = db.manufacturer_prefixed_name_map

    for (key, category, simd, tgen, ttile) in TARGETS:
        try:
            spec_key = prefixed[key]
            gpu = db.specifications[spec_key]
            entry = build_gpu_entry(gpu, category, simd, tgen, ttile)
            entries[entry["id"]] = entry
            print(f"  ✓ {gpu.name} — {entry['memory_bandwidth_gbs']} GB/s, {entry['fp16_tflops']} TFLOPS FP16")
        except KeyError:
            errors.append(key)
            print(f"  ✗ Not found: {key}")

    # Add manual overrides (datacenter + Apple)
    for entry in DATACENTER_OVERRIDES:
        entries[entry["id"]] = entry
        print(f"  + {entry['name']} (manual override)")

    output = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "source": "TechPowerUp GPU Database via dbgpu (MIT), manual specs for datacenter/Apple",
        "count": len(entries),
        "hardware": entries,
        "categories": {
            "consumer": "Consumer GPUs",
            "prosumer": "Prosumer / Workstation GPUs",
            "datacenter": "Datacenter GPUs",
            "cpu": "CPU-Only",
        }
    }

    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nWrote {len(entries)} entries to {out_path}")
    if errors:
        print(f"Not found ({len(errors)}): {', '.join(errors)}")

if __name__ == "__main__":
    main()
