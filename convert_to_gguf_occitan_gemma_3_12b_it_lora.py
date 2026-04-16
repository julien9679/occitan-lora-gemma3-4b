#!/usr/bin/env python3
"""
Convert merged Gemma model to GGUF and produce multiple quant levels.
Requires llama.cpp to be cloned and built alongside this script.
  git clone https://github.com/ggerganov/llama.cpp
  cd llama.cpp && make -j$(nproc)
  pip install -r llama.cpp/requirements.txt
"""

import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MERGED_MODEL   = Path("./occitan-gemma-3-12b-it-lora-merged")
GGUF_DIR       = Path("./occitan-gemma-3-12b-it-lora-gguf")
LLAMA_CPP_DIR  = Path("./llama.cpp")
QUANTIZE_BIN   = LLAMA_CPP_DIR / "build/bin/llama-quantize"

# Base conversion output (f16 — lossless, used as source for quantisation)
GGUF_FILENAME  = "occitan-gemma-3-12b-it-lora"
GGUF_F16       = GGUF_DIR / (GGUF_FILENAME + "-f16.gguf")

# Quant levels to produce from the f16 base.
# Q4_K_M  — main recommendation, ~2.5GB, best quality/size tradeoff
# Q5_K_M  — higher quality, ~3GB, for users with more RAM
# Q8_0    — near-lossless, ~4.5GB, for power users
# Q2_K    — aggressive, ~1.5GB, for very constrained hardware
QUANTS = [
    "Q4_K_M",
    "Q5_K_M",
    "Q8_0",
    "Q2_K",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run(cmd, **kwargs):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    subprocess.run(cmd, check=True, **kwargs)


def check_prerequisites():
    convert_script = LLAMA_CPP_DIR / "convert_hf_to_gguf.py"
    quantize_bin   = QUANTIZE_BIN

    if not convert_script.exists():
        print(f"ERROR: {convert_script} not found.")
        print("Clone and build llama.cpp first:")
        print("  git clone https://github.com/ggerganov/llama.cpp")
        print("  cd llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j$(nproc)")
        sys.exit(1)

    if not quantize_bin.exists():
        print(f"ERROR: {quantize_bin} not found — did you run cmake build?")
        sys.exit(1)

    if not MERGED_MODEL.exists():
        print(f"ERROR: merged model not found at {MERGED_MODEL}")
        print("Run merge_lora_gpu.py first.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    check_prerequisites()
    GGUF_DIR.mkdir(exist_ok=True)

    # Step 1: convert HF safetensors → f16 GGUF
    print("\n=== Step 1: HF → GGUF f16 ===")
    run([
        sys.executable,
        str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"),
        str(MERGED_MODEL),
        "--outfile", str(GGUF_F16),
        "--outtype", "f16",
        "--verbose",
    ])

    # Step 2: quantise f16 GGUF to each target level
    print("\n=== Step 2: quantisation ===")
    for quant in QUANTS:
        out = GGUF_DIR / (GGUF_FILENAME + f"-{quant}.gguf")
        print(f"\n--- {quant} → {out} ---")
        run([
            str(QUANTIZE_BIN),
            str(GGUF_F16),
            str(out),
            quant,
        ])
        size_gb = out.stat().st_size / 1e9
        print(f"    {out.name}  ({size_gb:.2f} GB)")

    # Summary
    print("\n=== Done ===")
    for f in sorted(GGUF_DIR.glob("*.gguf")):
        print(f"  {f.name:45s}  {f.stat().st_size/1e9:.2f} GB")


if __name__ == "__main__":
    main()

