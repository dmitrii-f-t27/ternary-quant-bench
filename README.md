# Native 1.58-Bit Ternary vs. INT8 & FP16 on Apple Silicon M4

Reproducible, packed-kernel quantization benchmark comparing **FP16 (`F16`)**, **INT8 (`Q8_0`)**, **INT4 (`Q4_K_M` reference)**, **naive post-training ternarization (`PTQ-TQ2_0`)**, and **native 1.58-bit Quantization-Aware Training (`QAT-TQ2_0` & `QAT-TQ1_0`)** on open **1.67B-parameter LLMs** (`tiiuae/Falcon3-1B-Instruct` & `tiiuae/Falcon3-1B-Instruct-1.58bit`) using `llama.cpp` on **Apple M4 (16 GB Unified Memory)**.

---

## Motivation

Public discussions around 1.58-bit / ternary (`{-1, 0, +1}`) LLMs frequently suffer from two extremes: either uncritical hype extrapolating theoretical bit-width ratios (`16 / 1.58 ≈ 10×`) to end-to-end wall-clock speedups, or flawed PyTorch scripts that dismiss ternary quantization because they never use packed low-bit kernels.

This repository provides a **clean, single-command reproducible benchmark** measuring actual disk weight footprint, isolated runtime Peak RSS memory, prompt-processing (`pp512`) and token-generation (`tg128`) throughput, and WikiText-2 perplexity (`PPL`) on real consumer hardware.

---

## Why Naive Ternary Benchmarks Mislead (3 Common Pitfalls)

1. **Pitfall 1 — Fake-Quantization in FP16/FP32 PyTorch:**  
   Rounding weights to `{-1, 0, +1}` inside `torch.float16` or `torch.bfloat16` tensors still transfers **16 bits per weight** across Unified Memory while adding dequantization/masking overhead. Autoregressive LLM decode (`batch=1`) is memory-bandwidth bound; without sub-byte bit-packing (`TQ1_0` / `TQ2_0`) and integer SIMD dot products (`_ggml_vec_dot_tq2_0_q8_K`), ternary cannot reduce memory traffic or latency.
2. **Pitfall 2 — Confusing Blind Post-Training Ternarization (PTQ) with Native 1.58-Bit QAT:**  
   Rounding a standard dense checkpoint directly to ternary values (`PTQ-TQ2_0`) destroys learned representations (`WikiText-2 PPL = 1,767,044.5` in our controlled ablation—worse than uniform random over a 131K vocabulary). Viable 1.58-bit inference requires **Quantization-Aware Training (QAT)** or native BitLinear pretraining (`QAT-TQ2_0`, `PPL = 14.54`).
3. **Pitfall 3 — Cache-Resident Toy Models & Cross-Tokenizer Confounders:**  
   Sub-100M synthetic benchmarks fit inside L2 / system-level cache and mask DRAM bandwidth bottlenecks. Conversely, comparing unrelated checkpoints (e.g., a 152K-vocab dense model vs. a 128K-vocab BitNet checkpoint) invalidates raw token-level perplexity comparisons and hides the **sub-2B large-vocabulary tax**: in `Falcon3-1B` (`1.67B` total parameters), untied `token_embd` + `lm_head` matrices (`2 × 131,072 × 2,048 = 536.9M` parameters) constitute **32.2%** of the entire model.

---

## Exact Setup & Iso-Architecture Experimental Design

To eliminate cross-architecture and cross-tokenizer confounders, all 6 configurations use the matched **1.67B-parameter Falcon3 pair** from Technology Innovation Institute (TII), sharing the exact same `LlamaForCausalLM` geometry (`18` layers, `d_model=2048`, `d_ff=8192`, GQA `8/4`, `1,669,408,768` parameters) and identical `131,072`-token vocabulary:

- **Dense & PTQ Checkpoints:** [`tiiuae/Falcon3-1B-Instruct`](https://huggingface.co/tiiuae/Falcon3-1B-Instruct) (`Falcon3-1B-Instruct-f16.gguf` from `tiiuae/Falcon3-1B-Instruct-GGUF`, quantized locally via `llama-quantize` to `Q8_0`, `Q4_K_M`, and controlled ablation `PTQ-TQ2_0`).
- **Native 1.58-Bit QAT Checkpoints:** [`tiiuae/Falcon3-1B-Instruct-1.58bit`](https://huggingface.co/tiiuae/Falcon3-1B-Instruct-1.58bit) (official BitLinear QAT model, unpacked losslessly via `convert_hf_to_gguf.py --no-lazy` and packed into `TQ2_0` `2.06 bpw` and `TQ1_0` `1.69 bpw`, with `token_embd`/`output` quantized to `Q4_K`/`Q6_K` matching `Q4_K_M`).
  - *Note on `microsoft/BitNet-b1.58-2B-4T`:* Microsoft's 2B-4T GGUF uses a custom `bitnet-b1.58` (`relu2` squared-ReLU + `i2_s`) schema targeting the forked `bitnet.cpp` runtime, whereas mainline `llama.cpp` `b8500` natively executes `TQ1_0` and `TQ2_0` ARM SIMD kernels on `Falcon3-1B-Instruct-1.58bit` alongside its exact dense twin.

| Parameter | Value |
|---|---|
| **Hardware** | Apple M4 (`10` cores: `4` Performance + `6` Efficiency), `16 GB` Unified RAM |
| **OS** | macOS `27.2.1` (`Build 26B131`, `arm64`) |
| **Runtime** | `llama.cpp` `b8500` (commit `342d6125b`, AppleClang `17.0.0.17000604`) |
| **CPU Backend** | `libggml-cpu-apple_m4.so` (`ARMv9 NEON`, `DOTPROD`, `I8MM`, `SME`, `Accelerate`) |
| **Primary Benchmark Config** | `-t 4` (4 P-cores), `-ngl 0`, `-mmp 0` (`--no-mmap`), `pp512`, `tg128`, `5` repetitions |
| **Memory Measurement** | Isolated single-model subprocess under `/usr/bin/time -l` (`maximum resident set size`, `1 MiB = 2^20 B`) |
| **Quality Metric** | WikiText-2 test split (`wikitext-2-raw-v1/wiki.test.raw`, `n_ctx=512`, first `40` chunks = `20,480` tokens) |
| **Measurement Date (UTC)** | `2026-11-29` |

---

## Measured Results

All numbers below come directly from [`results/benchmark_results.json`](results/benchmark_results.json).

| Model (`1.67B` Iso-Arch) | Quant Format | Regime | Body bpw | Eff. bpw | Disk (MiB) | Peak RSS (MiB) | Prefill `pp512` Med `[Min–Max]` (tok/s) | Decode `tg128` Med `[Min–Max]` (tok/s) | Metal GPU `tg128` (tok/s) | WikiText-2 PPL (`± stderr`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Falcon3-1B-Instruct` | **`F16`** | Dense Baseline | 16.00 | 16.00 | 3,188.8 | 2,909.0 | 311.1 `[290.7–331.7]` | 22.9 `[22.1–23.4]` | 34.2 | **9.62** `± 0.28` |
| `Falcon3-1B-Instruct` | **`Q8_0`** | INT8 PTQ | 8.50 | 8.50 | 1,696.3 | 2,159.2 | 296.3 `[278.4–306.8]` | 47.1 `[46.8–47.7]` | 59.7 | **9.64** `± 0.28` |
| `Falcon3-1B-Instruct` | **`Q4_K_M`** | INT4 PTQ Ref | 4.85 | 5.04 | 1,008.1 | 1,409.3 | 127.9 `[126.1–131.8]` | 57.5 `[56.6–60.1]` | **92.4** | **9.83** `± 0.28` |
| `Falcon3-1B-Instruct-1.58bit` | **`QAT-TQ2_0`** | **Native 1.58b QAT** | **2.06** | **3.18** | **637.2** | **1,118.0** | **367.8** `[362.0–375.0]` | **89.2** `[85.6–93.9]` | *N/A (CPU)* | **14.54** `± 0.44` |
| `Falcon3-1B-Instruct-1.58bit` | **`QAT-TQ1_0`** | **Native 1.58b QAT** | **1.69** | **2.93** | **586.6** | **1,067.3** | 359.1 `[315.5–370.0]` | 72.9 `[68.7–75.1]` | *N/A (CPU)* | **14.54** `± 0.44` |
| `Falcon3-1B-Instruct` | **`PTQ-TQ2_0`** | Naive Ternary PTQ | 2.06 | 3.18 | 637.2 | 1,118.0 | 341.4 `[307.8–384.0]` | 101.6 `[79.1–104.7]` | *N/A (CPU)* | **1,767,044.5** `± 52,189.5` |

### Memory Footprint (Disk Weights & Runtime Peak RSS)
![Memory Footprint](assets/memory_footprint.png)

### Packed-Kernel Throughput (`pp512` Prefill & `tg128` Decode)
![Throughput Comparison](assets/throughput_comparison.png)

### Quality vs. Efficiency & Controlled PTQ Ablation
![Quality vs Efficiency](assets/quality_vs_efficiency.png)

---

## Engineering Takeaways & Honest Limitations

1. **5.0×–5.4× Smaller Disk Footprint & >61% Lower Resident RAM:**  
   Packing the 1.13B BitLinear body into `TQ2_0` (`637.2 MiB`) or `TQ1_0` (`586.6 MiB`) cuts storage by **5.00×** and **5.44×** versus `F16` (`3,188.8 MiB`) and reduces Peak RSS from `2,909.0 MiB` (`F16`) and `2,159.2 MiB` (`Q8_0`) down to **`1,067–1,118 MiB`** (including KV cache and compute buffers).
2. **CPU Ternary Decode Outruns Even Metal GPU FP16 & INT8:**  
   Because single-stream autoregressive decode on Apple M4 (`~120 GB/s` peak Unified Memory bandwidth) is memory-bandwidth bound, `QAT-TQ2_0` running purely on **4 CPU Performance cores (`89.2 tok/s`)** is **3.90× faster** than CPU `F16` (`22.9 tok/s`), **1.89× faster** than CPU `Q8_0` (`47.1 tok/s`), **2.61× faster** than 10-core Metal GPU `F16` (`34.2 tok/s`), and **1.49× faster** than 10-core Metal GPU `Q8_0` (`59.7 tok/s`)—leaving the GPU completely free for UI, vision, or rendering workloads.
3. **`TQ2_0` (`2.06 bpw`) Beats `TQ1_0` (`1.69 bpw`) by +22% on Decode:**  
   `TQ2_0` stores 4 trits per byte in power-of-two 2-bit lanes unpacked via fast bitwise shifts, whereas `TQ1_0` packs 5 trits per byte in base-3 (`3^5 = 243`) requiring integer multiplication/modulo unpacking. Both decode the exact same QAT weights (`PPL = 14.5435` to 4 decimal places), making `TQ2_0` the superior default unless the extra `50.6 MiB` disk savings of `TQ1_0` is decisive.
4. **Honest Trade-Offs (`Q4_K_M` Quality & Metal Shader Gap):**  
   - **Perplexity gap:** While `QAT-TQ2_0` (`PPL = 14.54`) avoids the catastrophic collapse of naive ternary PTQ (`1,767,044.5`), 4-bit `Q4_K_M` (`1,008.1 MiB`, `PPL = 9.83`) stays much closer to dense `F16` (`9.62`). At sub-2B scale, 1.58-bit QAT trades noticeable perplexity degradation for an additional `37%` storage reduction and `+55%` faster CPU-only decode (`89.2` vs `57.5 tok/s`).
   - **Metal GPU kernel maturity:** Mainline `llama.cpp` `b8500` does not yet implement Metal compute shaders for `TQ1_0`/`TQ2_0`. When full GPU offload (`-ngl 99`) is acceptable, `Q4_K_M` on Metal reaches **`92.4 tok/s`** decode and **`1,268.4 tok/s`** prefill.
   - **Heterogeneous CPU scheduling:** On Apple M4 (`4P + 6E`), setting `-t 4` (P-cores only) avoids barrier synchronization stalls across slower Efficiency cores during `batch=1` decode.

---

## Reproduction Steps

### Prerequisites
- macOS on Apple Silicon (`M1`–`M4`)
- `llama.cpp` CLI tools (`brew install llama.cpp`, verified on `b8500` / `342d6125b`)
- Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (or standard `venv` + `pip`)

### 1. Clone & Environment Setup
```bash
git clone https://github.com/dmitrii-f-t27/ternary-quant-bench.git
cd ternary-quant-bench
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Run Full Benchmark Suite
Downloads official checkpoints from Hugging Face (`tiiuae/Falcon3-1B-Instruct-GGUF` and `tiiuae/Falcon3-1B-Instruct-1.58bit`), verifies WikiText-2 (`SHA256`), builds quantized GGUF variants (`Q8_0`, `Q4_K_M`, `QAT-TQ2_0`, `QAT-TQ1_0`, `PTQ-TQ2_0`), and writes [`results/benchmark_results.json`](results/benchmark_results.json):
```bash
.venv/bin/python scripts/run_benchmark.py --threads 4 --repetitions 5 --ppl-ctx 512 --ppl-chunks 40
```
*(Note: `run_benchmark.py` automatically passes `--no-lazy` to `convert_hf_to_gguf.py` to work around an upstream `llama.cpp` `LazyTorchTensor` meta-device bug in `dequant_bitnet`.)*

### 3. Regenerate Charts & Execute Analysis Notebook
```bash
.venv/bin/python scripts/plot_results.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace benchmark.ipynb
```

### 4. Run Validation Test Suite
```bash
.venv/bin/pytest
```

---

## Repository Structure

```text
.
├── README.md                        # Engineering write-up, results table & reproduction guide
├── benchmark.ipynb                  # Executed Jupyter notebook with tables, charts & analysis
├── scripts/
│   ├── run_benchmark.py             # End-to-end benchmark runner (llama-bench, RSS, perplexity)
│   └── plot_results.py              # Generates 220-DPI PNG charts from benchmark_results.json
├── results/
│   └── benchmark_results.json       # Verified hardware measurements on Apple M4
├── assets/
│   ├── memory_footprint.png         # Disk weight size & Peak RSS comparison
│   ├── throughput_comparison.png    # Prefill (pp512) & Decode (tg128) throughput + spread
│   └── quality_vs_efficiency.png    # WikiText-2 Perplexity vs RSS & Decode speed
├── docs/
│   └── linkedin-post-draft.md       # Technical LinkedIn post drafts (EN + RU)
└── tests/
    └── test_benchmark.py            # Pytest suite validating schema, physics ordering & notebook
```

## License

MIT — see [`LICENSE`](LICENSE).
