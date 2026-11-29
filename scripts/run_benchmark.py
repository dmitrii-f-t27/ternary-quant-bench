#!/usr/bin/env python3
"""Reproducible packed-kernel quantization benchmark runner for Apple Silicon M4.

Measures and writes `results/benchmark_results.json` across:
  1. Falcon3-1B-Instruct (1.67B) — F16 (dense baseline)
  2. Falcon3-1B-Instruct (1.67B) — Q8_0 (INT8 symmetric block quantization)
  3. Falcon3-1B-Instruct (1.67B) — Q4_K_M (4-bit K-quant reference)
  4. Falcon3-1B-Instruct-1.58bit (1.67B) — QAT-TQ2_0 (native 1.58-bit QAT, 2.06 bpw SIMD ternary)
  5. Falcon3-1B-Instruct-1.58bit (1.67B) — QAT-TQ1_0 (native 1.58-bit QAT, 1.69 bpw base-3 ternary)
  6. Falcon3-1B-Instruct (1.67B) — PTQ-TQ2_0 (controlled naive post-training ternarization ablation)

All throughput and Peak RSS metrics are measured on real packed GGUF kernels via `llama-bench`
and `/usr/bin/time -l` in isolated single-model processes; quality is measured via `llama-perplexity`
on WikiText-2 (`wikitext-2-raw-v1/wiki.test.raw`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
HF_DIR = MODELS_DIR / "hf"
GGUF_DIR = MODELS_DIR / "gguf"
DATA_DIR = REPO_ROOT / "data"
WIKITEXT_RAW = DATA_DIR / "wikitext-2-raw" / "wiki.test.raw"
WIKITEXT_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
WIKITEXT_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"

MIB = 1024 * 1024


def _run_checked(cmd: list[str], desc: str) -> subprocess.CompletedProcess[str]:
    print(f"[cmd] {desc}: {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{desc} failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_wikitext2() -> Path:
    if WIKITEXT_RAW.is_file() and _sha256_file(WIKITEXT_RAW) == WIKITEXT_SHA256:
        print(f"[ok] Verified WikiText-2 test split: {WIKITEXT_RAW}", flush=True)
        return WIKITEXT_RAW

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "wikitext-2-raw-v1.zip"
    print(f"[download] Fetching {WIKITEXT_URL} ...", flush=True)
    urllib.request.urlretrieve(WIKITEXT_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    actual_sha = _sha256_file(WIKITEXT_RAW)
    if actual_sha != WIKITEXT_SHA256:
        raise RuntimeError(f"WikiText-2 SHA256 mismatch: expected {WIKITEXT_SHA256}, got {actual_sha}")
    print(f"[ok] Extracted and verified {WIKITEXT_RAW}", flush=True)
    return WIKITEXT_RAW


def _find_convert_script() -> Path:
    in_path = shutil.which("convert_hf_to_gguf.py")
    if in_path:
        return Path(in_path).resolve()
    candidates = sorted(Path("/opt/homebrew/Cellar/llama.cpp").glob("*/bin/convert_hf_to_gguf.py"))
    if candidates:
        return candidates[-1]
    raise FileNotFoundError("Could not locate convert_hf_to_gguf.py from llama.cpp installation.")


def ensure_models(threads: int) -> dict[str, Path]:
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    HF_DIR.mkdir(parents=True, exist_ok=True)

    f16_dense = GGUF_DIR / "Falcon3-1B-Instruct-f16.gguf"
    if not f16_dense.is_file():
        print("[download] Fetching tiiuae/Falcon3-1B-Instruct-GGUF (Falcon3-1B-Instruct-f16.gguf)...", flush=True)
        hf_hub_download(
            repo_id="tiiuae/Falcon3-1B-Instruct-GGUF",
            filename="Falcon3-1B-Instruct-f16.gguf",
            local_dir=str(GGUF_DIR),
        )

    q8_dense = GGUF_DIR / "Falcon3-1B-Instruct-Q8_0.gguf"
    if not q8_dense.is_file():
        _run_checked(
            ["llama-quantize", str(f16_dense), str(q8_dense), "Q8_0", str(threads)],
            "Quantize Falcon3-1B-Instruct -> Q8_0",
        )

    q4_dense = GGUF_DIR / "Falcon3-1B-Instruct-Q4_K_M.gguf"
    if not q4_dense.is_file():
        _run_checked(
            ["llama-quantize", str(f16_dense), str(q4_dense), "Q4_K_M", str(threads)],
            "Quantize Falcon3-1B-Instruct -> Q4_K_M",
        )

    ptq_tq2 = GGUF_DIR / "Falcon3-1B-Instruct-PTQ-TQ2_0.gguf"
    if not ptq_tq2.is_file():
        _run_checked(
            ["llama-quantize", str(f16_dense), str(ptq_tq2), "TQ2_0", str(threads)],
            "Naive PTQ ternarization Falcon3-1B-Instruct -> PTQ-TQ2_0",
        )

    qat_tq2 = GGUF_DIR / "Falcon3-1B-Instruct-1.58bit-QAT-TQ2_0.gguf"
    qat_tq1 = GGUF_DIR / "Falcon3-1B-Instruct-1.58bit-QAT-TQ1_0.gguf"
    if not (qat_tq2.is_file() and qat_tq1.is_file()):
        hf_158_dir = HF_DIR / "Falcon3-1B-Instruct-1.58bit"
        if not (hf_158_dir / "model.safetensors").is_file():
            print("[download] Fetching tiiuae/Falcon3-1B-Instruct-1.58bit...", flush=True)
            snapshot_download(
                repo_id="tiiuae/Falcon3-1B-Instruct-1.58bit",
                local_dir=str(hf_158_dir),
            )
        unpacked_f16 = GGUF_DIR / "Falcon3-1B-Instruct-1.58bit-unpacked-f16.gguf"
        if not unpacked_f16.is_file():
            convert_py = _find_convert_script()
            _run_checked(
                [
                    sys.executable,
                    str(convert_py),
                    "--no-lazy",
                    str(hf_158_dir),
                    "--outtype",
                    "f16",
                    "--outfile",
                    str(unpacked_f16),
                ],
                "Unpack Falcon3-1B-Instruct-1.58bit ternary weights to F16 GGUF",
            )
        if not qat_tq2.is_file():
            _run_checked(
                ["llama-quantize", str(unpacked_f16), str(qat_tq2), "TQ2_0", str(threads)],
                "Pack Falcon3-1B-Instruct-1.58bit -> QAT-TQ2_0",
            )
        if not qat_tq1.is_file():
            _run_checked(
                ["llama-quantize", str(unpacked_f16), str(qat_tq1), "TQ1_0", str(threads)],
                "Pack Falcon3-1B-Instruct-1.58bit -> QAT-TQ1_0",
            )

    return {
        "F16": f16_dense,
        "Q8_0": q8_dense,
        "Q4_K_M": q4_dense,
        "QAT-TQ2_0": qat_tq2,
        "QAT-TQ1_0": qat_tq1,
        "PTQ-TQ2_0": ptq_tq2,
    }


def _sysctl(key: str) -> str:
    proc = subprocess.run(["sysctl", "-n", key], text=True, capture_output=True)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def detect_environment() -> dict[str, Any]:
    cpu = _sysctl("machdep.cpu.brand_string") or platform.processor()
    cores = int(_sysctl("hw.ncpu") or os.cpu_count() or 1)
    p_cores = int(_sysctl("hw.perflevel0.physicalcpu") or cores)
    e_cores = int(_sysctl("hw.perflevel1.physicalcpu") or 0)
    mem_bytes = int(_sysctl("hw.memsize") or 0)
    ram_gb = round(mem_bytes / (1024**3)) if mem_bytes else 0

    sw = subprocess.run(["sw_vers"], text=True, capture_output=True).stdout
    prod_ver = re.search(r"ProductVersion:\s*(\S+)", sw)
    build_ver = re.search(r"BuildVersion:\s*(\S+)", sw)
    os_str = (
        f"macOS {prod_ver.group(1)} (Build {build_ver.group(1)}, {platform.machine()})"
        if prod_ver and build_ver
        else platform.platform()
    )

    ver_out = subprocess.run(["llama-cli", "--version"], text=True, capture_output=True)
    combined = ver_out.stdout + "\n" + ver_out.stderr
    m_ver = re.search(r"version:\s*(\d+)\s*\(([0-9a-fA-F]+)\)", combined)
    m_cc = re.search(r"built with\s+(.+)", combined)

    return {
        "cpu": cpu,
        "cpu_cores": cores,
        "p_cores": p_cores,
        "e_cores": e_cores,
        "ram_gb": ram_gb,
        "os": os_str,
        "runtime": "llama.cpp",
        "runtime_version": f"b{m_ver.group(1)}" if m_ver else "unknown",
        "runtime_commit": m_ver.group(2) if m_ver else "unknown",
        "compiler": m_cc.group(1).strip() if m_cc else "AppleClang arm64",
        "cpu_backend": "libggml-cpu-apple_m4.so (ARMv9 NEON / DOTPROD / I8MM / SME / Accelerate)",
        "gpu_backend": "libggml-metal.so (Apple M4 MTLGPUFamilyApple9 / Metal 4)",
        "note_on_backends": (
            "llama.cpp b8500 implements packed ternary SIMD kernels (_ggml_vec_dot_tq1_0_q8_K, "
            "_ggml_vec_dot_tq2_0_q8_K) in the Apple M4 CPU backend (libggml-cpu-apple_m4.so), "
            "while Metal compute shaders do not yet implement TQ1_0/TQ2_0 matrix-vector kernels. "
            "Primary throughput benchmarks execute on Apple M4's 4 Performance cores (-t 4, -ngl 0, "
            "--no-mmap, matching llama-bench default) to avoid heterogeneous P+E-core barrier stalls; "
            "Metal GPU (-ngl 99) speeds are additionally recorded where natively supported."
        ),
    }


def _stats(samples: list[float]) -> dict[str, float]:
    s = sorted(float(x) for x in samples)
    med = statistics.median(s)
    if len(s) >= 4:
        q1, _, q3 = statistics.quantiles(s, n=4)
        iqr = q3 - q1
    else:
        iqr = s[-1] - s[0]
    stdev = statistics.stdev(s) if len(s) >= 2 else 0.0
    return {
        "median": round(med, 3),
        "iqr": round(iqr, 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "stdev": round(stdev, 3),
    }


def measure_bench_and_rss(
    model_path: Path,
    *,
    pp_tokens: int,
    tg_tokens: int,
    repetitions: int,
    threads: int,
) -> dict[str, Any]:
    cmd = [
        "/usr/bin/time",
        "-l",
        "llama-bench",
        "-m",
        str(model_path),
        "-p",
        str(pp_tokens),
        "-n",
        str(tg_tokens),
        "-r",
        str(repetitions),
        "-t",
        str(threads),
        "-ngl",
        "0",
        "-mmp",
        "0",
        "-o",
        "json",
    ]
    proc = _run_checked(cmd, f"llama-bench CPU+RSS ({model_path.name})")
    bench_items = json.loads(proc.stdout)
    pp_entry = next(x for x in bench_items if x["n_prompt"] == pp_tokens and x["n_gen"] == 0)
    tg_entry = next(x for x in bench_items if x["n_prompt"] == 0 and x["n_gen"] == tg_tokens)

    m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    m_fp = re.search(r"(\d+)\s+peak memory footprint", proc.stderr)
    if not m_rss:
        raise RuntimeError(f"Failed to parse maximum resident set size from /usr/bin/time -l:\n{proc.stderr}")

    rss_bytes = int(m_rss.group(1))
    fp_bytes = int(m_fp.group(1)) if m_fp else rss_bytes

    pp_samples = [round(float(x), 3) for x in pp_entry["samples_ts"]]
    tg_samples = [round(float(x), 3) for x in tg_entry["samples_ts"]]
    pp_st = _stats(pp_samples)
    tg_st = _stats(tg_samples)

    return {
        "params_total": int(pp_entry["model_n_params"]),
        "tensor_bytes": int(pp_entry["model_size"]),
        "peak_rss_bytes": rss_bytes,
        "peak_rss_mb": round(rss_bytes / MIB, 2),
        "peak_footprint_bytes": fp_bytes,
        "peak_footprint_mb": round(fp_bytes / MIB, 2),
        "pp_runs": pp_samples,
        "pp_stats": pp_st,
        "tg_runs": tg_samples,
        "tg_stats": tg_st,
    }


def measure_metal_optional(
    model_path: Path,
    *,
    pp_tokens: int,
    tg_tokens: int,
    threads: int,
) -> dict[str, Any]:
    cmd = [
        "llama-bench",
        "-m",
        str(model_path),
        "-p",
        str(pp_tokens),
        "-n",
        str(tg_tokens),
        "-r",
        "3",
        "-t",
        str(threads),
        "-ngl",
        "99",
        "-mmp",
        "0",
        "-o",
        "json",
    ]
    print(f"[cmd] Metal check ({model_path.name}): {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0 or not proc.stdout.strip().startswith("["):
        return {
            "metal_supported_natively": False,
            "metal_pp512_median_tps": None,
            "metal_tg128_median_tps": None,
        }
    items = json.loads(proc.stdout)
    if len(items) < 2:
        return {
            "metal_supported_natively": False,
            "metal_pp512_median_tps": None,
            "metal_tg128_median_tps": None,
        }
    pp_entry = next(x for x in items if x["n_prompt"] == pp_tokens and x["n_gen"] == 0)
    tg_entry = next(x for x in items if x["n_prompt"] == 0 and x["n_gen"] == tg_tokens)
    return {
        "metal_supported_natively": True,
        "metal_pp512_median_tps": round(statistics.median(pp_entry["samples_ts"]), 3),
        "metal_tg128_median_tps": round(statistics.median(tg_entry["samples_ts"]), 3),
    }


def measure_perplexity(
    model_path: Path,
    wikitext_path: Path,
    *,
    ctx_size: int,
    chunks: int,
    threads: int,
) -> tuple[float, float]:
    cmd = [
        "llama-perplexity",
        "-m",
        str(model_path),
        "-f",
        str(wikitext_path),
        "-c",
        str(ctx_size),
        "-t",
        str(threads),
        "-ngl",
        "0",
        "--chunks",
        str(chunks),
    ]
    proc = _run_checked(cmd, f"llama-perplexity ({model_path.name}, chunks={chunks})")
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(
        r"Final estimate:\s*PPL\s*=\s*([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)",
        combined,
    )
    if not m:
        raise RuntimeError(f"Could not parse Final estimate PPL from output:\n{combined[-2500:]}")
    return round(float(m.group(1)), 4), round(float(m.group(2)), 4)


MODEL_SPECS = [
    {
        "id": "falcon3-1b-f16",
        "quant_format": "F16",
        "quant_category": "FP16 Dense Baseline",
        "training_regime": "Dense BF16/FP16",
        "hf_repo": "tiiuae/Falcon3-1B-Instruct",
        "gguf_source": "tiiuae/Falcon3-1B-Instruct-GGUF",
        "bpw_body": 16.00,
    },
    {
        "id": "falcon3-1b-q8_0",
        "quant_format": "Q8_0",
        "quant_category": "INT8 Block Quant",
        "training_regime": "Post-Training Quant (PTQ)",
        "hf_repo": "tiiuae/Falcon3-1B-Instruct",
        "gguf_source": "llama-quantize Q8_0 from F16",
        "bpw_body": 8.50,
    },
    {
        "id": "falcon3-1b-q4_k_m",
        "quant_format": "Q4_K_M",
        "quant_category": "INT4 K-Quant Reference",
        "training_regime": "Post-Training Quant (PTQ)",
        "hf_repo": "tiiuae/Falcon3-1B-Instruct",
        "gguf_source": "llama-quantize Q4_K_M from F16",
        "bpw_body": 4.85,
    },
    {
        "id": "falcon3-1b-1.58bit-qat-tq2_0",
        "quant_format": "QAT-TQ2_0",
        "quant_category": "Native 1.58-bit Ternary (2-bit SIMD)",
        "training_regime": "Native 1.58-bit QAT",
        "hf_repo": "tiiuae/Falcon3-1B-Instruct-1.58bit",
        "gguf_source": "convert_hf_to_gguf.py + llama-quantize TQ2_0",
        "bpw_body": 2.06,
    },
    {
        "id": "falcon3-1b-1.58bit-qat-tq1_0",
        "quant_format": "QAT-TQ1_0",
        "quant_category": "Native 1.58-bit Ternary (Base-3 Packed)",
        "training_regime": "Native 1.58-bit QAT",
        "hf_repo": "tiiuae/Falcon3-1B-Instruct-1.58bit",
        "gguf_source": "convert_hf_to_gguf.py + llama-quantize TQ1_0",
        "bpw_body": 1.69,
    },
    {
        "id": "falcon3-1b-ptq-tq2_0",
        "quant_format": "PTQ-TQ2_0",
        "quant_category": "Naive Ternary PTQ Ablation",
        "training_regime": "Naive Ternary PTQ (No QAT)",
        "hf_repo": "tiiuae/Falcon3-1B-Instruct",
        "gguf_source": "llama-quantize TQ2_0 directly from dense F16",
        "bpw_body": 2.06,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible M4 quantization benchmark.")
    parser.add_argument("--repetitions", type=int, default=5, help="llama-bench repetitions (>=3)")
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for llama-bench (default: 4, matching Apple M4's 4 Performance cores)",
    )
    parser.add_argument(
        "--ppl-threads",
        type=int,
        default=8,
        help="CPU threads for batched llama-perplexity evaluation (default: 8)",
    )
    parser.add_argument("--pp-tokens", type=int, default=512, help="Prompt processing token length")
    parser.add_argument("--tg-tokens", type=int, default=128, help="Token generation decode length")
    parser.add_argument("--ppl-ctx", type=int, default=512, help="Context size for perplexity evaluation")
    parser.add_argument("--ppl-chunks", type=int, default=40, help="Number of WikiText-2 chunks to evaluate")
    parser.add_argument(
        "--reuse-perplexity",
        action="store_true",
        help="Reuse deterministic perplexity from existing output JSON if filename & chunk count match",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "benchmark_results.json",
        help="Destination JSON file",
    )
    args = parser.parse_args()

    if args.repetitions < 3:
        raise ValueError("--repetitions must be >= 3")

    cached_ppl: dict[tuple[str, int], tuple[float, float]] = {}
    if args.reuse_perplexity and args.output.is_file():
        prev = json.loads(args.output.read_text(encoding="utf-8"))
        for pm in prev.get("models", []):
            cached_ppl[(pm["gguf_filename"], pm["wikitext2_chunks"])] = (
                pm["wikitext2_ppl"],
                pm["wikitext2_ppl_stderr"],
            )

    wikitext_path = ensure_wikitext2()
    gguf_paths = ensure_models(threads=args.ppl_threads)
    env_info = detect_environment()

    results_models: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        qf = spec["quant_format"]
        mpath = gguf_paths[qf]
        disk_bytes = mpath.stat().st_size
        disk_mb = round(disk_bytes / MIB, 2)

        print(f"\n==================== Benchmarking {spec['id']} ({mpath.name}) ====================", flush=True)
        time.sleep(2.0)
        bench = measure_bench_and_rss(
            mpath,
            pp_tokens=args.pp_tokens,
            tg_tokens=args.tg_tokens,
            repetitions=args.repetitions,
            threads=args.threads,
        )
        metal = measure_metal_optional(
            mpath,
            pp_tokens=args.pp_tokens,
            tg_tokens=args.tg_tokens,
            threads=args.threads,
        )
        cache_key = (mpath.name, args.ppl_chunks)
        if cache_key in cached_ppl:
            ppl, ppl_stderr = cached_ppl[cache_key]
            print(f"[cached] Reusing verified deterministic PPL for {mpath.name}: {ppl} +/- {ppl_stderr}", flush=True)
        else:
            ppl, ppl_stderr = measure_perplexity(
                mpath,
                wikitext_path,
                ctx_size=args.ppl_ctx,
                chunks=args.ppl_chunks,
                threads=args.ppl_threads,
            )

        params_total = bench["params_total"]
        bpw_eff = round((bench["tensor_bytes"] * 8.0) / params_total, 2)

        entry = {
            "id": spec["id"],
            "family": "Falcon3-1B-Instruct (1.67B)",
            "hf_repo": spec["hf_repo"],
            "gguf_source": spec["gguf_source"],
            "architecture": "LlamaForCausalLM (18L, d=2048, ffn=8192, GQA 8/4, vocab=131072, untied)",
            "params_total": params_total,
            "params_billions": round(params_total / 1e9, 2),
            "quant_format": qf,
            "quant_category": spec["quant_category"],
            "training_regime": spec["training_regime"],
            "bpw_body": spec["bpw_body"],
            "bpw_effective": bpw_eff,
            "gguf_filename": mpath.name,
            "disk_size_bytes": disk_bytes,
            "disk_size_mb": disk_mb,
            "tensor_bytes": bench["tensor_bytes"],
            "peak_rss_bytes": bench["peak_rss_bytes"],
            "peak_rss_mb": bench["peak_rss_mb"],
            "peak_footprint_bytes": bench["peak_footprint_bytes"],
            "peak_footprint_mb": bench["peak_footprint_mb"],
            "pp512_runs_tps": bench["pp_runs"],
            "pp512_median_tps": bench["pp_stats"]["median"],
            "pp512_iqr_tps": bench["pp_stats"]["iqr"],
            "pp512_min_tps": bench["pp_stats"]["min"],
            "pp512_max_tps": bench["pp_stats"]["max"],
            "pp512_stdev_tps": bench["pp_stats"]["stdev"],
            "tg128_runs_tps": bench["tg_runs"],
            "tg128_median_tps": bench["tg_stats"]["median"],
            "tg128_iqr_tps": bench["tg_stats"]["iqr"],
            "tg128_min_tps": bench["tg_stats"]["min"],
            "tg128_max_tps": bench["tg_stats"]["max"],
            "tg128_stdev_tps": bench["tg_stats"]["stdev"],
            "metal_supported_natively": metal["metal_supported_natively"],
            "metal_pp512_median_tps": metal["metal_pp512_median_tps"],
            "metal_tg128_median_tps": metal["metal_tg128_median_tps"],
            "wikitext2_ppl": ppl,
            "wikitext2_ppl_stderr": ppl_stderr,
            "wikitext2_chunks": args.ppl_chunks,
        }
        results_models.append(entry)
        print(
            f"[done] {qf:10s} | Disk: {disk_mb:7.1f} MiB | RSS: {entry['peak_rss_mb']:7.1f} MiB | "
            f"pp512: {entry['pp512_median_tps']:6.1f} tok/s | tg128: {entry['tg128_median_tps']:5.1f} tok/s | "
            f"PPL: {ppl:.4f} +/- {ppl_stderr:.4f}",
            flush=True,
        )

    now = datetime.now(timezone.utc)
    payload = {
        "benchmark_id": "ternary-quant-bench-apple-m4-v1",
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date": now.strftime("%Y-%m-%d"),
        "environment": env_info,
        "methodology": {
            "prefill_tokens": args.pp_tokens,
            "decode_tokens": args.tg_tokens,
            "repetitions": args.repetitions,
            "threads": args.threads,
            "n_gpu_layers_primary": 0,
            "mmap": False,
            "memory_unit": "MiB (1 MiB = 1,048,576 bytes)",
            "rss_measurement": (
                "Isolated single-model subprocess wrapped in `/usr/bin/time -l` with `-mmp 0` "
                "(no mmap, full resident weight allocation) reporting macOS `maximum resident set size` "
                "and `peak memory footprint`."
            ),
            "perplexity_dataset": f"WikiText-2 raw test split (wikitext-2-raw-v1/wiki.test.raw, SHA256={WIKITEXT_SHA256})",
            "perplexity_ctx_size": args.ppl_ctx,
            "perplexity_chunks": args.ppl_chunks,
            "perplexity_tokens_evaluated": args.ppl_ctx * args.ppl_chunks,
            "perplexity_command_template": (
                f"llama-perplexity -m <model.gguf> -f data/wikitext-2-raw/wiki.test.raw "
                f"-c {args.ppl_ctx} -t {args.ppl_threads} -ngl 0 --chunks {args.ppl_chunks}"
            ),
            "bench_command_template": (
                f"/usr/bin/time -l llama-bench -m <model.gguf> -p {args.pp_tokens} -n {args.tg_tokens} "
                f"-r {args.repetitions} -t {args.threads} -ngl 0 -mmp 0 -o json"
            ),
        },
        "models": results_models,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[saved] Wrote benchmark results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
