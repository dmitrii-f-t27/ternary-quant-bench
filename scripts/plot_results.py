#!/usr/bin/env python3
"""Generate publication-grade benchmark charts from results/benchmark_results.json.

Outputs:
  - assets/memory_footprint.png
  - assets/throughput_comparison.png
  - assets/quality_vs_efficiency.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Colorblind-safe, high-contrast engineering palette
PALETTE = {
    "F16": "#4C566A",        # Slate gray — dense 16-bit baseline
    "Q8_0": "#2E6F95",       # Steel blue — INT8
    "Q4_K_M": "#459399",     # Teal — 4-bit K-quant reference
    "QAT-TQ2_0": "#1B9E77",  # Emerald — Native 1.58-bit QAT (2.06 bpw SIMD)
    "QAT-TQ1_0": "#0F766E",  # Deep emerald — Native 1.58-bit QAT (1.69 bpw base-3)
    "PTQ-TQ2_0": "#D95F02",  # Burnt orange — Naive PTQ ternary ablation
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFCFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 220,
        }
    )


def _short_label(entry: dict[str, Any]) -> str:
    fam = entry["family"].split(" ")[0].replace("-Instruct", "")
    qf = entry["quant_format"]
    bpw = entry["bpw_effective"]
    return f"{fam}\n{qf}\n({bpw:.2f} bpw)"


def _header_subtitle(data: dict[str, Any]) -> str:
    env = data["environment"]
    meth = data["methodology"]
    p_info = f"{meth['threads']} P-cores" if env.get("p_cores") == meth["threads"] else f"{meth['threads']} CPU threads"
    return (
        f"{env['cpu']} ({env['ram_gb']} GB Unified RAM) | {env['runtime']} {env['runtime_version']} "
        f"({env['runtime_commit']}) | {p_info}, -ngl {meth['n_gpu_layers_primary']}, "
        f"{meth['repetitions']} reps"
    )


def plot_memory_footprint(data: dict[str, Any], out_path: Path) -> None:
    """Chart 1: Disk weight size vs Peak RSS RAM across models & quantizations."""
    models = data["models"]
    labels = [_short_label(m) for m in models]
    disk_mb = [m["disk_size_mb"] for m in models]
    rss_mb = [m["peak_rss_mb"] for m in models]

    x = np.arange(len(models))
    width = 0.37

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    bars_disk = ax.bar(
        x - width / 2,
        disk_mb,
        width,
        label="GGUF Weight Size on Disk (MiB)",
        color="#3B82F6",
        edgecolor="#1D4ED8",
        linewidth=0.7,
        zorder=3,
    )
    bars_rss = ax.bar(
        x + width / 2,
        rss_mb,
        width,
        label="Peak Inference RSS Memory (MiB)",
        color="#0F766E",
        edgecolor="#115E59",
        linewidth=0.7,
        zorder=3,
    )

    max_val = max(max(disk_mb), max(rss_mb))
    ax.set_ylim(0, max_val * 1.18)
    ax.set_ylabel("Memory / Storage Size (MiB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)

    for bar in bars_disk:
        h = bar.get_height()
        ax.annotate(
            f"{h:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#1E3A8A",
            fontweight="bold",
        )
    for bar in bars_rss:
        h = bar.get_height()
        ax.annotate(
            f"{h:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#134E4A",
            fontweight="bold",
        )

    families = [m["family"] for m in models]
    for idx in range(1, len(families)):
        if families[idx] != families[idx - 1]:
            ax.axvline(idx - 0.5, color="#94A3B8", linestyle="-.", linewidth=1.1, zorder=2)

    fig.suptitle(
        "Disk Weight Footprint & Peak Inference RSS Memory Across Quantization Regimes",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.915,
        _header_subtitle(data),
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_throughput_comparison(data: dict[str, Any], out_path: Path) -> None:
    """Chart 2: Prefill (pp512) & Decode (tg128) tok/s with min-max spread bars."""
    models = data["models"]
    labels = [_short_label(m) for m in models]
    colors = [PALETTE.get(m["quant_format"], "#64748B") for m in models]

    pp_med = np.array([m["pp512_median_tps"] for m in models])
    pp_err_low = pp_med - np.array([m["pp512_min_tps"] for m in models])
    pp_err_high = np.array([m["pp512_max_tps"] for m in models]) - pp_med

    tg_med = np.array([m["tg128_median_tps"] for m in models])
    tg_err_low = tg_med - np.array([m["tg128_min_tps"] for m in models])
    tg_err_high = np.array([m["tg128_max_tps"] for m in models]) - tg_med

    x = np.arange(len(models))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 8.6), sharex=True)

    bars1 = ax1.bar(
        x,
        pp_med,
        width=0.56,
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.65,
        yerr=[pp_err_low, pp_err_high],
        capsize=4,
        error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
        zorder=3,
    )
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_title("Prompt Processing / Prefill (pp512) — Compute & Unpack/Repack Bound", fontsize=11.5, pad=8)
    ax1.set_ylim(0, float(np.max(pp_med + pp_err_high)) * 1.20)
    ax1.grid(axis="x", visible=False)

    for i, bar in enumerate(bars1):
        top = pp_med[i] + pp_err_high[i]
        ax1.annotate(
            f"{pp_med[i]:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, top),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
        )

    bars2 = ax2.bar(
        x,
        tg_med,
        width=0.56,
        color=colors,
        edgecolor="#1E293B",
        linewidth=0.65,
        yerr=[tg_err_low, tg_err_high],
        capsize=4,
        error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
        zorder=3,
    )
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("Autoregressive Token Generation / Decode (tg128) — Memory-Bandwidth & Bit-Unpack Bound", fontsize=11.5, pad=8)
    ax2.set_ylim(0, float(np.max(tg_med + tg_err_high)) * 1.20)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.grid(axis="x", visible=False)

    for i, bar in enumerate(bars2):
        top = tg_med[i] + tg_err_high[i]
        ax2.annotate(
            f"{tg_med[i]:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, top),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
        )

    families = [m["family"] for m in models]
    for idx in range(1, len(families)):
        if families[idx] != families[idx - 1]:
            ax1.axvline(idx - 0.5, color="#94A3B8", linestyle="-.", linewidth=1.1, zorder=2)
            ax2.axvline(idx - 0.5, color="#94A3B8", linestyle="-.", linewidth=1.1, zorder=2)

    # Place legend cleanly in header band above ax1 so it never touches bars
    seen: list[str] = []
    handles = []
    for m in models:
        qf = m["quant_format"]
        if qf not in seen:
            seen.append(qf)
            handles.append(
                plt.Rectangle(
                    (0, 0),
                    1,
                    1,
                    facecolor=PALETTE.get(qf, "#64748B"),
                    edgecolor="#1E293B",
                    linewidth=0.65,
                    label=f"{qf} ({m['quant_category']})",
                )
            )

    fig.suptitle(
        "Packed-Kernel Throughput on Apple M4 CPU SIMD (Median ± Min/Max Spread)",
        fontsize=13.5,
        fontweight="bold",
        y=0.978,
    )
    fig.text(
        0.5,
        0.942,
        _header_subtitle(data),
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.922),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.855])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_quality_vs_efficiency(data: dict[str, Any], out_path: Path) -> None:
    """Chart 3: WikiText-2 Perplexity vs Peak RSS RAM & Decode Speed (2-panel)."""
    models = data["models"]

    ppls = [m["wikitext2_ppl"] for m in models]
    median_ppl = float(np.median(ppls))
    viable = [m for m in models if m["wikitext2_ppl"] <= max(50.0, median_ppl * 4.0)]
    collapsed = [m for m in models if m not in viable]

    fig, (ax_mem, ax_spd) = plt.subplots(1, 2, figsize=(13.4, 6.2))

    families = sorted(set(m["family"] for m in viable))
    markers = {fam: mk for fam, mk in zip(families, ["o", "s", "D", "^"])}

    # Format-aware interior label offsets (staggered vertically so zero boxes touch)
    mem_placement: dict[str, tuple[int, int, str]] = {
        "F16": (-8, 16, "right"),
        "Q8_0": (0, 46, "center"),
        "Q4_K_M": (12, 12, "left"),
        "QAT-TQ2_0": (18, 12, "left"),
        "QAT-TQ1_0": (18, -30, "left"),
    }
    spd_placement: dict[str, tuple[int, int, str]] = {
        "F16": (8, 12, "left"),
        "Q8_0": (-4, 46, "center"),
        "Q4_K_M": (12, -26, "left"),
        "QAT-TQ1_0": (-14, -26, "right"),
        "QAT-TQ2_0": (-12, 14, "right"),
    }

    arrow_kw = {"arrowstyle": "-", "color": "#94A3B8", "lw": 0.8, "shrinkA": 0, "shrinkB": 5}

    for idx, m in enumerate(viable):
        qf = m["quant_format"]
        fam = m["family"]
        short_fam = fam.split(" ")[0].replace("-Instruct", "")
        color = PALETTE.get(qf, "#64748B")
        marker = markers.get(fam, "o")

        ax_mem.scatter(
            m["peak_rss_mb"],
            m["wikitext2_ppl"],
            s=125,
            color=color,
            marker=marker,
            edgecolors="#0F172A",
            linewidths=0.95,
            zorder=4,
        )
        dx1, dy1, ha1 = mem_placement.get(qf, (10, 10 - (idx % 2) * 22, "left"))
        ax_mem.annotate(
            f"{short_fam} {qf}\n({m['peak_rss_mb']:.0f} MiB, PPL {m['wikitext2_ppl']:.2f})",
            xy=(m["peak_rss_mb"], m["wikitext2_ppl"]),
            xytext=(dx1, dy1),
            textcoords="offset points",
            ha=ha1,
            fontsize=8.3,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFFFF", "ec": "#CBD5E1", "alpha": 0.94},
            arrowprops=arrow_kw,
            zorder=5,
        )

        ax_spd.scatter(
            m["tg128_median_tps"],
            m["wikitext2_ppl"],
            s=125,
            color=color,
            marker=marker,
            edgecolors="#0F172A",
            linewidths=0.95,
            zorder=4,
        )
        dx2, dy2, ha2 = spd_placement.get(qf, (10, 10 - (idx % 2) * 22, "left"))
        ax_spd.annotate(
            f"{short_fam} {qf}\n({m['tg128_median_tps']:.1f} tok/s, PPL {m['wikitext2_ppl']:.2f})",
            xy=(m["tg128_median_tps"], m["wikitext2_ppl"]),
            xytext=(dx2, dy2),
            textcoords="offset points",
            ha=ha2,
            fontsize=8.3,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFFFF", "ec": "#CBD5E1", "alpha": 0.94},
            arrowprops=arrow_kw,
            zorder=5,
        )

    for fam in families:
        fam_pts = sorted(
            [m for m in viable if m["family"] == fam],
            key=lambda item: item["bpw_effective"],
            reverse=True,
        )
        if len(fam_pts) >= 2:
            ax_mem.plot(
                [p["peak_rss_mb"] for p in fam_pts],
                [p["wikitext2_ppl"] for p in fam_pts],
                linestyle=":",
                linewidth=1.25,
                color="#64748B",
                zorder=3,
                label=f"{fam} trajectory",
            )
            ax_spd.plot(
                [p["tg128_median_tps"] for p in fam_pts],
                [p["wikitext2_ppl"] for p in fam_pts],
                linestyle=":",
                linewidth=1.25,
                color="#64748B",
                zorder=3,
                label=f"{fam} trajectory",
            )

    viable_ppls = [m["wikitext2_ppl"] for m in viable]
    ymin = max(0.0, min(viable_ppls) * 0.84)
    ymax = max(viable_ppls) * 1.21

    rss_vals = [m["peak_rss_mb"] for m in viable]
    spd_vals = [m["tg128_median_tps"] for m in viable]

    ax_mem.set_xlim(min(rss_vals) * 0.82, max(rss_vals) * 1.12)
    ax_mem.set_ylim(ymin, ymax)
    ax_mem.set_xlabel("Peak Inference RSS Memory (MiB)  [Lower is Better ←]")
    ax_mem.set_ylabel("WikiText-2 Perplexity (PPL)  [Lower is Better ↓]")
    ax_mem.set_title("Quality vs. Memory Footprint", fontsize=11.8, pad=8)

    ax_spd.set_xlim(min(spd_vals) * 0.72, max(spd_vals) * 1.15)
    ax_spd.set_ylim(ymin, ymax)
    ax_spd.set_xlabel("Decode Throughput tg128 (tok/s)  [→ Higher is Better]")
    ax_spd.set_ylabel("WikiText-2 Perplexity (PPL)  [Lower is Better ↓]")
    ax_spd.set_title("Quality vs. Decode Throughput", fontsize=11.8, pad=8)

    if collapsed:
        lines = ["Controlled PTQ Ablation (off-scale collapse):"]
        for c in collapsed:
            sf = c["family"].split(" ")[0].replace("-Instruct", "")
            lines.append(
                f"• {sf} {c['quant_format']}: PPL = {c['wikitext2_ppl']:,.1f} "
                f"({c['peak_rss_mb']:.0f} MiB, {c['tg128_median_tps']:.1f} tok/s)"
            )
        callout_text = "\n".join(lines)
        ax_mem.text(
            0.24,
            0.96,
            callout_text,
            transform=ax_mem.transAxes,
            va="top",
            ha="left",
            fontsize=8.3,
            color="#9A3412",
            bbox={"boxstyle": "round,pad=0.38", "fc": "#FFF7ED", "ec": "#EA580C", "lw": 0.95},
            zorder=6,
        )

    ax_mem.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)
    ax_spd.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.6)

    fig.suptitle(
        "Quality–Efficiency Trade-off: WikiText-2 Perplexity vs. Memory & Decode Speed",
        fontsize=13.5,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.924,
        _header_subtitle(data)
        + "  (Iso-architecture & iso-tokenizer 131K vocab comparison)",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_charts(results_path: Path, assets_dir: Path) -> list[Path]:
    _setup_style()
    data = json.loads(results_path.read_text(encoding="utf-8"))

    outputs = [
        assets_dir / "memory_footprint.png",
        assets_dir / "throughput_comparison.png",
        assets_dir / "quality_vs_efficiency.png",
    ]
    plot_memory_footprint(data, outputs[0])
    plot_throughput_comparison(data, outputs[1])
    plot_quality_vs_efficiency(data, outputs[2])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot quantization benchmark results.")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/benchmark_results.json"),
        help="Path to benchmark_results.json",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path("assets"),
        help="Output directory for PNG charts",
    )
    args = parser.parse_args()
    generated = generate_all_charts(args.results, args.assets_dir)
    for p in generated:
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
