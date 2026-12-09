"""Validation suite for ternary-quant-bench artifacts, metrics, charts, and notebook."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "results" / "benchmark_results.json"
ASSETS_DIR = REPO_ROOT / "assets"
NOTEBOOK_PATH = REPO_ROOT / "benchmark.ipynb"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import plot_results  # noqa: E402


@pytest.fixture(scope="module")
def results_data() -> dict:
    assert RESULTS_PATH.is_file(), f"Missing benchmark results file: {RESULTS_PATH}"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_top_level_schema(results_data: dict) -> None:
    required_top = {
        "benchmark_id",
        "timestamp_utc",
        "date",
        "environment",
        "methodology",
        "models",
    }
    assert required_top.issubset(results_data.keys())

    env = results_data["environment"]
    assert "Apple M4" in env["cpu"]
    assert env["ram_gb"] == 16
    assert env["runtime"] == "llama.cpp"
    assert env["runtime_version"]
    assert env["runtime_commit"]

    meth = results_data["methodology"]
    assert meth["prefill_tokens"] == 512
    assert meth["decode_tokens"] == 128
    assert meth["repetitions"] >= 3
    assert meth["perplexity_ctx_size"] >= 512
    assert meth["perplexity_chunks"] >= 20


def test_required_quantization_regimes_present(results_data: dict) -> None:
    models = results_data["models"]
    assert len(models) >= 6
    formats = {m["quant_format"] for m in models}
    for required in ("F16", "Q8_0", "Q4_K_M", "QAT-TQ2_0", "QAT-TQ1_0", "PTQ-TQ2_0"):
        assert required in formats, f"Missing required quantization format: {required}"


def test_numeric_sanity_all_entries(results_data: dict) -> None:
    for m in results_data["models"]:
        mid = m["id"]
        assert m["params_total"] > 1_000_000_000, f"{mid}: expected ~1.5B-2B params"
        assert m["disk_size_bytes"] > 100_000_000, f"{mid}: disk size too small"
        assert m["disk_size_mb"] > 100.0, f"{mid}: disk_size_mb too small"
        assert m["peak_rss_mb"] > 100.0, f"{mid}: peak_rss_mb must be positive"
        # With full resident loading (--no-mmap), peak RSS should reflect model weights
        assert m["peak_rss_mb"] >= m["disk_size_mb"] * 0.85, (
            f"{mid}: peak_rss_mb ({m['peak_rss_mb']}) suspiciously below disk_size_mb ({m['disk_size_mb']})"
        )

        pp_runs = m["pp512_runs_tps"]
        tg_runs = m["tg128_runs_tps"]
        assert len(pp_runs) >= 3, f"{mid}: need >= 3 prefill repetitions"
        assert len(tg_runs) >= 3, f"{mid}: need >= 3 decode repetitions"

        assert 0 < m["pp512_min_tps"] <= m["pp512_median_tps"] <= m["pp512_max_tps"]
        assert 0 < m["tg128_min_tps"] <= m["tg128_median_tps"] <= m["tg128_max_tps"]

        assert m["wikitext2_ppl"] > 1.0, f"{mid}: invalid perplexity {m['wikitext2_ppl']}"
        assert m["wikitext2_chunks"] >= 20


def test_compression_ordering_within_families(results_data: dict) -> None:
    by_family: dict[str, dict[str, dict]] = {}
    for m in results_data["models"]:
        by_family.setdefault(m["family"], {})[m["quant_format"]] = m

    for fam, qmap in by_family.items():
        if {"F16", "Q8_0", "Q4_K_M"}.issubset(qmap.keys()):
            assert qmap["F16"]["disk_size_mb"] > qmap["Q8_0"]["disk_size_mb"] > qmap["Q4_K_M"]["disk_size_mb"], (
                f"{fam}: violated F16 > Q8_0 > Q4_K_M disk compression ordering"
            )
            assert qmap["F16"]["peak_rss_mb"] > qmap["Q8_0"]["peak_rss_mb"] > qmap["Q4_K_M"]["peak_rss_mb"], (
                f"{fam}: violated F16 > Q8_0 > Q4_K_M RSS memory ordering"
            )

        if {"Q4_K_M", "QAT-TQ2_0", "QAT-TQ1_0"}.issubset(qmap.keys()):
            assert (
                qmap["Q4_K_M"]["disk_size_mb"]
                > qmap["QAT-TQ2_0"]["disk_size_mb"]
                > qmap["QAT-TQ1_0"]["disk_size_mb"]
            ), f"{fam}: violated Q4_K_M > QAT-TQ2_0 > QAT-TQ1_0 disk compression ordering"
            assert (
                qmap["Q4_K_M"]["peak_rss_mb"]
                > qmap["QAT-TQ2_0"]["peak_rss_mb"]
                > qmap["QAT-TQ1_0"]["peak_rss_mb"]
            ), f"{fam}: violated Q4_K_M > QAT-TQ2_0 > QAT-TQ1_0 RSS ordering"


def test_qat_beats_naive_ptq_ternary_perplexity(results_data: dict) -> None:
    by_qf = {m["quant_format"]: m for m in results_data["models"] if "Falcon3" in m["family"]}
    assert "QAT-TQ2_0" in by_qf and "PTQ-TQ2_0" in by_qf
    qat_ppl = by_qf["QAT-TQ2_0"]["wikitext2_ppl"]
    ptq_ppl = by_qf["PTQ-TQ2_0"]["wikitext2_ppl"]
    assert qat_ppl * 2.0 < ptq_ppl, (
        f"Expected native 1.58-bit QAT PPL ({qat_ppl}) << naive PTQ ternary PPL ({ptq_ppl})"
    )


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"{png_path} is not a valid PNG"
    assert raw[12:16] == b"IHDR"
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


def test_committed_charts_and_regenerability(tmp_path: Path) -> None:
    expected_names = [
        "memory_footprint.png",
        "throughput_comparison.png",
        "quality_vs_efficiency.png",
    ]
    for name in expected_names:
        p = ASSETS_DIR / name
        assert p.is_file(), f"Missing chart in assets/: {p}"
        assert p.stat().st_size > 25_000, f"Chart {p} unexpectedly small ({p.stat().st_size}B)"
        w, h = _read_png_dimensions(p)
        assert w >= 1200 and h >= 900, f"Chart {p} resolution too low: {w}x{h}"

    # Verify script regenerates all 3 charts cleanly into a fresh directory
    generated = plot_results.generate_all_charts(RESULTS_PATH, tmp_path)
    assert len(generated) == 3
    for gp in generated:
        assert gp.is_file() and gp.stat().st_size > 25_000


def test_notebook_valid_and_executed() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.strip()]
    assert len(code_cells) >= 3, "Expected >= 3 non-empty code cells in benchmark.ipynb"
    assert len(md_cells) >= 3, "Expected >= 3 markdown cells in benchmark.ipynb"

    for idx, cell in enumerate(code_cells):
        assert cell.execution_count is not None, f"Code cell #{idx} was not executed"
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", (
                f"Code cell #{idx} contains execution error: {out.get('ename')}: {out.get('evalue')}"
            )


def test_docs_consistent_with_measured_json(results_data: dict) -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    linkedin = (REPO_ROOT / "docs" / "linkedin-post-draft.md").read_text(encoding="utf-8")

    by_qf = {m["quant_format"]: m for m in results_data["models"]}
    tq2_tg = f"{by_qf['QAT-TQ2_0']['tg128_median_tps']:.1f}"
    tq2_ppl = f"{by_qf['QAT-TQ2_0']['wikitext2_ppl']:.2f}"
    f16_ppl = f"{by_qf['F16']['wikitext2_ppl']:.2f}"

    for doc_name, text in [("README.md", readme), ("docs/linkedin-post-draft.md", linkedin)]:
        assert tq2_tg in text, f"{doc_name} missing verified QAT-TQ2_0 decode speed {tq2_tg}"
        assert tq2_ppl in text, f"{doc_name} missing verified QAT-TQ2_0 PPL {tq2_ppl}"
        assert f16_ppl in text, f"{doc_name} missing verified F16 PPL {f16_ppl}"
        assert "https://github.com/dmitrii-f-t27/ternary-quant-bench" in text
        assert "<GITHUB_REPO_URL>" not in text


