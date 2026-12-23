"""Automated verification tests for the PSD v1.0_Clean_03B_4B paper asset pipeline and manuscript.

Verifies:
  1. ``experiments/scripts/generate_paper_assets.py --verify`` exits 0 on the real repo,
     all 9 LaTeX tables/macros and 7 vector PDFs (< 200 KB) exist and match canonical clean JSONs.
  2. Every ``\\cite{...}`` key in ``paper/main.tex``, ``paper/sections/*.tex``, and
     ``paper/tables/*.tex`` exists in ``paper/references.bib`` (and every entry is cited).
  3. Every ``\\input{...}`` and ``\\includegraphics{...}`` target exists on disk.
  4. Every ``\\ref{...}`` target resolves to an existing ``\\label{...}``.
  5. Every generated numeric macro referenced in the manuscript exists in
     ``paper/tables/generated_macros.tex``.
  6. Balanced LaTeX braces, balanced ``\\begin``/``\\end`` environments, tabular column parity,
     and zero unescaped raw underscores in text mode across all ``.tex`` files.
  7. Strict v1.0_Clean_03B_4B scope lock: zero cancelled ``8B`` references or stale placeholders,
     explicit ``simulated_bf16_fake_quant`` provenance, clean 4B/0.3B numbers, and drift detection.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "experiments" / "scripts" / "generate_paper_assets.py"
PAPER_DIR = REPO_ROOT / "paper"


def _all_tex_files(paper_dir: Path) -> List[Path]:
    files = [paper_dir / "main.tex"]
    files.extend(sorted((paper_dir / "sections").glob("*.tex")))
    files.extend(sorted((paper_dir / "tables").glob("*.tex")))
    return [f for f in files if f.is_file()]


def _strip_comments(tex: str) -> str:
    """Strip LaTeX % comments while preserving escaped \\%."""
    out_lines: List[str] = []
    for line in tex.splitlines():
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        out_lines.append(cleaned)
    return "\n".join(out_lines)


def _extract_bib_keys(bib_path: Path) -> Set[str]:
    text = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))


def _check_brace_balance(text: str) -> int:
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return depth
        i += 1
    return depth


def _find_unescaped_text_underscores(tex: str) -> List[Tuple[int, str]]:
    """Find raw unescaped underscores outside math mode and path/label/cite/ref commands."""
    no_comments = _strip_comments(tex)
    cleaned = re.sub(
        r"\\begin\{(equation|align|align\*|equation\*)\}.*?\\end\{\1\}",
        "",
        no_comments,
        flags=re.DOTALL,
    )
    cleaned = re.sub(
        r"\\(?:label|ref|eqref|cite|input|includegraphics|bibliography|bibliographystyle|url|href)\s*(?:\[[^\]]*\])?\s*\{[^}]*\}",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?<!\\)\$[^$]+(?<!\\)\$", "", cleaned)

    bad: List[Tuple[int, str]] = []
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        if re.search(r"(?<!\\)_", line):
            bad.append((lineno, line.strip()))
    return bad


def test_generate_paper_assets_verify_passes_on_real_repo() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--repo-root", str(REPO_ROOT), "--verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"--verify failed:\n{res.stdout}\n{res.stderr}"
    assert "[VERIFY PASS]" in res.stdout

    expected_tables = [
        "generated_macros.tex",
        "tab_systemx_comparison.tex",
        "tab_diagnosis_r2.tex",
        "tab_main_home.tex",
        "tab_main_cross_domain.tex",
        "tab_3seed_mcp.tex",
        "tab_latency_3slice.tex",
        "tab_xgrammar_and_mlx_latency.tex",
        "tab_official_bfcl.tex",
        "tab_stage2_calibration.tex",
        "tab_prefix_key_transition.tex",
        "tab_ablations.tex",
    ]
    for fname in expected_tables:
        assert (PAPER_DIR / "tables" / fname).is_file(), f"Missing table {fname}"

    expected_figs = [
        "fig1_architecture.pdf",
        "fig_diagnosis.pdf",
        "fig2_cross_domain_03b_4b.pdf",
        "fig3_latency_3slice.pdf",
        "fig4_official_bfcl.pdf",
        "fig5_prefix_key_transition.pdf",
        "fig6_ablations_stabilized.pdf",
        "fig7_calibration_and_breakeven.pdf",
    ]
    for fname in expected_figs:
        fpath = PAPER_DIR / "figures" / fname
        assert fpath.is_file(), f"Missing figure {fname}"
        raw = fpath.read_bytes()
        assert raw.startswith(b"%PDF-"), f"Invalid PDF header in {fname}"
        assert len(raw) < 200 * 1024, f"Figure {fname} exceeds 200 KB ({len(raw)} bytes)"


def test_all_citations_resolve_in_references_bib() -> None:
    bib_keys = _extract_bib_keys(PAPER_DIR / "references.bib")
    assert len(bib_keys) >= 27, f"Expected >=27 BibTeX entries, found {len(bib_keys)}"
    for required_key in (
        "systemx2026",
        "clef2026",
        "constrainttax2026slm",
        "constrainttax2026tool",
        "dccd2026",
        "recache2026",
        "opdlowbit2026",
        "geminidecision2026",
        "jaredpalmer2026kev",
    ):
        assert required_key in bib_keys, f"Missing required verified citation {required_key}"

    cited_keys: Set[str] = set()
    for fpath in _all_tex_files(PAPER_DIR):
        text = _strip_comments(fpath.read_text(encoding="utf-8"))
        for m in re.finditer(r"\\cite\w*(?:\[[^\]]*\])?\{([^}]+)\}", text):
            for k in m.group(1).split(","):
                k_clean = k.strip()
                if k_clean:
                    cited_keys.add(k_clean)

    missing = sorted(cited_keys - bib_keys)
    assert not missing, f"Undefined BibTeX keys cited in manuscript: {missing}"
    uncited = sorted(bib_keys - cited_keys)
    assert not uncited, f"Unused entries in paper/references.bib: {uncited}"


def test_all_inputs_graphics_refs_and_macros_resolve() -> None:
    all_files = _all_tex_files(PAPER_DIR)
    defined_labels: Set[str] = set()
    referenced_labels: Set[str] = set()

    for fpath in all_files:
        text = _strip_comments(fpath.read_text(encoding="utf-8"))

        for m in re.finditer(r"\\input\{([^}]+)\}", text):
            target = m.group(1).strip()
            if target.endswith(".bbl") or "\\jobname" in target:
                continue
            rel_path = PAPER_DIR / (target if target.endswith(".tex") else f"{target}.tex")
            assert rel_path.is_file(), f"{fpath.name}: \\input{{{target}}} not found at {rel_path}"

        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            target = m.group(1).strip()
            rel_path = PAPER_DIR / target
            assert rel_path.is_file(), f"{fpath.name}: \\includegraphics{{{target}}} not found at {rel_path}"

        for m in re.finditer(r"\\label\{([^}]+)\}", text):
            defined_labels.add(m.group(1).strip())
        for m in re.finditer(r"\\(?:ref|eqref)\{([^}]+)\}", text):
            referenced_labels.add(m.group(1).strip())

    missing_refs = sorted(referenced_labels - defined_labels)
    assert not missing_refs, f"Unresolved \\ref targets: {missing_refs}"

    macros_text = (PAPER_DIR / "tables" / "generated_macros.tex").read_text(encoding="utf-8")
    defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros_text))
    assert len(defined_macros) >= 100

    macro_prefix_re = re.compile(r"\\((?:RTwo|Home|FourB|Mcp|Gui|Abl|Bfcl|Pk|VTwelve|SeedThree|Xgr|Cal|Mlx)[A-Za-z0-9]+)\b")
    for fpath in all_files:
        if fpath.name == "generated_macros.tex":
            continue
        text = _strip_comments(fpath.read_text(encoding="utf-8"))
        for m in macro_prefix_re.finditer(text):
            mname = m.group(1)
            assert mname in defined_macros, f"{fpath.name}: undefined generated macro \\{mname}"


def test_latex_syntax_hygiene_braces_envs_and_underscores() -> None:
    for fpath in _all_tex_files(PAPER_DIR):
        raw = fpath.read_text(encoding="utf-8")
        text = _strip_comments(raw)

        assert _check_brace_balance(text) == 0, f"Unbalanced braces in {fpath}"

        begins = re.findall(r"\\begin\{([^}]+)\}", text)
        ends = re.findall(r"\\end\{([^}]+)\}", text)
        assert sorted(begins) == sorted(ends), f"Unbalanced environments in {fpath}: begins={begins} vs ends={ends}"

        bad_us = _find_unescaped_text_underscores(raw)
        assert not bad_us, f"Unescaped raw underscores in {fpath}: {bad_us}"

        pos = 0
        while True:
            idx = text.find(r"\begin{tabular}{", pos)
            if idx < 0:
                break
            spec_start = idx + len(r"\begin{tabular}{")
            depth = 1
            j = spec_start
            while j < len(text) and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            raw_col_spec = text[spec_start : j - 1]
            end_idx = text.find(r"\end{tabular}", j)
            assert end_idx > j, f"{fpath.name}: unclosed tabular environment"
            body = text[j:end_idx]
            pos = end_idx + len(r"\end{tabular}")

            col_spec = re.sub(r"@\{[^}]*\}|\|", "", raw_col_spec)
            n_cols = len(re.findall(r"[lcrpX]", col_spec))
            assert n_cols > 0, f"{fpath.name}: empty tabular col spec {raw_col_spec!r}"
            for row_raw in body.split(r"\\"):
                row = re.sub(
                    r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\})",
                    "",
                    row_raw,
                ).strip()
                if not row:
                    continue
                cells = re.split(r"(?<!\\)&", row)
                row_cols = 0
                for cell in cells:
                    mc = re.search(r"\\multicolumn\{(\d+)\}", cell)
                    row_cols += int(mc.group(1)) if mc else 1
                assert row_cols == n_cols, (
                    f"{fpath.name}: tabular declares {n_cols} cols ({raw_col_spec}), "
                    f"but row has {row_cols} cols: {row[:80]!r}"
                )


def test_v1_clean_03b_4b_scope_lock_and_drift_detection(tmp_path: Path) -> None:
    # 1. Zero cancelled 8B claims or stale placeholders anywhere in paper/
    forbidden_tokens = (
        "Qwen3-8B",
        "8B",
        "[Pending Batch",
        "[Pending Official",
        "TODO",
        "TBD",
    )
    for fpath in _all_tex_files(PAPER_DIR):
        body = _strip_comments(fpath.read_text(encoding="utf-8"))
        for tok in forbidden_tokens:
            assert tok not in body, f"Forbidden token {tok!r} found in {fpath}"

    # 2. Verify canonical clean 0.3B + 4B numbers and mandatory disclosures
    cross_tex = (PAPER_DIR / "tables" / "tab_main_cross_domain.tex").read_text(encoding="utf-8")
    assert "97.17\\%" in cross_tex  # 4B MCP PSD QAT
    assert "95.17\\%" in cross_tex  # 4B MCP Plan-A AR QAT
    assert "91.00\\%" in cross_tex  # 4B MCP prior unfloored AR QAT
    assert "100.00\\%" in cross_tex  # 4B GUI PSD QAT non-esc N=540
    assert "75.50\\%" in cross_tex  # 0.3B MCP PSD QAT r2_fixed
    assert "88.00\\%" in cross_tex  # 0.3B GUI PSD QAT r2_fixed
    assert "simulated BF16 fake quantization" in cross_tex

    bfcl_tex = (PAPER_DIR / "tables" / "tab_official_bfcl.tex").read_text(encoding="utf-8")
    assert "65.55\\%" in bfcl_tex  # 4B AR PTQ honestly displayed
    assert "64.92\\%" in bfcl_tex  # 4B AR BF16 honestly displayed
    assert "60.08\\%" in bfcl_tex  # 4B PSD QAT v1.2 B-3b
    assert "59.87\\%" in bfcl_tex  # 4B AR QAT v1.2 B-3b
    assert "58.61\\%" in bfcl_tex  # 4B PSD QAT canonical
    assert "57.56\\%" in bfcl_tex  # 4B AR QAT canonical
    assert "37.61\\%" in bfcl_tex  # 0.3B PSD QAT v1.2 Track 2
    assert "37.18\\%" in bfcl_tex  # 0.3B AR PTQ honestly displayed
    assert "34.87\\%" in bfcl_tex  # 0.3B PSD QAT canonical

    s3_tex = (PAPER_DIR / "tables" / "tab_3seed_mcp.tex").read_text(encoding="utf-8")
    assert "71.78$\\pm$6.02\\%" in s3_tex
    assert "72.00$\\pm$6.44\\%" in s3_tex

    cal_tex = (PAPER_DIR / "tables" / "tab_stage2_calibration.tex").read_text(encoding="utf-8")
    assert "0.0460" in cal_tex
    assert "7.46$\\times$" in cal_tex

    xgr_tex = (PAPER_DIR / "tables" / "tab_xgrammar_and_mlx_latency.tex").read_text(encoding="utf-8")
    assert "1.21$\\times$" in xgr_tex
    assert "2.03$\\times$" in xgr_tex
    assert "3.52$\\times$" in xgr_tex
    assert "1.10$\\times$" in xgr_tex

    home_tex = (PAPER_DIR / "tables" / "tab_main_home.tex").read_text(encoding="utf-8")
    assert "Provisional" in home_tex
    assert "real packed 4-bit Apple MLX" in home_tex
    assert "91.67\\%" in home_tex  # e2e_raw
    assert "98.33\\%" in home_tex  # e2e_decoder_fixed
    assert "2.50\\%" in home_tex  # E2E flip footnote disclosure
    assert "0.0517" in home_tex  # Raw ECE footnote disclosure

    pk_tex = (PAPER_DIR / "tables" / "tab_prefix_key_transition.tex").read_text(encoding="utf-8")
    assert "239.18~ms" in pk_tex
    assert "24.56~ms" in pk_tex
    assert "9.74$\\times$" in pk_tex

    # 3. Verify --verify catches manual drift cleanly on an isolated copy
    for rel in (
        "experiments/benchmark1_home_control/baseline_summary.json",
        "experiments/benchmark1_home_control/prefix_key_transition_summary.json",
        "experiments/phase4b_clean/official_bfcl/mnn_03b/results_summary.json",
        "experiments/phase4b_clean/official_bfcl/qwen3_4b/results_summary.json",
        "experiments/phase4b_clean/official_bfcl/official_bfcl_eval_parity.json",
        "experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_mcp_psd/results_summary.json",
        "experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_mcp_ar_qat/results_summary.json",
        "experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_gui_psd/results_summary.json",
        "experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_gui_ar_qat/results_summary.json",
        "experiments/phase4b_clean/batch2_4b/qwen3_4b_mcp_psd/results_summary.json",
        "experiments/phase4b_clean/batch2_4b/qwen3_4b_mcp_ar_qat/results_summary.json",
        "experiments/phase4b_clean/batch2_4b/qwen3_4b_gui_psd/results_summary.json",
        "experiments/phase4b_clean/batch2_4b/qwen3_4b_gui_ar_qat/results_summary.json",
        "experiments/phase4b_clean_r2/batch1_03b/a4_cf000_shuffle_on/results_summary.json",
        "experiments/phase4b_clean_r2/batch1_03b/a4_cf025_shuffle_off/results_summary.json",
        "experiments/phase4b_clean/batch1_03b/mnn_pocket_03b_mcp_psd/results_summary.json",
        "experiments/phase4b_clean/batch1_03b/mnn_pocket_03b_mcp_ar_qat/results_summary.json",
        "experiments/phase13_v12/track3_4b_mcp_ar_qat_plana/qwen3_4b_mcp_ar_qat/results_summary.json",
        "experiments/phase13_v12/track2_03b_bfcl_s2_aligned/mnn_pocket_03b_bfcl_v12_s2_aligned/results_summary.json",
        "experiments/phase13_v12/route_b3_a100_bfcl/mnn_pocket_03b_bfcl_v12_ar_8ep_ctrl/results_summary.json",
        "experiments/phase13_v12/route_b3_a100_bfcl/qwen3_4b_bfcl_v12_s2_aligned/results_summary.json",
        "experiments/phase13_v12/route_b2_a100_3seed/seed43_psd/results_summary.json",
        "experiments/phase13_v12/route_b2_a100_3seed/seed43_ar_qat/results_summary.json",
        "experiments/phase13_v12/route_b2_a100_3seed/seed44_psd/results_summary.json",
        "experiments/phase13_v12/route_b2_a100_3seed/seed44_ar_qat/results_summary.json",
        "experiments/phase13_v12/route_b1_a100_track1/a2_no_rms/results_summary.json",
        "experiments/phase13_v12/route_b1_a100_track1/a2_no_margin/results_summary.json",
        "experiments/phase13_v12/route_b1_a100_track1/a2_route_first/results_summary.json",
        "experiments/phase13_v12/route_b1_a100_track1/a3_freeze_stage1/results_summary.json",
        "experiments/phase13_v12/route_b1_a100_track1/a3_no_kl_anchor/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a2_no_rms/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a2_no_margin/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a2_route_first/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a2_lower_bound/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a3_freeze_stage1/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a3_no_kl_anchor/results_summary.json",
        "experiments/phase13_v12/track1_03b_ablations/a4_cf000_shuffle_off/results_summary.json",
        "experiments/phase13_v12/track4_compiled_grammar_bench/compiled_grammar_benchmark.json",
        "experiments/phase13_v12/stage2_confidence_ablation_03b_mcp.json",
        "experiments/phase14_mlx/mlx_m2ultra_ar_vs_psd_latency.json",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    res_gen = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_gen.returncode == 0, f"Isolated generation failed:\n{res_gen.stdout}\n{res_gen.stderr}"

    (tmp_path / "paper" / "tables" / "tab_official_bfcl.tex").write_text("% tampered\n", encoding="utf-8")
    res_drift = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--repo-root", str(tmp_path), "--verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_drift.returncode == 1
    assert "[VERIFY FAIL]" in res_drift.stdout
    assert "Drift detected" in res_drift.stdout
