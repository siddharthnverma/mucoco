"""End-to-end CLI pipeline smoke test (mutate -> run -> report)."""

from __future__ import annotations

import json
from pathlib import Path

from mucoco_guard.cli import main


def test_cli_end_to_end_simulated(tmp_path: Path) -> None:
    mutated = tmp_path / "mutated.jsonl"
    results = tmp_path / "results.json"
    stats = tmp_path / "stats.json"
    figs_dir = tmp_path / "figures"
    html_out = tmp_path / "report.html"
    cache_dir = tmp_path / "cache"

    assert main(["mutate", "--output", str(mutated), "--seed", "42"]) == 0
    assert mutated.exists()
    lines = mutated.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 270

    assert main([
        "run",
        "--input", str(mutated),
        "--results", str(results),
        "--stats", str(stats),
        "--mode", "simulated",
        "--cache-dir", str(cache_dir),
        "--limit", "27",
        "--max-workers", "2",
        "--seed", "42",
    ]) == 0
    assert results.exists() and stats.exists()

    stats_data = json.loads(stats.read_text(encoding="utf-8"))
    assert stats_data["mode_stamp"] == "SIMULATED_BENCHMARK"
    assert stats_data["baseline"]["total_pairs"] == 27

    assert main([
        "report",
        "--results", str(results),
        "--stats", str(stats),
        "--figures-dir", str(figs_dir),
        "--html", str(html_out),
    ]) == 0

    for fname in [
        "fig1_cer_by_mutation_family.png",
        "fig2_detector_auroc_comparison.png",
        "fig3_reliability_and_risk_coverage.png",
        "fig4_repair_efficiency.png",
    ]:
        p = figs_dir / fname
        assert p.exists() and p.stat().st_size > 1000

    html_text = html_out.read_text(encoding="utf-8")
    assert "SIMULATED_BENCHMARK" in html_text
    assert "box-shadow" not in html_text
    assert "linear-gradient" not in html_text
