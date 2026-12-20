"""Unit & CPU pre-flight tests for Batch 2 (`Qwen3-4B`) CUDA runner and Batch 1 <-> Batch 2 parity."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from scripts.remote_run_batch1 import resolve_batch1_task_config
from scripts.remote_run_batch2 import (
    BATCH2_TASKS,
    resolve_batch2_task_config,
    run_local_cpu_smoke_batch2,
)

from ptrslot.benchmarks.runner import load_benchmark_splits


def test_batch2_tasks_resolve_and_match_batch1_eval_parity() -> None:
    assert len(BATCH2_TASKS) == 4
    pairs = [
        ("qwen3_4b_mcp_psd", "mnn_pocket_03b_mcp_psd"),
        ("qwen3_4b_mcp_ar", "mnn_pocket_03b_mcp_ar"),
        ("qwen3_4b_gui_psd", "mnn_pocket_03b_gui_psd"),
        ("qwen3_4b_gui_ar", "mnn_pocket_03b_gui_ar"),
    ]
    for b2_name, b1_name in pairs:
        c2 = resolve_batch2_task_config(b2_name)
        c1 = resolve_batch1_task_config(b1_name)

        assert c2.scale_tag == "4B"
        assert c2.model_name_or_path == "Qwen/Qwen3-4B"
        assert c2.train.margin_mode == "boundary"
        assert c2.train.labeled_sentinels is True
        assert c2.train.preserve_catalog_size is True
        assert c2.train.lambda_kl == 0.50
        assert c2.train.freeze_stage1_in_3c is False

        # Strict apples-to-apples dataset & evaluation protocol parity with Batch 1 (0.3B)
        assert c2.benchmark == c1.benchmark
        assert c2.dataset == c1.dataset
        assert c2.eval == c1.eval

    # Verify exact test-split sample-ID identity between Batch 1 and Batch 2 on both benchmarks
    for b2_name, b1_name in (("qwen3_4b_mcp_psd", "mnn_pocket_03b_mcp_psd"), ("qwen3_4b_gui_psd", "mnn_pocket_03b_gui_psd")):
        c2 = resolve_batch2_task_config(b2_name)
        c1 = resolve_batch1_task_config(b1_name)
        s2 = load_benchmark_splits(c2.benchmark, c2.dataset)
        s1 = load_benchmark_splits(c1.benchmark, c1.dataset)
        assert [x.sample_id for x in s2["test"]] == [x.sample_id for x in s1["test"]]
        assert [x.sample_id for x in s2["valid"]] == [x.sample_id for x in s1["valid"]]


def test_remote_batch2_local_cpu_smoke(tmp_path: Path) -> None:
    torch.manual_seed(42)
    res = run_local_cpu_smoke_batch2(tmp_path)
    smoke_file = tmp_path / "smoke_batch2_report.json"
    assert smoke_file.exists()
    reloaded = json.loads(smoke_file.read_text(encoding="utf-8"))
    assert len(reloaded["resolved_tasks"]) == 4
    assert reloaded["sentinel_and_heads"]["zero_vocab_expansion"] is True
    assert reloaded["sentinel_and_heads"]["margin_mode"] == "boundary"
    for bm in ("bfcl_mcp", "gui_control"):
        assert bm in reloaded["benchmarks"]
        assert reloaded["benchmarks"][bm]["psd_keys"] == [
            "pointer_only",
            "psd_bf16",
            "psd_ptq_w4a16",
            "psd_qat_w4a16",
        ]
    assert res["resolved_tasks"] == reloaded["resolved_tasks"]
