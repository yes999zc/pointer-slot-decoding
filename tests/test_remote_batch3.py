"""Unit & CPU pre-flight tests for Batch 3 (`Qwen3-8B`) CUDA runner, BF16StochasticAdamW, and 3-scale parity."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from scripts.remote_run_batch1 import resolve_batch1_task_config
from scripts.remote_run_batch2 import resolve_batch2_task_config
from scripts.remote_run_batch3 import (
    BATCH3_TASKS,
    BF16StochasticAdamW,
    fp32_to_bf16_stochastic,
    resolve_batch3_task_config,
    run_local_cpu_smoke_batch3,
)

from ptrslot.benchmarks.runner import load_benchmark_splits


def test_batch3_tasks_resolve_and_match_batch1_batch2_parity() -> None:
    assert len(BATCH3_TASKS) == 4
    triples = [
        ("qwen3_8b_mcp_psd", "qwen3_4b_mcp_psd", "mnn_pocket_03b_mcp_psd"),
        ("qwen3_8b_mcp_ar", "qwen3_4b_mcp_ar", "mnn_pocket_03b_mcp_ar"),
        ("qwen3_8b_gui_psd", "qwen3_4b_gui_psd", "mnn_pocket_03b_gui_psd"),
        ("qwen3_8b_gui_ar", "qwen3_4b_gui_ar", "mnn_pocket_03b_gui_ar"),
    ]
    for b3_name, b2_name, b1_name in triples:
        c3 = resolve_batch3_task_config(b3_name)
        c2 = resolve_batch2_task_config(b2_name)
        c1 = resolve_batch1_task_config(b1_name)

        assert c3.scale_tag == "8B"
        assert c3.model_name_or_path == "Qwen/Qwen3-8B"
        assert c3.train.margin_mode == "boundary"
        assert c3.train.labeled_sentinels is True
        assert c3.train.preserve_catalog_size is True
        assert c3.train.lambda_kl == 0.50
        assert c3.train.freeze_stage1_in_3c is False

        # Strict apples-to-apples dataset & evaluation protocol parity with Batch 1 (0.3B) & Batch 2 (4B)
        assert c3.benchmark == c2.benchmark == c1.benchmark
        assert c3.dataset == c2.dataset == c1.dataset
        assert c3.eval == c2.eval == c1.eval

    # Verify exact test & valid sample-ID identity across all 3 scales on both benchmarks
    for b3_name, b2_name, b1_name in (
        ("qwen3_8b_mcp_psd", "qwen3_4b_mcp_psd", "mnn_pocket_03b_mcp_psd"),
        ("qwen3_8b_gui_psd", "qwen3_4b_gui_psd", "mnn_pocket_03b_gui_psd"),
    ):
        c3 = resolve_batch3_task_config(b3_name)
        c2 = resolve_batch2_task_config(b2_name)
        c1 = resolve_batch1_task_config(b1_name)
        s3 = load_benchmark_splits(c3.benchmark, c3.dataset)
        s2 = load_benchmark_splits(c2.benchmark, c2.dataset)
        s1 = load_benchmark_splits(c1.benchmark, c1.dataset)
        assert [x.sample_id for x in s3["test"]] == [x.sample_id for x in s2["test"]] == [x.sample_id for x in s1["test"]]
        assert [x.sample_id for x in s3["valid"]] == [x.sample_id for x in s2["valid"]] == [x.sample_id for x in s1["valid"]]


def test_bf16_stochastic_rounding_and_optimizer_small_lr() -> None:
    torch.manual_seed(42)
    # 1. Verify unbiasedness for both positive and negative values between adjacent BF16 grid points
    for val in (0.02003, -0.02003, 1.001, -1.001):
        x = torch.full((20000,), val, dtype=torch.float32)
        sr = fp32_to_bf16_stochastic(x)
        assert sr.dtype == torch.bfloat16
        assert abs(float(sr.float().mean().item()) - val) < 2e-5

    # 2. Verify BF16StochasticAdamW makes real progress at lr=1e-5 where naive BF16 AdamW stalls
    w_bf16 = torch.nn.Parameter(torch.full((1024,), 1.0, dtype=torch.bfloat16))
    w_fp32 = torch.nn.Parameter(torch.full((16,), 1.0, dtype=torch.float32))
    opt = BF16StochasticAdamW(
        [
            {"params": [w_bf16], "lr": 1e-5, "weight_decay": 0.0},
            {"params": [w_fp32], "lr": 1e-4, "weight_decay": 0.0},
        ]
    )
    for _ in range(200):
        opt.zero_grad()
        loss = (w_bf16.float() ** 2).mean() + (w_fp32**2).mean()
        loss.backward()
        opt.step()

    # Over 200 steps at lr=1e-5, mean moves by ~-0.002 (naive BF16 would stay stuck at 1.0)
    mean_bf16 = float(w_bf16.float().mean().item())
    assert 0.995 < mean_bf16 < 0.999, f"Expected unbiased BF16 SR descent, got {mean_bf16}"
    assert float(w_fp32.mean().item()) < 0.985


def test_remote_batch3_local_cpu_smoke(tmp_path: Path) -> None:
    torch.manual_seed(42)
    res = run_local_cpu_smoke_batch3(tmp_path)
    smoke_file = tmp_path / "smoke_batch3_report.json"
    assert smoke_file.exists()
    reloaded = json.loads(smoke_file.read_text(encoding="utf-8"))
    assert len(reloaded["resolved_tasks"]) == 4
    assert reloaded["sentinel_and_heads"]["zero_vocab_expansion"] is True
    assert reloaded["sentinel_and_heads"]["margin_mode"] == "boundary"
    for bm in ("bfcl_mcp", "gui_control"):
        assert bm in reloaded["benchmarks"]
        assert reloaded["benchmarks"][bm]["qat_modes_verified"] == ["bf16_sr_full", "lora_ste"]
        assert reloaded["benchmarks"][bm]["psd_keys"] == [
            "pointer_only",
            "psd_bf16",
            "psd_ptq_w4a16",
            "psd_qat_w4a16",
        ]
    assert res["resolved_tasks"] == reloaded["resolved_tasks"]
