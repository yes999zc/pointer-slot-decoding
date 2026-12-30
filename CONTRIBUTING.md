# Contributing to Pointer-Slot Decoding (PSD) 2.0

Contributions that improve mathematical clarity, pure-CPU static-KV verification coverage (`verification_v2/`), the Apple MLX 4-bit runtime (`src/ptrslot/backends/mlx_runtime.py`), or documentation are welcome.

## Verification First

Before opening a pull request, run the deterministic pure-CPU audit and repository hygiene checks:

```bash
# Verify SHA-256 digests, AST purity, all 3 core frozen JSON assertions, and website/report parity
python3 verification_v2/run_all_audits.py

# Verify file size caps, extensions, and zero private/secret leaks
python3 scripts/check_repo_hygiene.py
```

If you regenerate any frozen JSON artifact under `verification_v2/`, re-sync downstream manifests, website metrics, figures, and LaTeX macros with:

```bash
python3 scripts/sync_psd2_metrics.py
```

## Guidelines

- **Keep evidence boundaries explicit**: Never mix pure-CPU theoretical matrix simulations (`verification_v2/`) with real-hardware MLX benchmark numbers (`docs/EDGE_MLX_BENCH_REPORT.md`).
- **Keep the repo lean**: Never commit model checkpoints, raw datasets, or files larger than `5 MB`.
- **Commit messages**: Use concise [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- **License**: By submitting a pull request, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
