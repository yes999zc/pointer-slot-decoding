#!/usr/bin/env python3
"""Repository hygiene guardrail for pointer-slot-decoding.

Verifies all tracked, staged, and untracked non-ignored files in the repository:
  1. No file exceeds the size threshold (default: 5 MB).
  2. No file has a forbidden binary/checkpoint/dataset extension.
  3. No file leaks private household entity payloads, raw private evaluation dumps,
     hardcoded personal paths with secrets/emails, or credentials.

Exit codes:
  0 — repository is clean
  1 — one or more hygiene violations detected
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

MAX_FILE_BYTES_DEFAULT = 5 * 1024 * 1024  # 5 MB

FORBIDDEN_SUFFIXES: Tuple[str, ...] = (
    ".safetensors",
    ".pt",
    ".pth",
    ".bin",
    ".mnn",
    ".gguf",
    ".npz",
    ".jsonl",
    ".tar.gz",
    ".parquet",
)

FORBIDDEN_FILENAMES: Tuple[str, ...] = (
    "real_ha_entities.json",
    "ha_entities_snapshot.json",
    ".env",
    ".env.local",
)

# Secret / credential patterns (split literals prevent self-matching this file)
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b")),
    (
        "hardcoded_home_secret_path",
        re.compile(
            r"(?:/[U]sers/|/home/|C:\\[U]sers\\)[^\s\"']+?(?:/\.ssh/|/\.aws/|/\.env\b|credentials|secret|token|GoogleDrive-)",
            re.IGNORECASE,
        ),
    ),
)

# Private HA household payload markers (real entity dumps or leaked entity_id payloads in data/experiments)
_PRIVATE_PAYLOAD_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "private_ha_entity_dump",
        re.compile(r'"real_ha_entities"\s*:\s*[\[{]'),
    ),
    (
        "private_ha_pinyin_entity_id",
        re.compile(
            r'"entity_id"\s*:\s*"(?:light|cover|climate|switch|fan|lock|scene|sensor|camera|select|water_heater|media_player)\.'
            r'(?:ke_ting|zhu_wo|ci_wo|can_ting|chu_fang|xuan_guan|shu_fang|yang_tai|wei_sheng_jian|er_tong_fang)[a-z0-9_]*"'
        ),
    ),
)

_EXPERIMENTS_PERSONAL_PATH_RE = re.compile(r"(?:/[U]sers/|/home/)[A-Za-z0-9._-]+/")
_TEXT_SCAN_EXTS = {
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".tex",
    ".bib",
    ".txt",
    ".sh",
    ".cfg",
    ".ini",
    ".csv",
}
_SKIP_WALK_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _has_forbidden_suffix(path: Path) -> str | None:
    name_lower = path.name.lower()
    for suf in FORBIDDEN_SUFFIXES:
        if name_lower.endswith(suf):
            return suf
    return None


def _collect_repo_files(repo_root: Path) -> List[Path]:
    """Collect tracked, staged, and untracked non-ignored files via git, or directory walk fallback."""
    git_marker = repo_root / ".git"
    if git_marker.exists():
        res = subprocess.run(
            ["git", "ls-files", "-z", "-co", "--exclude-standard"],
            cwd=str(repo_root),
            capture_output=True,
            check=False,
        )
        if res.returncode == 0:
            raw_entries = [p for p in res.stdout.decode("utf-8", errors="replace").split("\0") if p]
            files = []
            for rel in raw_entries:
                p = repo_root / rel
                if p.is_file() and not p.is_symlink():
                    files.append(p)
            return sorted(set(files))

    files: List[Path] = []
    for p in repo_root.rglob("*"):
        if any(part in _SKIP_WALK_DIRS for part in p.relative_to(repo_root).parts):
            continue
        if p.is_file() and not p.is_symlink():
            files.append(p)
    return sorted(files)


def _scan_text_content(rel_path: str, text: str) -> List[str]:
    violations: List[str] = []
    for label, pat in _SECRET_PATTERNS:
        if pat.search(text):
            violations.append(f"{rel_path}: matched forbidden secret pattern `{label}`")

    for label, pat in _PRIVATE_PAYLOAD_PATTERNS:
        if pat.search(text):
            violations.append(f"{rel_path}: matched leaked private household pattern `{label}`")

    if rel_path.startswith(("src/", "scripts/", "experiments/", "paper/", "docs/")):
        if _EXPERIMENTS_PERSONAL_PATH_RE.search(text):
            violations.append(f"{rel_path}: contains hardcoded personal user home path")
    if rel_path.startswith(("experiments/", "paper/")):
        if "real_ha_entities" in text and '"entity_id"' in text:
            violations.append(f"{rel_path}: appears to embed raw real_ha_entities payload")
    return violations


def check_repo_hygiene(
    repo_root: Path,
    max_bytes: int = MAX_FILE_BYTES_DEFAULT,
    extra_files: Sequence[Path] | None = None,
) -> Tuple[int, List[str]]:
    """Run all hygiene checks on ``repo_root``.

    Returns:
        (num_files_checked, list_of_violation_messages)
    """
    repo_root = Path(repo_root).resolve()
    files = list(extra_files) if extra_files is not None else _collect_repo_files(repo_root)
    violations: List[str] = []
    self_path = Path(__file__).resolve()

    for fpath in files:
        try:
            rel = fpath.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            rel = str(fpath)

        # 1. Forbidden filenames
        if fpath.name.lower() in FORBIDDEN_FILENAMES:
            violations.append(f"{rel}: forbidden private/secret filename `{fpath.name}`")

        # 2. Forbidden extensions
        bad_ext = _has_forbidden_suffix(fpath)
        if bad_ext is not None:
            violations.append(f"{rel}: forbidden extension `{bad_ext}`")

        # 3. Size cap
        try:
            size = fpath.stat().st_size
        except OSError as exc:
            violations.append(f"{rel}: unable to stat file ({exc})")
            continue
        if size > max_bytes:
            mb = size / (1024 * 1024)
            cap_mb = max_bytes / (1024 * 1024)
            violations.append(f"{rel}: file size {mb:.2f} MB exceeds limit {cap_mb:.2f} MB")
            continue

        # 4. Text content scan (skip this script itself to avoid regex self-match)
        if fpath.resolve() == self_path:
            continue
        if fpath.suffix.lower() in _TEXT_SCAN_EXTS or fpath.name in {"Makefile", "Dockerfile"}:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            violations.extend(_scan_text_content(rel, text))

    return len(files), violations


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check pointer-slot-decoding repository hygiene.")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory to audit (default: project root).",
    )
    ap.add_argument(
        "--max-mb",
        type=float,
        default=5.0,
        help="Maximum allowed file size in MB (default: 5.0).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    max_bytes = int(args.max_mb * 1024 * 1024)
    n_files, violations = check_repo_hygiene(args.repo_root, max_bytes=max_bytes)

    if violations:
        print(f"[HYGIENE FAIL] Checked {n_files} files in {args.repo_root}; found {len(violations)} violation(s):")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(
        f"[HYGIENE PASS] Checked {n_files} files in {args.repo_root} "
        f"(size <= {args.max_mb:.1f} MB, 0 forbidden extensions, 0 private/secret leaks)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
