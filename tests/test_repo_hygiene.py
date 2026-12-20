"""Tests for scripts/check_repo_hygiene.py on both real repo and synthetic tmp_path traps."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _hygiene_script() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "check_repo_hygiene.py"


def test_repo_hygiene_passes_on_real_repo() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, str(_hygiene_script()), "--repo-root", str(repo_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Hygiene failed on real repo:\n{res.stdout}\n{res.stderr}"
    assert "[HYGIENE PASS]" in res.stdout


def test_repo_hygiene_catches_oversized_and_forbidden_files(tmp_path: Path) -> None:
    # Clean dir passes
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    res_ok = subprocess.run(
        [sys.executable, str(_hygiene_script()), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0

    # 1. Forbidden checkpoint & archive extensions
    (tmp_path / "weights.safetensors").write_bytes(b"fake")
    (tmp_path / "archive.tar.gz").write_bytes(b"fake")
    (tmp_path / "dump.jsonl").write_text("{}\n", encoding="utf-8")

    # 2. Oversized file (> 5 MB)
    (tmp_path / "huge.txt").write_bytes(b"0" * (5 * 1024 * 1024 + 1024))

    # 3. Private household filename + leaked payload
    (tmp_path / ("real_ha_" + "entities.json")).write_text(
        '{"entity_id": "light.' + 'ke_ting_zhu_deng"}\n',
        encoding="utf-8",
    )

    # 4. Hardcoded personal secret path
    (tmp_path / "leak.py").write_text(
        'KEY_PATH = "/' + 'Users/alice/.ssh/id_rsa"\n',
        encoding="utf-8",
    )

    res_fail = subprocess.run(
        [sys.executable, str(_hygiene_script()), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode == 1
    assert "[HYGIENE FAIL]" in res_fail.stdout
    assert "weights.safetensors" in res_fail.stdout
    assert "archive.tar.gz" in res_fail.stdout
    assert "dump.jsonl" in res_fail.stdout
    assert "huge.txt" in res_fail.stdout
    assert "forbidden private/secret filename" in res_fail.stdout
    assert "hardcoded_home_secret_path" in res_fail.stdout


def test_repo_hygiene_git_mode_respects_gitignore_and_catches_staged_and_src_paths(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    (tmp_path / ".gitignore").write_text("*.safetensors\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "clean.py").write_text("x = 1\n", encoding="utf-8")
    # Ignored .safetensors should NOT fail hygiene when gitignored
    (tmp_path / "ignored.safetensors").write_bytes(b"ok_ignored")
    subprocess.run(["git", "add", ".gitignore", "src/clean.py"], cwd=str(tmp_path), check=True)

    res_ok = subprocess.run(
        [sys.executable, str(_hygiene_script()), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stdout

    # Unignored forbidden file AND hardcoded personal path in src/ MUST fail via git ls-files path
    (tmp_path / "unignored.pt").write_bytes(b"bad")
    (tmp_path / "src" / "bad_path.py").write_text('P = "/' + 'Users/alice/local/repo"\n', encoding="utf-8")
    res_bad = subprocess.run(
        [sys.executable, str(_hygiene_script()), "--repo-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode == 1
    assert "unignored.pt" in res_bad.stdout
    assert "src/bad_path.py: contains hardcoded personal user home path" in res_bad.stdout
