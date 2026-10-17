"""Installed console entry points: pyproject ``[project.scripts]`` -> ``docrobust.cli:main``.

Contract under test:

- pyproject.toml declares ``docrobust-verify`` and the alias ``degradis-verify``,
  both pointing at ``docrobust.cli:main``, and the target resolves.
- ``main`` IS the ``docrobust verify`` command with scripts/verify.py's exit
  semantics: 0 = every sampled row regenerated bit-identically, 1 = at least one
  checksum/seed mismatch, 2 = usage or I/O error (argparse errors and the
  missing-clean-page hard failure alike).
- ``python -m docrobust.cli`` runs the same command.
- ``scripts/verify.py`` stays a working thin shim over ``docrobust.cli.verify_main``.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import docrobust.corruptions  # noqa: F401 — registers the taxonomy
from docrobust import cli
from docrobust.data import build

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = {
    "docrobust-verify": "docrobust.cli:main",
    "degradis-verify": "docrobust.cli:main",
}
_GRID = dict(corruptions=["jpeg_compression", "rotation"], severities=[1, 3])


def _make_page(image_id: str, h: int = 240, w: int = 200) -> np.ndarray:
    """Deterministic text-ish page (same recipe as tests/test_data.py)."""
    seed = int.from_bytes(hashlib.sha256(image_id.encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    page = np.full((h, w, 3), 255, dtype=np.uint8)
    for y in range(20, h - 20, 14):
        for x in range(15, w - 15, 12):
            if rng.random() < 0.8:
                page[y : y + 8, x : x + 9] = rng.integers(0, 60)
    return page


@pytest.fixture()
def built_shard(tmp_path):
    """Tiny shard (2 images x 2 corruptions x 2 severities = 8 rows) + clean PNGs."""
    images = [(f"pg{i}", _make_page(f"pg{i}")) for i in range(2)]
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    for image_id, arr in images:
        Image.fromarray(arr).save(clean_dir / f"{image_id}.png")  # PNG round-trips exactly
    result = build.build_shard("shiftproject", images, out_dir=tmp_path / "shards", **_GRID)
    assert result.n_written == 8 and result.n_failed == 0
    return Path(result.manifest_path), clean_dir


def _verify_argv(manifest: Path, clean_dir: Path) -> list[str]:
    return ["--manifest", str(manifest), "--images-dir", str(clean_dir)]


# --------------------------------------------------------------------------- entry points


class TestEntryPoints:
    def test_pyproject_declares_both_console_scripts(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert data["project"]["scripts"] == ENTRY_POINTS

    def test_targets_resolve_to_callables(self):
        for target in set(ENTRY_POINTS.values()):
            module_name, _, attr = target.partition(":")
            assert callable(getattr(importlib.import_module(module_name), attr))
        assert cli.main.__module__ == "docrobust.cli"

    def test_installed_metadata_matches_pyproject(self):
        """When the package is pip-installed, its console_scripts metadata must
        carry both names (a stale editable install needs `pip install -e .`)."""
        try:
            dist = importlib.metadata.distribution("docrobust")
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("docrobust is not pip-installed in this interpreter")
        installed = {
            ep.name: ep.value for ep in dist.entry_points if ep.group == "console_scripts"
        }
        assert installed == ENTRY_POINTS, (
            "installed console_scripts metadata is stale; re-run "
            "`python -m pip install --no-deps -e .`"
        )

    def test_prog_name_follows_invocation(self, monkeypatch):
        monkeypatch.setattr(cli.sys, "argv", ["degradis-verify.exe"])
        assert cli._prog_from_argv0() == "degradis-verify"
        monkeypatch.setattr(cli.sys, "argv", ["/opt/venv/bin/docrobust-verify"])
        assert cli._prog_from_argv0() == "docrobust-verify"
        monkeypatch.setattr(cli.sys, "argv", ["cli.py"])
        assert cli._prog_from_argv0() == cli.DEFAULT_PROG
        monkeypatch.setattr(cli.sys, "argv", [])
        assert cli._prog_from_argv0() == cli.DEFAULT_PROG

    def test_help_uses_the_console_script_name(self, monkeypatch, capsys):
        monkeypatch.setattr(cli.sys, "argv", ["docrobust-verify"])
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["--help"])
        assert excinfo.value.code == 0
        assert capsys.readouterr().out.startswith("usage: docrobust-verify")


# --------------------------------------------------------------------------- verify command


class TestVerifyCommand:
    def test_exit_semantics_match_the_script(self, built_shard, capsys):
        manifest, clean_dir = built_shard
        argv = _verify_argv(manifest, clean_dir)

        assert cli.main(argv) == cli.EXIT_OK == 0
        out = capsys.readouterr().out
        assert out.startswith("PASS") and "8 of 8" in out

        # Deterministic sampling; N >= total clamps to a full pass.
        assert cli.main(argv + ["--sample", "3", "--seed", "7"]) == 0
        assert "3 of 8" in capsys.readouterr().out
        assert cli.main(argv + ["--sample", "999"]) == 0
        assert "8 of 8" in capsys.readouterr().out

        # Manifest tamper -> mismatch -> 1.
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        rows[0]["checksum"] = "0" * 64
        manifest.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        assert cli.main(argv) == cli.EXIT_MISMATCH == 1
        out = capsys.readouterr().out
        assert "MISMATCH" in out and "FAIL: 1 of 8" in out

        # Missing clean page -> hard failure -> 2 (not a mismatch).
        (clean_dir / "pg0.png").unlink()
        assert cli.main(argv) == cli.EXIT_ERROR == 2
        assert "FAIL" in capsys.readouterr().out

    def test_usage_and_io_errors_exit_2(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli.main([])
        assert excinfo.value.code == 2

        with pytest.raises(SystemExit) as excinfo:
            cli.main(["--manifest", str(tmp_path / "missing.jsonl"), "--images-dir", str(tmp_path)])
        assert excinfo.value.code == 2

        bad = tmp_path / "bad.jsonl"
        bad.write_text("{not json}\n", encoding="utf-8")
        assert cli.main(["--manifest", str(bad), "--images-dir", str(tmp_path)]) == 2
        assert capsys.readouterr().out.startswith("FAIL")

        empty = tmp_path / "empty.jsonl"
        empty.write_text("\n", encoding="utf-8")
        assert cli.main(["--manifest", str(empty), "--images-dir", str(tmp_path)]) == 2
        assert "no manifest rows" in capsys.readouterr().out

    def test_python_dash_m_runs_the_same_command(self, built_shard):
        manifest, clean_dir = built_shard
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")) if p
        )
        proc = subprocess.run(
            [sys.executable, "-m", "docrobust.cli", *_verify_argv(manifest, clean_dir)],
            capture_output=True, text=True, cwd=REPO_ROOT, env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.startswith("PASS") and "8 of 8" in proc.stdout


# --------------------------------------------------------------------------- script shim


def _load_script_shim():
    path = REPO_ROOT / "scripts" / "verify.py"
    spec = importlib.util.spec_from_file_location("docrobust_scripts_verify_shim", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_shim_delegates_to_the_package(built_shard, capsys):
    shim = _load_script_shim()
    assert shim.verify_main is cli.verify_main

    with pytest.raises(SystemExit) as excinfo:
        shim.main(["--help"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.startswith("usage: verify.py")

    manifest, clean_dir = built_shard
    assert shim.main(_verify_argv(manifest, clean_dir)) == 0
    assert capsys.readouterr().out.startswith("PASS")
