"""Registry form for generated subsets (PS-C.a (e), v1.1 WS-C).

A generated subset has no upstream repo: its SubsetSpec carries a GeneratedSource
(generator path + version, master seed + seed schedule, font SHA-256s, and a
content pin over the decoded pixels). These tests cover the dataclass rules,
the template_collapse_v1_1 entry, its agreement with the committed production
provenance (docs/v1_1/ws_c/production/), and the consumers that must treat a
generated subset as a corpus (matrix driver / merge grid selection, the corpus
loader's revision stamp) without touching the v1.0 grid.

CI-path: no GPU, no network, no generated pages needed (the page files live in
the untracked data cache; the committed manifests carry their checksums).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docrobust.data import registry
from docrobust.data.registry import GeneratedSource, SubsetSpec, pixel_manifest_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = REPO_ROOT / "docs" / "v1_1" / "ws_c" / "production"
KEY = "template_collapse_v1_1"

_FONTS = (("A.ttf", "a" * 64), ("B.ttf", "b" * 64))


def _source(**overrides) -> GeneratedSource:
    fields = dict(
        generator="docs/x/gen.py",
        generator_version="gen-1.0.0",
        master_seed=7,
        seed_schedule="family f: default_rng([7, f])",
        font_sha256=_FONTS,
        pixel_manifest_sha256="c" * 64,
        config="docs/x/config.json",
    )
    fields.update(overrides)
    return GeneratedSource(**fields)


def _spec(**overrides) -> SubsetSpec:
    fields = dict(
        key="gen_x", hf_repo=None, tier="redistributable", license_tag="cc-by-4.0", upstream_note="",
        approx_queries=1, approx_corpus_pages=1, grid="v1.1", generated=_source(),
    )
    fields.update(overrides)
    return SubsetSpec(**fields)


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test_generated", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses under `from __future__ import annotations`
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- dataclass rules


def test_generated_source_valid_and_revision_label():
    src = _source()
    assert src.revision == "generated:gen-1.0.0:seed=7:pixels=" + "c" * 16
    spec = _spec()
    assert spec.source_kind == "generated" and spec.has_corpus
    assert _spec(generated=None, hf_repo=None, tier="eval_only").source_kind == "none"


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"generator": "C:\\gen.py"}, "repository-relative"),
        ({"generator": "/abs/gen.py"}, "repository-relative"),
        ({"generator": "docs/x/gen.txt"}, "repository-relative"),
        ({"config": "/abs/config.json"}, "repository-relative"),
        ({"generator_version": "  "}, "generator_version"),
        ({"master_seed": -1}, "master_seed"),
        ({"master_seed": True}, "master_seed"),
        ({"master_seed": 7.0}, "master_seed"),
        ({"seed_schedule": ""}, "seed_schedule"),
        ({"font_sha256": ()}, "font_sha256"),
        ({"font_sha256": (("B.ttf", "b" * 64), ("A.ttf", "a" * 64))}, "sorted"),
        ({"font_sha256": (("A.ttf", "a" * 64), ("A.ttf", "a" * 64))}, "sorted"),
        ({"font_sha256": (("fonts/A.ttf", "a" * 64),)}, "bare file name"),
        ({"font_sha256": (("A.ttf", "A" * 64),)}, "64 lowercase hex"),
        ({"font_sha256": (("A.ttf", "a" * 63),)}, "64 lowercase hex"),
        ({"pixel_manifest_sha256": "c" * 40}, "pixel_manifest_sha256"),
    ],
)
def test_generated_source_rejects(overrides, match):
    with pytest.raises(ValueError, match=match):
        _source(**overrides)


def test_subset_spec_generated_rules():
    # a generated subset has no upstream repo or revision ...
    with pytest.raises(ValueError, match="no hf_repo / hf_revision"):
        _spec(hf_repo="vidore/x")
    with pytest.raises(ValueError, match="no hf_repo / hf_revision"):
        _spec(hf_revision="0" * 40)
    # ... it has a corpus, so it cannot be eval-only ...
    with pytest.raises(ValueError, match="cannot be eval_only"):
        _spec(tier="eval_only")
    with pytest.raises(ValueError, match="GeneratedSource"):
        _spec(generated={"generator": "x.py"})
    # ... and hf_repo=None stays illegal for a corpus tier without a generated source
    with pytest.raises(ValueError, match="hf_repo \\(or a generated source\\) required"):
        _spec(generated=None)
    assert _spec(tier="loader_only").tier == "loader_only"  # generated + loader tier is allowed


def test_pixel_manifest_digest_definition():
    pairs = [("b", "2" * 64), ("a", "1" * 64)]
    expected = hashlib.sha256(f"a\t{'1' * 64}\nb\t{'2' * 64}\n".encode()).hexdigest()
    assert pixel_manifest_digest(pairs) == expected
    assert pixel_manifest_digest(reversed(pairs)) == expected  # order-independent
    assert pixel_manifest_digest([]) == hashlib.sha256(b"").hexdigest()


# --------------------------------------------------------------------------- the WS-C entry


def test_template_collapse_entry():
    spec = registry.get_subset(KEY)
    assert spec.tier == "redistributable" and spec.grid == "v1.1"
    assert spec.hf_repo is None and spec.hf_revision is None
    assert spec.source_kind == "generated" and spec.has_corpus
    assert spec.license_tag == "cc-by-4.0" and not spec.modification_notice_required
    assert spec.approx_corpus_pages == 1600 and spec.approx_queries == 9600  # 4,800 x 2 phrasings
    gen = spec.generated
    assert gen.generator == "docs/v1_1/ws_c/gen_families.py" and (REPO_ROOT / gen.generator).is_file()
    assert gen.config == "docs/v1_1/ws_c/production/config.json" and (REPO_ROOT / gen.config).is_file()
    assert gen.master_seed == 20260926
    # PS-C.a (b): DejaVu faces only
    assert {name for name, _ in gen.font_sha256} == {
        "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf",
        "DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf",
    }
    assert "fictitious" in spec.upstream_note and "within-family" in spec.upstream_note
    # grid bookkeeping: in the v1.1 corpus list, never HF-backed, never on the v1.0 grid
    assert spec in registry.corpus_subsets("v1.1") and spec in registry.generated_subsets("v1.1")
    assert spec not in registry.hf_backed_subsets(None)
    assert registry.corpus_subsets("v1.0") == registry.hf_backed_subsets("v1.0")
    assert registry.generated_subsets("v1.0") == []
    assert {s.key for s in registry.corpus_subsets("v1.1")} == {"vidore_v3_finance_en", "realmmrag_finslides", KEY}
    assert len(registry.corpus_subsets(None)) == 13
    with pytest.raises(ValueError, match="unknown grid"):
        registry.corpus_subsets("v9")
    with pytest.raises(ValueError, match="unknown grid"):
        registry.generated_subsets("v9")


def test_template_collapse_entry_matches_committed_provenance():
    """Registry pin == committed generator config == committed page manifest == the generator's constants."""
    gen = registry.get_subset(KEY).generated
    config = json.loads((PRODUCTION / "config.json").read_text(encoding="utf-8"))
    assert config["production"] is True and config["font_pool"] == "portable"
    assert config["generator_version"] == gen.generator_version
    assert config["master_seed"] == gen.master_seed
    assert config["font_files_sha256"] == dict(gen.font_sha256)
    assert config["n_families"] == 200 and config["siblings_per_family"] == 8
    assert config["n_pages"] == 1600 and config["n_queries"] == 4800
    assert str(gen.master_seed) in gen.seed_schedule
    # no machine-local paths leak into the committed provenance
    assert not re.search(r"[A-Za-z]:\\\\|/Users/|/home/", json.dumps(config))

    source = (REPO_ROOT / gen.generator).read_text(encoding="utf-8")
    assert f'GENERATOR_VERSION = "{gen.generator_version}"' in source
    assert f"PRODUCTION_SEED = {gen.master_seed}" in source

    rows = [json.loads(line) for line in (PRODUCTION / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1600 and len({r["family_id"] for r in rows}) == 200
    assert pixel_manifest_digest((r["image_id"], r["pixel_checksum"]) for r in rows) == gen.pixel_manifest_sha256
    meta = json.loads((PRODUCTION / "meta.json").read_text(encoding="utf-8"))
    assert meta["pixel_manifest_sha256"] == gen.pixel_manifest_sha256
    assert meta["subset_key"] == KEY and meta["source"] == "generated"
    assert meta["queries"] == {"primary": 4800, "pilot_style": 4800, "total": 9600}

    sha_lines = (PRODUCTION / "pages.sha256").read_text(encoding="utf-8").splitlines()
    names = [line.split("  ", 1)[1] for line in sha_lines]
    assert names == sorted(f"{r['image_id']}.png" for r in rows)
    assert all(re.fullmatch(r"[0-9a-f]{64}", line.split("  ", 1)[0]) for line in sha_lines)

    queries = [json.loads(line) for line in (PRODUCTION / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(queries) == 4800
    assert {q["stratum"] for q in queries} == {"table", "figure", "body"}
    assert all(q["value"] in q["text"] and q["value"] in q["text_pilot_style"] for q in queries)


def test_template_collapse_fonts_match_installed_dejavu():
    """The recorded font hashes are the DejaVu files matplotlib ships here (skip on another matplotlib)."""
    matplotlib = pytest.importorskip("matplotlib")
    config = json.loads((PRODUCTION / "config.json").read_text(encoding="utf-8"))
    recorded = config["text_engine"].get("matplotlib")
    if matplotlib.__version__ != recorded:
        pytest.skip(f"matplotlib {matplotlib.__version__} here, fonts recorded from {recorded}")
    font_dir = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    for name, digest in registry.get_subset(KEY).generated.font_sha256:
        assert hashlib.sha256((font_dir / name).read_bytes()).hexdigest() == digest, name


# --------------------------------------------------------------------------- consumers


def test_corpus_loader_stamps_generator_revision(tmp_path):
    """A generated subset's corpus loads like any dialect-A export; the revision is the generator pin."""
    from docrobust.retrieval.corpus import load_dataset_dir

    subset_dir = tmp_path / KEY
    subset_dir.mkdir()
    for name in ("F000_S0_png_x", "F000_S1_png_y"):
        Image.fromarray(np.full((8, 8, 3), 255, dtype=np.uint8)).save(subset_dir / f"{name}.png")
    (subset_dir / "queries.jsonl").write_text(json.dumps({"qid": f"{KEY}_q00000", "text": "q"}) + "\n", encoding="utf-8")
    (subset_dir / "qrels.jsonl").write_text(
        json.dumps({"qid": f"{KEY}_q00000", "image_id": "F000_S0_png_x", "rel": 1}) + "\n", encoding="utf-8"
    )
    ds = load_dataset_dir(tmp_path, KEY)
    assert len(ds.pages) == 2 and ds.qrels == {f"{KEY}_q00000": {"F000_S0_png_x": 1}}
    assert ds.upstream_revision == registry.get_subset(KEY).generated.revision
    assert ds.upstream_revision.startswith("generated:ws_c_gen-1.0.0:seed=20260926:pixels=")


def test_hf_exporter_refuses_generated_subset(tmp_path):
    from docrobust.retrieval.corpus import export_subset

    with pytest.raises(ValueError, match="is generated"):
        export_subset(KEY, tmp_path)


def test_matrix_driver_and_merge_select_generated_subset_on_v1_1_only():
    run_matrix = _load_script("run_matrix")
    merge = _load_script("merge_results")
    for module in (run_matrix, merge):
        v1_0 = module.subsets_for_grid("v1.0")
        assert v1_0 == module.DEFAULT_SUBSETS  # the v1.0 default is unchanged
        assert KEY not in v1_0
        assert module.subsets_for_grid("v1.1") == ["vidore_v3_finance_en", "realmmrag_finslides", KEY]
        assert KEY in module.subsets_for_grid("all")
        assert "rvl_cdip" not in module.subsets_for_grid("all")  # eval-only: still no corpus
    run_matrix.validate_subsets([KEY, "tatdqa"])  # accepted: the generated subset has a corpus
    with pytest.raises(SystemExit):
        run_matrix.validate_subsets(["rvl_cdip"])


def test_spec_replace_keeps_validation():
    """dataclasses.replace re-runs __post_init__, so a generated entry cannot be edited into an invalid one."""
    spec = registry.get_subset(KEY)
    with pytest.raises(ValueError):
        replace(spec, hf_repo="vidore/x")
    with pytest.raises(ValueError):
        replace(spec, generated=None)
