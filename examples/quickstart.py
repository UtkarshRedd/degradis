"""Degradis quickstart: five verified steps, CPU only, well under five minutes.

Degradis (repository package ``docrobust``) is a severity-controlled
corruption-robustness benchmark for visual document retrievers. This script
walks the release artifacts end to end and PRINTS WHAT IT VERIFIED at every
step, so a reviewer can tell a working checkout from a broken one at a glance:

  1. load one redistributable-tier corrupted condition through the real
     loader and verify it against the released manifest (file sha256 of the
     shipped JPEGs when they are present locally; deterministic regeneration
     of the pre-encode pixel checksum + seed via the ``verify`` machinery;
     and the ``scripts/verify.py`` CLI itself);
  2. compute nDCG@5 for one (model, subset, condition) from the persisted fp16
     score matrix, resolving the query/doc orderings with the sorted-docid
     rule of ``scripts/merge_results.py`` and cross-checking against
     pytrec_eval;
  3. reproduce that cell's stored ``results.jsonl`` value BIT-EXACTLY (all six
     metrics plus relative robustness R);
  4. re-compose the H3 targeted-vs-background experiment for one subset from
     the frozen matrices alone (no GPU, mirroring
     ``docs/paper/build_registered.py``) and, when the frozen canonical
     numbers are available, reproduce the paper's per-subset effect;
  5. add a retriever to the harness registry from a template module
     (``examples/quickstart_retriever.py``) and run the real runner on a
     12-page mini corpus, persisting a matrix exactly like a production run.

Inputs (all local; nothing is downloaded, nothing is uploaded):

  --store        frozen store: ``results.jsonl`` + ``matrices/`` tree
                 (default results/merged_v2; env DEGRADIS_STORE)
  --corpora-dir  exported clean corpus per subset: page PNGs + queries + qrels
                 (default data_cache/corpora; env DEGRADIS_CORPORA; rebuild
                 from the pinned upstream revisions with
                 ``python scripts/export_corpus.py --subsets <subset>``)
  --shards-dir   released corrupted shards, at least ``<subset>/manifest.jsonl``
                 (default data_cache/shards_v1; env DEGRADIS_SHARDS)

Usage::

    python examples/quickstart.py                      # defaults below
    python examples/quickstart.py --steps 2,3          # a subset of the steps
    python examples/quickstart.py --condition jpeg_compression:4 --n-pages 12

Exit codes: 0 = every requested step verified; 1 = a verification failed;
2 = a required input is missing (the preflight says which and how to get it).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (REPO_ROOT / "src", HERE):  # importable on a clean checkout without pip install -e
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# CPU-ONLY BY CONSTRUCTION: hide every GPU before torch can be imported (step 5
# is the only step that touches torch; steps 1-4 are numpy + PIL). "-1" names a
# device index that never exists; an EMPTY value is not honored on every
# platform (observed on Windows: torch.cuda.is_available() stayed True).
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

try:  # Windows consoles default to a legacy code page; ids/texts are UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
except (AttributeError, ValueError):
    pass

# The visual-10 headline fleet (docs/paper/build_canonical.py VIS10): the
# systems whose H3 composition is exact (embedding-scored) and confirmatory.
VISUAL10 = [
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
    "ModernVBERT/colmodernvbert",
    "MrLight/dse-qwen2-2b-mrl-v1",
    "OpenSearch-AI/Ops-Colqwen3-4B",
    "vidore/colpali-v1.3",
    "vidore/colqwen2-v1.0",
    "vidore/colqwen2.5-v0.2",
    "Qwen/Qwen3-VL-Embedding-2B",
    "jinaai/jina-embeddings-v4#multi",
    "jinaai/jina-embeddings-v4#single",
]
METRIC_KEYS = ("ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr")


class QuickstartError(RuntimeError):
    """A verification failed (exit 1) or an input is missing (exit 2)."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# --------------------------------------------------------------------------- config
@dataclass
class Config:
    subset: str = "shiftproject"
    model_id: str = "vidore/colqwen2-v1.0"
    condition: str = "defocus_blur:2"
    store: Path = REPO_ROOT / "results" / "merged_v2"
    corpora_dir: Path = REPO_ROOT / "data_cache" / "corpora"
    shards_dir: Path = REPO_ROOT / "data_cache" / "shards_v1"
    canonical: Path = REPO_ROOT / "docs" / "paper" / "canonical_numbers.json"
    n_pages: int = 6  # manifest rows regenerated in step 1
    sample_seed: int = 0
    h3_models: list[str] = field(default_factory=lambda: list(VISUAL10))
    skip_cli: bool = False

    @classmethod
    def from_args(cls, argv: list[str] | None = None) -> tuple["Config", list[int]]:
        parser = argparse.ArgumentParser(
            prog="quickstart.py",
            description=__doc__.splitlines()[0],
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument("--subset", default=cls.subset,
                            help="redistributable-tier subset key (default shiftproject)")
        parser.add_argument("--model", dest="model_id", default=cls.model_id,
                            help="results.jsonl model_id for steps 2-3 (default vidore/colqwen2-v1.0)")
        parser.add_argument("--condition", default=cls.condition,
                            help="'<corruption>:<severity>' (default defocus_blur:2)")
        parser.add_argument("--store", type=Path,
                            default=Path(os.environ.get("DEGRADIS_STORE", cls.store)))
        parser.add_argument("--corpora-dir", type=Path,
                            default=Path(os.environ.get("DEGRADIS_CORPORA", cls.corpora_dir)))
        parser.add_argument("--shards-dir", type=Path,
                            default=Path(os.environ.get("DEGRADIS_SHARDS", cls.shards_dir)))
        parser.add_argument("--canonical", type=Path, default=cls.canonical,
                            help="frozen canonical_numbers.json (optional; step 4 comparison)")
        parser.add_argument("--n-pages", type=int, default=cls.n_pages,
                            help="manifest rows regenerated + verified in step 1 (default 6)")
        parser.add_argument("--sample-seed", type=int, default=cls.sample_seed)
        parser.add_argument("--h3-models", nargs="+", default=None,
                            help="model_ids for the step-4 fleet (default: the visual-10)")
        parser.add_argument("--skip-cli", action="store_true",
                            help="step 1: do not spawn the scripts/verify.py subprocess")
        parser.add_argument("--steps", default="1,2,3,4,5",
                            help="comma-separated subset of 1..5 (default all)")
        args = parser.parse_args(argv)
        steps = sorted({int(s) for s in args.steps.split(",") if s.strip()})
        if any(s not in (1, 2, 3, 4, 5) for s in steps):
            parser.error("--steps must name steps in 1..5")
        cfg = cls(
            subset=args.subset, model_id=args.model_id, condition=args.condition,
            store=args.store, corpora_dir=args.corpora_dir, shards_dir=args.shards_dir,
            canonical=args.canonical, n_pages=args.n_pages, sample_seed=args.sample_seed,
            h3_models=args.h3_models or list(VISUAL10), skip_cli=args.skip_cli,
        )
        return cfg, steps


@dataclass
class StepResult:
    step: int
    title: str
    verified: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


def _banner(step: int, title: str) -> None:
    print(f"\n=== step {step}: {title} ===", flush=True)


def _ok(msg: str) -> None:
    print(f"  [verified] {msg}", flush=True)


def _note(msg: str) -> None:
    print(f"  [note]     {msg}", flush=True)


# --------------------------------------------------------------------------- shared helpers
def condition_of(cfg: Config):
    from docrobust.retrieval.matrices import Condition

    cond = Condition.parse(cfg.condition)
    if cond.is_clean:
        raise QuickstartError("pick a corrupted condition ('<corruption>:<severity>'), not clean", 2)
    return cond


def pages_dir_of(cfg: Config) -> Path:
    """Directory holding the clean ``<image_id>.png`` files (both corpus dialects)."""
    subset_dir = cfg.corpora_dir / cfg.subset
    return subset_dir / "pages" if (subset_dir / "pages").is_dir() else subset_dir


def load_corpus(cfg: Config):
    from docrobust.retrieval.corpus import load_dataset_dir

    return load_dataset_dir(cfg.corpora_dir, cfg.subset)


def resolve_sorted_order(dataset) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    """The sidecar-less column-order rule of scripts/merge_results.py (OrderResolver).

    docids = the corpus image ids sorted case-sensitively; qrels restricted to
    docids present; qids = sorted query ids that keep at least one gold page.
    """
    docids = sorted(p.image_id for p in dataset.pages)
    docset = set(docids)
    qrels = {
        qid: kept
        for qid, docs in dataset.qrels.items()
        if (kept := {d: r for d, r in docs.items() if d in docset})
    }
    qids = sorted(q for q in dataset.queries if q in qrels)
    return qids, docids, qrels


def metric_row(run, qrels, n_docs: int) -> dict[str, float]:
    """The runner's published-number metric set (runner._metric_row)."""
    from docrobust.eval import metrics as eval_metrics

    out: dict[str, float] = {}
    for k in (5, 10):
        _, out[f"ndcg@{k}"] = eval_metrics.ndcg_at_k(run, qrels, k)
    for k in (1, 5, 10):
        _, out[f"recall@{k}"] = eval_metrics.recall_at_k(run, qrels, k)
    _, out["mrr"] = eval_metrics.mrr_at_k(run, qrels, n_docs)
    return out


def load_store_rows(cfg: Config) -> list[dict[str, Any]]:
    path = cfg.store / "results.jsonl"
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def store_row(rows: list[dict[str, Any]], model_id: str, subset: str, condition: str) -> dict[str, Any]:
    hits = [r for r in rows if r["model_id"] == model_id and r["subset"] == subset and r["condition"] == condition]
    if len(hits) != 1:
        raise QuickstartError(
            f"expected exactly one results.jsonl row for ({model_id}, {subset}, {condition}); found {len(hits)}"
        )
    return hits[0]


def _matrix_base(cfg: Config, model_id: str, cond_slug: str) -> Path:
    from docrobust.retrieval.matrices import model_slug

    return cfg.store / "matrices" / model_slug(model_id) / cfg.subset / cond_slug


# --------------------------------------------------------------------------- preflight
def preflight(cfg: Config, steps: list[int] | None = None) -> None:
    """Check every input the requested steps need; explain how to obtain the rest."""
    from docrobust.data.registry import get_subset

    steps = steps or [1, 2, 3, 4, 5]
    print(f"Degradis quickstart (package docrobust) - repo root {REPO_ROOT}")
    print(f"  subset={cfg.subset}  model={cfg.model_id}  condition={cfg.condition}")
    try:
        spec = get_subset(cfg.subset)
    except KeyError as exc:
        raise QuickstartError(str(exc), 2) from exc
    if spec.tier != "redistributable":
        raise QuickstartError(
            f"subset {cfg.subset!r} is tier {spec.tier!r}; the quickstart deliberately uses a "
            "redistributable-tier subset (shiftproject | tatdqa) - loader-tier page images "
            "(tabfquad included since 2026-09-25) are never redistributed, so there is no "
            "released shard to load",
            2,
        )
    cond = condition_of(cfg)
    checks: list[tuple[str, Path, bool, str]] = []
    subset_dir = cfg.corpora_dir / cfg.subset
    pages_dir = pages_dir_of(cfg)
    has_pages = pages_dir.is_dir() and any(p.suffix.lower() == ".png" for p in pages_dir.iterdir())
    has_queries = (subset_dir / "queries.jsonl").is_file() or (subset_dir / "queries.json").is_file()
    has_qrels = (subset_dir / "qrels.jsonl").is_file() or (subset_dir / "qrels.json").is_file()
    corpus_hint = (
        f"export it from the pinned upstream revision: python scripts/export_corpus.py --subsets {cfg.subset}"
    )
    if {1, 2, 3, 4, 5} & set(steps):
        checks.append(("clean corpus pages", pages_dir, has_pages, corpus_hint))
        checks.append(("queries", subset_dir, has_queries, corpus_hint))
        checks.append(("qrels", subset_dir, has_qrels, corpus_hint))
    if 1 in steps:
        manifest = cfg.shards_dir / cfg.subset / "manifest.jsonl"
        checks.append(("released shard manifest", manifest, manifest.is_file(),
                       "download <subset>/manifest.jsonl from the Degradis dataset release into --shards-dir"))
    if {2, 3, 4} & set(steps):
        results = cfg.store / "results.jsonl"
        checks.append(("frozen results.jsonl", results, results.is_file(),
                       "the frozen store ships with the code release (results/merged_v2/results.jsonl)"))
        npz = _matrix_base(cfg, cfg.model_id, cond.slug).with_suffix(".npz")
        checks.append(("fp16 score matrix for the cell", npz, npz.is_file(),
                       "download the matrices_merged_v2 archives from the Degradis archive deposit and unpack them at the repository root"))
    if 4 in steps:
        clean = _matrix_base(cfg, cfg.h3_models[0], "clean").with_suffix(".npz")
        checks.append(("clean matrix for the H3 fleet", clean, clean.is_file(),
                       "same matrices archives as above (H3 needs every condition of the subset)"))
    missing = []
    for label, path, ok, hint in checks:
        print(f"  {'OK     ' if ok else 'MISSING'} {label:34s} {path}")
        if not ok:
            missing.append(f"{label}: {hint}")
    if missing:
        raise QuickstartError("missing inputs:\n  - " + "\n  - ".join(missing), 2)
    if not cfg.canonical.is_file():
        _note(f"canonical_numbers.json not found at {cfg.canonical}; step 4 skips the paper comparison")


# --------------------------------------------------------------------------- step 1
def step1_load_and_verify(cfg: Config) -> StepResult:
    """Load one released corrupted condition and verify it against its manifest."""
    from PIL import Image

    from docrobust.corruptions import base as corr_base
    from docrobust.data import loader
    from docrobust.retrieval.corpus import ShardSource, load_shard_page_array

    t0 = time.perf_counter()
    cond = condition_of(cfg)
    res = StepResult(1, f"load + verify {cfg.subset}/{cond.label} through the loader")
    _banner(res.step, res.title)

    manifest_path = cfg.shards_dir / cfg.subset / "manifest.jsonl"
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cond_rows = [r for r in rows if r["corruption"] == cond.corruption and int(r["severity"]) == cond.severity]
    if not cond_rows:
        raise QuickstartError(f"manifest {manifest_path} has no rows for {cond.label}")
    n = min(cfg.n_pages, len(cond_rows))
    picked = sorted(random.Random(cfg.sample_seed).sample(range(len(cond_rows)), n))
    sample = [cond_rows[i] for i in picked]
    _note(f"manifest: {len(rows):,} rows, {len(cond_rows):,} for {cond.label}; "
          f"verifying a deterministic sample of {n} (seed {cfg.sample_seed})")

    # (a) the SHIPPED JPEGs, when present locally: manifest-verified decode.
    shipped = [cfg.shards_dir.joinpath(*r["path"].split("/")) for r in sample]
    if all(p.is_file() for p in shipped):
        source = ShardSource(cfg.shards_dir, cfg.subset)
        pages = source.condition_pages(cond.corruption, cond.severity, [r["image_id"] for r in sample])
        shapes = []
        for page in pages:
            arr = load_shard_page_array(page)  # raises on a file_sha256 mismatch
            shapes.append(tuple(arr.shape))
        _ok(f"{len(pages)} shipped JPEGs decoded via ShardSource with file_sha256 == manifest "
            f"(e.g. {pages[0].image_id} -> {shapes[0]} RGB uint8)")
        res.verified.append(f"{len(pages)} shipped JPEG files match their manifest file_sha256")
        res.details["shipped_files_verified"] = len(pages)
    else:
        _note("shipped JPEGs not present locally (only the manifest) - skipping the file-sha256 check; "
              "the regeneration check below needs no shipped images at all")
        res.details["shipped_files_verified"] = 0

    # (b) REGENERATE from the clean pages through the real loader and compare
    #     pixel checksum + derived seed with the manifest (loader.verify_entries).
    pages_dir = pages_dir_of(cfg)

    def provider(dataset: str, image_id: str) -> Image.Image:
        path = pages_dir / f"{image_id}.png"
        if not path.is_file():
            raise FileNotFoundError(f"clean page missing: {path}")
        with Image.open(path) as im:
            return im.convert("RGB")

    entries = [loader.ManifestEntry.from_dict(r) for r in sample]
    first = entries[0]
    seed = corr_base.derive_seed(first.dataset, first.image_id, first.corruption, first.severity)
    if seed != first.seed:
        raise QuickstartError(f"derive_seed disagrees with the manifest for {first.image_id}")
    _ok(f"seed scheme: sha256('{first.dataset}|<image_id>|{first.corruption}|{first.severity}')[:8] "
        f"reproduces the manifest seed {first.seed}")
    corrupted, regen = loader.corrupt_page(first.dataset, first.image_id, provider(first.dataset, first.image_id),
                                           first.corruption, first.severity)
    _ok(f"corrupt_page -> {corrupted.shape} uint8; pixel checksum {regen.checksum[:16]}... == manifest "
        f"{first.checksum[:16]}... ({regen.checksum == first.checksum})")
    mismatches = loader.verify_entries(entries, provider)
    if mismatches:
        for m in mismatches:
            print(f"  MISMATCH {m.entry.image_id}: manifest {m.entry.checksum[:16]} != regenerated {m.recomputed_checksum[:16]}")
        raise QuickstartError(f"{len(mismatches)} of {len(entries)} manifest rows did NOT regenerate bit-identically")
    _ok(f"loader.verify_entries: {len(entries)}/{len(entries)} rows regenerated bit-identically "
        "(decoded-pixel SHA-256 + seed) from the clean pages")
    res.verified.append(f"{len(entries)} manifest rows regenerated bit-identically via the loader")
    _note("the shipped JPEG (q85) pixels differ from the pre-encode checksum by design: the manifest "
          "covers both the bytes on disk (file_sha256) and the regenerable pixels (checksum)")

    # (c) the same check through the `verify` CLI (what a release consumer runs).
    if cfg.skip_cli:
        _note("--skip-cli: not spawning scripts/verify.py")
    else:
        tmpdir = Path(tempfile.mkdtemp(prefix="degradis-quickstart-"))
        try:
            tmp_manifest = tmpdir / "manifest_sample.jsonl"
            tmp_manifest.write_text("".join(json.dumps(r) + "\n" for r in sample), encoding="utf-8")
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "verify.py"),
                   "--manifest", str(tmp_manifest), "--images-dir", str(pages_dir)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            tail = (proc.stdout.strip().splitlines() or ["<no output>"])[-1]
            if proc.returncode != 0:
                print(proc.stdout, proc.stderr, sep="\n")
                raise QuickstartError(f"scripts/verify.py exited {proc.returncode}")
            _ok(f"scripts/verify.py exit 0: {tail}")
            res.verified.append("scripts/verify.py CLI PASS on the same rows")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    res.details.update({"n_rows": len(entries), "condition": cond.label, "example_image_id": first.image_id})
    res.seconds = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- step 2
def step2_ndcg_from_matrix(cfg: Config) -> StepResult:
    """nDCG@5 for one cell from its persisted fp16 matrix under the sorted-docid rule."""
    from docrobust.eval import metrics as eval_metrics
    from docrobust.retrieval import matrices as mat

    t0 = time.perf_counter()
    cond = condition_of(cfg)
    res = StepResult(2, f"nDCG@5 from the fp16 matrix: {cfg.model_id} x {cfg.subset} x {cond.label}")
    _banner(res.step, res.title)

    base = _matrix_base(cfg, cfg.model_id, cond.slug)
    npz_path, json_path = base.with_suffix(".npz"), base.with_suffix(".json")
    with np.load(npz_path) as z:
        scores = z["scores"]
    if scores.dtype != np.float16:
        raise QuickstartError(f"{npz_path}: expected float16 scores, got {scores.dtype}")
    _note(f"{npz_path.relative_to(cfg.store)}: {scores.dtype} {scores.shape}")

    dataset = load_corpus(cfg)
    qids, docids, qrels = resolve_sorted_order(dataset)
    _ok(f"sorted-docid rule (merge_results.OrderResolver): {len(qids)} sorted qids with gold pages x "
        f"{len(docids)} case-sensitively sorted docids")
    if scores.shape != (len(qids), len(docids)):
        raise QuickstartError(f"scores shape {scores.shape} != resolved ({len(qids)}, {len(docids)})")

    provenance = "resolved_sorted_docids (no sidecar)"
    if json_path.is_file():
        matrix = mat.load_score_matrix(cfg.store / "matrices", cfg.model_id, cfg.subset, cond)
        if matrix.qids != qids or matrix.docids != docids:
            raise QuickstartError("the sidecar's recorded orderings differ from the sorted-docid rule")
        provenance = str(matrix.metadata.get("column_order_provenance", "sidecar"))
        synthesized = matrix.metadata.get("sidecar_synthesized_by")
        origin_txt = (f"sidecar synthesized by {synthesized} from the resolved orderings" if synthesized
                      else "sidecar recorded by the producing run")
        _ok(f"sidecar orderings == sorted rule (column_order_provenance={provenance}; {origin_txt})")
        res.verified.append("sidecar qid/docid orderings equal the sorted-docid rule")
    else:
        matrix = mat.ScoreMatrix(scores=scores, qids=qids, docids=docids, metadata={})
        _note("no sidecar next to the npz: orderings resolved by the rule")

    run = mat.run_from_matrix(matrix)  # fp16 -> float64 exactly as the runner scores
    per_query, ndcg5 = eval_metrics.ndcg_at_k(run, qrels, 5)
    metrics = metric_row(run, qrels, n_docs=len(docids))
    _ok(f"nDCG@5 = {ndcg5!r} over {len(per_query)} queries (trec_eval semantics: score desc, ties by docid desc, "
        "linear gain, 1/log2(rank+1))")
    diffs = eval_metrics.cross_check(run, qrels)
    worst = max(diffs.values())
    _ok(f"pytrec_eval cross-check: max |numpy - pytrec_eval| = {worst:.1e} over {sorted(diffs)}")
    res.verified += [f"nDCG@5 = {ndcg5:.6f} computed from the fp16 matrix",
                     f"pytrec_eval parity within {worst:.1e}"]
    res.details.update({"metrics": metrics, "n_queries": len(qids), "n_docs": len(docids),
                        "provenance": provenance, "qids": qids, "docids": docids, "qrels": qrels})
    res.seconds = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- step 3
def step3_reproduce_store_row(cfg: Config, recomputed: StepResult | None = None) -> StepResult:
    """The recomputed metrics must equal the frozen results.jsonl row bit for bit."""
    from docrobust.eval.robustness import relative_robustness

    t0 = time.perf_counter()
    cond = condition_of(cfg)
    res = StepResult(3, f"bit-exact reproduction of the stored results.jsonl row for {cond.label}")
    _banner(res.step, res.title)
    if recomputed is None:
        recomputed = step2_ndcg_from_matrix(cfg)
    metrics = recomputed.details["metrics"]

    rows = load_store_rows(cfg)
    row = store_row(rows, cfg.model_id, cfg.subset, cond.label)
    origin = (row.get("origin") or {}).get("kind", "recorded_by_run")
    _note(f"store: {len(rows):,} rows; this row's provenance class: {origin} "
          f"(column_order={(row.get('origin') or {}).get('column_order', 'sidecar')})")
    exact = True
    for key in METRIC_KEYS:
        stored, got = row["metrics"][key], metrics[key]
        same = stored == got
        exact &= same
        print(f"  {key:9s} stored={stored!r:22s} recomputed={got!r:22s} {'BIT-EXACT' if same else f'DIFF {abs(stored - got):.3e}'}")
    if not exact:
        raise QuickstartError("recomputed metrics are not bit-exact against results.jsonl")
    _ok("all six stored metrics reproduced bit-exactly from the fp16 matrix")
    res.verified.append("six stored metrics reproduced bit-exactly")

    clean_row = store_row(rows, cfg.model_id, cfg.subset, "clean")
    r_val = relative_robustness(metrics["ndcg@5"], clean_row["metrics"]["ndcg@5"])
    stored_r = row.get("relative_robustness_ndcg5")
    if stored_r is None or stored_r != r_val:
        raise QuickstartError(f"relative robustness mismatch: stored {stored_r!r} vs {r_val!r}")
    _ok(f"relative robustness R = nDCG@5(corrupted)/nDCG@5(clean) = {r_val!r} == stored")
    res.verified.append(f"R = {r_val:.6f} reproduced bit-exactly")
    res.details.update({"row_ts": row.get("ts"), "origin": origin, "R": r_val, "clean_ndcg5": clean_row["metrics"]["ndcg@5"]})
    res.seconds = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- step 4
def _canonical_matrix(base: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """fp16 matrix -> float64 reindexed to (sorted qids) x (sorted docids) (build_registered)."""
    with np.load(base.with_suffix(".npz")) as z:
        scores = z["scores"].astype(np.float64)
    sidecar = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    qids, docids = sidecar["qids"], sidecar["docids"]
    if scores.shape != (len(qids), len(docids)):
        raise QuickstartError(f"matrix shape mismatch at {base}")
    qo = sorted(range(len(qids)), key=lambda i: qids[i])
    do = sorted(range(len(docids)), key=lambda j: docids[j])
    return scores[np.ix_(qo, do)], [qids[i] for i in qo], [docids[j] for j in do]


def _gold_index(qrels, qids: list[str], docids: list[str]) -> np.ndarray:
    """Gold column per query; the fast path requires single-gold rel=1 (loud otherwise)."""
    dpos = {d: j for j, d in enumerate(docids)}
    idx = np.empty(len(qids), dtype=np.int64)
    for i, q in enumerate(qids):
        g = qrels.get(q)
        if g is None or len(g) != 1 or next(iter(g.values())) != 1:
            raise QuickstartError(f"query {q} violates the single-gold rel=1 structure; use the generic nDCG path")
        idx[i] = dpos[next(iter(g))]
    return idx


def _rank_nd5(comp: np.ndarray, gold_scores: np.ndarray, g: np.ndarray, *, own_excluded: bool) -> np.ndarray:
    """Per-query nDCG@5 of a gold page scoring ``gold_scores`` against competitor scores ``comp``.

    Exact trec_eval semantics for single-gold rel=1: rank = 1 + #{j != g: s_j > s_g or
    (s_j == s_g and docid_j > docid_g)}; columns are docid-ascending so docid_j > docid_g
    <=> j > g. With ``own_excluded`` the gold column of ``comp`` holds a competitor value
    from the OTHER condition that must not count (build_registered.ensure_h3_cache).
    """
    n_q, n_d = comp.shape
    ar = np.arange(n_q)
    cols = np.arange(n_d)
    gt = (comp > gold_scores[:, None]).sum(axis=1)
    if own_excluded:
        gt = gt - (comp[ar, g] > gold_scores)
    eq_hi = ((comp == gold_scores[:, None]) & (cols[None, :] > g[:, None])).sum(axis=1)
    rank = (1 + gt + eq_hi).astype(np.float64)
    return np.where(rank <= 5.0, 1.0 / np.log2(rank + 1.0), 0.0)


def step4_h3_recomposition(cfg: Config) -> StepResult:
    """H3 targeted-vs-background from the frozen matrices of one subset (GPU-free)."""
    t0 = time.perf_counter()
    res = StepResult(4, f"H3 targeted-vs-background re-composition for {cfg.subset} from matrices")
    _banner(res.step, res.title)

    dataset = load_corpus(cfg)
    _, _, qrels = resolve_sorted_order(dataset)
    rows = load_store_rows(cfg)
    stored = {(r["model_id"], r["condition"]): r["metrics"]["ndcg@5"] for r in rows if r["subset"] == cfg.subset}

    models = []
    for m in cfg.h3_models:
        if _matrix_base(cfg, m, "clean").with_suffix(".npz").is_file():
            models.append(m)
        else:
            _note(f"{m}: no clean matrix for {cfg.subset} in the store - excluded from the fleet")
    if not models:
        raise QuickstartError(f"no H3 models available for {cfg.subset}")

    per_model: dict[str, dict[str, float]] = {}
    fleet_dq: list[np.ndarray] = []  # per (model, condition): per-query targeted - background
    backbone_checked = 0
    backbone_worst = 0.0
    n_cond_total = 0
    for m in models:
        Sc, qids, docids = _canonical_matrix(_matrix_base(cfg, m, "clean"))
        g = _gold_index(qrels, qids, docids)
        n_q = len(qids)
        ar = np.arange(n_q)
        clean_nd = _rank_nd5(Sc, Sc[ar, g], g, own_excluded=False)
        clean_mean = float(np.mean(clean_nd))
        if (m, "clean") in stored:
            backbone_worst = max(backbone_worst, abs(clean_mean - stored[(m, "clean")]))
            backbone_checked += 1
        conds = sorted(
            p.stem for p in _matrix_base(cfg, m, "clean").parent.glob("*.npz")
            if p.stem != "clean" and not p.stem.startswith("dim_scan")
        )
        t_rows, b_rows, f_rows = [], [], []
        for slug in conds:
            Sx, qids2, docids2 = _canonical_matrix(_matrix_base(cfg, m, slug))
            if qids2 != qids or docids2 != docids:
                raise QuickstartError(f"id mismatch {m}/{cfg.subset}/{slug}")
            name, sev = slug.rsplit("_s", 1)
            label = f"{name}:{int(sev)}"
            full = _rank_nd5(Sx, Sx[ar, g], g, own_excluded=False)  # the main grid (all pages corrupted)
            if (m, label) in stored:
                backbone_worst = max(backbone_worst, abs(float(np.mean(full)) - stored[(m, label)]))
                backbone_checked += 1
            # targeted: gold pages take corrupted scores, distractors stay clean
            t_rows.append(_rank_nd5(Sc, Sx[ar, g], g, own_excluded=True))
            # background: distractors corrupted, gold stays clean
            b_rows.append(_rank_nd5(Sx, Sc[ar, g], g, own_excluded=True))
            f_rows.append(full)
        T, B, F = np.vstack(t_rows), np.vstack(b_rows), np.vstack(f_rows)
        n_cond_total += len(conds)
        fleet_dq.append(np.mean(T - B, axis=0))
        per_model[m] = {
            "n_conditions": len(conds),
            "clean_ndcg5": clean_mean,
            "targeted_dndcg5_pts": 100.0 * (float(np.mean(T)) - clean_mean),
            "background_dndcg5_pts": 100.0 * (float(np.mean(B)) - clean_mean),
            "full_corpus_dndcg5_pts": 100.0 * (float(np.mean(F)) - clean_mean),
            "targeted_minus_background_pts": 100.0 * float(np.mean(T - B)),
        }
    if backbone_worst > 1e-12:
        raise QuickstartError(f"per-query backbone does not reproduce the store: max diff {backbone_worst!r}")
    _ok(f"per-query nDCG@5 backbone: mean over queries reproduces {backbone_checked} stored cells "
        f"(max |diff| = {backbone_worst:.1e})")
    res.verified.append(f"{backbone_checked} stored cells reproduced by the per-query backbone")

    print(f"  {'model':40s} {'conds':>5s} {'clean':>7s} {'targeted':>9s} {'backgrnd':>9s} {'full':>8s} {'T - B':>8s}")
    for m, d in per_model.items():
        print(f"  {m:40s} {d['n_conditions']:5d} {d['clean_ndcg5']:7.4f} {d['targeted_dndcg5_pts']:+9.3f} "
              f"{d['background_dndcg5_pts']:+9.3f} {d['full_corpus_dndcg5_pts']:+8.3f} "
              f"{d['targeted_minus_background_pts']:+8.3f}")
    _note("columns are delta nDCG@5 in points vs clean; negative T - B = corrupting the gold page hurts "
          "more than corrupting its distractors (H3)")

    dq = np.mean(np.vstack(fleet_dq), axis=0)  # unit = query, averaged over models x conditions
    effect = 100.0 * float(np.mean(dq))
    _ok(f"fleet effect for {cfg.subset} ({len(models)} systems x {n_cond_total // len(models)} conditions): "
        f"targeted - background = {effect:+.6f} pts")
    res.verified.append(f"H3 effect {effect:+.4f} pts composed from {len(models)} x {n_cond_total // len(models)} matrices")
    res.details.update({"models": models, "per_model": per_model, "effect_pts": effect})

    if cfg.canonical.is_file() and set(models) == set(VISUAL10):
        canon = json.loads(cfg.canonical.read_text(encoding="utf-8"))
        try:
            paper = canon["registered"]["h3"]["confirmatory"]["per_subset_effect_pts"][cfg.subset]
        except KeyError:
            paper = None
        if paper is not None:
            if abs(paper - effect) > 1e-6:
                raise QuickstartError(f"H3 per-subset effect {effect!r} != frozen canonical {paper!r}")
            _ok(f"matches the frozen canonical_numbers.json registered.h3 per-subset effect ({paper:+.6f}, 6 dp)")
            res.verified.append("paper's per-subset H3 effect reproduced")
            res.details["canonical_effect_pts"] = paper
    elif cfg.canonical.is_file():
        _note("fleet differs from the visual-10; the canonical per-subset effect is not comparable")
    res.seconds = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- step 5
def step5_add_a_retriever(cfg: Config) -> StepResult:
    """Register a retriever from a template module and run the real runner on a mini corpus."""
    from docrobust.retrieval import models as model_registry

    t0 = time.perf_counter()
    res = StepResult(5, "add a retriever to the harness registry (examples/quickstart_retriever.py)")
    _banner(res.step, res.title)

    module = "quickstart_retriever"
    probe = model_registry.probe_modules([module])
    _ok(f"models.probe_modules([{module!r}]) -> {probe[module]}")
    specs = model_registry.load_specs([module])
    key, spec = next(iter(specs.items()))
    _ok(f"models.load_specs: row {key!r} -> model_id={spec['model_id']} embedding_type={spec['embedding_type']} "
        f"env={spec['env']} grid={spec['grid']} (validated against the registry contract)")
    res.verified += [f"template module registered as row {key!r}"]
    retriever = model_registry.build_retriever(spec, device="cpu")
    scoring = model_registry.expected_scoring(spec)
    if retriever.scoring != scoring:
        raise QuickstartError(f"spec implies {scoring} scoring but the wrapper says {retriever.scoring}")
    _ok(f"models.build_retriever -> {type(retriever).__name__}(model_id={retriever.model_id!r}, scoring={retriever.scoring!r})")
    _note("permanent registration: copy the module to src/docrobust/retrieval/ and append its dotted name to "
          "models.WRAPPER_MODULES; one-off: scripts/run_matrix.py --wrapper-modules ... " + module)

    try:
        import torch

        if torch.cuda.is_available():  # belt and braces: the harness picks CUDA whenever it is visible
            torch.cuda.is_available = lambda: False  # type: ignore[assignment]
            _note("a CUDA device was still visible; forcing torch.cuda.is_available() -> False for this process")
        _ok(f"torch {torch.__version__} with CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r} -> "
            f"torch.cuda.is_available() = {torch.cuda.is_available()} (the runner scores on CPU)")
    except ImportError:
        _note("torch is not installed: the registry accepted the spec without it (by contract); install the "
              "retrieval extra (pip install -e '.[retrieval]') to run the scoring demo below")
        res.details["runner_demo"] = "skipped (no torch)"
        res.seconds = time.perf_counter() - t0
        return res

    from docrobust.retrieval import matrices as mat
    from docrobust.retrieval.base import Retriever
    from docrobust.retrieval.corpus import RetrievalDataset, ShardSource
    from docrobust.retrieval.runner import evaluate

    if not isinstance(retriever, Retriever):
        raise QuickstartError("wrapper does not satisfy docrobust.retrieval.base.Retriever")
    _ok("isinstance(retriever, docrobust.retrieval.base.Retriever) (runtime-checked protocol)")

    # A 12-page mini corpus: the gold pages of the first four queries + eight distractors.
    dataset = load_corpus(cfg)
    qids = sorted(q for q in dataset.queries if q in dataset.qrels)[:4]
    gold = {d for q in qids for d in dataset.qrels[q]}
    by_id = {p.image_id: p for p in dataset.pages}
    distractors = [p for p in dataset.pages if p.image_id not in gold][:8]
    pages = sorted([by_id[d] for d in sorted(gold)] + distractors, key=lambda p: p.image_id)
    mini = RetrievalDataset(
        subset_key=cfg.subset,
        pages=pages,
        queries={q: dataset.queries[q] for q in qids},
        qrels={q: dict(dataset.qrels[q]) for q in qids},
        upstream_revision=dataset.upstream_revision,
    )
    cond = condition_of(cfg)
    shard_source = None
    manifest = cfg.shards_dir / cfg.subset / "manifest.jsonl"
    if manifest.is_file():
        try:
            candidate = ShardSource(cfg.shards_dir, cfg.subset)
            candidate.condition_pages(cond.corruption, cond.severity, [p.image_id for p in pages])
            shard_source = candidate
        except (FileNotFoundError, ValueError):
            shard_source = None
    source = "shard (released JPEGs, manifest-verified)" if shard_source else "on_the_fly (loader.corrupt_page)"
    _note(f"mini corpus: {len(pages)} pages, {len(qids)} queries; corrupted pages come from {source}")

    tmpdir = Path(tempfile.mkdtemp(prefix="degradis-quickstart-"))
    try:
        report = evaluate(
            mini, retriever, [mat.CLEAN, cond],
            matrices_dir=tmpdir / "matrices", results_path=tmpdir / "results.jsonl",
            batch_size=4, shard_source=shard_source,
        )
        for cr in report.results:
            m = cr.row["metrics"]
            r_txt = "" if cr.row["relative_robustness_ndcg5"] is None else f"  R={cr.row['relative_robustness_ndcg5']:.4f}"
            print(f"  {cr.condition.label:18s} source={cr.row['source']:12s} nDCG@5={m['ndcg@5']:.4f} "
                  f"recall@1={m['recall@1']:.2f} mrr={m['mrr']:.4f}{r_txt}")
        npz_path, json_path = mat.matrix_paths(tmpdir / "matrices", retriever.model_id, cfg.subset, cond)
        persisted = mat.load_score_matrix(tmpdir / "matrices", retriever.model_id, cfg.subset, cond)
        if persisted.scores.dtype != np.float16 or persisted.scores.shape != (len(qids), len(pages)):
            raise QuickstartError("persisted matrix has an unexpected dtype/shape")
        _ok(f"runner persisted {npz_path.relative_to(tmpdir)} as {persisted.scores.dtype} "
            f"{persisted.scores.shape} + sidecar (qids, docids, metadata incl. source={persisted.metadata.get('source')!r}, "
            f"scoring={persisted.metadata.get('scoring')!r}) and appended {len(report.results)} rows to results.jsonl")
        recomputed = metric_row(mat.run_from_matrix(persisted), mini.qrels, n_docs=len(pages))
        stored = next(cr.row["metrics"] for cr in report.results if cr.condition == cond)
        if any(recomputed[k] != stored[k] for k in METRIC_KEYS):
            raise QuickstartError("runner row metrics are not bit-exact against its own persisted matrix")
        _ok("the new row's metrics re-derive bit-exactly from its persisted fp16 matrix (published-number contract)")
        res.verified += ["runner evaluated the template retriever on CPU (clean + one corrupted condition)",
                         "persisted fp16 matrix + sidecar re-derive the row bit-exactly"]
        res.details["runner_demo"] = {cr.condition.label: cr.row["metrics"]["ndcg@5"] for cr in report.results}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    _note("the toy's scores are meaningless by design - it demonstrates the protocol, the registry and the "
          "persistence contract, not retrieval quality")
    res.seconds = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- driver
STEP_FUNCS = {
    1: step1_load_and_verify,
    2: step2_ndcg_from_matrix,
    3: step3_reproduce_store_row,
    4: step4_h3_recomposition,
    5: step5_add_a_retriever,
}


def print_summary(results: list[StepResult], total_seconds: float) -> None:
    print(f"\n=== Degradis quickstart: {len(results)} step(s) verified in {total_seconds:.1f} s on CPU ===")
    for r in results:
        print(f"  step {r.step} ({r.seconds:.1f} s): {r.title}")
        for v in r.verified:
            print(f"      - {v}")


def main(argv: list[str] | None = None) -> int:
    cfg, steps = Config.from_args(argv)
    t0 = time.perf_counter()
    try:
        preflight(cfg, steps)
        results: list[StepResult] = []
        step2: StepResult | None = None
        for step in steps:
            if step == 2:
                step2 = step2_ndcg_from_matrix(cfg)
                results.append(step2)
            elif step == 3:
                results.append(step3_reproduce_store_row(cfg, step2))
            else:
                results.append(STEP_FUNCS[step](cfg))
    except QuickstartError as exc:
        sys.stdout.flush()  # keep the FAIL line after the step output in captured logs
        print(f"\nFAIL: {exc}", file=sys.stderr, flush=True)
        return exc.exit_code
    print_summary(results, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
