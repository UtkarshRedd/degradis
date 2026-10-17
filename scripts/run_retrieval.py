"""W5 retrieval-evaluation CLI: embed a corpus per condition, persist score
matrices, and append metric rows to results/results.jsonl.

Examples:
  # Benchmark-canonical run: corrupted pages come from the pre-built released
  # q85 JPEG shards (manifest-verified; no on-the-fly corruption tax):
  python scripts/run_retrieval.py --model vidore/colSmol-256M --subset shiftproject \
      --shards-dir data_cache/shards_v1 \
      --conditions clean jpeg_compression:2 jpeg_compression:4 defocus_blur:2 defocus_blur:4

  # Fallback (no --shards-dir): corrupt on the fly; rows are stamped
  # source=on_the_fly and are NOT the benchmark-canonical numbers.
  python scripts/run_retrieval.py --model vidore/colSmol-256M --subset shiftproject \
      --conditions clean jpeg_compression:2 jpeg_compression:4 defocus_blur:2 defocus_blur:4

  # Tiny smoke (30 pages, one condition per process):
  python scripts/run_retrieval.py --subset shiftproject --max-pages 30 --max-conditions 1

  # Export the corpus from HF (pinned registry revision) if not yet exported:
  python scripts/run_retrieval.py --subset shiftproject --export-if-missing ...

SEGMENT SAFETY (see docrobust/retrieval/runner.py docstring): embedding models
may leak native memory per call the way docTR did in the W2-3 calibration run
(~185 MB/call, gc-immune, killed the process at 113 GB commit). If a long run's
commit charge climbs monotonically, drive this CLI in a restart loop with
--max-conditions 1: persisted matrices are checkpoints, so each restart skips
finished conditions and the OS reclaims any leaked memory between segments.

Exit codes: 0 = all requested conditions done; 3 = --max-conditions budget
exhausted with conditions remaining (drive the restart loop off this).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from docrobust.retrieval.corpus import ShardSource, export_subset, load_dataset_dir  # noqa: E402
from docrobust.retrieval.matrices import Condition  # noqa: E402
from docrobust.retrieval.runner import evaluate  # noqa: E402

DEFAULT_CONDITIONS = (
    "clean",
    "jpeg_compression:2",
    "jpeg_compression:4",
    "defocus_blur:2",
    "defocus_blur:4",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="vidore/colSmol-256M", help="HF model id (colpali-engine family)")
    parser.add_argument("--model-revision", default=None, help="optional model checkpoint revision pin")
    parser.add_argument("--subset", default="shiftproject", help="registry subset key")
    parser.add_argument(
        "--conditions", nargs="+", default=list(DEFAULT_CONDITIONS),
        help="'clean' and/or '<corruption>:<severity>' entries",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="page embedding batch size")
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--max-pages", type=int, default=None, help="truncate corpus (smoke runs)")
    parser.add_argument(
        "--max-conditions", type=int, default=None,
        help="embed at most N conditions this process (segment-safety budget)",
    )
    parser.add_argument("--corpus-root", type=Path, default=REPO_ROOT / "data_cache" / "corpora")
    parser.add_argument(
        "--shards-dir", type=Path, default=None,
        help="pre-built corrupted-JPEG shard root (data_cache/shards_v1 layout). When given, "
        "corrupted conditions decode the RELEASED q85 JPEGs (benchmark-canonical, "
        "manifest-verified) instead of corrupting on the fly; clean still reads --corpus-root",
    )
    parser.add_argument("--matrices-dir", type=Path, default=REPO_ROOT / "results" / "matrices")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "results.jsonl")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument(
        "--dtype", default=None, choices=[None, "bfloat16", "float16", "float32"],
        help="model compute dtype (default: bf16 on CUDA if supported)",
    )
    parser.add_argument(
        "--export-if-missing", action="store_true",
        help="download+export the subset at its pinned revision when the corpus dir is missing",
    )
    parser.add_argument("--overwrite", action="store_true", help="recompute existing matrices")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    conditions = [Condition.parse(c) for c in args.conditions]

    # Validate corruption names against the registry before loading anything heavy.
    import docrobust.corruptions  # noqa: F401 — registers the taxonomy
    from docrobust.corruptions import base as corr_base

    for c in conditions:
        if not c.is_clean:
            corr_base.get(c.corruption)  # raises with the known-names list

    try:
        dataset = load_dataset_dir(args.corpus_root, args.subset)
    except FileNotFoundError:
        if not args.export_if_missing:
            raise
        print(f"corpus for {args.subset!r} not found — exporting from HF (pinned revision) ...", flush=True)
        dataset = export_subset(args.subset, args.corpus_root)
    print(
        f"corpus: {args.subset} — {len(dataset.pages)} pages, {len(dataset.queries)} queries "
        f"(upstream revision {dataset.upstream_revision})",
        flush=True,
    )

    shard_source = None
    if args.shards_dir is not None:
        shard_source = ShardSource(args.shards_dir, args.subset)
        print(
            f"shards: corrupted conditions read released JPEGs from {args.shards_dir} "
            "(source=shard, benchmark-canonical)",
            flush=True,
        )
    elif any(not c.is_clean for c in conditions):
        print(
            "shards: no --shards-dir — corrupting on the fly (source=on_the_fly fallback; "
            "NOT the benchmark-canonical pixels, and +63-180% slower)",
            flush=True,
        )

    import torch  # noqa: E402

    from docrobust.retrieval.colpali_family import ColPaliFamilyRetriever

    dtype = getattr(torch, args.dtype) if args.dtype else None
    retriever = ColPaliFamilyRetriever(
        args.model, device=args.device, dtype=dtype, revision=args.model_revision
    )

    report = evaluate(
        dataset,
        retriever,
        conditions,
        matrices_dir=args.matrices_dir,
        results_path=args.results,
        batch_size=args.batch_size,
        query_batch_size=args.query_batch_size,
        max_pages=args.max_pages,
        max_conditions=args.max_conditions,
        overwrite=args.overwrite,
        progress=True,
        shard_source=shard_source,
    )

    print("\ncondition                     nDCG@5   nDCG@10  R@1     R@5     MRR     R(nDCG@5)  pages/s  source")
    for result in report.results:
        m = result.row["metrics"]
        rr = result.row["relative_robustness_ndcg5"]
        speed = result.row["pages_per_second"]
        print(
            f"{result.condition.label:<28}  {m['ndcg@5']:.4f}   {m['ndcg@10']:.4f}   "
            f"{m['recall@1']:.4f}  {m['recall@5']:.4f}  {m['mrr']:.4f}  "
            f"{rr if rr is None else format(rr, '.4f')!s:<9}  "
            f"{speed if speed is not None else 'cached'!s:<7}  {result.row['source']}"
        )
    if report.n_queries_dropped:
        print(f"note: {report.n_queries_dropped} queries dropped (gold pages outside the restricted corpus)")
    if report.skipped_conditions:
        print(f"budget exhausted; remaining conditions: {report.skipped_conditions}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
