# Degradis examples

| file | purpose |
|---|---|
| `quickstart.py` | five verified steps over the release artifacts, CPU only, well under five minutes (30-38 s measured) |
| `quickstart.ipynb` | the same steps as a notebook (imports `quickstart.py`; no outputs stored) |
| `quickstart_retriever.py` | copy-me template for adding a retriever to the harness registry (used by step 5) |
| `quickstart_corruption.py` | copy-me template for adding a corruption type: contract, determinism and SSIM-ladder checks on a synthetic page, CPU only, no OCR engine |

```
python examples/quickstart.py                # all five steps
python examples/quickstart.py --steps 2,3    # matrix -> nDCG@5 -> bit-exact store row
python examples/quickstart.py --help         # inputs, env overrides, exit codes
```

What the steps verify (each prints `[verified] ...` lines and the run ends with a summary):

1. one redistributable-tier corrupted condition (`shiftproject / defocus_blur:2` by default) loaded through
   the real loader: shipped-JPEG `file_sha256` (when the images are present), regenerated pixel checksum +
   seed via `docrobust.data.loader.verify_entries`, and the `scripts/verify.py` CLI;
2. nDCG@5 of one `(model, subset, condition)` cell from its persisted fp16 score matrix, orderings resolved by
   the sorted-docid rule of `scripts/merge_results.py`, cross-checked against `pytrec_eval`;
3. bit-exact reproduction of that cell's six stored metrics and its relative robustness `R` from
   `results.jsonl`;
4. GPU-free H3 targeted-vs-background re-composition for one subset from the matrices alone (mirrors
   `docs/paper/build_registered.py`); reproduces every stored cell of the subset and, when
   `docs/paper/canonical_numbers.json` is present, the paper's frozen per-subset effect;
5. a retriever added from `quickstart_retriever.py` through the registry (`models.load_specs` /
   `build_retriever`) and evaluated by the real runner on a 12-page mini corpus, persisting a matrix and a
   results row exactly like a production run (skips the scoring demo when `torch` is not installed).

Inputs are local only (the script downloads nothing and uploads nothing): the frozen store
(`results/merged_v2/results.jsonl`, in git, plus `matrices/`, 1.9 GB, not in git — unpack the `matrices_merged_v2__part*.tar` files
from the DOI-archived deposit [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003) at the repository root), the exported clean corpus of the subset
(`data_cache/corpora/<subset>/`: page PNGs + `queries.jsonl` + `qrels.jsonl` + `corpus_manifest.csv`; build it from
the pinned upstream revision with `python scripts/export_corpus.py --subsets <subset>`), and the released shard
manifest (`data_cache/shards_v1/<subset>/manifest.jsonl`, from
`hf download utkarsh-lal/degradis --repo-type dataset --local-dir data_cache/shards_v1`; the shipped JPEGs are optional). Override the locations with
`--store / --corpora-dir / --shards-dir` or `DEGRADIS_STORE / DEGRADIS_CORPORA / DEGRADIS_SHARDS`. The
preflight names every missing input and how to obtain it (exit 2). Loader-tier subsets are refused on
purpose: their page images are never redistributed.
