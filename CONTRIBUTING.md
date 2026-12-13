# Contributing to Degradis

Contributions are welcome in three forms:

- **adding a model to the leaderboard** (this guide);
- **reporting a problem**: open an issue (there is a form for leaderboard questions);
- **adding a corruption type or a subset**: see "Adding a corruption type" and "Adding a subset or another
  script" in the [README](README.md).

## Adding a model to the leaderboard

The leaderboard, <https://utkarsh-lal.github.io/degradis/>, is built from the folders in
`leaderboard/submissions/`. You add one folder through a pull request. You run the benchmark on your own
hardware; what you submit is your model's result rows (a few hundred lines of JSON) and a short description.

### What you need

- The harness, installed from the lockfile (README, Quickstart step 1).
- Your retriever wrapped in the harness's `Retriever` interface, with a `MODEL_SPECS` entry (README, "Adding a
  retriever"; the template is `examples/quickstart_retriever.py`).
- A GPU, for most models: one full pass encodes about 330,000 page images.
- Disk space for the corrupted pages. The two subsets that can be downloaded take 22.7 GiB; all ten take several
  times that. The shard builder will not start with less than 40 GB free.

### Steps

1. **Build the corrupted pages.** Most ViDoRe V1 page images may not be redistributed, so you rebuild them from
   the original pages. The seeds are fixed, so you get the same pixels as the paper. Export the clean pages
   once, then build every subset into one folder:

   ```bash
   SUBSETS="arxivqa docvqa infovqa shiftproject syntheticdocqa_artificial_intelligence syntheticdocqa_energy \
            syntheticdocqa_government_reports syntheticdocqa_healthcare_industry tabfquad tatdqa"
   python scripts/export_corpus.py --subsets $SUBSETS --out-root data_cache/corpora
   for s in $SUBSETS; do
     python scripts/build_shards.py --pages-dir data_cache/corpora/$s --subset $s \
         --out-dir data_cache/shards_local --jpeg-quality 85
   done
   ```

   Pass `--jpeg-quality 85`: the builder's default is 90, and the benchmark's pages are stored at 85.
   `python scripts/verify.py` checks a sample of pages against a manifest (README, Quickstart step 2).

2. **Run the grid.** By default the harness runs all ten subsets on the full grid: the clean pages plus 12
   corruption types at 4 levels.

   ```bash
   python scripts/run_matrix.py --plan --models <your-row-key>          # what will run, no model loaded
   python scripts/run_matrix.py --models <your-row-key> --shards-dir data_cache/shards_local
   ```

   For a wrapper module that is not in the registry, add `--wrapper-modules <your_module>`. Do not use
   `--max-pages`: it shortens the run, and the check rejects such rows. If the full grid is too expensive,
   set `"grid": "reduced"` in your `MODEL_SPECS` entry; the harness then runs levels 2 and 4 only, and your
   entry is labelled "reduced grid".

3. **Optional: the financial and the look-alike pages.** These are the annual reports (D1), the earnings
   slides (D2) and the look-alike pages. On them, R divides by the clean page stored as JPEG, so they need one
   more condition, `clean_jpeg:1`. Build it into a separate folder: a second build into the same folder
   replaces the first one's manifest.

   ```bash
   python scripts/export_corpus.py --subsets vidore_v3_finance_en realmmrag_finslides --out-root data_cache/corpora
   # the clean look-alike pages, with their queries, ship on the Hugging Face dataset (362 MB)
   hf download utkarsh-lal/degradis --repo-type dataset --include "lookalike/*" --local-dir data_cache/hf
   tar -xf data_cache/hf/lookalike/template_collapse_v1_1.b9d2966ed18f.tar -C data_cache/corpora
   for s in vidore_v3_finance_en realmmrag_finslides template_collapse_v1_1; do
     python scripts/build_shards.py --pages-dir data_cache/corpora/$s --subset $s \
         --out-dir data_cache/shards_local --jpeg-quality 85
     python scripts/build_shards.py --pages-dir data_cache/corpora/$s --subset $s \
         --out-dir data_cache/shards_clean_jpeg --jpeg-quality 85 --corruptions clean_jpeg --severities 1
   done
   python scripts/run_matrix.py --models <your-row-key> --grid v1.1 --shards-dir data_cache/shards_local
   python scripts/run_matrix.py --models <your-row-key> --grid v1.1 --shards-dir data_cache/shards_clean_jpeg \
       --conditions clean_jpeg:1
   ```

   Each of these subsets is all or nothing (every condition, or none), and D1 and D2 go together. For the
   look-alike board, compute within-family accuracy from the saved score matrices; the tool prints the block to
   paste into `submission.toml`:

   ```bash
   python leaderboard/lookalike_accuracy.py --model-id <model_id> --matrices results/matrices
   ```

4. **Create your folder** from the run (`<folder>`: lowercase letters, digits, dots and hyphens):

   ```bash
   python leaderboard/build_leaderboard.py new <folder> --model-id <model_id> --results results/results.jsonl
   ```

   This copies your model's rows into `leaderboard/submissions/<folder>/results.jsonl` and writes a
   `submission.toml` to fill in.

5. **Fill in `submission.toml`**: the display name, the checkpoint link and its 40-character revision, the
   license, and the two disclosures: whether the model was trained on ViDoRe V1 test data, and whether it was
   trained on corrupted pages. Both are allowed; readers need to know. Paste the look-alike block if you ran it.

6. **Run the check** (Python 3.11 or newer, nothing else to install):

   ```bash
   python leaderboard/build_leaderboard.py
   ```

7. **Open a pull request** that adds only your folder. The "Leaderboard check" workflow runs the same check;
   its summary shows the row your model will get.

### What the check verifies

- Every ViDoRe V1 subset and condition of your grid is present, with exactly one row each (and, if you
  submitted them, every condition of the financial and look-alike pages).
- Query and page counts match the benchmark, so a shortened run cannot enter.
- The dataset revisions, the corruption code version and the taxonomy version are the pinned ones.
- Scores are valid numbers between 0 and 1, the model is not already listed, and the clean score is above a
  sanity floor.
- The metrics are computed exactly as for the paper's systems, and those still reproduce the paper.

### Status labels

- **self-reported**: your submission, checked by the workflow but not re-run. Every new entry starts here.
- **verified**: a maintainer re-ran the model with the harness and got the same scores. Ask for it with the
  issue form; the maintainers may ask for your wrapper code or score matrices.
- **paper**: the systems evaluated in the Degradis paper.

### Rules

- One folder per model and checkpoint. A model with two readouts (like jina-embeddings-v4) gets one folder per
  readout, with the readout's `model_id` (e.g. `org/model#multi`).
- Use the released harness unchanged: the check rejects rows made with another corruption code, taxonomy or
  dataset revision.
- Submitted result files are released under CC BY 4.0, like the rest of the benchmark's result data.
- The maintainers may decline or remove an entry that cannot be reproduced or whose disclosures turn out to
  be wrong.

To update or withdraw an entry, open a pull request that changes or deletes its folder.

## How the leaderboard is built

`leaderboard/build_leaderboard.py` (standard library only) computes every number from result rows with the
paper's definitions and checks that the paper's 15 systems reproduce the paper's tables. On every merge to
`main`, the "Leaderboard site" workflow runs it and deploys `leaderboard/site/` to GitHub Pages; an invalid
entry stops the deployment.
