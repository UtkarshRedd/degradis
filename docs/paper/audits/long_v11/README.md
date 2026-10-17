# Checks of the paper (`main_long.tex`)

`docs/paper/latex/main_long.tex` is the paper. It presents the ViDoRe V1 subsets, the two financial subsets (the
hard split) and the look-alike pages in the same sections; the tests are H1 to H7.
Every number comes from `docs/paper/canonical_numbers.json` (canonical v2.2.0 since 2026-10-18; v2.1.0 of
2026-10-17 added `ps0_exploratory` from `build_ps0.py` and `factcheck_2026_10` from `build_factcheck.py`, and
v2.2.0 adds `riskcheck_2026_10` from `build_riskcheck.py` for the corrections after the risk check; every
earlier section is byte-identical, enforced by the builder's freeze guard).

Two checks, both read-only and CPU-only:

- `crosscheck_long.py` rebuilds each number on the financial and look-alike pages, and the H1 and H3 rows
  of the tests table, from the canonical file (plus the raw calibration rows for the one non-monotone
  panel ladder) and checks that the exact LaTeX text is in `main_long.tex`. Its last section checks the eleven figures: every
  plotted value (recomputed from the canonical file and the frozen store, not taken from the figure script) and
  every number in the captions and alt texts. Result (2026-10-25, with the three optional figures and Appendix B):
  337 checks, 0 failures.
- `compare_independent.py` compares the independent recompute
  (`docs/paper/verify_v11_independent.py`, output `docs/v1_1/campaign_a/analysis/independent_recompute_v11.json`,
  written from the definitions without reading the project's analysis code) with the canonical file.
  Result: 283 values agree within rounding (6 decimals).

Two details, both explained:

- Engine swap on the look-alike set (TC): the recompute scored all 9,600 TC queries (both phrasings);
  the canonical analysis and the paper use the 4,800 primary queries. On D1 and D2 the 12 pairs agree.
- The H4 interval with the lossless clean baseline has its upper end stored as -0.4305, exactly halfway at 3
  decimals. The same seeded bootstrap without rounding (`analysis_v1_1.dh1()`) gives -0.43050038, so the paper
  prints -0.431.

Run from the repository root:

    .venv/Scripts/python.exe docs/paper/audits/long_v11/crosscheck_long.py
    .venv/Scripts/python.exe docs/paper/audits/long_v11/compare_independent.py

## Final fact check of 2026-10-25

Two independent checkers read the paper after the figure work. One recomputed every number, table cell, caption
and alt text from the canonical file, the stores and the figure CSVs. The other read the built PDF as a reviewer
would. No value was wrong. Fixed in the paper:

- Fig. 2: the caption and the text now describe panel (b) as plotted (1 - MS-SSIM: pixelate dips at s2, then
  rises). Fig. 5: the clean page is "c" on the axis, never level 0. Fig. 7: R is on the y-axis, so the caption
  and alt text say "R against clean nDCG@5";
- scope: the H1 sentence on matched backbones is limited to ViDoRe V1 (on the hard split two of the three
  single-vector systems score higher on clean pages); the exploratory slope and grid tests are said to work per
  subset; bad_photocopy's s4 dCER of 0.006 is named as the panel mean (0.017 on shiftproject's own 25 panel
  pages); the largest of the nine small s4 drops is named (3.5%, pixelate);
- wording: the unused term "legibility slice" removed; leftovers removed ("reference row", "again", "further",
  "pending", an unbacked "about 2x"); "mid-severity effect" and "adds nothing of its own" rephrased; model and
  pipeline names as in the tables (Qwen3-VL-Embedding-2B, Ops-Colqwen3-4B, Tesseract->BM25 (T5)); "R points"
  defined with R; Table 8's row label and caption; American spelling.

Kept on purpose (author): the abstract, the release-tense sentences (true on posting day), "post-hoc",
"criterion" and the interim-defect sentence. After the fixes: 312 checks, 0 failures; 283 values agree.

## Fact check of 2026-10-17

Four independent checkers (read-only, each with its own scripts) checked the whole paper against the canonical
file and the primary files: the older tables (298 claims), the newer tables and both figures (323 cells, 215
plotted points, 38 caption claims), Sections 1-4 (about 220 claims) and Section 5 onward (about 480 claims).
No table cell was wrong. The fixes were about wording and coverage:

- coverage: the four exploratory analyses (tatdqa answer location, documents instead of pages, hybrid fusion,
  type size) were missing from the paper and from canonical v2.0.0; they are now in canonical v2.1.0
  (`ps0_exploratory`) and in Sections 5.1, 5.3 and 5.4. Also added: the real slide families and the query audit
  (Sect. 3), the full label rules, the figure/table-cell contrast at both levels, the second query phrasing,
  and the OCR-by-answer-location result;
- determinism paragraph corrected (three platform classes; the one-gray-level figure shows the mechanism);
- corrected counts or causes: GPU checks (6-30 cells per pod, max 0.0053), jina batch (14 cells, max 0.007),
  ranking agreement (mainly Qwen3-VL-Embedding-2B, 1st on ViDoRe V1, 7th on the hard split), Surya under
  rotation (fleet 0.975 on the same six subsets), Tesseract on shiftproject (within the visual range), C4
  intervals without the wrong query, the two-pass real-slide check (88/12, then 92/7/1);
- precision: three exact pilot fractions (0.1625, 0.7125, 0.7875), unhedged claims hedged, typos fixed.

## Rebuilding the numbers from the public tree (canonical v2.2.0, 2026-10-18)

Canonical v2.2.0 adds one section, `riskcheck_2026_10` (`build_riskcheck.py`): the values the correction of the
paper cites. The same builder also runs in the public code repository (the allowlisted part of this one) and gives
the same two files, byte for byte. To check, from the repository root:

    python docs/paper/check_public_build.py

It builds into a separate folder (the committed files are never written), compares `canonical_numbers.json` and
`mediation_numbers.json` with the committed copies, and lists the inputs: checked directly, checked through a
pseudonymization manifest, and recorded (not recomputed). Exit code 0 means both files are identical. Point it at
the downloaded data with `DOCROBUST_MATRICES_DIR`, `DOCROBUST_CORPORA_DIR`, `DOCROBUST_PQ_CACHE_DIR`,
`DOCROBUST_PQ11_CACHE_DIR` and `DOCROBUST_PQ11_JPEGCTL_CACHE_DIR`.

How the inputs are handled (`docs/paper/public_inputs.py`):

- Pseudonymized copies (pod ids and host names replaced): the three stores, the merge report of the ViDoRe V1
  store and the 34 pre-launch equivalence checks. A copy is accepted only if
  `docs/release/PSEUDONYMIZATION_MANIFEST*.json` maps it to the private file with verification "ok". The builder
  then writes the private hash, so the numbers file does not change.
- Recorded, not recomputed, because these two inputs are private and are not in the public tree:
  - `docs/v1_1/campaign_a/campaign_a.json` (the run settings; it holds prices and an account balance): its hash
    and the page count, query count and page class of D1, D2 and the look-alike set;
  - the jina-v4 rows at page batch 16 (a results file under `data_cache/v1_1_campaign_a/`, from the private ops
    channel, never merged): the 10 cells of `factcheck_2026_10.jina_batch_d1`, their hash, count and largest
    difference. The batch-4 side of each cell is still checked against `results/v1_1`.

  The builder copies these values from the committed `canonical_numbers.json` and prints
  `recorded, not recomputed: <path>` for each. If a value is missing it stops; it never makes one up.
- Everything else is recomputed exactly as in this repository, and the freeze guard checks every section.

`DEGRADIS_PUBLIC_TREE=1` makes a build here act like the public one (the two private inputs count as absent).
Result on 2026-10-18: a simulated public tree (`git archive` of the allowlist and the build inputs, the staged
pseudonymized copies, no private-only file) rebuilt both files byte-identical to v2.2.0; so did this repository,
twice, and with `DEGRADIS_PUBLIC_TREE=1`.
