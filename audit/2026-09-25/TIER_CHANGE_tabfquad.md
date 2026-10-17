# Tier change: tabfquad, redistributable → loader-only (2026-09-25)

Required by `LICENSING.md` §7 (tier changes need a dated audit entry and a registry change).

- **Subset:** `tabfquad` — `vidore/tabfquad_test_subsampled` @ `16c8e633612fbda7400bfcbbc31d61a7534f580f`, 70 unique pages, 280 queries.
- **Change:** tier `redistributable` → `loader_only` in `src/docrobust/data/registry.py`.
- **Decided by:** the author, 2026-09-25 ("do the safest option").
- **Ground:** the upstream `mit` tag covers the TabFQuAD/ViDoRe compilation; the French table images are crops from unnamed source documents, so their per-image rights could not be established. This is the same ground that placed infovqa and the four syntheticDocQA subsets in the loader tier (2026-07-02). The staged dataset card and `scripts/upload_release.py` had already recorded the per-image rights as unknown.
- **Effect on the release:** the dataset repository ships corrupted images for shiftproject and tatdqa only (1,277 pages × 48 conditions = 61,296 JPEG-q85 images, 22.7 GiB). tabfquad's 3,360 staged images are removed before the public flip (`docs/release/trackc_hf_steps.py drop-subset tabfquad`, which refuses to run without the author's Track-C go); its 2026-07-02 checksum manifest (seeds, decoded-pixel checksums) remains as a loader-tier manifest, and its pixels regenerate locally from the pinned upstream pages.
- **Effect on published numbers:** none. The frozen store and every v1.0 number are unchanged; the tabfquad cells were computed on the images built 2026-07-02, which the manifest still describes exactly (`LICENSING.md` §7: a demotion never mutates published numbers).
- **Documents updated:** registry, tests, LICENSING.md §2, DATASHEET, README, upload and flip scripts, HF audit note, the paper (commit `17b554a`).
