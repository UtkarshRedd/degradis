# How this public repository was built

This repository is one commit. It was built from a private working repository with
`docs/release/build_public_tree.py`.

1. **File list.** `docs/release/public_allowlist.txt` lists every path in this repository,
   and nothing else is included.
2. **Versions.** Every file is the committed version from the private repository's release
   commit. Uncommitted work never enters.
3. **Cleaned files.** Some files were cleaned before release. A manifest lists each one with
   both SHA-256 hashes, the private one and the public one:
   - `PSEUDONYMIZATION_MANIFEST.json` and `PSEUDONYMIZATION_MANIFEST_V1_1.json` cover the
     result stores, merge reports, matrix sidecars and run records. Cloud pod ids became
     `pod-` plus 8 hex characters (from a hash). Container host names became
     `pod-container-NN`, and the workstation became `dev-laptop`. Absolute user paths became
     `<home>` or `<scratch>`. Every other value is unchanged; this was checked value by value.
   - `PSEUDONYMIZATION_MANIFEST_PATHS.json` covers analysis scripts with recorded hashes.
     Only absolute user-profile path prefixes were replaced.

   So a hash recorded in this repository refers to the private file. The manifest gives the
   hash of the copy here.
4. **Two transforms.** Comments are removed from the LaTeX sources.
   `docs/calibration/ocr_clean.jsonl` keeps only the rows of subsets that may be redistributed;
   OCR text of loader-only pages is not published.
5. **Checks before publishing.** `docs/release/check_public_tree.py` scans the built
   repository for identifiers, secrets, e-mail addresses, loader-only text, leftover
   placeholders, extra or missing files, and the commit identity.

Some records cite commits of the private repository (for example the notes of the analysis
plan). Those commits are not part of this repository's history.

The numbers file can be rebuilt from this repository plus the published data: the score
matrices, the per-query caches and the queries and relevance labels of each subset. Run
`python docs/paper/check_public_build.py`; `docs/paper/audits/long_v11/README.md` says where each
input comes from. Two private inputs (a campaign configuration with prices, and one pod's raw
result rows) are not published; the values they contribute are taken from the committed numbers
file, and the check lists them.
