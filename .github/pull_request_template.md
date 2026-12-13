<!-- Adding a model to the leaderboard? Keep the checklist below. For other changes, delete it and describe the change. -->

## Leaderboard submission

- **Model:** <!-- name and checkpoint, e.g. org/my-retriever @ 1a2b3c4 -->
- **Folder:** `leaderboard/submissions/<your-folder>/`

### Checklist

- [ ] The pull request adds only my folder: `submission.toml` and `results.jsonl` (plus nothing else).
- [ ] `results.jsonl` holds the harness rows of this one model, from an unmodified harness run on the full
      grid (clean and 12 types x 4 levels) of all ten ViDoRe V1 subsets, or on the reduced grid (levels 2 and 4).
- [ ] `submission.toml` is filled in: checkpoint, 40-character revision, license, link, and both disclosures
      (training on ViDoRe V1 test data, training on corrupted pages).
- [ ] `verification` is `"self-reported"`.
- [ ] `python leaderboard/build_leaderboard.py` passes on my machine.
- [ ] I agree that the submitted result files are released under CC BY 4.0, like the benchmark's other result data.

### Anything a reviewer should know

<!-- e.g. a non-default input size, a custom wrapper (link to its code), or the optional look-alike run -->
