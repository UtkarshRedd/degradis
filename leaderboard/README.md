# Leaderboard

The Degradis leaderboard: <https://utkarsh-lal.github.io/degradis/>. To add a model, see
[CONTRIBUTING.md](../CONTRIBUTING.md).

| Path | What it is |
| --- | --- |
| `submissions/<folder>/submission.toml` | one entry: model, checkpoint, license, disclosures, status |
| `submissions/<folder>/results.jsonl` | that model's harness result rows (the paper's entries read the stores in `results/`) |
| `submission_template.toml` | the commented template that `build_leaderboard.py new` fills in |
| `grid.json` | the benchmark grid the check enforces: subsets, query and page counts, pinned revisions, conditions |
| `build_leaderboard.py` | validates every entry, computes the metrics, checks the paper's numbers, writes `site/data/leaderboard.json` |
| `lookalike_accuracy.py` | within-family accuracy on the look-alike pages, from a run's score matrices |
| `site/` | the static page (no build step, no external libraries); its data file is generated |
| `tools/seed_paper_entries.py` | how `grid.json` and the paper's 15 entries were created |

Preview the site locally:

```bash
python leaderboard/build_leaderboard.py --out leaderboard/site/data/leaderboard.json
python -m http.server 8765 --directory leaderboard/site      # then open http://localhost:8765
```
