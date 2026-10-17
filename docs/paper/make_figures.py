"""FREEZE regeneration of the three paper figures (draft_v0.md Figures 1-3).

Adapted from docs/paper/make_figures.py. The ONLY change of substance is the
data source: ladders are computed directly from the frozen immutable store
results/merged_v2/results.jsonl (5,952 rows) instead of the retired
preliminary_numbers.json snapshot (in-flight matrix-w16 pull). Figure
scope is pinned to what the paper references: DSE-Qwen2-2B full s1..s4
grids on infovqa and syntheticdocqa_artificial_intelligence, plus the s4
relative-drop bars over those two subsets. Titles now cite the frozen
store instead of the PRELIMINARY in-flight-burn banner.

Style (unchanged): colorblind-safe categorical slots (blue #2a78d6, aqua
#1baf7a, yellow #eda100 in fixed order; marker shapes as secondary
encoding; tabular CSV alongside), recessive grid, no chartjunk.

Run:  .venv/Scripts/python.exe <this file>
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Resolved from the repository root (two directories above this file) so the
# script runs on a clean checkout; DOCROBUST_FIG_DIR redirects the outputs.
REPO_ROOT = Path(__file__).resolve().parents[2]
STORE = REPO_ROOT / "results" / "merged_v2" / "results.jsonl"
FIG_DIR = Path(os.environ.get("DOCROBUST_FIG_DIR")
               or REPO_ROOT / "docs" / "paper" / "figures")

sys.path.insert(0, str(REPO_ROOT / "src"))

DSE = "MrLight/dse-qwen2-2b-mrl-v1"
DSE_SHORT = "DSE-Qwen2-2B (MrLight/dse-qwen2-2b-mrl-v1)"
EXCLUDED_MODELS = {"vidore/colSmol-256M"}  # pilot cells excluded from every aggregate

# the two subsets the paper's Figures 1-3 are defined on
PAPER_SUBSETS = ["infovqa", "syntheticdocqa_artificial_intelligence"]

SOURCE_NOTE = "frozen store results/merged_v2/results.jsonl (number freeze 2026-07-25)"

# fixed-order categorical slots (validated reference palette, light mode)
SERIES = ["#2a78d6", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^"]

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

FAMILY_ORDER = ["blur", "compression", "photometric", "geometric", "physical"]
SEV_LABELS = ["clean", "s1", "s2", "s3", "s4"]

SUBSET_LABEL = {
    "infovqa": "infovqa",
    "syntheticdocqa_artificial_intelligence": "syntheticdocqa_ai",
}

FULL_SEVS = (1, 2, 3, 4)


def family_map() -> dict[str, str]:
    """corruption name -> family, from the package registry (source of truth)."""
    from docrobust.corruptions import get, names

    return {name: get(name).spec.family for name in names()}


def build_ladders() -> list[dict]:
    """Complete full s1..s4 ladders for DSE on the paper subsets, from the
    frozen store. Mirrors fetch_preliminary.analyze but reads merged_v2."""
    fam = family_map()
    rows = [json.loads(l) for l in STORE.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    rows = [r for r in rows if r["model_id"] not in EXCLUDED_MODELS]
    print(f"[figures] frozen store rows (excl. colSmol pilot): {len(rows)}")

    scope = [r for r in rows if r["model_id"] == DSE and r["subset"] in PAPER_SUBSETS]
    # the frozen store is merged and immutable: identity must be unique
    seen = set()
    for r in scope:
        key = (r["model_id"], r["subset"], r["condition"])
        if key in seen:
            raise SystemExit(f"duplicate cell in frozen store: {key}")
        seen.add(key)

    grid: dict[tuple, dict] = defaultdict(dict)
    for r in scope:
        key = (r["model_id"], r["subset"])
        if r["condition"] == "clean":
            grid[key]["clean"] = r
        elif r.get("corruption") is not None and r.get("severity") is not None:
            grid[key][(r["corruption"], int(r["severity"]))] = r

    def ndcg(row):
        return (row.get("metrics") or {}).get("ndcg@5")

    ladders = []
    for (model, subset), cells in sorted(grid.items()):
        clean_row = cells.get("clean")
        if clean_row is None:
            raise SystemExit(f"missing clean cell for {model}/{subset}")
        clean = ndcg(clean_row)
        cond_keys = [k for k in cells if isinstance(k, tuple)]
        corruptions = sorted({c for c, _ in cond_keys})
        for corr in corruptions:
            sevs_present = tuple(sorted(s for c, s in cond_keys if c == corr))
            if sevs_present != FULL_SEVS:
                raise SystemExit(
                    f"incomplete ladder {model}/{subset}/{corr}: {sevs_present}")
            vals = {f"s{s}": ndcg(cells[(corr, s)]) for s in FULL_SEVS}
            rvals = {f"s{s}": ndcg(cells[(corr, s)]) / clean for s in FULL_SEVS}
            ladders.append({
                "model": model, "subset": subset, "corruption": corr,
                "family": fam.get(corr, "?"), "grid": "full_s1_s4",
                "clean_ndcg5": round(clean, 6),
                "ndcg5": {k: round(v, 6) for k, v in vals.items()},
                "R": {k: round(v, 6) for k, v in rvals.items()},
            })
    print(f"[figures] built {len(ladders)} complete full-grid dse ladders")
    return ladders


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_2, labelsize=8, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def severity_response_figure(ladders: list[dict], subset: str) -> None:
    subset_ladders = [l for l in ladders
                      if l["model"] == DSE and l["subset"] == subset
                      and l["grid"] == "full_s1_s4"]
    if not subset_ladders:
        print(f"[figures] no complete full-grid dse ladders for {subset} - skipped")
        return
    by_family: dict[str, list[dict]] = {f: [] for f in FAMILY_ORDER}
    for l in subset_ladders:
        by_family.setdefault(l["family"], []).append(l)

    families = [f for f in FAMILY_ORDER if by_family.get(f)]
    fig, axes = plt.subplots(1, len(families), figsize=(3.1 * len(families), 3.4),
                             sharey=True)
    if len(families) == 1:
        axes = [axes]

    ymin = min(min(l["ndcg5"].values()) for l in subset_ladders)
    ymin = min(ymin, min(l["clean_ndcg5"] for l in subset_ladders))
    lo = max(0.0, (int(ymin * 20) - 1) / 20.0)

    for ax, family in zip(axes, families):
        for i, l in enumerate(sorted(by_family[family], key=lambda d: d["corruption"])):
            ys = [l["clean_ndcg5"]] + [l["ndcg5"][f"s{s}"] for s in (1, 2, 3, 4)]
            ax.plot(range(5), ys, color=SERIES[i], marker=MARKERS[i],
                    markersize=4.5, linewidth=1.8, label=l["corruption"])
        ax.set_title(family, fontsize=10, color=INK)
        ax.set_xticks(range(5), SEV_LABELS)
        ax.set_ylim(lo, 1.0)
        style_axes(ax)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left",
                  labelcolor=INK_2, handlelength=1.6)
    axes[0].set_ylabel("nDCG@5", fontsize=9, color=INK_2)
    fig.supxlabel("severity", fontsize=9, color=INK_2, y=0.02)

    short = SUBSET_LABEL.get(subset, subset)
    fig.suptitle(
        f"Severity response, {DSE_SHORT} on {subset}\n"
        f"{SOURCE_NOTE}",
        fontsize=10.5, color=INK, y=1.04,
    )
    fig.tight_layout()
    for ext in ("svg", "png"):
        out = FIG_DIR / f"dse_severity_response_{short}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white")
        print(f"[figures] wrote {out}")
    plt.close(fig)

    # tabular figure data
    csv_path = FIG_DIR / f"dse_severity_response_{short}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "subset", "family", "corruption", "condition",
                    "ndcg@5", "R_vs_clean"])
        for l in sorted(subset_ladders, key=lambda d: (d["family"], d["corruption"])):
            w.writerow([DSE, subset, l["family"], l["corruption"], "clean",
                        l["clean_ndcg5"], 1.0])
            for s in (1, 2, 3, 4):
                w.writerow([DSE, subset, l["family"], l["corruption"], f"s{s}",
                            l["ndcg5"][f"s{s}"], l["R"][f"s{s}"]])
    print(f"[figures] wrote {csv_path}")


def s4_drop_figure(ladders: list[dict], subsets: list[str]) -> None:
    rows = []  # (corruption, family, subset, clean, s4, rel_drop)
    for l in ladders:
        if l["model"] != DSE or l["subset"] not in subsets or l["grid"] != "full_s1_s4":
            continue
        drop = 1.0 - l["R"]["s4"]
        rows.append((l["corruption"], l["family"], l["subset"],
                     l["clean_ndcg5"], l["ndcg5"]["s4"], drop))
    if not rows:
        print("[figures] no dse s4 data - skipped bar chart")
        return

    corrs = sorted({r[0] for r in rows},
                   key=lambda c: -sum(r[5] for r in rows if r[0] == c)
                   / max(1, sum(1 for r in rows if r[0] == c)))
    drop_pct = {(r[0], r[2]): r[5] * 100.0 for r in rows}

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    n_sub = len(subsets)
    width = 0.8 / n_sub
    x0 = range(len(corrs))
    for j, subset in enumerate(subsets):
        xs = [x - 0.4 + width / 2 + j * width for x in x0]
        ys = [drop_pct.get((c, subset), float("nan")) for c in corrs]
        ax.bar(xs, ys, width=width * 0.92, color=SERIES[j],
               edgecolor="white", linewidth=1.0,
               label=SUBSET_LABEL.get(subset, subset))
    ax.axhline(0, color=BASELINE, linewidth=1.0)
    ax.set_xticks(list(x0), corrs, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("relative nDCG@5 drop at s4 (%)", fontsize=9, color=INK_2)
    style_axes(ax)
    ax.legend(fontsize=8.5, frameon=False, labelcolor=INK_2, title="subset",
              title_fontsize=8.5)
    ax.set_title(
        f"s4 relative drop per corruption type, {DSE_SHORT}\n"
        f"drop = 1 - R(s4); {SOURCE_NOTE}",
        fontsize=10.5, color=INK,
    )
    fig.tight_layout()
    for ext in ("svg", "png"):
        out = FIG_DIR / f"dse_s4_relative_drop.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"[figures] wrote {out}")
    plt.close(fig)

    csv_path = FIG_DIR / "dse_s4_relative_drop.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "corruption", "family", "subset", "clean_ndcg@5",
                    "s4_ndcg@5", "rel_drop", "rel_drop_pct"])
        for r in sorted(rows, key=lambda r: (corrs.index(r[0]), r[2])):
            w.writerow([DSE, r[0], r[1], r[2], r[3], r[4],
                        round(r[5], 6), round(r[5] * 100.0, 3)])
    print(f"[figures] wrote {csv_path}")


def main() -> int:
    ladders = build_ladders()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "svg.fonttype": "none",
    })

    for subset in PAPER_SUBSETS:
        severity_response_figure(ladders, subset)
    s4_drop_figure(ladders, PAPER_SUBSETS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
