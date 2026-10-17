"""DocRobust number FREEZE — single-writer builder for the canonical paper-number artifacts.

Reads ONLY the immutable store results/merged_v2/results.jsonl (plus the calibration
table for the mediation join, the merge report and the durable in-repo dedup report
docs/paper/raw/merge_v2_dedup_report.json for provenance disclosure, and the durable
in-repo template-collapse pilot copy docs/paper/template_collapse_pilot.json). Writes:

  1. docs/paper/canonical_numbers.json          (every paper-citable number)
  2. docs/paper/mediation_numbers.json          (mediation section, same numbers)

(Earlier builder versions also wrote 3. template_collapse_pilot.json and
4. raw/merge_v2_dedup_report.json as verbatim copies of session-scratchpad
originals. Those originals no longer exist; the durable copies are now the
builder's INPUTS and are never rewritten.)

Paths: every input is resolved from the repository root (two directories above
this file), so the builder runs on a clean checkout. Environment overrides:
  DOCROBUST_PAPER_OUT_DIR   write the two output JSONs here instead of docs/paper/
                            (the freeze guard still compares against the committed
                            docs/paper/canonical_numbers.json)
  DOCROBUST_MATRICES_DIR, DOCROBUST_CORPORA_DIR, DOCROBUST_PQ_CACHE_DIR
                            see build_registered.py (fp16 score matrices, qrels,
                            regenerable per-query cache)
  DOCROBUST_PQ11_CACHE_DIR, DOCROBUST_PQ11_JPEGCTL_CACHE_DIR
                            see build_v11.py (v1.1 per-query caches)
  DEGRADIS_PUBLIC_TREE, DEGRADIS_INPUTS_REPORT
                            see public_inputs.py (public-tree build: pseudonymized
                            copies, private-only inputs, input report)

Deterministic: byte-identical output on re-run (no wall-clock timestamps; the
"generated_utc" field is pinned to the newest row ts inside the frozen store).
Every float is rounded to 6 decimals; counts are exact.

Builder v3 (canonical v1.2.0) adds the "registered" top-level section — the
§4.4/§4.5 pre-registered PER-QUERY inference computed from the persisted fp16
score matrices via the sibling module build_registered.py. Base + extend
sections stay byte-identical (guarded in main()).

Builder v3.1 (canonical v1.3.0, 2026-09-26) adds ONE block inside it,
registered.hard_slice (build_registered.py): the league statistic on the
legibility slice, at defocus_blur:4, and on the slice's two table subsets, with
the league's shared per-query draws. Every v1.2.0 leaf, including the rest of
"registered", is now protected by the guard in main(); APPENDABLE_PATHS lists
the only permitted addition.

Builder v4.0 (canonical v2.0.0, 2026-09-30) adds the "v1_1" top-level section
(build_v11.py): the v1.1 results with the SHA-256 of every input, figure data,
and the condition-clustered intervals. All earlier sections stay protected.

Builder v4.1 (canonical v2.1.0, 2026-10-17) adds the "ps0_exploratory"
top-level section (build_ps0.py): the four zero-GPU exploratory analyses of
V1_1_PRESPEC.md PS-0 (tatdqa answer-location strata, document-level protocol,
hybrid fusion, type size), copied from their committed result files with the
SHA-256 of each, and the "factcheck_2026_10" section (build_factcheck.py):
small values recomputed from primary files for the 2026-10-17 fact check.
All earlier sections, "v1_1" included, stay protected.

Builder v4.2 (canonical v2.2.0, 2026-10-17) adds the "riskcheck_2026_10"
top-level section (build_riskcheck.py): the values a correction of the long
paper cites after the 2026-10-17 risk check (the ViDoRe V1 side of the JPEG-path
proxy, the D-H6 ranking agreement on a consistent baseline, the true clean-JPEG
container ratios outside 0.97-1.03, the FinSlides label check). It also builds
from the public code repository with the same bytes: every recorded input hash
goes through public_inputs.py (pseudonymized copies are accepted through the
docs/release/PSEUDONYMIZATION_MANIFEST*.json files and their private hash is
written), and the few private-only inputs, when absent, contribute the values
recorded in the committed canonical_numbers.json (check_public_build.py runs
and compares the build). All earlier sections stay protected.

Definitions are exactly those certified by the 2026-07-25 adversarial audit
(scratchpad/preterm_final/science_v2.py + judge_verification.json):
  R = ndcg@5 / clean ndcg@5 within (model, subset)
  rel drop = 1 - R; corruption-level = mean over (model, subset) cells
  monotonicity = raw ndcg@5 ladders, absolute tolerance 0.01, both variants
  mediation = pooled Pearson over corrupted cells joined to calibration_table
              on (corruption, severity)
"""
import copy
import csv
import hashlib
import json
import math
import os
import shutil
import sys

import public_inputs

# Every path is resolved from the repository root (two directories above this
# file) so the builder runs on a clean checkout; no machine-specific literals.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir, os.pardir)).replace("\\", "/")
PAPER_DIR = REPO + "/docs/paper"
STORE = REPO + "/results/merged_v2/results.jsonl"
MERGE_REPORT = REPO + "/results/merged_v2/merge_report.json"
CAL = REPO + "/docs/calibration/calibration_table.csv"
# The durable in-repo copies are the builder's inputs (the session-scratchpad
# originals they were copied from no longer exist). The *_REL strings are the
# repo-relative labels written into the provenance fields.
DEDUP_REPORT_REL = "docs/paper/raw/merge_v2_dedup_report.json"
TEMPLATE_REL = "docs/paper/template_collapse_pilot.json"
DEDUP_REPORT = REPO + "/" + DEDUP_REPORT_REL
TEMPLATE_SRC = REPO + "/" + TEMPLATE_REL
# The DSE re-verification memo (DSE_VERIFICATION.md, 2026-07-13) sat next to
# the pilot results.json in a session scratchpad and is not in the repository;
# its numbers are quoted (not recomputed) in the dse_verification block below.
TEMPLATE_VERIF_REF = ("DSE_VERIFICATION.md (2026-07-13 adversarial re-verification "
                      "memo; quoted, not recomputed; not shipped in the repository)")

# Outputs default to docs/paper/; DOCROBUST_PAPER_OUT_DIR redirects them (e.g.
# for a rebuild check) while the freeze guard keeps comparing against the
# committed REF_CANONICAL.
OUT_DIR = (os.environ.get("DOCROBUST_PAPER_OUT_DIR") or PAPER_DIR).replace("\\", "/")
OUT_CANONICAL = OUT_DIR + "/canonical_numbers.json"
OUT_MEDIATION = OUT_DIR + "/mediation_numbers.json"
REF_CANONICAL = PAPER_DIR + "/canonical_numbers.json"

# Provenance labels that name WHERE the builder read an input (not numbers).
# They changed when the builder was re-pointed from the session scratchpad to
# the durable in-repo copies, so the freeze guard compares sections with these
# keys removed and reports them separately.
PROVENANCE_PATH_LABELS = (
    ("dup_disclosure", "sources", "dedup_report"),
    ("template_collapse_pilot", "source_path"),
    ("template_collapse_pilot", "dse_verification", "source"),
)

# Paths a build may ADD relative to the committed file; every other key on disk
# is frozen. Canonical v1.3.0 appends registered.hard_slice; the rest of
# "registered" (v1.2.0) is protected like every earlier section.
APPENDABLE_PATHS = (
    ("registered", "hard_slice"),
)

PINNED_DEFINITIONS = [
    'R = ndcg@5/clean within (model, subset).',
    'Scopes: "visual10" = 10 full-grid systems, all severities; "visual12" = '
    '+ nemotron + tomoro restricted to severities {2,4} where all 12 exist; '
    'OCR never pools with visual.',
    'Monotonicity: raw-ndcg ladders, abs tolerance 0.01; report BOTH '
    '"clean_inclusive" (clean as rung 0) and "severity_only" variants - the '
    'paper picks later.',
    'Overall mean R: report BOTH "macro_over_models" and "pooled_over_cells" - '
    'the paper picks later.',
    'Mediation: join docs/calibration/calibration_table.csv on (corruption, '
    'severity); pooled Pearson r over corrupted cells.',
]

PILOT = {"vidore/colSmol-256M"}
OCRSYS = ["ocr/bm25-tesseract", "ocr/bm25-surya", "ocr/bge-m3-surya"]
NEMOTRON = "nvidia/llama-nemotron-colembed-vl-3b-v2"
TOMORO = "TomoroAI/tomoro-colqwen3-embed-8b"
VIS10 = [
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "ModernVBERT/colmodernvbert",
    "MrLight/dse-qwen2-2b-mrl-v1", "OpenSearch-AI/Ops-Colqwen3-4B",
    "vidore/colpali-v1.3", "vidore/colqwen2-v1.0", "vidore/colqwen2.5-v0.2",
    "Qwen/Qwen3-VL-Embedding-2B", "jinaai/jina-embeddings-v4#multi",
    "jinaai/jina-embeddings-v4#single",
]
REDUCED = [NEMOTRON, TOMORO]
VIS12 = VIS10 + REDUCED

SIZE_B = {  # approx published total params (billions) - identical to audited science_v2.py
    "ModernVBERT/colmodernvbert": 0.25,
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": 2.21,
    "MrLight/dse-qwen2-2b-mrl-v1": 2.21,
    "vidore/colqwen2-v1.0": 2.21,
    "Qwen/Qwen3-VL-Embedding-2B": 2.1,
    "vidore/colpali-v1.3": 2.92,
    "vidore/colqwen2.5-v0.2": 3.75,
    "jinaai/jina-embeddings-v4#multi": 3.8,
    "jinaai/jina-embeddings-v4#single": 3.8,
    "nvidia/llama-nemotron-colembed-vl-3b-v2": 4.4,
    "OpenSearch-AI/Ops-Colqwen3-4B": 4.4,
    "TomoroAI/tomoro-colqwen3-embed-8b": 8.8,
}
MULTIVEC = {
    "ModernVBERT/colmodernvbert", "vidore/colpali-v1.3", "vidore/colqwen2-v1.0",
    "vidore/colqwen2.5-v0.2", "OpenSearch-AI/Ops-Colqwen3-4B",
    "nvidia/llama-nemotron-colembed-vl-3b-v2", "TomoroAI/tomoro-colqwen3-embed-8b",
    "jinaai/jina-embeddings-v4#multi",
}
ARCH = {m: ("multi" if m in MULTIVEC else "single") for m in VIS12}

TESS_PANEL = ["shiftproject", "syntheticdocqa_artificial_intelligence",
              "syntheticdocqa_energy", "tabfquad", "tatdqa"]
SURYA_PANEL = ["arxivqa", "docvqa", "syntheticdocqa_artificial_intelligence",
               "syntheticdocqa_government_reports",
               "syntheticdocqa_healthcare_industry", "tatdqa"]  # tabfquad only clean+jpeg2


# ----------------------------------------------------------------------------- helpers
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def partial(rxy, rxz, ryz):
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def round6(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: round6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [round6(v) for v in o]
    return o


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_path(doc, keys):
    node = doc
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def strip_path_labels(doc):
    """Deep copy of `doc` with the PROVENANCE_PATH_LABELS keys removed
    (used only by the freeze guard's value comparison)."""
    out = copy.deepcopy(doc)
    for keys in PROVENANCE_PATH_LABELS:
        parent = _get_path(out, keys[:-1])
        if isinstance(parent, dict):
            parent.pop(keys[-1], None)
    return out


def strip_appendable(doc):
    """Deep copy of `doc` with the APPENDABLE_PATHS keys removed (used only by
    the freeze guard: everything else must match the committed file)."""
    out = copy.deepcopy(doc)
    for keys in APPENDABLE_PATHS:
        parent = _get_path(out, keys[:-1])
        if isinstance(parent, dict):
            parent.pop(keys[-1], None)
    return out


def backup_if_needed(path, backups, new_bytes=None):
    """First-touch pre-freeze backup: only if the target exists, no .bak exists yet,
    and (when new_bytes is given) the existing content actually differs - so
    idempotent re-runs never back up this builder's own previous output."""
    if os.path.exists(path):
        bak = path + ".pre-freeze.bak"
        if os.path.exists(bak):
            return
        if new_bytes is not None:
            with open(path, "rb") as f:
                if f.read() == new_bytes:
                    return
        shutil.copyfile(path, bak)
        backups.append(bak)


# ----------------------------------------------------------------------------- load
def load_store():
    rows = [json.loads(l) for l in open(STORE, encoding="utf-8")]
    kept = [r for r in rows if r["model_id"] not in PILOT]
    return rows, kept


def r_table(rows):
    clean, R, raw = {}, {}, {}
    for r in rows:
        if r["condition"] == "clean":
            clean[(r["model_id"], r["subset"])] = r["metrics"]["ndcg@5"]
    for r in rows:
        if r["condition"] == "clean":
            continue
        c = clean.get((r["model_id"], r["subset"]))
        if c is None or c == 0:
            continue
        key = (r["model_id"], r["subset"], r["corruption"], r["severity"])
        R[key] = r["metrics"]["ndcg@5"] / c
        raw[key] = r["metrics"]["ndcg@5"]
    return clean, R, raw


def load_cal():
    out = {}
    with open(CAL, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                sev = int(row["severity"])
            except (ValueError, TypeError):
                continue
            out[(row["corruption"], sev)] = {
                "ssim": float(row["ssim_mean"]), "cer": float(row["cer_mean"])}
    return out


# ----------------------------------------------------------------------------- build
def build():
    flags = []
    all_rows, rows = load_store()
    vis_rows = [r for r in rows if not r["model_id"].startswith("ocr/")]
    ocr_rows = [r for r in rows if r["model_id"].startswith("ocr/")]
    clean, R, raw = r_table(vis_rows)
    clean_o, R_o, raw_o = r_table(ocr_rows)
    cal = load_cal()

    corrs = sorted(set(k[2] for k in R))
    subs = sorted(set(r["subset"] for r in vis_rows))
    # A pseudonymized public copy of the store is accepted through the release
    # manifest and its private hash is written (public_inputs.py).
    store_sha = public_inputs.input_sha256("results/merged_v2/results.jsonl",
                                           ("provenance", "store_sha256"))
    latest_ts = max(r["ts"] for r in all_rows)

    # ---------------- provenance
    # The merge report's hash is not written; its public copy (pseudonymized
    # paths and pod ids) is still checked against the release manifest.
    public_inputs.check_listed("results/merged_v2/merge_report.json")
    mrep = json.load(open(MERGE_REPORT, encoding="utf-8"))
    provenance = {
        "store_path": "results/merged_v2/results.jsonl",
        "store_sha256": store_sha,
        "store_rows": len(all_rows),
        "generated_utc": latest_ts,
        "generated_utc_note": ("pinned to the newest row ts inside the frozen store "
                               "(NOT build wall-clock) so repeated builds are "
                               "byte-identical; builder = scratchpad/freeze/"
                               "build_canonical.py"),
        "definitions": PINNED_DEFINITIONS,
        "merge_report_ref": {
            "path": "results/merged_v2/merge_report.json",
            "schema": mrep.get("schema"),
            "created_at": mrep.get("created_at"),
            "rows_in": mrep.get("rows_in"),
            "rows_out": mrep.get("rows_out"),
        },
        "exclusions": {
            "vidore/colSmol-256M": "5 pilot cells present in the store; excluded "
                                   "from every aggregate in this file",
        },
        "systems": {
            "visual10_full_490": VIS10,
            "reduced_250": REDUCED,
            "ocr": OCRSYS,
        },
        "judge_audit_ref": "2026-07-25 adversarial audit "
                           "(scratchpad/preterm_final/judge_verification.json); every "
                           "judge-verified expected value is re-asserted by this "
                           "builder at generation time",
    }

    # ---------------- headline drops
    def drop_cells(models, corr, sev, sev_filter=None):
        return [1 - R[k] for k in R
                if k[0] in models and k[2] == corr and k[3] == sev
                and (sev_filter is None or k[3] in sev_filter)]

    def full_table(models, sevs, sev_filter=None):
        tab = {}
        for c in corrs:
            tab[c] = {}
            for s in sevs:
                cells = drop_cells(models, c, s, sev_filter)
                tab[c]["s%d" % s] = {"mean_rel_drop_pct": 100 * mean(cells),
                                     "n": len(cells)}
        return tab

    v10_tab = full_table(set(VIS10), (1, 2, 3, 4))
    v12_tab = full_table(set(VIS12), (2, 4), sev_filter={2, 4})

    def s4_ranking(tab):
        r = sorted(((c, d["s4"]["mean_rel_drop_pct"], d["s4"]["n"])
                    for c, d in tab.items()), key=lambda x: (-x[1], x[0]))
        return [{"corruption": c, "mean_rel_drop_pct": p, "n": n} for c, p, n in r]

    rank10 = s4_ranking(v10_tab)
    rank12 = s4_ranking(v12_tab)
    headline = {
        "note": "mean relative drop pct = 100*(1-R) averaged over (model,subset) "
                "cells at the given (corruption,severity); visual10 = 10 full-grid "
                "systems all severities; visual12 = +nemotron+tomoro at severities "
                "{2,4} only (the common scope)",
        "visual10_full_table": v10_tab,
        "visual12_s24_table": v12_tab,
        "s4_ranking_visual10": rank10,
        "s4_ranking_visual12": rank12,
        "n_corruptions_below_5pct_s4_visual10":
            sum(1 for x in rank10 if x["mean_rel_drop_pct"] < 5.0),
        "n_corruptions_below_4pct_s4_visual10":
            sum(1 for x in rank10 if x["mean_rel_drop_pct"] < 4.0),
    }

    # ---------------- min R
    vis12_keys = [k for k in R if k[0] in VIS12]
    worst = sorted(vis12_keys, key=lambda k: (R[k], k))[:10]

    def cellid(k):
        return {"model": k[0], "subset": k[1], "condition": "%s:%d" % (k[2], k[3])}

    per_sys_min = {}
    for m in VIS12:
        ks = [k for k in R if k[0] == m]
        mk = min(ks, key=lambda k: (R[k], k))
        per_sys_min[m] = dict(R=R[mk], **cellid(mk))
    per_ocr_min = {}
    for m in OCRSYS:
        ks = [k for k in R_o if k[0] == m]
        mk = min(ks, key=lambda k: (R_o[k], k))
        per_ocr_min[m] = dict(R=R_o[mk], **cellid(mk))
    gmin = worst[0]
    min_r = {
        "global_visual12": dict(R=R[gmin], **cellid(gmin)),
        "worst10_visual12": [dict(R=R[k], **cellid(k)) for k in worst],
        "per_system_visual12": per_sys_min,
        "per_system_ocr_never_pooled_with_visual": per_ocr_min,
    }

    # ---------------- monotonicity (raw ndcg@5 ladders, abs tol 0.01)
    def mono(models, tol=0.01):
        per = {}
        CI = SO = TOT = 0
        for m in models:
            sevs = (2, 4) if m in REDUCED else (1, 2, 3, 4)
            ci = so = tot = 0
            for s in subs:
                for c in corrs:
                    lad = [raw.get((m, s, c, v)) for v in sevs]
                    top = clean.get((m, s))
                    if any(v is None for v in lad) or top is None:
                        continue
                    tot += 1
                    seq = [top] + lad
                    if all(seq[i + 1] <= seq[i] + tol for i in range(len(seq) - 1)):
                        ci += 1
                    if all(lad[i + 1] <= lad[i] + tol for i in range(len(lad) - 1)):
                        so += 1
            per[m] = {"clean_inclusive_pct": 100 * ci / tot,
                      "severity_only_pct": 100 * so / tot, "n_ladders": tot,
                      "ladder_points": len(sevs)}
            CI += ci; SO += so; TOT += tot
        return {"clean_inclusive_pct": 100 * CI / TOT,
                "severity_only_pct": 100 * SO / TOT, "n_ladders": TOT,
                "per_model": per}

    m10 = mono(VIS10)
    m12_mixed = mono(VIS12)                       # 4-pt for full-grid, 2-pt for reduced
    # all-2pt variant: every model evaluated on {2,4} rungs only
    def mono_2pt(models, tol=0.01):
        CI = SO = TOT = 0
        for m in models:
            for s in subs:
                for c in corrs:
                    lad = [raw.get((m, s, c, v)) for v in (2, 4)]
                    top = clean.get((m, s))
                    if any(v is None for v in lad) or top is None:
                        continue
                    TOT += 1
                    seq = [top] + lad
                    if all(seq[i + 1] <= seq[i] + tol for i in range(len(seq) - 1)):
                        CI += 1
                    if lad[1] <= lad[0] + tol:
                        SO += 1
        return {"clean_inclusive_pct": 100 * CI / TOT,
                "severity_only_pct": 100 * SO / TOT, "n_ladders": TOT}

    monotonicity = {
        "definition": "ladder passes if raw ndcg@5 is non-increasing along severities "
                      "within absolute tolerance 0.01; clean_inclusive prepends the "
                      "clean ndcg@5 as rung 0; severity_only uses corrupted rungs only",
        "visual10": m10,
        "visual12_mixed_ladders": {
            "note": "4-point ladders for the 10 full-grid systems + 2-point (s2,s4) "
                    "ladders for nemotron/tomoro, pooled",
            "clean_inclusive_pct": m12_mixed["clean_inclusive_pct"],
            "severity_only_pct": m12_mixed["severity_only_pct"],
            "n_ladders": m12_mixed["n_ladders"],
            "per_model_reduced": {m: m12_mixed["per_model"][m] for m in REDUCED},
        },
        "visual12_all_2pt_variant": mono_2pt(VIS12),
    }

    # ---------------- overall mean R
    def overall(models, sev_filter=None):
        keys = [k for k in R if k[0] in models
                and (sev_filter is None or k[3] in sev_filter)]
        pooled = mean(R[k] for k in keys)
        per_model = {m: mean(R[k] for k in keys if k[0] == m) for m in models}
        return {"pooled_over_cells": pooled, "n_cells": len(keys),
                "macro_over_models": mean(per_model.values()),
                "n_models": len(models),
                "per_model_mean_R": dict(sorted(per_model.items()))}

    overall_mean_r = {
        "visual10_all_severities": overall(set(VIS10)),
        "visual10_s24_restricted": overall(set(VIS10), {2, 4}),
        "visual12_s24": overall(set(VIS12), {2, 4}),
    }

    # ---------------- capacity (visual12 @ s2/s4 common scope)
    per_sys = {}
    for m in VIS12:
        cells = [R[k] for k in R if k[0] == m and k[3] in (2, 4)]
        blur = [R[k] for k in R if k[0] == m and k[3] in (2, 4)
                and k[2] in ("defocus_blur", "motion_blur")]
        per_sys[m] = {"mean_R_s24": mean(cells), "n_cells": len(cells),
                      "blur_mean_R_s24": mean(blur), "n_blur_cells": len(blur),
                      "size_B": SIZE_B[m], "arch": ARCH[m]}
    ranked = sorted(per_sys.items(), key=lambda kv: (-kv[1]["mean_R_s24"], kv[0]))
    vals = [v["mean_R_s24"] for v in per_sys.values()]
    mR = [per_sys[m]["mean_R_s24"] for m in VIS12]
    bR = [per_sys[m]["blur_mean_R_s24"] for m in VIS12]
    sizes = [SIZE_B[m] for m in VIS12]
    archnum = [1.0 if ARCH[m] == "multi" else 0.0 for m in VIS12]
    capacity = {
        "scope": "visual12 restricted to severities {2,4} (240 corrupted cells per "
                 "full-grid system, 240 for reduced systems too: 10 subsets x 12 "
                 "corruptions x 2 severities)",
        "league_ranked": [dict(model=m, **d) for m, d in ranked],
        "spread_pts": 100 * (max(vals) - min(vals)),
        "r_meanR_size": pearson(mR, sizes),
        "r_meanR_multivec": pearson(mR, archnum),
        "r_blurR_size": pearson(bR, sizes),
        "r_blurR_multivec": pearson(bR, archnum),
        "param_sizes_B_used": dict(sorted(SIZE_B.items())),
        "arch_labels_used": dict(sorted(ARCH.items())),
    }

    # ---------------- H1 contrasts
    def mean_R_model(m, corr=None):
        cs = [R[k] for k in R if k[0] == m and (corr is None or k[2] == corr)]
        return mean(cs), len(cs)

    def pair(a, b, matched, note):
        ma, na = mean_R_model(a)
        mb, nb = mean_R_model(b)
        d = {"a": a, "b": b, "matched_backbone": matched, "note": note,
             "a_mean_R": ma, "b_mean_R": mb, "n_cells_each": [na, nb],
             "overall_pt": 100 * (ma - mb)}
        for c in ("defocus_blur", "motion_blur"):
            xa, _ = mean_R_model(a, c)
            xb, _ = mean_R_model(b, c)
            d["%s_pt" % c] = 100 * (xa - xb)
        return d

    # jina duel over all 490 (subset, condition) cells incl clean, raw ndcg@5
    jm = {(r["subset"], r["condition"]): r["metrics"]["ndcg@5"] for r in vis_rows
          if r["model_id"] == "jinaai/jina-embeddings-v4#multi"}
    js = {(r["subset"], r["condition"]): r["metrics"]["ndcg@5"] for r in vis_rows
          if r["model_id"] == "jinaai/jina-embeddings-v4#single"}
    common = sorted(set(jm) & set(js))
    margins = [jm[k] - js[k] for k in common]
    wins = sum(1 for d in margins if d > 0)
    ties = sum(1 for d in margins if d == 0)
    losses = sum(1 for d in margins if d < 0)
    loss_detail = sorted(
        [{"margin": jm[k] - js[k], "subset": k[0], "condition": k[1]}
         for k in common if jm[k] - js[k] < 0], key=lambda x: x["margin"])
    corrupted_margins = [jm[k] - js[k] for k in common if k[1] != "clean"]
    cm_multi = mean(jm[k] for k in common if k[1] == "clean")
    cm_single = mean(js[k] for k in common if k[1] == "clean")
    duel = {
        "n_conditions": len(common), "multi_wins": wins, "ties": ties,
        "losses": losses, "loss_detail": loss_detail,
        "mean_ndcg5_margin_all_conditions": mean(margins),
        "mean_ndcg5_margin_corrupted_only": mean(corrupted_margins),
        "clean_mean_ndcg5_multi": cm_multi,
        "clean_mean_ndcg5_single": cm_single,
        "clean_mean_ndcg5_margin": cm_multi - cm_single,
        "note": "duel = per-(subset,condition) raw ndcg@5 comparison over all 490 "
                "cells incl clean; the freeze context's '+0.0537 margin' is "
                "mean_ndcg5_margin_all_conditions",
    }

    h1 = {
        "definition": "overall_pt = 100*(mean R of A - mean R of B) over each "
                      "system's full corrupted grid (480 cells); defocus/motion pts "
                      "analogous within the named corruption",
        "colqwen2_minus_dse": pair(
            "vidore/colqwen2-v1.0", "MrLight/dse-qwen2-2b-mrl-v1", True,
            "MATCHED Qwen2-VL-2B backbone, multi vs single vector"),
        "colqwen2_minus_gme": pair(
            "vidore/colqwen2-v1.0", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", True,
            "MATCHED Qwen2-VL-2B backbone, multi vs single vector"),
        "jina_multi_minus_single": pair(
            "jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single",
            True, "PERFECTLY MATCHED same weights, multi vs single scoring - "
                  "cleanest H1 pair in fleet"),
        "jina_multi_vs_single_duel": duel,
        "non_matched_extras": {
            "colqwen25_minus_jina_single": pair(
                "vidore/colqwen2.5-v0.2", "jinaai/jina-embeddings-v4#single", False,
                "NON-MATCHED: both Qwen2.5-VL-3B-family but different "
                "training/params (3.75B vs 3.8B+LoRA)"),
            "qwen3emb_minus_ops_colqwen3": pair(
                "Qwen/Qwen3-VL-Embedding-2B", "OpenSearch-AI/Ops-Colqwen3-4B", False,
                "NON-MATCHED SIZES: 2B single vs 4.4B multi (same Qwen3-VL "
                "generation) - size confound, label clearly"),
        },
    }

    # ---------------- clean league
    league_rows = []
    for m in VIS12:
        per = {s: clean[(m, s)] for s in subs if (m, s) in clean}
        league_rows.append({"model": m, "n_subsets": len(per),
                            "mean_clean_ndcg5": mean(per.values()),
                            "per_subset": dict(sorted(per.items()))})
    league_rows.sort(key=lambda r: (-r["mean_clean_ndcg5"], r["model"]))
    ocr_league = []
    for m in OCRSYS:
        per = {s: clean_o[(m, s)] for s in subs if (m, s) in clean_o}
        ocr_league.append({"model": m, "n_subsets": len(per),
                           "mean_clean_ndcg5_over_available_subsets": mean(per.values()),
                           "per_subset": dict(sorted(per.items()))})
    subset_means = {s: mean(clean[(m, s)] for m in VIS12 if (m, s) in clean)
                    for s in subs}
    clean_league = {
        "visual12_ranked": league_rows,
        "subset_mean_clean_ndcg5_over_visual12": dict(sorted(subset_means.items())),
        "hardest_subset": min(subset_means.items(), key=lambda kv: kv[1])[0],
        "ocr_reference_rows_never_pooled_with_visual": ocr_league,
        "colSmol_note": "vidore/colSmol-256M has 5 pilot cells in the store and is "
                        "excluded from every table and aggregate",
    }

    # ---------------- mediation
    def med(pairs):
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]   # ssim
        zs = [p[2] for p in pairs]   # cer
        r_rc = pearson(xs, zs)
        r_rs = pearson(xs, ys)
        r_sc = pearson(ys, zs)
        return {"n": len(xs), "r_R_dCER": r_rc, "r_R_SSIM": r_rs,
                "r_SSIM_dCER": r_sc,
                "partial_R_SSIM_given_CER": partial(r_rs, r_rc, r_sc),
                "partial_R_CER_given_SSIM": partial(r_rc, r_rs, r_sc)}

    def triples(keys, Rmap):
        out = []
        unjoined = 0
        for k in sorted(keys):
            c = cal.get((k[2], k[3]))
            if not c:
                unjoined += 1
                continue
            out.append((Rmap[k], c["ssim"], c["cer"]))
        return out, unjoined

    k10 = [k for k in R if k[0] in VIS10]
    k12 = [k for k in R if k[0] in VIS12]
    t10, u10 = triples(k10, R)
    t12, u12 = triples(k12, R)
    to, uo = triples(list(R_o), R_o)
    mediation = {
        "definition": "cells joined to docs/calibration/calibration_table.csv on "
                      "(corruption, severity); dCER = held-out docTR cer_mean, SSIM "
                      "= ssim_mean; pooled Pearson over corrupted cells; partials "
                      "are first-order partial correlations",
        "visual10": dict(med(t10), unjoined_cells=u10),
        "visual12": dict(med(t12), unjoined_cells=u12,
                         note="all corrupted cells of the 12 systems (reduced "
                              "systems contribute s2/s4 only)"),
        "incl_ocr_visual10": dict(med(t10 + to), unjoined_cells=u10 + uo),
        "incl_ocr_visual12": dict(med(t12 + to), unjoined_cells=u12 + uo),
    }

    # ---------------- ocr
    ocr_counts = {}
    for m in OCRSYS:
        per_sub = {}
        for r in ocr_rows:
            if r["model_id"] == m:
                per_sub[r["subset"]] = per_sub.get(r["subset"], 0) + 1
        ocr_counts[m] = {"rows": sum(per_sub.values()),
                         "per_subset": dict(sorted(per_sub.items()))}
    tess_conds = {}
    for r in ocr_rows:
        if r["model_id"] == "ocr/bm25-tesseract":
            tess_conds.setdefault(r["subset"], set()).add(r["condition"])
    all49 = set(tess_conds["shiftproject"])
    energy_missing = sorted(all49 - tess_conds["syntheticdocqa_energy"])

    def ocr_ladder(model, corr):
        per_subset = {}
        for s in sorted(set(k[1] for k in R_o if k[0] == model)):
            lad = {}
            for sev in (1, 2, 3, 4):
                v = R_o.get((model, s, corr, sev))
                if v is not None:
                    lad["s%d" % sev] = v
            if lad:
                per_subset[s] = lad
        mean_lad = {}
        for sev in (1, 2, 3, 4):
            cells = [R_o[k] for k in R_o if k[0] == model and k[2] == corr
                     and k[3] == sev]
            if cells:
                mean_lad["s%d" % sev] = {"mean_R": mean(cells), "n": len(cells)}
        return {"mean_over_subsets": mean_lad, "per_subset_R": per_subset}

    def surya_rot_s4(model):
        cells = [R_o[k] for k in R_o if k[0] == model and k[2] == "rotation"
                 and k[3] == 4]
        return {"mean_R": mean(cells), "n": len(cells)}

    # tesseract-vs-surya matched corrupted pairs (same subset+condition, BM25 both)
    tess_map = {(k[1], "%s:%d" % (k[2], k[3])): R_o[k]
                for k in R_o if k[0] == "ocr/bm25-tesseract"}
    surya_map = {(k[1], "%s:%d" % (k[2], k[3])): R_o[k]
                 for k in R_o if k[0] == "ocr/bm25-surya"}
    bge_map = {(k[1], "%s:%d" % (k[2], k[3])): R_o[k]
               for k in R_o if k[0] == "ocr/bge-m3-surya"}
    matched = sorted(set(tess_map) & set(surya_map))
    diffs = [surya_map[k] - tess_map[k] for k in matched]
    matched_stats = {
        "n_matched_corrupted_pairs": len(matched),
        "subset_condition_breakdown": {
            s: sum(1 for k in matched if k[0] == s)
            for s in sorted(set(k[0] for k in matched))},
        "mean_R_tesseract": mean(tess_map[k] for k in matched),
        "mean_R_surya_bm25": mean(surya_map[k] for k in matched),
        "mean_R_diff_surya_minus_tesseract": mean(diffs),
        "surya_wins": sum(1 for d in diffs if d > 0),
        "ties": sum(1 for d in diffs if d == 0),
        "tesseract_wins": sum(1 for d in diffs if d < 0),
        "note": "engine-isolated: BM25 retrieval on both sides, only the OCR engine "
                "differs; pairs are every (subset, corrupted condition) present for "
                "both ocr/bm25-tesseract and ocr/bm25-surya",
        "bge_m3_surya_on_same_pairs": {
            "n": sum(1 for k in matched if k in bge_map),
            "mean_R": mean(bge_map[k] for k in matched if k in bge_map),
        },
    }

    # defocus-s4 pools (v1 'visual 0.582' recomputed on v2 scopes)
    def vis_pool(models, subsets=None):
        cells = [R[k] for k in R if k[0] in models and k[2] == "defocus_blur"
                 and k[3] == 4 and (subsets is None or k[1] in subsets)]
        return {"mean_R": mean(cells), "n": len(cells)}

    def ocr_pool(model, subsets=None):
        cells = [R_o[k] for k in R_o if k[0] == model and k[2] == "defocus_blur"
                 and k[3] == 4 and (subsets is None or k[1] in subsets)]
        return {"mean_R": mean(cells), "n": len(cells)}

    defocus_pools = {
        "note": "v1 draft cited visual-pool defocus-s4 mean R ~0.582 on the "
                "7-system partial burn; these are the frozen v2 recomputes. OCR "
                "pools are reported alongside but never averaged with visual.",
        "visual10_all_subsets": vis_pool(set(VIS10)),
        "visual12_all_subsets": vis_pool(set(VIS12)),
        "visual10_tesseract_panel_subsets": vis_pool(set(VIS10), set(TESS_PANEL)),
        "visual10_surya_panel_subsets": vis_pool(set(VIS10), set(SURYA_PANEL)),
        "bm25_tesseract": ocr_pool("ocr/bm25-tesseract"),
        "bm25_surya": ocr_pool("ocr/bm25-surya"),
        "bge_m3_surya": ocr_pool("ocr/bge-m3-surya"),
    }

    ocr_section = {
        "scoping": {
            "row_counts": ocr_counts,
            "tesseract_panel": "shiftproject/tatdqa/tabfquad/"
                               "syntheticdocqa_artificial_intelligence x49 conditions "
                               "+ syntheticdocqa_energy 47",
            "tesseract_energy_missing_conditions": energy_missing,
            "surya_panel": "6 subsets x25 conditions (clean + 12 corruptions x s{2,4}) "
                           "+ tabfquad 2 rows (clean, jpeg_compression:2)",
        },
        "tesseract_R_ladders": {
            "rotation": ocr_ladder("ocr/bm25-tesseract", "rotation"),
            "defocus_blur": ocr_ladder("ocr/bm25-tesseract", "defocus_blur"),
        },
        "surya_rotation_s4": {
            "ocr/bm25-surya": surya_rot_s4("ocr/bm25-surya"),
            "ocr/bge-m3-surya": surya_rot_s4("ocr/bge-m3-surya"),
        },
        "tesseract_vs_surya_matched_pairs": matched_stats,
        "defocus_s4_pools": defocus_pools,
    }

    # ---------------- dup disclosure
    dedup = json.load(open(DEDUP_REPORT, encoding="utf-8"))
    drifts = sorted(c["drift"] for c in dedup["dup_cells"])

    def pct_nearest_rank(sorted_vals, p):
        if not sorted_vals:
            return float("nan")
        idx = max(0, math.ceil(p / 100.0 * len(sorted_vals)) - 1)
        return sorted_vals[idx]

    policy = {}
    for c in dedup["dup_cells"]:
        policy[c["winner_rule"]] = policy.get(c["winner_rule"], 0) + 1
    drop_reasons = {}
    gaps = []
    for d in dedup["rows_dropped"]:
        drop_reasons[d["reason"]] = drop_reasons.get(d["reason"], 0) + 1
        if d.get("ndcg5") is not None and d.get("kept_value") is not None:
            gaps.append(abs(d["ndcg5"] - d["kept_value"]))
    dup_disclosure = {
        "sources": {
            "merge_report": "results/merged_v2/merge_report.json",
            "dedup_report": DEDUP_REPORT_REL,
            "dedup_report_durable_copy": "docs/paper/raw/merge_v2_dedup_report.json",
            "note": "merge_report.json carries the row-collapse counts but no drift "
                    "fields; drift/policy stats come from the merge-v2 dedup report "
                    "(copied into docs/paper/raw/ for durability)",
        },
        "duplicate_cells": dedup["dup_count"],
        "duplicate_copies_total": dedup["n_copies"],
        "unique_keys": dedup["n_keys"],
        "drift_ndcg5": {
            "max": dedup["dup_max_drift"],
            "p50_nearest_rank": pct_nearest_rank(drifts, 50),
            "p90_nearest_rank": pct_nearest_rank(drifts, 90),
            "n_zero_drift": sum(1 for d in drifts if d == 0),
            "n_nonzero_drift": sum(1 for d in drifts if d > 0),
        },
        "policy_splits_winner_rule": dict(sorted(policy.items())),
        "rows_dropped": {
            "count": len(dedup["rows_dropped"]),
            "reasons": dict(sorted(drop_reasons.items())),
            "max_abs_gap_to_kept_value": max(gaps) if gaps else None,
        },
        "matrices_pruned": dedup["n_matrices_pruned"],
        "merge_report_counts": {
            "rows_in": mrep["rows_in"], "rows_out": mrep["rows_out"],
            "rows_collapsed_identical": mrep["rows_collapsed_identical"],
            "rows_collapsed_unverified": mrep["rows_collapsed_unverified"],
            "conflicts": len(mrep["conflicts"]),
            "rows_synthesized_from_matrices":
                len(mrep["rows_synthesized_from_matrices"]),
            "per_input_rows_collapsed": {
                os.path.basename(i["label"]): i["rows_collapsed"]
                for i in mrep["inputs"]},
        },
    }

    # ---------------- template collapse pilot
    template_section = None
    if os.path.exists(TEMPLATE_SRC):
        tc = json.load(open(TEMPLATE_SRC, encoding="utf-8"))
        template_section = {
            "source_path": TEMPLATE_REL,
            "durable_copy": "docs/paper/template_collapse_pilot.json",
            "config": tc["config"],
            "retriever_condition_summaries": {
                m: {"scoring": d["scoring"], "conditions": d["conditions"]}
                for m, d in tc["retrievers"].items()},
            "headline": {
                "colmodernvbert_clean_acc": tc["retrievers"]["colmodernvbert"]
                    ["conditions"]["clean"]["overall"]["acc"],
                "colmodernvbert_defocus_s2_acc": tc["retrievers"]["colmodernvbert"]
                    ["conditions"]["defocus_s2"]["overall"]["acc"],
                "colmodernvbert_defocus_s4_acc": tc["retrievers"]["colmodernvbert"]
                    ["conditions"]["defocus_s4"]["overall"]["acc"],
                "colmodernvbert_jpeg_s4_acc": tc["retrievers"]["colmodernvbert"]
                    ["conditions"]["jpeg_s4"]["overall"]["acc"],
                "colmodernvbert_rotation_s4_acc": tc["retrievers"]["colmodernvbert"]
                    ["conditions"]["rotation_s4"]["overall"]["acc"],
                "dse_clean_acc": tc["retrievers"]["dse"]["conditions"]["clean"]
                    ["overall"]["acc"],
                "chance_acc": tc["config"]["chance_acc"],
            },
            "dse_verification": {
                "verdict": "GENUINE - pipeline healthy, result stands "
                           "(DSE_VERIFICATION.md, 2026-07-13 adversarial "
                           "re-verification)",
                "quoted_not_recomputed": True,
                "dse_clean_acc_vs_chance_binomial_p": 0.097,
                "company_augmented_crossfamily_acc": 1.0,
                "within_family_cosine_mean": 0.998129,
                "cross_family_cosine_mean": 0.954995,
                "source": TEMPLATE_VERIF_REF,
            },
            "n_per_query_rows_in_source": len(tc.get("per_query", [])),
        }
    else:
        flags.append("TEMPLATE_COLLAPSE_PILOT_NOT_FOUND: durable in-repo copy "
                     + TEMPLATE_REL + " is missing - section set to null")

    canonical = {
        "_readme": "DocRobust FREEZE canonical numbers. Regenerate with "
                   "scratchpad/freeze/build_canonical.py; every number derives from "
                   "the immutable merged_v2 store (sha256 in provenance). Floats "
                   "rounded to 6 decimals; the paper rounds further.",
        "provenance": provenance,
        "headline_drops": headline,
        "min_R": min_r,
        "monotonicity": monotonicity,
        "overall_mean_R": overall_mean_r,
        "capacity": capacity,
        "h1_contrasts": h1,
        "clean_league": clean_league,
        "mediation": mediation,
        "ocr": ocr_section,
        "dup_disclosure": dup_disclosure,
        "template_collapse_pilot": template_section,
    }

    # EXTEND (v2.0.0): appended as a single new top-level section; every
    # freeze section above is left byte-identical (asserted in main()).
    canonical["extend"] = build_extend(all_rows, rows, vis_rows, ocr_rows,
                                       clean, R, raw, clean_o, R_o, raw_o,
                                       subs, corrs, h1)

    # REGISTERED (builder v3 layer, canonical v1.2.0): the §4.4/§4.5
    # pre-registered PER-QUERY inference, computed from the persisted fp16
    # score matrices (see build_registered.py). Appended as one new top-level
    # section; base + extend stay byte-identical (guard in main() now
    # protects them all). Canonical v1.3.0 adds registered.hard_slice inside
    # it; the rest of "registered" is frozen too (APPENDABLE_PATHS).
    from build_registered import build_registered
    canonical["registered"] = build_registered(
        all_rows, R, raw, clean, R_o, raw_o, clean_o, subs, corrs, canonical,
        load_cal_ext(),
        {"VIS10": VIS10, "REDUCED": REDUCED, "VIS12": VIS12,
         "OCRSYS": OCRSYS, "PILOT": PILOT, "FAMILY": FAMILY,
         "FAMILIES": FAMILIES, "BELOW_FLOOR_TYPES": BELOW_FLOOR_TYPES,
         "H1_PAIRS": H1_PAIRS, "MCE_BASE": MCE_BASE, "MCE_FLOOR": MCE_FLOOR,
         "TESS_PANEL": TESS_PANEL, "OCR_COMMON_PANEL": OCR_COMMON_PANEL})

    # V1_1 (builder v4.0, canonical v2.0.0, 2026-09-30): the v1.1 results
    # (Campaign A, the author's checks, the clean-JPEG control) as one new
    # top-level section built by the sibling module build_v11.py. Every
    # earlier section stays byte-identical (guard in main()).
    from build_v11 import build_v11
    canonical["v1_1"] = build_v11(R, load_cal_ext(), {"VIS10": VIS10}, canonical)

    # PS0_EXPLORATORY (builder v4.1, canonical v2.1.0, 2026-10-17): the four
    # zero-GPU exploratory analyses of PS-0 on the frozen store, from their
    # committed result files (build_ps0.py). Every earlier section stays
    # byte-identical (guard in main()).
    from build_ps0 import build_ps0
    canonical["ps0_exploratory"] = build_ps0(REPO)

    # FACTCHECK_2026_10 (builder v4.1): small values recomputed from primary
    # files for the 2026-10-17 fact check of the long paper (build_factcheck.py).
    from build_factcheck import build_factcheck
    canonical["factcheck_2026_10"] = build_factcheck(REPO, VIS10, VIS12)

    # RISKCHECK_2026_10 (builder v4.2, canonical v2.2.0, 2026-10-17): the values
    # a correction of the long paper cites after the 2026-10-17 risk check, from
    # jpeg_path_check.json and the "v1_1" section above (build_riskcheck.py).
    # Every earlier section stays byte-identical (guard in main()).
    from build_riskcheck import build_riskcheck
    canonical["riskcheck_2026_10"] = build_riskcheck(REPO, canonical, VIS10, VIS12)

    mediation_file = {
        "_readme": "DocRobust FREEZE mediation numbers - identical to the "
                   "'mediation' section of canonical_numbers.json; regenerate with "
                   "scratchpad/freeze/build_canonical.py",
        "provenance": {
            "store_path": provenance["store_path"],
            "store_sha256": store_sha,
            "store_rows": len(all_rows),
            "generated_utc": latest_ts,
            "calibration_table": "docs/calibration/calibration_table.csv",
        },
        "mediation": mediation,
    }

    return canonical, mediation_file, store_sha, flags


# ============================================================================
# EXTEND (builder v2.0.0) — out-of-canonical statistics for the [MATRIX]
# placeholders and the §4.4 pre-registered protocol. Everything below reads the
# SAME frozen store / calibration table; it only APPENDS a new top-level
# "extend" section. No existing freeze section is touched (asserted in main()).
# ============================================================================
BUILDER_VERSION = "2.0.0"          # v1 = freeze; v2 adds the 'extend' section
EXTEND_VERSION = "1.1.0"

FAMILY = {
    "brightness": "photometric", "contrast": "photometric",
    "rotation": "geometric", "perspective": "geometric",
    "resolution_loss": "geometric",
    "jpeg_compression": "compression", "pixelate": "compression",
    "defocus_blur": "blur", "motion_blur": "blur",
    "ink_bleed": "physical", "shadow_lighting": "physical",
    "bad_photocopy": "physical",
}
FAMILIES = ["photometric", "geometric", "compression", "blur", "physical"]
BELOW_FLOOR_TYPES = sorted(set(FAMILY) - {"defocus_blur", "motion_blur",
                                          "ink_bleed"})
H1_PAIRS = [
    ("colqwen2_minus_dse", "vidore/colqwen2-v1.0",
     "MrLight/dse-qwen2-2b-mrl-v1"),
    ("colqwen2_minus_gme", "vidore/colqwen2-v1.0",
     "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"),
    ("jina_multi_minus_single", "jinaai/jina-embeddings-v4#multi",
     "jinaai/jina-embeddings-v4#single"),
]
MCE_BASE = "ocr/bm25-tesseract"
MCE_FLOOR = 0.25
SIGNFLIP_EPS = 1e-12
BOOT_B = 10000
BOOT_B_MCE = 2000
OCR_COMMON_PANEL = ["syntheticdocqa_artificial_intelligence", "tatdqa"]


def seed_from(label):
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def boot_draws(label, n, B):
    import random as _random
    rng = _random.Random(seed_from(label))
    return [[rng.randrange(n) for _ in range(n)] for _ in range(B)]


def pct_ci(vals):
    """Percentile 95% CI, nearest-rank on the sorted bootstrap values."""
    s = sorted(vals)
    B = len(s)
    lo = s[max(0, math.ceil(0.025 * B) - 1)]
    hi = s[max(0, math.ceil(0.975 * B) - 1)]
    return [lo, hi]


def signflip_p(d):
    """Exact two-sided sign-flip permutation over all 2^n subset sign
    patterns; p = share of patterns with |mean| >= |observed| - 1e-12."""
    n = len(d)
    t_obs = mean(d)
    total = 1 << n
    thr = abs(t_obs) - SIGNFLIP_EPS
    cnt = 0
    for mask in range(total):
        tot = 0.0
        for j in range(n):
            tot += d[j] if (mask >> j) & 1 else -d[j]
        if abs(tot / n) >= thr:
            cnt += 1
    return t_obs, cnt / total, total


def holm_adjust(pmap, m):
    """Holm step-down adjusted p-values with family size m (missing family
    members count toward m but contribute no p)."""
    items = sorted(pmap.items(), key=lambda kv: (kv[1], kv[0]))
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def bh_fdr(pmap):
    items = sorted(pmap.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    q, prev = {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        prev = min(prev, p * m / (i + 1))
        q[k] = prev
    return q


def lin_solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / p
                for cc in range(col, n + 1):
                    M[r][cc] -= f * M[col][cc]
    return [M[i][n] / M[i][i] for i in range(n)]


def ols_fit(X, y):
    k = len(X[0])
    XtX = [[0.0] * k for _ in range(k)]
    Xty = [0.0] * k
    for row, yy in zip(X, y):
        for a in range(k):
            Xty[a] += row[a] * yy
            for b2 in range(k):
                XtX[a][b2] += row[a] * row[b2]
    beta = lin_solve(XtX, Xty)
    my = mean(y)
    sse = sst = 0.0
    for row, yy in zip(X, y):
        pred = sum(bb * v for bb, v in zip(beta, row))
        sse += (yy - pred) ** 2
        sst += (yy - my) ** 2
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    return beta, r2, len(y)


def slope_1234(ys, xs):
    """OLS slope of ys against xs (closed form)."""
    mx, my = mean(xs), mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def load_cal_ext():
    out = {}
    with open(CAL, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                sev = int(row["severity"])
            except (ValueError, TypeError):
                continue
            out[(row["corruption"], sev)] = {
                "ssim": float(row["ssim_mean"]),
                "ms_ssim": float(row["ms_ssim_mean"]),
                "cer": float(row["cer_mean"])}
    return out


def build_extend(all_rows, rows, vis_rows, ocr_rows, clean, R, raw,
                 clean_o, R_o, raw_o, subs, corrs, h1_frozen):
    eflags = []
    cal = load_cal_ext()

    # ------------------------------------------------ 1. family means (§1 site 1)
    def fam_table(models, sevs):
        per_fam = {}
        for fam in FAMILIES:
            fam_corrs = sorted(c for c in corrs if FAMILY[c] == fam)
            cells = [R[k] for k in sorted(R) if k[0] in models
                     and k[3] in sevs and FAMILY[k[2]] == fam]
            by_sev = {}
            for s in sorted(sevs):
                cs = [R[k] for k in sorted(R) if k[0] in models
                      and k[3] == s and FAMILY[k[2]] == fam]
                by_sev["s%d" % s] = {"mean_R": mean(cs),
                                     "mean_rel_drop_pct": 100 * (1 - mean(cs)),
                                     "n": len(cs)}
            per_model = {}
            for m in sorted(models):
                cs = [R[k] for k in sorted(R) if k[0] == m and k[3] in sevs
                      and FAMILY[k[2]] == fam]
                per_model[m] = mean(cs)
            per_fam[fam] = {"corruptions": fam_corrs, "mean_R": mean(cells),
                            "mean_rel_drop_pct": 100 * (1 - mean(cells)),
                            "n_cells": len(cells), "by_severity": by_sev,
                            "per_model_mean_R": per_model}
        return per_fam

    family_means = {
        "definition": "mean R (and 100*(1-R)) over (model,subset,corruption,"
                      "severity) cells grouped by the five corruption "
                      "families; family map is the locked v1.0 taxonomy",
        "family_map": {c: FAMILY[c] for c in sorted(FAMILY)},
        "visual10_all_severities": fam_table(set(VIS10), (1, 2, 3, 4)),
        "visual12_s24": fam_table(set(VIS12), (2, 4)),
    }

    # ------------------------------------------------ 2. league with CIs (§5.4 site 16)
    def league_block(models, sevs, label):
        ms = sorted(models)
        st = {}
        for m in ms:
            for sub in subs:
                rr, dd, n = [], [], 0
                for c in corrs:
                    for s in sevs:
                        k = (m, sub, c, s)
                        if k in R:
                            rr.append(R[k])
                            dd.append(100 * (raw[k] - clean[(m, sub)]))
                            n += 1
                st[(m, sub)] = (mean(rr), mean(dd), n)
        draws = boot_draws("league|" + label, len(subs), BOOT_B)
        table = []
        for m in ms:
            Rs = [st[(m, sub)][0] for sub in subs]
            Ds = [st[(m, sub)][1] for sub in subs]
            bR = [mean(Rs[i] for i in d) for d in draws]
            bD = [mean(Ds[i] for i in d) for d in draws]
            table.append({
                "model": m, "macro_mean_R": mean(Rs),
                "macro_mean_R_ci95": pct_ci(bR),
                "macro_mean_dndcg5_pts": mean(Ds),
                "macro_mean_dndcg5_pts_ci95": pct_ci(bD),
                "n_cells": sum(st[(m, sub)][2] for sub in subs)})
        table.sort(key=lambda r: (-r["macro_mean_R"], r["model"]))
        fleet_sub = [mean(st[(m, sub)][0] for m in ms) for sub in subs]
        bF = [mean(fleet_sub[i] for i in d) for d in draws]
        return {"ranked": table,
                "fleet_macro_mean_R": mean(fleet_sub),
                "fleet_macro_mean_R_ci95": pct_ci(bF)}

    def ocr_league_rows():
        out = {}
        for m in OCRSYS:
            panel = sorted(set(k[1] for k in R_o if k[0] == m))
            st = {}
            for sub in panel:
                cells = [(R_o[k], 100 * (raw_o[k] - clean_o[(m, sub)]))
                         for k in sorted(R_o) if k[0] == m and k[1] == sub]
                st[sub] = (mean(x[0] for x in cells),
                           mean(x[1] for x in cells), len(cells))
            draws = boot_draws("league_ocr|" + m, len(panel), BOOT_B)
            Rs = [st[sub][0] for sub in panel]
            Ds = [st[sub][1] for sub in panel]
            bR = [mean(Rs[i] for i in d) for d in draws]
            bD = [mean(Ds[i] for i in d) for d in draws]
            out[m] = {"panel_subsets": panel,
                      "macro_mean_R": mean(Rs),
                      "macro_mean_R_ci95": pct_ci(bR),
                      "macro_mean_dndcg5_pts": mean(Ds),
                      "macro_mean_dndcg5_pts_ci95": pct_ci(bD),
                      "n_cells": sum(st[sub][2] for sub in panel),
                      "per_subset_mean_R": {sub: st[sub][0] for sub in panel}}
        return out

    league = {
        "definition": "per model: per-subset mean over corrupted cells of R "
                      "and of 100*(ndcg-clean), macro-averaged with equal "
                      "subset weight; 95% percentile bootstrap CIs from "
                      "10,000 subset-level resamples (shared draws within a "
                      "block). SUBSET-level resampling, not the "
                      "pre-registered within-subset query resampling "
                      "(per-query scores are not in the frozen store).",
        "visual10_all_severities": league_block(set(VIS10), (1, 2, 3, 4),
                                                "visual10_all"),
        "visual12_s24": league_block(set(VIS12), (2, 4), "visual12_s24"),
        "ocr_rows_never_pooled_with_visual": ocr_league_rows(),
    }

    # ------------------------------------------------ 3. strict monotonicity (§5.3 site 15)
    def mono_ext(models, mode):
        per = {}
        CI = SO = TOT = 0
        for m in sorted(models):
            sevs = (2, 4) if m in REDUCED else (1, 2, 3, 4)
            ci = so = tot = 0
            for s in subs:
                for c in corrs:
                    lad = [raw.get((m, s, c, v)) for v in sevs]
                    top = clean.get((m, s))
                    if any(v is None for v in lad) or top is None:
                        continue
                    tot += 1
                    seq = [top] + lad
                    if mode == "strict_noninc":
                        okc = all(seq[i + 1] <= seq[i]
                                  for i in range(len(seq) - 1))
                        oks = all(lad[i + 1] <= lad[i]
                                  for i in range(len(lad) - 1))
                    else:  # strictly decreasing
                        okc = all(seq[i + 1] < seq[i]
                                  for i in range(len(seq) - 1))
                        oks = all(lad[i + 1] < lad[i]
                                  for i in range(len(lad) - 1))
                    ci += okc
                    so += oks
            per[m] = {"clean_inclusive_pct": 100 * ci / tot,
                      "severity_only_pct": 100 * so / tot, "n_ladders": tot}
            CI += ci
            SO += so
            TOT += tot
        return {"clean_inclusive_pct": 100 * CI / TOT,
                "severity_only_pct": 100 * SO / TOT, "n_ladders": TOT,
                "per_model": per}

    monotonicity_strict = {
        "definition": "strict_noninc: every rung <= previous with ZERO "
                      "tolerance; strictly_decreasing: every rung < previous. "
                      "Same ladders as the frozen tol-0.01 section; the "
                      "frozen section stays the headline convention.",
        "visual10_strict_nonincreasing": mono_ext(VIS10, "strict_noninc"),
        "visual10_strictly_decreasing": mono_ext(VIS10, "strict_dec"),
        "visual12_mixed_strict_nonincreasing": mono_ext(VIS12,
                                                        "strict_noninc"),
        "visual12_mixed_strictly_decreasing": mono_ext(VIS12, "strict_dec"),
    }

    # ------------------------------------------------ 4. retr-mCE (§4.3; sites 2/17/23/24)
    def sys_maps(m):
        return (raw_o, clean_o) if m.startswith("ocr/") else (raw, clean)

    def mce_block(systems, sevs, panel, label):
        S_c = {c: [sub for sub in panel
                   if all((MCE_BASE, sub, c, s) in raw_o for s in sevs)]
               for c in corrs}
        A, B = {}, {}
        for m in systems:
            rmap, cmap = sys_maps(m)
            for c in corrs:
                for sub in S_c[c]:
                    if all((m, sub, c, s) in rmap for s in sevs):
                        A[(m, c, sub)] = sum(1 - rmap[(m, sub, c, s)]
                                             for s in sevs)
                        B[(m, c, sub)] = sum(cmap[(m, sub)]
                                             - rmap[(m, sub, c, s)]
                                             for s in sevs)
        T = {}
        for m in systems:
            for c in corrs:
                T[(m, c)] = [sub for sub in S_c[c] if (m, c, sub) in A]
        den_abs, den_rel, stable_abs, stable_rel = {}, {}, {}, {}
        per_sys = {}
        for m in sorted(systems):
            per_c = {}
            for c in corrs:
                tt = T[(m, c)]
                if not tt:
                    per_c[c] = None
                    continue
                da = mean(A[(MCE_BASE, c, sub)] for sub in tt)
                dr = mean(B[(MCE_BASE, c, sub)] for sub in tt)
                ce = mean(A[(m, c, sub)] for sub in tt) / da if da != 0 \
                    else float("nan")
                rce = mean(B[(m, c, sub)] for sub in tt) / dr if dr != 0 \
                    else float("nan")
                per_c[c] = {"ce": ce, "rel_ce": rce, "den_abs": da,
                            "den_rel": dr, "n_subsets": len(tt),
                            "stable_abs": da >= MCE_FLOOR,
                            "stable_rel": dr >= MCE_FLOOR}
            stab_a = sorted(c for c in corrs if per_c[c]
                            and per_c[c]["stable_abs"])
            stab_r = sorted(c for c in corrs if per_c[c]
                            and per_c[c]["stable_rel"])
            per_sys[m] = {"per_corruption": per_c,
                          "stable_abs_corruptions": stab_a,
                          "stable_rel_corruptions": stab_r,
                          "mce_stable": mean(per_c[c]["ce"] for c in stab_a),
                          "rel_mce_stable":
                              mean(per_c[c]["rel_ce"] for c in stab_r)
                              if stab_r else None}
        # full-ratio bootstrap: shared subset draws across systems and cells
        draws = boot_draws("mce|" + label, len(panel), BOOT_B_MCE)
        for m in sorted(systems):
            stab_a = per_sys[m]["stable_abs_corruptions"]
            stab_r = per_sys[m]["stable_rel_corruptions"]
            bm, br = [], []
            for dset in draws:
                drawn = [panel[i] for i in dset]

                def ce_star(c, M):
                    tt = T[(m, c)]
                    rs = [sub for sub in drawn if sub in tt]
                    if not rs:
                        rs = tt
                    db = mean(M[(MCE_BASE, c, sub)] for sub in rs)
                    if db == 0:
                        return None
                    return mean(M[(m, c, sub)] for sub in rs) / db

                va = [ce_star(c, A) for c in stab_a]
                va = [v for v in va if v is not None]
                if va:
                    bm.append(mean(va))
                if stab_r:
                    vr = [ce_star(c, B) for c in stab_r]
                    vr = [v for v in vr if v is not None]
                    if vr:
                        br.append(mean(vr))
            per_sys[m]["mce_stable_ci95"] = pct_ci(bm) if bm else None
            per_sys[m]["rel_mce_stable_ci95"] = pct_ci(br) if br else None
        ranked = sorted(((m, per_sys[m]["mce_stable"]) for m in per_sys),
                        key=lambda kv: (kv[1], kv[0]))
        return {"panel_subsets": list(panel), "severities": list(sevs),
                "league_ranked_by_mce": [
                    {"model": m, "mce_stable": v} for m, v in ranked],
                "per_system": per_sys}

    retr_mce = {
        "definition": "CE_c(f) = sum_s Emac_{f,c,s} / sum_s Emac_{b,c,s}, "
                      "Emac = macro-mean over panel subsets of (1 - ndcg@5), "
                      "b = ocr/bm25-tesseract; per-corruption denominator "
                      "floor 0.25 (below -> excluded from mce_stable, "
                      "flagged); relative variant substitutes excess error "
                      "over clean (clean - ndcg) on both sides, same 0.25 "
                      "floor on its own denominator. mCE = mean CE over the "
                      "system's stable corruptions. Baseline row included as "
                      "a sanity anchor (CE = 1 by construction). CIs: "
                      "full-ratio percentile bootstrap, 2,000 subset-level "
                      "resamples, one shared draw per subset across cells "
                      "and systems; stability flags frozen at full-sample "
                      "values.",
        "full_ladder_visual10_tesseract_panel": mce_block(
            VIS10 + [MCE_BASE], (1, 2, 3, 4), TESS_PANEL, "full_v10"),
        "s24_visual12_tesseract_panel": mce_block(
            VIS12 + [MCE_BASE], (2, 4), TESS_PANEL, "s24_v12"),
        "s24_ocr_vs_visual_common_panel": mce_block(
            VIS12 + OCRSYS, (2, 4), OCR_COMMON_PANEL, "s24_common"),
    }
    eflags.append(
        "RETR_MCE_SCOPE: the Tesseract-BM25 denominator exists only on the "
        "5-subset panel (energy missing shadow_lighting s3/s4 -> that "
        "corruption's macro uses 4 subsets); the league is computed on that "
        "panel, not all 10 subsets. The OCR-vs-visual mCE league shares only "
        "2 panel subsets (synthAI, tatdqa) -> its CIs are near-degenerate.")
    eflags.append(
        "RETR_MCE_DEFINITION_CHOICE: the stated formula is implemented "
        "literally (macro error over subsets first, then the severity-summed "
        "ratio). A per-subset-ratio-then-macro variant would differ; the "
        "floor language ('conditions with sum_s E_b < 0.25') matches the "
        "implemented macro-first reading. 'Same floor' for the relative "
        "variant is read as 0.25 applied to the relative denominator.")

    # ------------------------------------------------ 5. confirmatory H1 + Holm (§4.4/§5.4 site 18)
    confirm = {}
    pmap = {}
    for name, a, b in H1_PAIRS:
        keys = sorted(k for k in R if k[0] == a
                      and (b, k[1], k[2], k[3]) in R)
        d_R, d_N = [], []
        for sub in subs:
            ks = [k for k in keys if k[1] == sub]
            d_R.append(mean(100 * (R[k] - R[(b, k[1], k[2], k[3])])
                            for k in ks))
            d_N.append(mean(100 * (raw[k] - raw[(b, k[1], k[2], k[3])])
                            for k in ks))
        t_obs, p, nperm = signflip_p(d_R)
        tN, pN, _ = signflip_p(d_N)
        draws = boot_draws("h1|" + name, len(subs), BOOT_B)
        bR = [mean(d_R[i] for i in dd) for dd in draws]
        bN = [mean(d_N[i] for i in dd) for dd in draws]
        pmap[name] = p
        confirm[name] = {
            "a": a, "b": b, "n_matched_cells": len(keys),
            "effect_R_pt": t_obs, "effect_R_pt_ci95": pct_ci(bR),
            "p_two_sided_signflip": p,
            "effect_dndcg5_pt": tN, "effect_dndcg5_pt_ci95": pct_ci(bN),
            "p_two_sided_signflip_dndcg5": pN,
            "per_subset_paired_delta_R_pt": {
                sub: d_R[i] for i, sub in enumerate(subs)},
        }
        frozen_pt = h1_frozen[name]["overall_pt"]
        if abs(t_obs - frozen_pt) > 1e-9:
            raise SystemExit("extend H1 %s effect %r != frozen overall_pt %r"
                             % (name, t_obs, frozen_pt))
    adj = holm_adjust(pmap, 4)
    for name in pmap:
        confirm[name]["p_holm_m4"] = adj[name]
        confirm[name]["reject_at_fwer05"] = adj[name] <= 0.05
    confirmatory = {
        "definition": "frozen confirmatory family (4 members): the three H1 "
                      "matched-backbone contrasts below + the H3 "
                      "targeted-minus-background contrast. Statistic: "
                      "macro-averaged paired per-subset mean Delta-R in pts "
                      "(equals the frozen h1_contrasts overall_pt on these "
                      "balanced grids; Delta-nDCG@5 variant alongside). p: "
                      "exact two-sided sign-flip permutation over all 1,024 "
                      "subset sign patterns. Holm step-down run with the "
                      "FROZEN family size m=4; the H3 member is not "
                      "computable from the frozen store (needs score-matrix "
                      "re-composition), so its slot is vacant - conservative.",
        "contrasts": confirm,
        "h3_member": {"status": "NOT COMPUTABLE from the frozen cell-level "
                                "store; requires the persisted score "
                                "matrices for targeted/background/mixed-rho "
                                "re-composition (kept in the Holm family "
                                "size as a vacant slot)"},
    }
    eflags.append(
        "H3_NOT_COMPUTABLE: the pre-registered confirmatory H3 contrast "
        "(targeted vs background corruption) and the mixed-rho curve need "
        "score-matrix re-composition; the frozen store holds only "
        "cell-level metrics. Holm was run with family size m=4 (slot kept).")
    eflags.append(
        "PERMUTATION_INSTEAD_OF_QUERY_BOOTSTRAP: the pre-registered "
        "instrument (10,000 WITHIN-subset query resamples; per-query OLS "
        "severity slopes) cannot run from the frozen store (no per-query "
        "rows). Deterministic substitutes: exact subset-level sign-flip "
        "permutation (2^10 patterns) for p-values and subset-level "
        "percentile bootstrap for CIs. This is a protocol deviation and is "
        "disclosed in extend_provenance.")
    eflags.append(
        "TWO_SIDED_VS_DIRECTIONAL: §4.4 calls the confirmatory contrasts "
        "directional but fixes a two-sided sign-flip p; two-sided is "
        "reported (conservative). colqwen2_minus_dse is negative-direction.")

    # ------------------------------------------------ 6. exploratory BH-FDR (§4.4)
    grid = {}
    gp = {}
    for m in VIS12:
        sevs = (2, 4) if m in REDUCED else (1, 2, 3, 4)
        for fam in FAMILIES:
            fam_c = sorted(c for c in corrs if FAMILY[c] == fam)
            for s in sevs:
                d = []
                for sub in subs:
                    d.append(mean(100 * (raw[(m, sub, c, s)]
                                         - clean[(m, sub)]) for c in fam_c))
                t_obs, p, _ = signflip_p(d)
                key = "%s|%s|s%d" % (m, fam, s)
                gp[key] = p
                grid[key] = {"effect_dndcg5_pt": t_obs, "p": p}
    slopes = {}
    sp = {}
    for name, a, b in H1_PAIRS:
        for fam in FAMILIES:
            fam_c = sorted(c for c in corrs if FAMILY[c] == fam)
            d = []
            for sub in subs:
                diffs = []
                for c in fam_c:
                    ya = [raw[(a, sub, c, s)] for s in (1, 2, 3, 4)]
                    yb = [raw[(b, sub, c, s)] for s in (1, 2, 3, 4)]
                    diffs.append(100 * (slope_1234(ya, [1, 2, 3, 4])
                                        - slope_1234(yb, [1, 2, 3, 4])))
                d.append(mean(diffs))
            t_obs, p, _ = signflip_p(d)
            key = "slope|%s|%s" % (name, fam)
            sp[key] = p
            slopes[key] = {"effect_slope_diff_pt_per_step": t_obs, "p": p}
    allp = dict(gp)
    allp.update(sp)
    q = bh_fdr(allp)
    for key in grid:
        grid[key]["q_bh"] = q[key]
        grid[key]["significant_q05"] = q[key] <= 0.05
    for key in slopes:
        slopes[key]["q_bh"] = q[key]
        slopes[key]["significant_q05"] = q[key] <= 0.05
    trend = {}
    tp_ = {}
    for c in corrs:
        d = []
        for sub in subs:
            per_m = []
            for m in VIS10:
                ys = [raw[(m, sub, c, s)] for s in (1, 2, 3, 4)]
                per_m.append(100 * slope_1234(ys, [1, 2, 3, 4]))
            d.append(mean(per_m))
        t_obs, p, _ = signflip_p(d)
        tp_[c] = p
        trend[c] = {"mean_slope_pt_per_step": t_obs, "p": p}
    tq = bh_fdr(tp_)
    for c in trend:
        trend[c]["q_bh"] = tq[c]
        trend[c]["significant_q05"] = tq[c] <= 0.05
    exploratory = {
        "definition": "BH-FDR q=0.05 over ONE exploratory family of 235 "
                      "tests: the 220-cell family x model x severity grid "
                      "(visual12; reduced systems at s2/s4 only; statistic = "
                      "macro-over-subsets mean Delta-nDCG@5 in pts pooled "
                      "over the family's corruptions, tested against zero by "
                      "exact subset sign-flip) + 15 per-family severity-"
                      "slope comparisons on the three H1 pairs (paired "
                      "per-subset OLS-slope differences, pts per severity "
                      "step). The 12 per-corruption severity-trend tests "
                      "(§5.3) are reported separately with BH within their "
                      "own set (their family membership is not specified in "
                      "§4.4 - flagged).",
        "n_tests_bh_family": len(allp),
        "family_model_severity_grid": {k: grid[k] for k in sorted(grid)},
        "h1_per_family_severity_slope_comparisons":
            {k: slopes[k] for k in sorted(slopes)},
        "per_corruption_severity_trend_visual10":
            {c: trend[c] for c in sorted(trend)},
    }
    eflags.append(
        "EXPLORATORY_FAMILY_ENUMERATION: §4.4's exploratory family is "
        "enumerated loosely ('the full family x model x severity contrast "
        "grid ... and every cross-system comparison outside the "
        "confirmatory set'). Implemented as the 220 grid tests + 15 slope "
        "comparisons (one BH family, 235 tests). The 12 severity-trend "
        "tests are BH-corrected within their own set; §4.4 does not assign "
        "them a family.")

    # ------------------------------------------------ 7. H2 regression (§4.4/§5.4 sites 9/19)
    def cells_for(models, use_ocr=False):
        out = []
        Rm = R_o if use_ocr else R
        rm = raw_o if use_ocr else raw
        cm = clean_o if use_ocr else clean
        for k in sorted(Rm):
            if k[0] not in models:
                continue
            cc = cal.get((k[2], k[3]))
            if not cc:
                continue
            out.append((k, rm[k] - cm[(k[0], k[1])], cc))
        return out

    def reg_block(cells):
        y = [c[1] for c in cells]
        Xc = [[1.0, c[2]["cer"]] for c in cells]
        beta, r2, n = ols_fit(Xc, y)
        r_cer = pearson([c[2]["cer"] for c in cells], y)
        Xm = [[1.0, c[2]["cer"], c[2]["ssim"], c[2]["ms_ssim"]]
              for c in cells]
        beta_m, r2_m, _ = ols_fit(Xm, y)
        return {
            "n": n,
            "bivariate": {"slope_dndcg_per_unit_cer": beta[1],
                          "slope_pts_per_unit_cer": 100 * beta[1],
                          "intercept": beta[0], "pearson_r": r_cer,
                          "r2": r2},
            "multiple_cer_ssim_msssim": {
                "coef_cer": beta_m[1], "coef_ssim": beta_m[2],
                "coef_ms_ssim": beta_m[3], "intercept": beta_m[0],
                "r2": r2_m},
        }

    vis10_cells = cells_for(set(VIS10))
    vis12_cells = cells_for(set(VIS12))
    ocr_cells_all = cells_for(set(OCRSYS), use_ocr=True)
    per_sys_slopes = {}
    for m in VIS12:
        cs = cells_for({m})
        per_sys_slopes[m] = {
            "slope_pts_per_unit_cer": 100 * ols_fit(
                [[1.0, c[2]["cer"]] for c in cs],
                [c[1] for c in cs])[0][1],
            "pearson_r": pearson([c[2]["cer"] for c in cs],
                                 [c[1] for c in cs]),
            "n": len(cs)}
    for m in OCRSYS:
        cs = cells_for({m}, use_ocr=True)
        per_sys_slopes[m] = {
            "slope_pts_per_unit_cer": 100 * ols_fit(
                [[1.0, c[2]["cer"]] for c in cs],
                [c[1] for c in cs])[0][1],
            "pearson_r": pearson([c[2]["cer"] for c in cs],
                                 [c[1] for c in cs]),
            "n": len(cs)}

    def ocr_contrast(ocr_model):
        okeys = sorted((k[1], k[2], k[3]) for k in R_o if k[0] == ocr_model)
        oset = set(okeys)
        panel = sorted(set(k[0] for k in okeys))
        cells = []
        for (sub, c, s) in okeys:
            cc = cal.get((c, s))
            if not cc:
                continue
            cells.append((sub, raw_o[(ocr_model, sub, c, s)]
                          - clean_o[(ocr_model, sub)], cc["cer"], 1.0))
        for m in VIS10:
            for k in sorted(R):
                if k[0] != m or (k[1], k[2], k[3]) not in oset:
                    continue
                cc = cal.get((k[2], k[3]))
                if not cc:
                    continue
                cells.append((k[1], raw[k] - clean[(m, k[1])],
                              cc["cer"], 0.0))
        X = [[1.0, c[2], c[3]] for c in cells]
        y = [c[1] for c in cells]
        beta, r2, n = ols_fit(X, y)
        gap_sub = []
        for sub in panel:
            yo = [c[1] for c in cells if c[0] == sub and c[3] == 1.0]
            yv = [c[1] for c in cells if c[0] == sub and c[3] == 0.0]
            gap_sub.append(100 * (mean(yo) - mean(yv)))
        # per-subset Gram matrices for the b2 bootstrap
        grams = {}
        for sub in panel:
            XtX = [[0.0] * 3 for _ in range(3)]
            Xty = [0.0] * 3
            for c in cells:
                if c[0] != sub:
                    continue
                row = [1.0, c[2], c[3]]
                for a2 in range(3):
                    Xty[a2] += row[a2] * c[1]
                    for b3 in range(3):
                        XtX[a2][b3] += row[a2] * row[b3]
            grams[sub] = (XtX, Xty)
        draws = boot_draws("h2ocr|" + ocr_model, len(panel), BOOT_B)
        b2s, gaps = [], []
        for dd in draws:
            XtX = [[0.0] * 3 for _ in range(3)]
            Xty = [0.0] * 3
            for i in dd:
                gx, gy = grams[panel[i]]
                for a2 in range(3):
                    Xty[a2] += gy[a2]
                    for b3 in range(3):
                        XtX[a2][b3] += gx[a2][b3]
            try:
                b2s.append(lin_solve(XtX, Xty)[2])
            except ZeroDivisionError:
                pass
            gaps.append(mean(gap_sub[i] for i in dd))
        return {
            "matched_panel_subsets": panel, "n_cells": n,
            "n_ocr_cells": sum(1 for c in cells if c[3] == 1.0),
            "n_visual_cells": sum(1 for c in cells if c[3] == 0.0),
            "unadjusted_macro_gap_pts_ocr_minus_visual": mean(gap_sub),
            "unadjusted_gap_ci95": pct_ci(gaps),
            "cer_controlled_ocr_coef_pts": 100 * beta[2],
            "cer_controlled_ocr_coef_pts_ci95":
                [100 * v for v in pct_ci(b2s)],
            "cer_coef_pts": 100 * beta[1], "r2": r2,
            "note": "OLS Delta-nDCG@5 ~ 1 + heldout_dCER + is_ocr on "
                    "matched (subset, corruption, severity) cells; positive "
                    "is_ocr coefficient = the OCR row loses LESS than the "
                    "visual fleet at matched held-out character error.",
        }

    h2_regression = {
        "definition": "H2 observational regression: per-cell Delta-nDCG@5 "
                      "(corrupted - clean, raw fraction) on held-out docTR "
                      "cer_mean joined on (corruption, severity); pixel "
                      "covariates (grayscale SSIM, MS-SSIM) entered "
                      "alongside in the multiple fit. Reported "
                      "observationally, never causally.",
        "visual10": reg_block(vis10_cells),
        "visual12": reg_block(vis12_cells),
        "visual10_plus_ocr": reg_block(vis10_cells + ocr_cells_all),
        "per_system_slopes": {m: per_sys_slopes[m]
                              for m in sorted(per_sys_slopes)},
        "ocr_vs_visual_cer_controlled": {
            "ocr/bm25-tesseract": ocr_contrast("ocr/bm25-tesseract"),
            "ocr/bm25-surya": ocr_contrast("ocr/bm25-surya"),
            "ocr/bge-m3-surya": ocr_contrast("ocr/bge-m3-surya"),
        },
    }

    # ------------------------------------------------ 8. MDE proxy (§5.2 site 13)
    nq = {}
    for r in rows:
        nq.setdefault(r["subset"], set()).add(r["n_queries"])
    for sub in nq:
        if len(nq[sub]) != 1:
            eflags.append("N_QUERIES_INCONSISTENT for %s: %s"
                          % (sub, sorted(nq[sub])))
    mde = {}
    for sub in subs:
        vals = []
        for m in VIS10:
            for c in BELOW_FLOOR_TYPES:
                vals.append(100 * (raw[(m, sub, c, 4)] - clean[(m, sub)]))
        mu = mean(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
        p95 = sorted(abs(v) for v in vals)[
            max(0, math.ceil(0.95 * len(vals)) - 1)]
        mde[sub] = {"n_queries": sorted(nq[sub])[0], "n_cells": len(vals),
                    "mean_dndcg5_pts": mu, "sd_pts": sd,
                    "p95_abs_pts": p95,
                    "single_cell_95_halfwidth_pts": 1.96 * sd}
    mde_proxy = {
        "definition": "DESCRIPTIVE PROXY, NOT the pre-registered MDE: the "
                      "pre-registered per-subset minimum detectable effect "
                      "needs per-query score variance, absent from the "
                      "frozen cell-level store. Proxy: per subset, the "
                      "spread of Delta-nDCG@5 (pts) over the 90 cells "
                      "(visual10 x the 9 below-detection-floor corruption "
                      "types) at severity 4, with query counts for the "
                      "floor-scales-with-1/sqrt(n) narrative.",
        "below_floor_types": BELOW_FLOOR_TYPES,
        "per_subset": {sub: mde[sub] for sub in sorted(mde)},
    }
    eflags.append(
        "MDE_IS_PROXY: per-subset MDE as pre-registered (per-query "
        "bootstrap) is not computable from the frozen store; a labeled "
        "descriptive noise-floor proxy is provided instead.")

    # ------------------------------------------------ 9. OCR-vs-visual league (§4.4 item 1; sites 3/6/7/12/25)
    def ocr_vs_visual(ocr_model):
        okeys = sorted((k[1], k[2], k[3]) for k in R_o if k[0] == ocr_model)
        by_fs = {}
        for fam in FAMILIES:
            for s in (1, 2, 3, 4):
                cells = [(sub, c, s) for (sub, c, ss) in okeys
                         if ss == s and FAMILY[c] == fam]
                if not cells:
                    continue
                o_R = mean(R_o[(ocr_model, sub, c, s)]
                           for (sub, c, s2) in cells)
                o_D = mean(100 * (raw_o[(ocr_model, sub, c, s)]
                                  - clean_o[(ocr_model, sub)])
                           for (sub, c, s2) in cells)
                v_R = mean(mean(R[(m, sub, c, s)] for m in VIS10)
                           for (sub, c, s2) in cells)
                v_D = mean(mean(100 * (raw[(m, sub, c, s)]
                                       - clean[(m, sub)]) for m in VIS10)
                           for (sub, c, s2) in cells)
                by_fs.setdefault(fam, {})["s%d" % s] = {
                    "ocr_mean_R": o_R, "visual10_macro_mean_R": v_R,
                    "ocr_mean_dndcg5_pts": o_D,
                    "visual10_mean_dndcg5_pts": v_D, "n_cells": len(cells)}
        per_type = {}
        n_ge = 0
        for c in sorted(set(c for (_, c, _) in okeys)):
            cells = [(sub, c, s) for (sub, cc, s) in okeys if cc == c]
            o_R = mean(R_o[(ocr_model, sub, cc, s)]
                       for (sub, cc, s) in cells)
            v_R = mean(mean(R[(m, sub, cc, s)] for m in VIS10)
                       for (sub, cc, s) in cells)
            per_type[c] = {"ocr_mean_R": o_R, "visual10_macro_mean_R": v_R,
                           "diff_ocr_minus_visual": o_R - v_R,
                           "n_cells": len(cells)}
            if o_R >= v_R:
                n_ge += 1
        return {"per_family_by_severity": by_fs,
                "per_type_pooled_severities": per_type,
                "n_types_ocr_ge_visual": n_ge,
                "n_types_total": len(per_type),
                "matched_cells_note": "visual side = visual10 macro over "
                                      "the IDENTICAL (subset, corruption, "
                                      "severity) cells the OCR row ran"}

    ocr_vs_visual_league = {
        "definition": "head-to-head R and Delta-nDCG@5 per corruption "
                      "family across severities, each OCR row against the "
                      "visual10 macro on identically matched cells; OCR "
                      "never pooled with visual. Full-severity ladder "
                      "anchored on ocr/bm25-tesseract (5-subset panel); "
                      "Surya rows contribute s2/s4 on their 6-subset panel "
                      "(+ tabfquad jpeg:2 only).",
        "ocr/bm25-tesseract": ocr_vs_visual("ocr/bm25-tesseract"),
        "ocr/bm25-surya": ocr_vs_visual("ocr/bm25-surya"),
        "ocr/bge-m3-surya": ocr_vs_visual("ocr/bge-m3-surya"),
    }

    # ------------------------------------------------ 10. throughput (§4.1 site 5)
    def med(vals):
        s = sorted(vals)
        n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    thr = {}
    for m in sorted(set(r["model_id"] for r in rows)):
        rr = [r for r in rows if r["model_id"] == m
              and r.get("pages_per_second") is not None]
        if rr:
            thr[m] = {"n_rows_with_measurement": len(rr),
                      "median_pages_per_second":
                          med([r["pages_per_second"] for r in rr]),
                      "median_embed_seconds":
                          med([r["embed_seconds"] for r in rr]),
                      "max_vram_peak_gb":
                          max(r["vram_peak_gb"] for r in rr)}
        else:
            thr[m] = {"n_rows_with_measurement": 0,
                      "median_pages_per_second": None,
                      "median_embed_seconds": None,
                      "max_vram_peak_gb": None}
    throughput = {
        "definition": "per-system throughput measured on the store rows "
                      "that carry live encode timings (rows recomputed "
                      "from persisted matrices carry none). COVERAGE IS "
                      "UNEVEN - disclose n alongside any use.",
        "per_model": thr,
    }
    eflags.append(
        "THROUGHPUT_COVERAGE_UNEVEN: pages_per_second is present on 3,778 "
        "of 5,952 rows; gme and colqwen2 have n=2 measured rows, "
        "ocr/bm25-tesseract has none. The [MATRIX: W5' fleet throughput "
        "table] can only be filled with these per-row medians plus an "
        "explicit n disclosure.")

    # ------------------------------------------------ not computable from the store
    eflags.append(
        "NOT_COMPUTABLE_FROM_FROZEN_STORE: (a) token-level MaxSim "
        "answer-region drift figure (§5.2) - needs persisted patch-level "
        "similarity maps; (b) synthetic-to-real rank correlation on "
        "RVL-CDIP/Tobacco3482 (§6.3) - eval-only sets have no rows in the "
        "store; (c) H3 targeted/background/mixed-rho quantities (§4.5/§5.4) "
        "- need score-matrix re-composition; (d) H4 items are out of scope "
        "by instruction.")

    extend = {
        "extend_provenance": {
            "extend_version": EXTEND_VERSION,
            "builder_version": BUILDER_VERSION,
            "source": "identical frozen store + calibration table as the "
                      "freeze sections; no new inputs",
            "bootstrap_spec": {
                "rng": "CPython random.Random(seed) (Mersenne Twister)",
                "seed": "int(first 8 hex chars of sha256(label), 16); "
                        "labels: 'league|<block>', 'league_ocr|<model>', "
                        "'mce|<block>', 'h1|<contrast>', 'h2ocr|<model>'",
                "draw": "per resample: [rng.randrange(n_subsets) for _ in "
                        "range(n_subsets)], resamples drawn sequentially",
                "ci": "percentile nearest-rank: lo = sorted[ceil(.025*B)-1]"
                      ", hi = sorted[ceil(.975*B)-1]",
                "B": {"default": BOOT_B, "mce_full_ratio": BOOT_B_MCE},
                "sign_flip": "exact enumeration of all 2^n_subsets sign "
                             "patterns; two-sided p = share with |mean| >= "
                             "|observed| - 1e-12",
            },
            "resampling_unit_deviation":
                "all CIs/p-values resample or permute SUBSETS (n=10, or the "
                "stated panel); the pre-registered within-subset per-query "
                "machinery is not runnable from the frozen cell-level store",
        },
        "family_means": family_means,
        "league_with_cis": league,
        "monotonicity_strict": monotonicity_strict,
        "retr_mce": retr_mce,
        "confirmatory_holm": confirmatory,
        "exploratory_bh_fdr": exploratory,
        "h2_regression": h2_regression,
        "mde_proxy": mde_proxy,
        "ocr_vs_visual_league": ocr_vs_visual_league,
        "throughput": throughput,
        "_extend_flags": eflags,
    }
    return extend


# ----------------------------------------------------------------------------- checks
def assert_expected(c, flags):
    """Judge-verified expected values (2026-07-25 adversarial audit)."""
    errs = []

    def chk(name, got, want, tol):
        if got is None or abs(got - want) > tol:
            errs.append("%s: got %r want %r (tol %r)" % (name, got, want, tol))

    hd = c["headline_drops"]
    chk("defocus_s4_visual10",
        hd["visual10_full_table"]["defocus_blur"]["s4"]["mean_rel_drop_pct"],
        44.6, 0.06)
    assert hd["visual10_full_table"]["defocus_blur"]["s4"]["n"] == 100, "n!=100"
    chk("defocus_s4_visual12",
        hd["visual12_s24_table"]["defocus_blur"]["s4"]["mean_rel_drop_pct"],
        42.6, 0.06)
    assert hd["visual12_s24_table"]["defocus_blur"]["s4"]["n"] == 120, "n12!=120"
    expected_rank = ["defocus_blur", "motion_blur", "ink_bleed", "pixelate",
                     "rotation", "resolution_loss", "contrast", "perspective",
                     "brightness", "jpeg_compression", "shadow_lighting",
                     "bad_photocopy"]
    got_rank = [x["corruption"] for x in hd["s4_ranking_visual10"]]
    if got_rank != expected_rank:
        errs.append("s4 ranking mismatch: %s" % got_rank)
    for x, want in zip(hd["s4_ranking_visual10"],
                       [44.6, 20.1, 12.0, 3.5, 3.1, 2.2, 2.0, 1.8, 1.8, 0.4, 0.2, 0.1]):
        chk("rank:" + x["corruption"], x["mean_rel_drop_pct"], want, 0.06)
    if hd["n_corruptions_below_5pct_s4_visual10"] != 9:
        errs.append("below5pct != 9")
    if hd["n_corruptions_below_4pct_s4_visual10"] != 9:
        errs.append("below4pct != 9")

    g = c["min_R"]["global_visual12"]
    chk("min_R", g["R"], 0.0792, 0.00006)
    if not (g["model"] == "ModernVBERT/colmodernvbert" and g["subset"] == "tatdqa"
            and g["condition"] == "defocus_blur:4"):
        errs.append("min_R cell mismatch: %r" % g)

    mo = c["monotonicity"]
    chk("mono_v10_ci", mo["visual10"]["clean_inclusive_pct"], 84.8, 0.05)
    chk("mono_v10_so", mo["visual10"]["severity_only_pct"], 90.2, 0.05)
    assert mo["visual10"]["n_ladders"] == 1200, "mono n != 1200"
    chk("mono_v12_ci", mo["visual12_mixed_ladders"]["clean_inclusive_pct"], 86.0, 0.05)
    chk("mono_v12_so", mo["visual12_mixed_ladders"]["severity_only_pct"], 91.7, 0.05)
    assert mo["visual12_mixed_ladders"]["n_ladders"] == 1440, "mono n12 != 1440"

    cap = c["capacity"]
    chk("spread", cap["spread_pts"], 6.5, 0.05)
    top = cap["league_ranked"][0]
    bot = cap["league_ranked"][-1]
    if top["model"] != "nvidia/llama-nemotron-colembed-vl-3b-v2":
        errs.append("capacity top != nemotron")
    chk("nemotron_meanR", top["mean_R_s24"], 0.9824, 0.00006)
    if bot["model"] != "ModernVBERT/colmodernvbert":
        errs.append("capacity bottom != colmodernvbert")
    chk("cmv_meanR", bot["mean_R_s24"], 0.9175, 0.00006)
    chk("r_size", cap["r_meanR_size"], 0.53, 0.005)
    chk("r_multivec", cap["r_meanR_multivec"], -0.23, 0.005)

    h1 = c["h1_contrasts"]
    chk("h1_dse", h1["colqwen2_minus_dse"]["overall_pt"], -0.013, 0.0006)
    chk("h1_gme", h1["colqwen2_minus_gme"]["overall_pt"], 0.469, 0.0006)
    chk("h1_jina", h1["jina_multi_minus_single"]["overall_pt"], 0.117, 0.0006)
    duel = h1["jina_multi_vs_single_duel"]
    if not (duel["n_conditions"] == 490 and duel["multi_wins"] == 487
            and duel["losses"] == 3 and duel["ties"] == 0):
        errs.append("duel record mismatch: %r" % {k: duel[k] for k in
                    ("n_conditions", "multi_wins", "losses", "ties")})
    chk("duel_margin", duel["mean_ndcg5_margin_all_conditions"], 0.0537, 0.00006)

    med = c["mediation"]
    chk("med_v10_cer", med["visual10"]["r_R_dCER"], -0.574, 0.0006)
    chk("med_v10_ssim", med["visual10"]["r_R_SSIM"], 0.257, 0.0006)
    chk("med_v10_pssim", med["visual10"]["partial_R_SSIM_given_CER"], -0.249, 0.0006)
    chk("med_v10_pcer", med["visual10"]["partial_R_CER_given_SSIM"], -0.572, 0.0006)
    assert med["visual10"]["n"] == 4800, "mediation n != 4800"
    chk("med_inclocr", med["incl_ocr_visual10"]["r_R_dCER"], -0.535, 0.0006)

    expected_league = [
        ("nvidia/llama-nemotron-colembed-vl-3b-v2", 0.9088),
        ("OpenSearch-AI/Ops-Colqwen3-4B", 0.9080),
        ("TomoroAI/tomoro-colqwen3-embed-8b", 0.8983),
        ("jinaai/jina-embeddings-v4#multi", 0.8908),
        ("vidore/colqwen2-v1.0", 0.8834),
        ("vidore/colqwen2.5-v0.2", 0.8789),
        ("Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", 0.8657),
        ("MrLight/dse-qwen2-2b-mrl-v1", 0.8516),
        ("vidore/colpali-v1.3", 0.8369),
        ("jinaai/jina-embeddings-v4#single", 0.8365),
        ("ModernVBERT/colmodernvbert", 0.8057),
        ("Qwen/Qwen3-VL-Embedding-2B", 0.7857),
    ]
    got_league = c["clean_league"]["visual12_ranked"]
    for (em, ev), row in zip(expected_league, got_league):
        if row["model"] != em:
            errs.append("league order: got %s want %s" % (row["model"], em))
            break
        chk("league:" + em, row["mean_clean_ndcg5"], ev, 0.00006)

    if errs:
        for e in errs:
            print("EXPECTED-VALUE MISMATCH:", e)
        raise SystemExit("FAILED %d judge-verified expected-value checks" % len(errs))
    print("All judge-verified expected values match.")


# ----------------------------------------------------------------------------- main
def main():
    backups = []
    canonical, mediation_file, store_sha, flags = build()
    canonical = round6(canonical)
    mediation_file = round6(mediation_file)

    assert_expected(canonical, flags)

    # FREEZE guard (v3.1): every pre-existing section on disk — the base freeze
    # sections, "extend" (v1.1.0) AND "registered" (v1.2.0) — must be
    # value-identical; APPENDABLE_PATHS (registered.hard_slice, v1.3.0) is the
    # only permitted addition (and, once written, must itself reproduce
    # identically on re-runs — determinism is verified by the byte-identical
    # re-run check).
    # The guard always reads the COMMITTED file (REF_CANONICAL), even when
    # DOCROBUST_PAPER_OUT_DIR redirects the outputs. Provenance path labels
    # (PROVENANCE_PATH_LABELS) are compared separately: they are input-location
    # strings, not numbers.
    if os.path.exists(REF_CANONICAL):
        prev = json.load(open(REF_CANONICAL, encoding="utf-8"))
        protected = list(prev)
        prev_cmp = strip_appendable(strip_path_labels(prev))
        cur_cmp = strip_appendable(strip_path_labels(round6(canonical)))
        changed = [k for k in protected if k in cur_cmp
                   and prev_cmp[k] != cur_cmp[k]]
        missing = [k for k in protected if k not in canonical]
        if changed or missing:
            raise SystemExit("FREEZE SECTIONS CHANGED: changed=%r missing=%r"
                             % (changed, missing))
        print("freeze-section guard: %d pre-existing sections unchanged "
              "(permitted additions: %s)"
              % (len(protected),
                 ", ".join(".".join(p) for p in APPENDABLE_PATHS)))
        relabelled = ["/".join(keys) for keys in PROVENANCE_PATH_LABELS
                      if _get_path(prev, keys) != _get_path(canonical, keys)]
        if relabelled:
            print("freeze-section guard: provenance path labels differ from "
                  "the committed file (strings only, no numbers): %r"
                  % relabelled)

    if flags:
        canonical["_flags"] = flags

    canonical_bytes = (json.dumps(canonical, indent=1) + "\n").encode("utf-8")
    mediation_bytes = (json.dumps(mediation_file, indent=1) + "\n").encode("utf-8")

    os.makedirs(OUT_DIR, exist_ok=True)
    backup_if_needed(OUT_CANONICAL, backups, canonical_bytes)
    backup_if_needed(OUT_MEDIATION, backups, mediation_bytes)

    with open(OUT_CANONICAL, "wb") as f:
        f.write(canonical_bytes)
    with open(OUT_MEDIATION, "wb") as f:
        f.write(mediation_bytes)

    print("store_sha256:", store_sha)
    print("backups:", backups)
    print("flags:", flags)
    for p in (OUT_CANONICAL, OUT_MEDIATION):
        print("wrote %s sha256=%s" % (p, sha256_file(p)))
    for p in (TEMPLATE_SRC, DEDUP_REPORT):
        if os.path.exists(p):
            print("input %s sha256=%s" % (p, sha256_file(p)))
    public_inputs.finish()


if __name__ == "__main__":
    main()
