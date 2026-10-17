"""DocRobust REGISTERED per-query inference — builder module for canonical v1.2.0
(+ the v1.3.0 hard-slice block).

Imported by build_canonical.py (builder v3 layer). Computes the §4.4/§4.5
pre-registered per-query statistical protocol from the persisted fp16 score
matrices in results/merged_v2/matrices/ and appends ONE new top-level section
"registered" to canonical_numbers.json. Every pre-existing section (base freeze
+ extend v1.1.0) is left byte-identical — build_canonical.py's guard now
protects them all.

Canonical v1.3.0 (builder 3.1.0, 2026-09-26) adds ONE block,
registered.hard_slice: the league statistic on condition slices where damage
makes pages hard to read (slice L = held-out docTR dCER >= 0.10 minus the
whole-page warps, derived from docs/calibration/type_severity_dcer.csv and
asserted), R at defocus_blur:4, and slice L on the two table subsets — with
the SAME shared per-subset bootstrap draws as the league (no new random
numbers). Every v1.2.0 leaf, including the rest of "registered", stays
byte-identical (guard in build_canonical.main). The slice is a post-hoc
presentation choice and is labelled as such.

Registered spec implemented here (draft_v0.md §4.4, verbatim anchors):
  - "paired bootstrap (macro-averaged paired Δ, 10,000 within-subset resamples,
    percentile 95% CIs, two-sided sign-flip permutation p with +1 smoothing)"
    — resampling unit = QUERY, stratified within subsets (the pre-registered
    instrument the extend section could not run from the cell-level store).
  - retr-mCE uncertainty: "full-ratio bootstrap (2,000 resamples, one shared
    draw per subset across cells and systems)" — here one shared QUERY draw
    per subset.
  - "per-subset minimum detectable effect" — computed from per-query paired
    Δ(corrupted − clean) variance (replaces the labeled descriptive proxy).
  - Holm step-down at FWER 0.05 over the frozen confirmatory family (m = 4):
    the three H1 matched-backbone contrasts + the H3 targeted-minus-background
    contrast (§4.5) — H3 is now COMPUTED (score-matrix re-composition), so the
    previously vacant slot is filled.

Backbone: per-query nDCG@5 for every (model, subset, condition) cell, computed
from the frozen fp16 matrices with exact trec_eval semantics (score desc, ties
docid DESCENDING, linear gain, 1/log2(rank+1) discount) and validated
BIT-EXACTLY against every metrics.ndcg@5 value in the frozen store. Cached
under data_cache/perquery_cache/ (gitignored; DOCROBUST_PQ_CACHE_DIR relocates
it); cache content is a pure deterministic function of the frozen matrices, so
builds with a warm cache, a cold cache, or a relocated cache are byte-identical
(the provenance labels always name the default location).

Paths: resolved from the repository root (two directories above this file).
Environment overrides for a clean checkout, where the two inputs below are
gitignored and fetched separately:
  DOCROBUST_MATRICES_DIR   fp16 score matrices (default results/merged_v2/matrices)
  DOCROBUST_CORPORA_DIR    qrels/corpora root   (default data_cache/corpora)
  DOCROBUST_PQ_CACHE_DIR   per-query cache root (default data_cache/perquery_cache)

Determinism: all randomness from numpy PCG64 Generators seeded by
int(sha256(label)[:8], 16) — the same label→seed derivation rule the extend
section documents; labels are enumerated in registered_provenance. Matmuls,
sorts and reductions are deterministic on a fixed BLAS build, so repeated
builds are byte-identical.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os

import numpy as np

import public_inputs

# Every path is resolved from the repository root (two directories above this
# file); env overrides let a clean checkout point at fetched copies of the
# gitignored inputs and relocate the regenerable per-query cache.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir, os.pardir)).replace("\\", "/")
MATS = (os.environ.get("DOCROBUST_MATRICES_DIR")
        or REPO + "/results/merged_v2/matrices").replace("\\", "/")
CORP = (os.environ.get("DOCROBUST_CORPORA_DIR")
        or REPO + "/data_cache/corpora").replace("\\", "/")
# Per-query nDCG cache: a pure deterministic function of the frozen matrices,
# regenerated on a cold start. Default location is repo-local and gitignored
# (data_cache/); DOCROBUST_PQ_CACHE_DIR relocates it. The provenance labels
# (*_LABEL) always name the default location, so output bytes never depend on
# where the cache happens to live.
PQ_CACHE_REL = "data_cache/perquery_cache"
CACHE_ROOT = (os.environ.get("DOCROBUST_PQ_CACHE_DIR")
              or REPO + "/" + PQ_CACHE_REL).replace("\\", "/")
PQ_DIR = CACHE_ROOT + "/perquery"
H3_DIR = CACHE_ROOT + "/perquery_h3"
PQ_DIR_LABEL = PQ_CACHE_REL + "/perquery"
H3_DIR_LABEL = PQ_CACHE_REL + "/perquery_h3"

REGISTERED_VERSION = "1.2.0"
REGISTERED_BUILDER_VERSION = "3.0.0"
PQ_CACHE_VERSION = "pq-1"
H3_CACHE_VERSION = "h3-1"

B_BOOT = 10000          # registered per-query bootstrap resamples
B_MCE = 2000            # registered full-ratio bootstrap resamples (mCE)
B_FLIP = 10000          # Monte-Carlo sign-flip permutations (+1 smoothing)
EPS = 1e-12
Z_975 = 1.959964        # z_{0.975} (two-sided alpha = 0.05), 6dp constant
Z_80 = 0.841621         # z_{0.80} (power 0.80), 6dp constant
T_975_DF9 = 2.262157    # t_{0.975, df=9} for the 10-subset cluster CI, 6dp

H3_RHOS = (0.1, 0.25, 0.5)
H3_MIXED_SEVS = (2, 4)
H3_MIXED_REPS = 3
MSSSIM_SAT_MIN = 0.93   # type is "MS-SSIM-saturated" iff min over s1..s4 >= this
MCE_FLOORS = (0.15, 0.25, 0.35)

# Hard slice (canonical v1.3.0, builder 3.1.0; presentation chosen 2026-09-26
# after the v1.0 results). Slice L is DERIVED from the held-out calibration at
# build time and asserted equal to the list stated before the build.
HARD_SLICE_VERSION = "1.3.0"
HARD_SLICE_BUILDER_VERSION = "3.1.0"
DCER_CSV_REL = "docs/calibration/type_severity_dcer.csv"
DEDUP_REPORT_REL = "docs/paper/raw/merge_v2_dedup_report.json"
HARD_DCER_MIN = 0.10
WHOLE_PAGE_WARPS = ("perspective", "rotation")
HARD_SLICE_EXPECTED = ("defocus_blur:3", "defocus_blur:4", "ink_bleed:4",
                       "motion_blur:3", "motion_blur:4", "pixelate:4",
                       "resolution_loss:4")
HARDEST_SINGLE = "defocus_blur:4"
TABLE_SUBSETS = ("tabfquad", "tatdqa")


# --------------------------------------------------------------------- helpers
def _slug(model_id):
    return model_id.replace("/", "__")


def _cond_file(cond):
    if cond == "clean":
        return "clean"
    c, s = cond.split(":")
    return "%s_s%s" % (c, s)


def _sev_of(cond):
    return None if cond == "clean" else int(cond.split(":")[1])


def _corr_of(cond):
    return None if cond == "clean" else cond.split(":")[0]


def _seed(label):
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def _gen(label):
    return np.random.Generator(np.random.PCG64(_seed(label)))


def boot_W(subset, n_q, B, kind):
    """(n_q, B) float64 multinomial resample counts — one stratified
    within-subset query bootstrap draw per column."""
    g = _gen("registered|%s|%s" % (kind, subset))
    counts = g.multinomial(n_q, np.full(n_q, 1.0 / n_q), size=B)
    return counts.T.astype(np.float64)


def flip_Z(label, n_q, B):
    """(n_q, B) float64 of 0/1 label-swap indicators for sign-flip perms."""
    return _gen(label).integers(0, 2, size=(n_q, B)).astype(np.float64)


def pct_ci(v):
    """Percentile 95% CI, nearest-rank on sorted values (extend convention)."""
    s = np.sort(np.asarray(v, dtype=np.float64))
    n = s.size
    lo = s[max(0, math.ceil(0.025 * n) - 1)]
    hi = s[max(0, math.ceil(0.975 * n) - 1)]
    return [float(lo), float(hi)]


def mc_p(tstars, t_obs):
    """Two-sided Monte-Carlo permutation p with +1 smoothing (§4.4)."""
    cnt = int(np.sum(np.abs(tstars) >= abs(t_obs) - EPS))
    return (1 + cnt) / (len(tstars) + 1)


def holm_adjust(pmap, m):
    items = sorted(pmap.items(), key=lambda kv: (kv[1], kv[0]))
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def pearson_np(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xd = x - x.mean()
    yd = y - y.mean()
    den = math.sqrt(float(xd @ xd)) * math.sqrt(float(yd @ yd))
    return float(xd @ yd) / den if den > 0 else float("nan")


def partial_r(rxy, rxz, ryz):
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


# ------------------------------------------------------- per-query backbone
def _load_gold(subset):
    gold = {}
    with open(os.path.join(CORP, subset, "qrels.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold.setdefault(r["qid"], {})[r["image_id"]] = r["rel"]
    return gold


def _canonical_matrix(base_path):
    """fp16 matrix -> float64 reindexed to (sorted qids) x (sorted docids)."""
    with np.load(base_path + ".npz") as z:
        S = z["scores"].astype(np.float64)
    sc = json.loads(open(base_path + ".json", encoding="utf-8").read())
    qids, docids = sc["qids"], sc["docids"]
    if S.shape != (len(qids), len(docids)):
        raise SystemExit("registered: matrix shape mismatch at %s" % base_path)
    qo = sorted(range(len(qids)), key=lambda i: qids[i])
    do = sorted(range(len(docids)), key=lambda j: docids[j])
    S = S[np.ix_(qo, do)]
    return S, [qids[i] for i in qo], [docids[j] for j in do]


def _gold_idx(subset, qids, docids):
    """Gold column per query (single-gold rel=1 fast path; loud otherwise)."""
    gold = _load_gold(subset)
    dpos = {d: j for j, d in enumerate(docids)}
    idx = np.empty(len(qids), dtype=np.int64)
    for i, q in enumerate(qids):
        g = gold.get(q)
        if g is None or len(g) != 1 or next(iter(g.values())) != 1:
            raise SystemExit(
                "registered backbone: subset %s query %s violates the "
                "single-gold rel=1 structure — generic nDCG path required" %
                (subset, q))
        d = next(iter(g))
        if d not in dpos:
            raise SystemExit("registered backbone: gold doc %s of %s not in "
                             "matrix docids (%s)" % (d, q, subset))
        idx[i] = dpos[d]
    return idx


def _nd5_from_scores(S, g_idx):
    """Per-query nDCG@5, exact trec_eval semantics for single-gold rel=1:
    rank = 1 + #{j != g: s_j > s_g or (s_j == s_g and docid_j > docid_g)};
    docids ascending in columns, so docid_j > docid_g  <=>  j > g."""
    n_q, n_d = S.shape
    ar = np.arange(n_q)
    gs = S[ar, g_idx]
    gt = (S > gs[:, None]).sum(axis=1)          # own column compares False
    cols = np.arange(n_d)
    eq_hi = ((S == gs[:, None]) & (cols[None, :] > g_idx[:, None])).sum(axis=1)
    rank = (1 + gt + eq_hi).astype(np.float64)
    return np.where(rank <= 5.0, 1.0 / np.log2(rank + 1.0), 0.0)


def ensure_perquery_cache(all_rows):
    """{(model_id, subset): {conds, cond_index, qids, nd (n_cond, n_q)}} for
    every cell in the frozen store; built from the matrices, cached as npz."""
    index = {}
    for r in all_rows:
        index.setdefault((r["model_id"], r["subset"]), set()).add(r["condition"])
    data = {}
    gold_cache = {}
    for (mid, sub) in sorted(index):
        conds = sorted(index[(mid, sub)])
        cdir = os.path.join(PQ_DIR, _slug(mid))
        os.makedirs(cdir, exist_ok=True)
        path = os.path.join(cdir, sub + ".npz")
        entry = None
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                if (str(z["version"]) == PQ_CACHE_VERSION
                        and list(z["conds"]) == conds):
                    entry = {"conds": conds, "qids": list(z["qids"]),
                             "nd": z["nd"].astype(np.float64)}
        if entry is None:
            nd_rows, qids_ref = [], None
            for cond in conds:
                base = os.path.join(MATS, _slug(mid), sub, _cond_file(cond))
                S, qids, docids = _canonical_matrix(base)
                key = (sub, tuple(docids))
                if key not in gold_cache:
                    gold_cache[key] = _gold_idx(sub, qids, docids)
                if qids_ref is None:
                    qids_ref = qids
                elif qids != qids_ref:
                    raise SystemExit("registered: qid mismatch across "
                                     "conditions for %s/%s" % (mid, sub))
                nd_rows.append(_nd5_from_scores(S, gold_cache[key]))
            nd = np.vstack(nd_rows)
            np.savez_compressed(path, version=PQ_CACHE_VERSION,
                                conds=np.array(conds), qids=np.array(qids_ref),
                                nd=nd)
            entry = {"conds": conds, "qids": qids_ref, "nd": nd}
        entry["cond_index"] = {c: i for i, c in enumerate(entry["conds"])}
        data[(mid, sub)] = entry
    return data


def validate_backbone(data, all_rows):
    """Assert mean(per-query nDCG@5) reproduces every store metric bit-exactly."""
    worst = 0.0
    for r in all_rows:
        e = data[(r["model_id"], r["subset"])]
        got = float(np.mean(e["nd"][e["cond_index"][r["condition"]]]))
        d = abs(got - r["metrics"]["ndcg@5"])
        worst = max(worst, d)
    if worst > 1e-12:
        raise SystemExit("registered backbone validation FAILED: max "
                         "|mean(per-query) - store ndcg@5| = %r" % worst)
    return worst


# ------------------------------------------------------------ H3 composition
def ensure_h3_cache(mid, sub, conds, include_mixed):
    """Targeted / background per-query nDCG@5 (+ mixed-rho per-cell means)
    composed from the FROZEN clean + corrupted matrices (§4.5 [OPEN] decided:
    frozen matrices, no BM25 recompute — see registered_provenance)."""
    cdir = os.path.join(H3_DIR, _slug(mid))
    os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, sub + ".npz")
    corr_conds = sorted(c for c in conds if c != "clean")
    mix_conds = ([c for c in corr_conds if _sev_of(c) in H3_MIXED_SEVS]
                 if include_mixed else [])
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            if (str(z["version"]) == H3_CACHE_VERSION
                    and list(z["conds"]) == corr_conds
                    and list(z["mix_conds"]) == mix_conds):
                return {"conds": corr_conds, "t": z["t"].astype(np.float64),
                        "b": z["b"].astype(np.float64),
                        "mix_conds": mix_conds,
                        "mix": z["mix"].astype(np.float64)}
    base_clean = os.path.join(MATS, _slug(mid), sub, "clean")
    Sc, qids, docids = _canonical_matrix(base_clean)
    g = _gold_idx(sub, qids, docids)
    n_q, n_d = Sc.shape
    ar = np.arange(n_q)
    cols = np.arange(n_d)
    gs_clean = Sc[ar, g]

    def _rank_nd(comp, gsv, own_excluded):
        gt = (comp > gsv[:, None]).sum(axis=1)
        if own_excluded:                       # gold column holds a competitor
            gt = gt - (comp[ar, g] > gsv)      # value that must not count
        eq_hi = ((comp == gsv[:, None]) & (cols[None, :] > g[:, None])).sum(axis=1)
        rank = (1 + gt + eq_hi).astype(np.float64)
        return np.where(rank <= 5.0, 1.0 / np.log2(rank + 1.0), 0.0)

    t_rows, b_rows = [], []
    mix_means = np.zeros((len(mix_conds), len(H3_RHOS), H3_MIXED_REPS))
    mix_pos = {c: i for i, c in enumerate(mix_conds)}
    for cond in corr_conds:
        Sx, qids2, docids2 = _canonical_matrix(
            os.path.join(MATS, _slug(mid), sub, _cond_file(cond)))
        if qids2 != qids or docids2 != docids:
            raise SystemExit("registered H3: id mismatch %s/%s/%s"
                             % (mid, sub, cond))
        gs_corr = Sx[ar, g]
        # targeted: gold pages corrupted, distractors clean
        t_rows.append(_rank_nd(Sc, gs_corr, own_excluded=True))
        # background: distractors corrupted, gold clean
        b_rows.append(_rank_nd(Sx, gs_clean, own_excluded=True))
        if cond in mix_pos:
            corr, sev = _corr_of(cond), _sev_of(cond)
            for ri, rho in enumerate(H3_RHOS):
                k = int(round(rho * n_d))
                for rep in range(H3_MIXED_REPS):
                    lab = ("registered|h3mix|%s|%s|s%d|rho%s|rep%d"
                           % (sub, corr, sev, rho, rep))
                    pick = _gen(lab).choice(n_d, size=k, replace=False)
                    msk = np.zeros(n_d, dtype=bool)
                    msk[pick] = True
                    Su = np.where(msk[None, :], Sx, Sc)
                    nd_m = _rank_nd(Su, Su[ar, g], own_excluded=False)
                    mix_means[mix_pos[cond], ri, rep] = float(np.mean(nd_m))
    t = np.vstack(t_rows) if t_rows else np.zeros((0, n_q))
    b = np.vstack(b_rows) if b_rows else np.zeros((0, n_q))
    np.savez_compressed(path, version=H3_CACHE_VERSION,
                        conds=np.array(corr_conds), t=t, b=b,
                        mix_conds=np.array(mix_conds, dtype="U40"),
                        mix=mix_means)
    return {"conds": corr_conds, "t": t, "b": b,
            "mix_conds": mix_conds, "mix": mix_means}


# -------------------------------------------------- hard slice (v1.3.0)
def derive_legibility_slice(core_types):
    """Slice L from the held-out calibration: every core-type condition whose
    docTR dCER (s<k>_mean_dcer in DCER_CSV_REL) is >= HARD_DCER_MIN, minus the
    whole-page warps; asserted equal to HARD_SLICE_EXPECTED."""
    path = REPO + "/" + DCER_CSV_REL
    # Recorded hash checked against the committed file (public_inputs.py).
    sha = public_inputs.input_sha256(
        DCER_CSV_REL, ("registered", "hard_slice", "slice_L_derivation", "source_sha256"))
    dcer = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for s in (1, 2, 3, 4):
                dcer["%s:%d" % (row["corruption"], s)] = float(
                    row["s%d_mean_dcer" % s])
    absent = sorted(t for t in core_types if "%s:1" % t not in dcer)
    if absent:
        raise SystemExit("hard slice: core types missing from %s: %r"
                         % (DCER_CSV_REL, absent))
    passing = sorted(c for c in dcer if _corr_of(c) in core_types
                     and dcer[c] >= HARD_DCER_MIN)
    warps = [c for c in passing if _corr_of(c) in WHOLE_PAGE_WARPS]
    conds = [c for c in passing if _corr_of(c) not in WHOLE_PAGE_WARPS]
    if tuple(conds) != HARD_SLICE_EXPECTED:
        raise SystemExit("hard slice: derived slice %r != expected %r"
                         % (conds, list(HARD_SLICE_EXPECTED)))
    return {"conditions": conds,
            "dcer": {c: dcer[c] for c in conds},
            "warps_dropped": {c: dcer[c] for c in warps},
            "non_core_rows_ignored": sorted({_corr_of(c) for c in dcer}
                                            - set(core_types)),
            "sha256": sha}


def _dropped_clean_ndcg5():
    """{(model, subset): {nDCG@5 of each clean copy the v2 merge DROPPED as a
    non-winning duplicate}} from the durable in-repo dedup report."""
    with open(REPO + "/" + DEDUP_REPORT_REL, encoding="utf-8") as f:
        rep = json.load(f)
    out = {}
    for r in rep.get("rows_dropped", []):
        m, sub, cond = r["key"]
        if cond == "clean":
            out.setdefault((m, sub), set()).add(r["ndcg5"])
    return out


# ---------------------------------------------------------------- main build
def build_registered(all_rows, R, raw, clean, R_o, raw_o, clean_o, subs, corrs,
                     canonical, cal_ext, C):
    """C: constants dict from build_canonical (VIS10, REDUCED, VIS12, OCRSYS,
    PILOT, TESS_PANEL, FAMILY, FAMILIES, BELOW_FLOOR_TYPES, H1_PAIRS,
    MCE_BASE, MCE_FLOOR, OCR_COMMON_PANEL)."""
    VIS10, REDUCED, VIS12 = C["VIS10"], C["REDUCED"], C["VIS12"]
    OCRSYS, PILOT = C["OCRSYS"], C["PILOT"]
    FAMILY, FAMILIES = C["FAMILY"], C["FAMILIES"]
    BELOW = C["BELOW_FLOOR_TYPES"]
    H1_PAIRS = C["H1_PAIRS"]
    MCE_BASE, TESS_PANEL = C["MCE_BASE"], C["TESS_PANEL"]
    OCR_COMMON_PANEL = C["OCR_COMMON_PANEL"]
    extend = canonical["extend"]
    rflags = []

    def _chk(name, got, want, tol=1e-9):
        if got is None or want is None or abs(got - want) > tol:
            raise SystemExit("registered consistency FAILED %s: got %r want %r"
                             % (name, got, want))

    # ---------------- backbone + validation
    data = ensure_perquery_cache(all_rows)
    max_diff = validate_backbone(data, all_rows)
    n_q_sub = {}
    for (m, s), e in data.items():
        n_q_sub.setdefault(s, len(e["qids"]))
        if n_q_sub[s] != len(e["qids"]):
            raise SystemExit("registered: inconsistent n_q on %s" % s)

    # ---------------- shared bootstrap cell means (B_BOOT), per-subset draws
    all_subsets = sorted(n_q_sub)
    BM = {}
    for sub in all_subsets:
        W = boot_W(sub, n_q_sub[sub], B_BOOT, "boot")
        for (m, s), e in sorted(data.items()):
            if s == sub and m not in PILOT:
                BM[(m, sub)] = e["nd"] @ W / n_q_sub[sub]
        del W

    def cellR_b(m, sub, cond):
        bm = BM[(m, sub)]
        ci = data[(m, sub)]["cond_index"]
        return bm[ci[cond]] / bm[ci["clean"]]

    def cellD_b(m, sub, cond):
        bm = BM[(m, sub)]
        ci = data[(m, sub)]["cond_index"]
        return 100.0 * (bm[ci[cond]] - bm[ci["clean"]])

    def conds_at(m, sub, sevs):
        return [c for c in data[(m, sub)]["conds"]
                if c != "clean" and _sev_of(c) in sevs]

    # ---------------- 1. league with per-query CIs
    def league_pq(models, sevs, extend_block):
        table = []
        fleet_sub_b = {}
        for m in sorted(models):
            subR_b, subD_b, pointR, pointD, ncells = [], [], [], [], 0
            for sub in subs:
                cs = conds_at(m, sub, sevs)
                rb = np.mean([cellR_b(m, sub, c) for c in cs], axis=0)
                db = np.mean([cellD_b(m, sub, c) for c in cs], axis=0)
                subR_b.append(rb)
                subD_b.append(db)
                key = [(m, sub, _corr_of(c), _sev_of(c)) for c in cs]
                pointR.append(float(np.mean([R[k] for k in key])))
                pointD.append(float(np.mean(
                    [100.0 * (raw[k] - clean[(m, sub)]) for k in key])))
                ncells += len(cs)
                fleet_sub_b.setdefault(sub, []).append(rb)
            macroR_b = np.mean(subR_b, axis=0)
            macroD_b = np.mean(subD_b, axis=0)
            table.append({
                "model": m,
                "macro_mean_R": float(np.mean(pointR)),
                "macro_mean_R_ci95": pct_ci(macroR_b),
                "macro_mean_dndcg5_pts": float(np.mean(pointD)),
                "macro_mean_dndcg5_pts_ci95": pct_ci(macroD_b),
                "n_cells": ncells})
        table.sort(key=lambda r: (-r["macro_mean_R"], r["model"]))
        for row, erow in zip(table, extend_block["ranked"]):
            if row["model"] != erow["model"]:
                raise SystemExit("registered league order != extend at %s"
                                 % row["model"])
            _chk("league:" + row["model"], row["macro_mean_R"],
                 erow["macro_mean_R"])
        fleet_b = np.mean([np.mean(fleet_sub_b[sub], axis=0)
                           for sub in subs], axis=0)
        return {"ranked": table,
                "fleet_macro_mean_R": extend_block["fleet_macro_mean_R"],
                "fleet_macro_mean_R_ci95": pct_ci(fleet_b)}

    def ocr_league_pq():
        out = {}
        for m in OCRSYS:
            panel = sorted(s for (mm, s) in data if mm == m)
            subR_b, subD_b, pointR, pointD, ncells = [], [], [], [], 0
            for sub in panel:
                cs = [c for c in data[(m, sub)]["conds"] if c != "clean"]
                subR_b.append(np.mean([cellR_b(m, sub, c) for c in cs], axis=0))
                subD_b.append(np.mean([cellD_b(m, sub, c) for c in cs], axis=0))
                key = [(m, sub, _corr_of(c), _sev_of(c)) for c in cs]
                pointR.append(float(np.mean([R_o[k] for k in key])))
                pointD.append(float(np.mean(
                    [100.0 * (raw_o[k] - clean_o[(m, sub)]) for k in key])))
                ncells += len(cs)
            erow = extend["league_with_cis"][
                "ocr_rows_never_pooled_with_visual"][m]
            _chk("ocr_league:" + m, float(np.mean(pointR)),
                 erow["macro_mean_R"])
            out[m] = {"panel_subsets": panel,
                      "macro_mean_R": float(np.mean(pointR)),
                      "macro_mean_R_ci95": pct_ci(np.mean(subR_b, axis=0)),
                      "macro_mean_dndcg5_pts": float(np.mean(pointD)),
                      "macro_mean_dndcg5_pts_ci95":
                          pct_ci(np.mean(subD_b, axis=0)),
                      "n_cells": ncells}
        return out

    def slice_pq(models, panel, conds, tag):
        """league_pq's statistic on a FIXED condition list and subset panel
        (hard slice, v1.3.0): per-subset mean over `conds` of R and of
        100*(ndcg - clean), equal-subset-weight macro; fleet = mean over the
        subsets of the mean over systems. CIs from the SAME shared draws (BM).
        Returns (block, fleet R bootstrap vector)."""
        models = sorted(models)
        table = []
        fR_b, fD_b, fR_pt, fD_pt = {}, {}, {}, {}
        for m in models:
            subR_b, subD_b, pointR, pointD, pqR, pqD = [], [], [], [], [], []
            for sub in panel:
                e = data[(m, sub)]
                ci = e["cond_index"]
                if any(c not in ci for c in conds):
                    raise SystemExit("hard slice %s: %s/%s lacks a slice "
                                     "condition" % (tag, m, sub))
                rb = np.mean([cellR_b(m, sub, c) for c in conds], axis=0)
                db = np.mean([cellD_b(m, sub, c) for c in conds], axis=0)
                key = [(m, sub, _corr_of(c), _sev_of(c)) for c in conds]
                pr = float(np.mean([R[k] for k in key]))
                pdn = float(np.mean([100.0 * (raw[k] - clean[(m, sub)])
                                     for k in key]))
                # full-sample per-query estimate (every resample weight = 1)
                mcl = float(np.mean(e["nd"][ci["clean"]]))
                mco = [float(np.mean(e["nd"][ci[c]])) for c in conds]
                pqR.append(float(np.mean([v / mcl for v in mco])))
                pqD.append(float(np.mean([100.0 * (v - mcl) for v in mco])))
                subR_b.append(rb)
                subD_b.append(db)
                pointR.append(pr)
                pointD.append(pdn)
                for acc, val in ((fR_b, rb), (fD_b, db), (fR_pt, pr),
                                 (fD_pt, pdn)):
                    acc.setdefault(sub, []).append(val)
            row = {"model": m,
                   "macro_mean_R": float(np.mean(pointR)),
                   "macro_mean_R_ci95": pct_ci(np.mean(subR_b, axis=0)),
                   "macro_mean_dndcg5_pts": float(np.mean(pointD)),
                   "macro_mean_dndcg5_pts_ci95":
                       pct_ci(np.mean(subD_b, axis=0)),
                   "n_cells": len(panel) * len(conds)}
            _chk("hard_slice:%s:perquery_R:%s" % (tag, m),
                 row["macro_mean_R"], float(np.mean(pqR)))
            _chk("hard_slice:%s:perquery_dndcg5:%s" % (tag, m),
                 row["macro_mean_dndcg5_pts"], float(np.mean(pqD)))
            table.append(row)
        table.sort(key=lambda r: (-r["macro_mean_R"], r["model"]))
        fleetR = float(np.mean([np.mean(fR_pt[s]) for s in panel]))
        fleetD = float(np.mean([np.mean(fD_pt[s]) for s in panel]))
        # balanced design: the fleet macro equals the plain mean over cells
        _chk("hard_slice:%s:fleet_plain_R" % tag, fleetR, float(np.mean(
            [R[(m, s, _corr_of(c), _sev_of(c))]
             for m in models for s in panel for c in conds])), 1e-12)
        fleetR_b = np.mean([np.mean(fR_b[s], axis=0) for s in panel], axis=0)
        fleetD_b = np.mean([np.mean(fD_b[s], axis=0) for s in panel], axis=0)
        block = {"conditions": list(conds),
                 "subsets": list(panel),
                 "n_cells": sum(r["n_cells"] for r in table),
                 "fleet_macro_mean_R": fleetR,
                 "fleet_macro_mean_R_ci95": pct_ci(fleetR_b),
                 "fleet_macro_mean_dndcg5_pts": fleetD,
                 "fleet_macro_mean_dndcg5_pts_ci95": pct_ci(fleetD_b),
                 "ranked": table}
        return block, fleetR_b

    league = {
        "definition": "identical statistic to extend.league_with_cis (per-"
                      "subset mean over corrupted cells of R and of "
                      "100*(ndcg-clean), equal-subset-weight macro) but with "
                      "the REGISTERED uncertainty: 95% percentile CIs from "
                      "10,000 stratified per-query bootstrap resamples "
                      "(queries resampled within subsets, one shared draw "
                      "set per subset across all systems). Point estimates "
                      "asserted equal to the extend section.",
        "visual10_all_severities": league_pq(set(VIS10), (1, 2, 3, 4),
                                             extend["league_with_cis"]
                                             ["visual10_all_severities"]),
        "visual12_s24": league_pq(set(VIS12), (2, 4),
                                  extend["league_with_cis"]["visual12_s24"]),
        "ocr_rows_never_pooled_with_visual": ocr_league_pq(),
    }

    # ---------------- 2. headline drop tables with per-query CIs
    def headline_pq(models, sevs, frozen_tab):
        tab = {}
        for c in corrs:
            tab[c] = {}
            for s in sevs:
                cond = "%s:%d" % (c, s)
                cells = [(m, sub) for m in sorted(models) for sub in subs
                         if cond in data[(m, sub)]["cond_index"]]
                drop_b = 100.0 * (1.0 - np.mean(
                    [cellR_b(m, sub, cond) for (m, sub) in cells], axis=0))
                point = frozen_tab[c]["s%d" % s]["mean_rel_drop_pct"]
                mine = 100.0 * (1.0 - float(np.mean(
                    [R[(m, sub, c, s)] for (m, sub) in cells])))
                _chk("headline:%s:s%d" % (c, s), mine, point, 5e-7)
                tab[c]["s%d" % s] = {"mean_rel_drop_pct": point,
                                     "ci95": pct_ci(drop_b),
                                     "n": len(cells)}
        return tab

    headline_pq_section = {
        "definition": "the frozen headline mean-relative-drop tables with "
                      "95% CIs from the registered per-query bootstrap "
                      "(same shared per-subset draws as the league).",
        "visual10_full_table": headline_pq(set(VIS10), (1, 2, 3, 4),
                                           canonical["headline_drops"]
                                           ["visual10_full_table"]),
        "visual12_s24_table": headline_pq(set(VIS12), (2, 4),
                                          canonical["headline_drops"]
                                          ["visual12_s24_table"]),
    }

    # ---------------- 2b. hard slice (canonical v1.3.0, builder 3.1.0):
    # slice_pq on condition slices that separate the systems; SAME shared
    # draws (BM), no new random numbers; post-hoc presentation, labelled so.
    def hard_slice_block():
        vis = sorted(VIS10)
        der = derive_legibility_slice(set(corrs))
        L = der["conditions"]
        all48 = [c for c in data[(vis[0], subs[0])]["conds"] if c != "clean"]
        if len(all48) != 48:
            raise SystemExit("hard slice: expected 48 corrupted conditions")

        # proof 1: on the full grid, slice_pq IS the league (same statistic,
        # same shared per-subset draws): order, points and CIs reproduce
        full, _ = slice_pq(vis, subs, all48, "full_grid")
        lg = league["visual10_all_severities"]
        if [r["model"] for r in full["ranked"]] != [r["model"]
                                                    for r in lg["ranked"]]:
            raise SystemExit("hard slice: full-grid order != league order")
        for mine, ref in zip(full["ranked"], lg["ranked"]):
            if mine["n_cells"] != ref["n_cells"]:
                raise SystemExit("hard slice: full-grid n_cells != league")
            for f in ("macro_mean_R", "macro_mean_dndcg5_pts"):
                _chk("hard_slice:full_grid:%s:%s" % (f, mine["model"]),
                     mine[f], ref[f], 1e-12)
            for f in ("macro_mean_R_ci95", "macro_mean_dndcg5_pts_ci95"):
                for j in (0, 1):
                    _chk("hard_slice:full_grid:%s[%d]:%s"
                         % (f, j, mine["model"]), mine[f][j], ref[f][j], 1e-12)
        for j in (0, 1):
            _chk("hard_slice:full_grid:fleet_ci[%d]" % j,
                 full["fleet_macro_mean_R_ci95"][j],
                 lg["fleet_macro_mean_R_ci95"][j], 1e-12)
        _chk("hard_slice:full_grid:fleet_R", full["fleet_macro_mean_R"],
             lg["fleet_macro_mean_R"])

        # defocus_blur:4 is the harshest single condition (lowest fleet R)
        fleet_by_cond = {c: float(np.mean([R[(m, s, _corr_of(c), _sev_of(c))]
                                           for m in vis for s in subs]))
                         for c in all48}
        harsh = min(all48, key=lambda c: (fleet_by_cond[c], c))
        if harsh != HARDEST_SINGLE:
            raise SystemExit("hard slice: harshest condition is %s, not %s"
                             % (harsh, HARDEST_SINGLE))

        sl, _ = slice_pq(vis, subs, L, "slice_L")
        d4, d4_b = slice_pq(vis, subs, [HARDEST_SINGLE], "defocus_blur_s4")
        tb, _ = slice_pq(vis, list(TABLE_SUBSETS), L, "slice_L_tables")
        for name, blk, want in (("slice_L", sl, 700),
                                ("defocus_blur_s4", d4, 100),
                                ("slice_L_tables", tb, 140)):
            if blk["n_cells"] != want:
                raise SystemExit("hard slice: %s n_cells %d != %d"
                                 % (name, blk["n_cells"], want))

        # proof 2: the defocus_blur:4 fleet draws reproduce the frozen
        # headline block's per-query CI on the drop scale
        hd = headline_pq_section["visual10_full_table"]["defocus_blur"]["s4"]
        d4_drop = pct_ci(100.0 * (1.0 - d4_b))
        for j in (0, 1):
            _chk("hard_slice:defocus_s4_draws_vs_headline[%d]" % j,
                 d4_drop[j], hd["ci95"][j])
        _chk("hard_slice:defocus_s4_point_vs_headline",
             100.0 * (1.0 - d4["fleet_macro_mean_R"]), hd["mean_rel_drop_pct"],
             5e-7)

        # store field relative_robustness_ndcg5, cell by cell: equal to R, or
        # (a documented dedup case) equal to ndcg@5 / the clean copy the v2
        # merge dropped as a non-winning duplicate
        store_field = {(r["model_id"], r["subset"], r["condition"]):
                       r["relative_robustness_ndcg5"]
                       for r in all_rows if r["condition"] != "clean"}
        dropped = _dropped_clean_ndcg5()
        n_exact, rebased = 0, []
        for m in vis:
            for s in subs:
                for c in L:
                    k = (m, s, _corr_of(c), _sev_of(c))
                    sf = store_field[(m, s, c)]
                    if sf is not None and abs(sf - R[k]) <= 1e-12:
                        n_exact += 1
                    elif sf is not None and any(
                            abs(sf - raw[k] / dc) <= 1e-12
                            for dc in dropped.get((m, s), ())):
                        rebased.append("%s|%s|%s" % (m, s, c))
                    else:
                        raise SystemExit("hard slice: store field of %s|%s|%s "
                                         "is neither R nor ndcg/dropped-"
                                         "duplicate clean" % (m, s, c))

        def store_field_gap(blk):
            conds, panel = blk["conditions"], blk["subsets"]

            def per_sub(m, s):
                return float(np.mean([store_field[(m, s, c)] for c in conds]))
            gaps = [abs(float(np.mean([per_sub(r["model"], s)
                                       for s in panel])) - r["macro_mean_R"])
                    for r in blk["ranked"]]
            fleet = float(np.mean([np.mean([per_sub(m, s) for m in vis])
                                   for s in panel]))
            gaps.append(abs(fleet - blk["fleet_macro_mean_R"]))
            return max(gaps)

        return {
            "definition": "Hard-slice summary (canonical v1.3.0): the league "
                          "statistic of registered.league_perquery (per-"
                          "subset mean over the block's cells of R and of "
                          "100*(ndcg - clean), equal-subset-weight macro; "
                          "visual-10 fleet; fleet = mean over subsets of the "
                          "mean over systems) on condition slices where "
                          "damage makes pages hard to read, with the "
                          "REGISTERED uncertainty: 95% percentile CIs from "
                          "the SAME 10,000 shared per-subset query-bootstrap "
                          "draws as the league. Slice L ('legibility slice') "
                          "= every core-type condition whose held-out docTR "
                          "dCER is >= 0.10, excluding the whole-page warps "
                          "rotation and perspective (Sect. 5.1: geometric "
                          "warps break the held-out engine's reading while "
                          "leaving the content legible).",
            "post_hoc_presentation": "chosen 2026-09-26 after the v1.0 "
                                     "results; defined by the held-out "
                                     "calibration (ΔCER ≥ 0.10) with the "
                                     "whole-page-warp exception documented "
                                     "in Sect. 5.1",
            "hard_slice_provenance": {
                "hard_slice_version": HARD_SLICE_VERSION,
                "builder_version": HARD_SLICE_BUILDER_VERSION,
                "canonical_version_note": "canonical_numbers.json v1.3.0 = "
                    "v1.2.0 plus this block; no v1.2.0 leaf changed (freeze "
                    "guard in build_canonical.main: registered.hard_slice is "
                    "the only permitted addition)",
                "why": "the league ranks systems by the mean R over all 48 "
                       "corrupted conditions, most of them mild by design; "
                       "that flat mean hides how differently systems behave "
                       "where damage makes pages hard to read. This block "
                       "adds the separating metrics with the registered "
                       "per-query CIs.",
                "draws": "the league's shared per-subset query-bootstrap "
                         "draws (registered|boot|<subset>, B = 10,000; "
                         "registered_provenance.bootstrap_spec); no new "
                         "random numbers",
                "inputs": ["results/merged_v2/results.jsonl "
                           "(provenance.store_sha256)",
                           "per-query backbone (registered_provenance."
                           "backbone)",
                           DCER_CSV_REL + " (slice definition; sha256 in "
                           "slice_L_derivation)",
                           DEDUP_REPORT_REL + " (store-field check only)"],
            },
            "slice_L_derivation": {
                "source": DCER_CSV_REL,
                "source_sha256": der["sha256"],
                "rule": "core type (the 12 v1.0 types of the store) AND "
                        "held-out docTR dCER (s<k>_mean_dcer) >= dcer_min "
                        "AND not a whole-page warp; derived at build time "
                        "and asserted equal to the 7 conditions below",
                "dcer_min": HARD_DCER_MIN,
                "whole_page_warps_excluded": list(WHOLE_PAGE_WARPS),
                "conditions": L,
                "conditions_dcer": der["dcer"],
                "dropped_whole_page_warp_conditions_dcer": der["warps_dropped"],
                "non_core_rows_ignored": der["non_core_rows_ignored"],
            },
            "slice_L": dict({"definition": "slice L on all 10 subsets"}, **sl),
            "defocus_blur_s4": dict(
                {"definition": "R at defocus_blur:4, the harshest single "
                               "condition (lowest visual-10 fleet mean R of "
                               "all 48; asserted at build)"}, **d4),
            "slice_L_tables": dict(
                {"definition": "slice L restricted to the two table-heavy "
                               "subsets (macro over tabfquad and tatdqa)"},
                **tb),
            "consistency": {
                "point_estimates": "cell R = metrics.ndcg@5 / clean "
                                   "metrics.ndcg@5 of the same (model, "
                                   "subset) in results/merged_v2/"
                                   "results.jsonl (the canonical R, as in "
                                   "league_perquery)",
                "asserted_at_build": [
                    "slice L derived from the calibration CSV equals the "
                    "stated 7 conditions",
                    "the same function on the full 48-condition grid "
                    "reproduces registered.league_perquery."
                    "visual10_all_severities (order, points and CIs to "
                    "1e-12): same statistic, same shared draws",
                    "the defocus_blur:4 fleet draws reproduce registered."
                    "headline_drops_perquery.visual10_full_table."
                    "defocus_blur.s4 (CI on the drop scale to 1e-9)",
                    "every system and fleet point equals the per-query "
                    "full-sample estimate (1e-9); each fleet point equals "
                    "the plain mean over its cells (1e-12)",
                    "defocus_blur:4 has the lowest visual-10 fleet mean R of "
                    "the 48 corrupted conditions",
                ],
                "store_field_relative_robustness_ndcg5": {
                    "n_cells_checked": n_exact + len(rebased),
                    "n_cells_equal_to_R": n_exact,
                    "cells_on_dropped_duplicate_clean": rebased,
                    "explanation": "on these cells the stored field was "
                                   "written by the producing pod against its "
                                   "own clean copy, which the v2 merge "
                                   "replaced by the newer duplicate ("
                                   + DEDUP_REPORT_REL + " rows_dropped); "
                                   "asserted equal to ndcg@5 / that dropped "
                                   "clean value (1e-12). R here uses the "
                                   "kept clean row, like every other number "
                                   "in this file.",
                    "max_abs_diff_point_vs_store_field_mean": {
                        "slice_L": store_field_gap(sl),
                        "defocus_blur_s4": store_field_gap(d4),
                        "slice_L_tables": store_field_gap(tb),
                    },
                },
            },
        }

    hard_slice = hard_slice_block()

    # ---------------- 3. H1 confirmatory contrasts, registered inference
    h1_reg = {}
    pmap = {}
    for name, a, b in H1_PAIRS:
        subR_b, subD_b = [], []
        for sub in subs:
            cs = conds_at(a, sub, (1, 2, 3, 4))
            subR_b.append(np.mean([100.0 * (cellR_b(a, sub, c)
                                            - cellR_b(b, sub, c))
                                   for c in cs], axis=0))
            # Delta-nDCG variant = extend's d_N statistic: raw corrupted-cell
            # nDCG difference (NO clean subtraction), matching effect_dndcg5_pt
            bma, bmb = BM[(a, sub)], BM[(b, sub)]
            cia = data[(a, sub)]["cond_index"]
            cib = data[(b, sub)]["cond_index"]
            subD_b.append(np.mean([100.0 * (bma[cia[c]] - bmb[cib[c]])
                                   for c in cs], axis=0))
        ciR = pct_ci(np.mean(subR_b, axis=0))
        ciD = pct_ci(np.mean(subD_b, axis=0))
        # observed statistics (must equal frozen)
        t_obs = canonical["h1_contrasts"][name]["overall_pt"]
        t_obsN = extend["confirmatory_holm"]["contrasts"][name][
            "effect_dndcg5_pt"]
        # per-query sign-flip permutation (model labels swapped per query)
        TsR = np.zeros(B_FLIP)
        TsN = np.zeros(B_FLIP)
        for sub in subs:
            ea, eb = data[(a, sub)], data[(b, sub)]
            Ma, Mb = ea["nd"], eb["nd"]
            if ea["conds"] != eb["conds"]:
                raise SystemExit("registered H1: cond mismatch %s" % name)
            n_q = n_q_sub[sub]
            Z = flip_Z("registered|h1flip|%s|%s" % (name, sub), n_q, B_FLIP)
            sA = (Ma @ (1.0 - Z) + Mb @ Z) / n_q            # (n_cond, B)
            tot = (Ma + Mb).sum(axis=1)[:, None] / n_q
            sB = tot - sA
            ci_map = ea["cond_index"]
            ic = ci_map["clean"]
            rows = [ci_map[c] for c in ea["conds"] if c != "clean"]
            TsR += np.mean([100.0 * (sA[i] / sA[ic] - sB[i] / sB[ic])
                            for i in rows], axis=0)
            TsN += np.mean([100.0 * (sA[i] - sB[i])
                            for i in rows], axis=0)
        TsR /= len(subs)
        TsN /= len(subs)
        pR = mc_p(TsR, t_obs)
        pN = mc_p(TsN, t_obsN)
        pmap[name] = pR
        h1_reg[name] = {
            "a": a, "b": b,
            "effect_R_pt": t_obs, "effect_R_pt_ci95": ciR,
            "p_two_sided_signflip_perquery": pR,
            "effect_dndcg5_pt": t_obsN, "effect_dndcg5_pt_ci95": ciD,
            "p_two_sided_signflip_perquery_dndcg5": pN,
            "subset_level_p_extend": extend["confirmatory_holm"]["contrasts"]
                [name]["p_two_sided_signflip"],
        }

    # ---------------- 4. H3 composition (fills the vacant Holm slot)
    h3_cache = {}
    for m in VIS10:
        for sub in subs:
            h3_cache[(m, sub)] = ensure_h3_cache(
                m, sub, data[(m, sub)]["conds"], include_mixed=True)
    for m in OCRSYS:
        for (mm, sub) in sorted(data):
            if mm == m:
                h3_cache[(m, sub)] = ensure_h3_cache(
                    m, sub, data[(m, sub)]["conds"], include_mixed=False)

    # confirmatory statistic: unit = query; Dq = mean over the visual-10
    # models x 48 corrupted conditions of (targeted - background) nDCG@5
    h3_sub_effect = {}
    h3_Dq = {}
    for sub in subs:
        Dq = np.mean([h3_cache[(m, sub)]["t"] - h3_cache[(m, sub)]["b"]
                      for m in VIS10], axis=(0, 1))
        h3_Dq[sub] = Dq
        h3_sub_effect[sub] = 100.0 * float(np.mean(Dq))
    h3_obs = float(np.mean([h3_sub_effect[s] for s in subs]))
    # one shared bootstrap pass per subset: per-(system, subset) t-b draws
    # for the per-model CIs plus the fleet draws for the confirmatory CI
    TB_boot = {}
    fleet_boot_by_sub = {}
    for sub in subs:
        W = boot_W(sub, n_q_sub[sub], B_BOOT, "boot")
        for m in VIS10 + OCRSYS:
            e = h3_cache.get((m, sub))
            if e is None or e["t"].shape[0] == 0:
                continue
            Dq = np.mean(e["t"] - e["b"], axis=0)
            TB_boot[(m, sub)] = 100.0 * (Dq @ W) / n_q_sub[sub]
        fleet_boot_by_sub[sub] = 100.0 * (h3_Dq[sub] @ W) / n_q_sub[sub]
        del W
    h3_boot = np.mean([fleet_boot_by_sub[s] for s in subs], axis=0)
    # sign-flip p
    h3_Ts = np.zeros(B_FLIP)
    for sub in subs:
        n_q = n_q_sub[sub]
        signs = 1.0 - 2.0 * flip_Z("registered|h3flip|%s" % sub, n_q, B_FLIP)
        h3_Ts += 100.0 * (h3_Dq[sub] @ signs) / n_q
    h3_Ts /= len(subs)
    h3_p = mc_p(h3_Ts, h3_obs)
    pmap["h3_targeted_minus_background"] = h3_p

    # per-model targeted/background/full drops (visual-10) with CIs
    def h3_per_model(m, Rmap, rawmap, cleanmap, panel):
        subT, subB, subF, subTB_b, pointTB = [], [], [], [], []
        for sub in panel:
            e = h3_cache[(m, sub)]
            if e["t"].shape[0] == 0:
                continue
            cl = cleanmap[(m, sub)]
            subT.append(100.0 * (float(np.mean(e["t"])) - cl))
            subB.append(100.0 * (float(np.mean(e["b"])) - cl))
            key = [(m, sub, _corr_of(c), _sev_of(c)) for c in e["conds"]]
            subF.append(float(np.mean(
                [100.0 * (rawmap[k] - cleanmap[(m, sub)]) for k in key])))
            Dq = np.mean(e["t"] - e["b"], axis=0)
            pointTB.append(100.0 * float(np.mean(Dq)))
            subTB_b.append(TB_boot[(m, sub)])
        return {"targeted_dndcg5_pts": float(np.mean(subT)),
                "background_dndcg5_pts": float(np.mean(subB)),
                "full_corpus_dndcg5_pts": float(np.mean(subF)),
                "targeted_minus_background_pts": float(np.mean(pointTB)),
                "targeted_minus_background_ci95":
                    pct_ci(np.mean(subTB_b, axis=0)),
                "n_subsets": len(subT)}

    h3_models = {m: h3_per_model(m, R, raw, clean, subs) for m in VIS10}
    h3_ocr = {}
    for m in OCRSYS:
        panel = sorted(s for (mm, s) in data if mm == m)
        h3_ocr[m] = h3_per_model(m, R_o, raw_o, clean_o, panel)
        h3_ocr[m]["bm25_scoring_note"] = (
            "composed from the FROZEN matrices; for BM25 rows the clean-side "
            "scores carry clean-corpus statistics and the corrupted-side "
            "scores corrupted-corpus statistics (no recompute) — approximate "
            "by the §4.5 [OPEN] decision, exact for embedding systems")

    # mixed-rho curve (visual-10, severities {2,4}, 3 replicates per rho)
    def _mix_R(m, sub, fam=None, rho_i=None, rep=None):
        e = h3_cache[(m, sub)]
        cl = clean[(m, sub)]
        vals = []
        for i, c in enumerate(e["mix_conds"]):
            if fam is not None and FAMILY[_corr_of(c)] != fam:
                continue
            block = e["mix"][i]
            if rho_i is not None:
                block = block[rho_i]
            if rep is not None:
                block = block[rep] if rho_i is not None else block[:, rep]
            vals.append(np.asarray(block, dtype=np.float64) / cl)
        return float(np.mean(vals)) if vals else float("nan")

    def _curve_point(rho_i, fam=None, rep=None):
        per_sub = []
        for sub in subs:
            per_sub.append(float(np.mean(
                [_mix_R(m, sub, fam, rho_i, rep) for m in VIS10])))
        return float(np.mean(per_sub))

    def _full_R(fam=None):
        per_sub = []
        for sub in subs:
            vals = []
            for m in VIS10:
                for c in conds_at(m, sub, H3_MIXED_SEVS):
                    if fam is not None and FAMILY[_corr_of(c)] != fam:
                        continue
                    vals.append(R[(m, sub, _corr_of(c), _sev_of(c))])
            per_sub.append(float(np.mean(vals)))
        return float(np.mean(per_sub))

    mixed_curve = {"rho_0.0_clean_anchor": 1.0}
    rep_spread = {}
    for ri, rho in enumerate(H3_RHOS):
        mixed_curve["rho_%s" % rho] = _curve_point(ri)
        reps = [_curve_point(ri, rep=rp) for rp in range(H3_MIXED_REPS)]
        rep_spread["rho_%s" % rho] = float(max(reps) - min(reps))
    mixed_curve["rho_1.0_full_corpus"] = _full_R()
    mixed_by_family = {}
    for fam in FAMILIES:
        row = {"rho_0.0_clean_anchor": 1.0}
        for ri, rho in enumerate(H3_RHOS):
            row["rho_%s" % rho] = _curve_point(ri, fam=fam)
        row["rho_1.0_full_corpus"] = _full_R(fam)
        mixed_by_family[fam] = row

    h3_section = {
        "open_decision_bm25": {
            "decision": "FROZEN matrices (no BM25 recompute)",
            "rationale": "freeze-consistency: every published number derives "
                         "from the immutable frozen matrices, and score "
                         "swapping is exact for the 13 embedding-scored "
                         "systems; recomputing BM25 corpus statistics would "
                         "introduce a new post-freeze scoring path. The BM25 "
                         "rows' composed cells mix clean-corpus and "
                         "corrupted-corpus score scales and are labeled "
                         "approximate; the confirmatory H3 statistic is "
                         "computed on the visual-10 fleet, where composition "
                         "is exact, so the approximation never touches the "
                         "confirmatory family.",
        },
        "protocol": {
            "compositions": "targeted = gold pages take corrupted scores, "
                            "distractors clean; background = distractors "
                            "corrupted, gold clean; full = the main grid; "
                            "mixed = a page subset of fraction rho takes "
                            "corrupted scores",
            "confirmatory_statistic": "unit = query; Dq = mean over the "
                            "visual-10 models x 48 corrupted conditions of "
                            "(targeted - background) per-query nDCG@5; "
                            "per-subset mean, equal-weight macro over the 10 "
                            "subsets, in pts (severities pooled per §4.4)",
            "severity_coverage": "targeted/background: all 48 corrupted "
                            "conditions; mixed-rho: severities {2,4}",
            "mixed_rho": {"rhos": list(H3_RHOS), "replicates": H3_MIXED_REPS,
                          "page_draw": "Generator.choice(n_docs, "
                          "size=round(rho*n_docs), replace=False), seed = "
                          "sha256 label registered|h3mix|<subset>|<corr>|"
                          "s<sev>|rho<rho>|rep<i> (shared across models)"},
        },
        "confirmatory": {
            "effect_pts_targeted_minus_background": h3_obs,
            "ci95": pct_ci(h3_boot),
            "p_two_sided_signflip_perquery": h3_p,
            "per_subset_effect_pts": {s: h3_sub_effect[s] for s in subs},
            "direction": "negative = corrupting the gold page hurts more "
                         "than corrupting its distractors",
        },
        "per_model_visual10": h3_models,
        "ocr_rows_descriptive": h3_ocr,
        "mixed_rho_curve_visual10": {
            "mean_R": mixed_curve,
            "replicate_spread_max_minus_min": rep_spread,
            "per_family_mean_R": mixed_by_family,
        },
    }

    # ---------------- 5. Holm family, registered (m = 4, H3 slot FILLED)
    adj = holm_adjust(pmap, 4)
    holm_out = {}
    for k in sorted(pmap):
        holm_out[k] = {"p": pmap[k], "p_holm_m4": adj[k],
                       "reject_at_fwer05": bool(adj[k] <= 0.05)}
    subset_level = {n: extend["confirmatory_holm"]["contrasts"][n]
                    for n in [p[0] for p in H1_PAIRS]}
    changes = []
    for n, _, _ in H1_PAIRS:
        old_rej = subset_level[n]["reject_at_fwer05"]
        new_rej = holm_out[n]["reject_at_fwer05"]
        if old_rej != new_rej:
            changes.append("%s: %s -> %s (subset-level p %.4g -> per-query "
                           "p %.4g)" % (n, old_rej, new_rej,
                                        subset_level[n]
                                        ["p_two_sided_signflip"], pmap[n]))
    changes.append("h3_targeted_minus_background: slot VACANT -> computed "
                   "(p %.4g, reject=%s)" %
                   (h3_p, holm_out["h3_targeted_minus_background"]
                    ["reject_at_fwer05"]))
    confirmatory = {
        "definition": "frozen confirmatory family (m = 4): three H1 matched-"
                      "backbone contrasts + the H3 targeted-minus-background "
                      "contrast, Holm step-down at FWER 0.05. REGISTERED "
                      "inference: p from 10,000 Monte-Carlo per-query "
                      "sign-flip permutations with +1 smoothing (model labels "
                      "swapped per query for H1; per-query paired Delta sign "
                      "for H3), CIs from the 10,000-resample stratified "
                      "per-query bootstrap. The H3 slot, vacant in the "
                      "extend section, is now filled.",
        "h1_contrasts": h1_reg,
        "holm_family": holm_out,
        "outcome_changes_vs_subset_level": changes,
    }

    # ---------------- 6. registered per-subset MDE (replaces the proxy)
    mde = {}
    for sub in subs:
        n_q = n_q_sub[sub]
        var_all, var_bf = [], []
        for m in VIS10:
            e = data[(m, sub)]
            nd_clean = e["nd"][e["cond_index"]["clean"]]
            for c in e["conds"]:
                if c == "clean":
                    continue
                d = e["nd"][e["cond_index"][c]] - nd_clean
                v = float(np.var(d, ddof=1))
                var_all.append(v)
                if _sev_of(c) == 4 and _corr_of(c) in BELOW:
                    var_bf.append(v)
        sd_all = math.sqrt(sum(var_all) / len(var_all))
        sd_bf = math.sqrt(sum(var_bf) / len(var_bf))
        factor = (Z_975 + Z_80) * 100.0 / math.sqrt(n_q)
        mde[sub] = {
            "n_queries": n_q,
            "pooled_perquery_sd_pts_all_cells": 100.0 * sd_all,
            "mde_pts_all_cells": factor * sd_all,
            "pooled_perquery_sd_pts_belowfloor_s4": 100.0 * sd_bf,
            "mde_pts_belowfloor_s4": factor * sd_bf,
            "n_cells_all": len(var_all), "n_cells_belowfloor_s4": len(var_bf),
        }
    mde_vals = [mde[s]["mde_pts_all_cells"] for s in subs]
    mde_section = {
        "definition": "REGISTERED per-subset minimum detectable effect for a "
                      "paired corrupted-vs-clean contrast: MDE = (z_.975 + "
                      "z_.80) * sd(per-query Delta-nDCG@5) / sqrt(n_queries), "
                      "in pts; sd pooled as sqrt(mean per-cell ddof-1 "
                      "variance) over the visual-10 corrupted cells of the "
                      "subset (480 cells; below-floor-s4 90-cell variant "
                      "alongside, matching the proxy's frame). alpha = 0.05 "
                      "two-sided, power = 0.80. REPLACES extend.mde_proxy "
                      "(kept for the record).",
        "z_constants": {"z_975": Z_975, "z_80": Z_80},
        "per_subset": mde,
        "range_pts_all_cells": [float(min(mde_vals)), float(max(mde_vals))],
        "claimed_band_check": "paper claims MDE ~1-2 nDCG pts at these "
                              "sample sizes; see range_pts_all_cells",
    }

    # ---------------- 7. retr-mCE with registered per-query CIs
    BM2 = {}
    for sub in TESS_PANEL:
        W = boot_W(sub, n_q_sub[sub], B_MCE, "mceboot")
        for (m, s), e in sorted(data.items()):
            if s == sub and m not in PILOT:
                BM2[(m, sub)] = e["nd"] @ W / n_q_sub[sub]
        del W

    def sys_maps(m):
        return (raw_o, clean_o) if m.startswith("ocr/") else (raw, clean)

    def mce_pq(systems, sevs, panel, extend_block):
        base_e = {sub: data[(MCE_BASE, sub)] for sub in panel
                  if (MCE_BASE, sub) in data}
        S_c = {c: [sub for sub in panel
                   if sub in base_e and all(
                       "%s:%d" % (c, s) in base_e[sub]["cond_index"]
                       for s in sevs)]
               for c in corrs}
        per_sys = {}
        for m in sorted(systems):
            rmap, cmap = sys_maps(m)
            eb = extend_block["per_system"][m]
            T = {}
            A_pt, B_pt = {}, {}
            A_b, B_b = {}, {}
            for c in corrs:
                tt = []
                for sub in S_c[c]:
                    if (m, sub) not in data:
                        continue
                    e = data[(m, sub)]
                    if not all("%s:%d" % (c, s) in e["cond_index"]
                               for s in sevs):
                        continue
                    tt.append(sub)
                    A_pt[(c, sub)] = sum(
                        1.0 - rmap[(m, sub, c, s)] for s in sevs)
                    B_pt[(c, sub)] = sum(
                        cmap[(m, sub)] - rmap[(m, sub, c, s)] for s in sevs)
                    bm = BM2[(m, sub)]
                    ci_m = e["cond_index"]
                    rowsum = np.sum([bm[ci_m["%s:%d" % (c, s)]]
                                     for s in sevs], axis=0)
                    A_b[(c, sub)] = len(sevs) - rowsum
                    B_b[(c, sub)] = len(sevs) * bm[ci_m["clean"]] - rowsum
                T[c] = tt
            stab_a = eb["stable_abs_corruptions"]
            stab_r = eb["stable_rel_corruptions"]
            baseA_pt, baseB_pt, baseA_b, baseB_b = {}, {}, {}, {}
            for c in corrs:
                for sub in T[c]:
                    be = base_e[sub]
                    bb = BM2[(MCE_BASE, sub)]
                    ci_b = be["cond_index"]
                    rowsum = np.sum([bb[ci_b["%s:%d" % (c, s)]]
                                     for s in sevs], axis=0)
                    baseA_pt[(c, sub)] = sum(
                        1.0 - raw_o[(MCE_BASE, sub, c, s)] for s in sevs)
                    baseB_pt[(c, sub)] = sum(
                        clean_o[(MCE_BASE, sub)] - raw_o[(MCE_BASE, sub, c, s)]
                        for s in sevs)
                    baseA_b[(c, sub)] = len(sevs) - rowsum
                    baseB_b[(c, sub)] = (len(sevs) * bb[ci_b["clean"]]
                                         - rowsum)

            def ce_point(c, num, den):
                tt = T[c]
                d = float(np.mean([den[(c, sub)] for sub in tt]))
                return (float(np.mean([num[(c, sub)] for sub in tt])) / d
                        if d != 0 else float("nan"))

            def ce_boot(c, num, den):
                tt = T[c]
                d = np.mean([den[(c, sub)] for sub in tt], axis=0)
                return np.mean([num[(c, sub)] for sub in tt], axis=0) / d

            mce_pt = float(np.mean([ce_point(c, A_pt, baseA_pt)
                                    for c in stab_a]))
            _chk("mce:%s" % m, mce_pt, eb["mce_stable"], 1e-9)
            mce_b = np.mean([ce_boot(c, A_b, baseA_b) for c in stab_a], axis=0)
            entry = {"mce_stable": mce_pt, "mce_stable_ci95": pct_ci(mce_b),
                     "stable_abs_corruptions": list(stab_a)}
            if stab_r:
                rel_pt = float(np.mean([ce_point(c, B_pt, baseB_pt)
                                        for c in stab_r]))
                _chk("relmce:%s" % m, rel_pt, eb["rel_mce_stable"], 1e-9)
                rel_b = np.mean([ce_boot(c, B_b, baseB_b) for c in stab_r],
                                axis=0)
                entry["rel_mce_stable"] = rel_pt
                entry["rel_mce_stable_ci95"] = pct_ci(rel_b)
            else:
                entry["rel_mce_stable"] = None
                entry["rel_mce_stable_ci95"] = None
            per_sys[m] = entry
        return {"panel_subsets": list(panel), "severities": list(sevs),
                "per_system": per_sys}

    retr_mce_pq = {
        "definition": "extend.retr_mce statistic (macro-error-first ratio, "
                      "stability flags FROZEN at full-sample values) with "
                      "the REGISTERED full-ratio uncertainty: 2,000 "
                      "stratified per-query bootstrap resamples, one shared "
                      "query draw per subset across cells and systems "
                      "(§4.4). Point estimates asserted equal to extend.",
        "full_ladder_visual10_tesseract_panel": mce_pq(
            VIS10 + [MCE_BASE], (1, 2, 3, 4), TESS_PANEL,
            extend["retr_mce"]["full_ladder_visual10_tesseract_panel"]),
        "s24_visual12_tesseract_panel": mce_pq(
            VIS12 + [MCE_BASE], (2, 4), TESS_PANEL,
            extend["retr_mce"]["s24_visual12_tesseract_panel"]),
        "s24_ocr_vs_visual_common_panel": mce_pq(
            VIS12 + OCRSYS, (2, 4), OCR_COMMON_PANEL,
            extend["retr_mce"]["s24_ocr_vs_visual_common_panel"]),
    }

    # ---------------- 8. mCE floor sensitivity (0.15 / 0.25 / 0.35)
    def mce_floor_block(systems, sevs, panel, floor):
        base_ok = {}
        out = {}
        for m in sorted(systems):
            rmap, cmap = sys_maps(m)
            per_c = {}
            for c in corrs:
                tt = []
                for sub in panel:
                    if (m, sub) not in data or (MCE_BASE, sub) not in data:
                        continue
                    okb = all("%s:%d" % (c, s) in
                              data[(MCE_BASE, sub)]["cond_index"]
                              for s in sevs)
                    okm = all("%s:%d" % (c, s) in data[(m, sub)]["cond_index"]
                              for s in sevs)
                    if okb and okm:
                        tt.append(sub)
                if not tt:
                    continue
                da = float(np.mean([sum(1.0 - raw_o[(MCE_BASE, sub, c, s)]
                                        for s in sevs) for sub in tt]))
                na = float(np.mean([sum(1.0 - rmap[(m, sub, c, s)]
                                        for s in sevs) for sub in tt]))
                per_c[c] = (na / da if da != 0 else float("nan"), da)
            stab = sorted(c for c in per_c if per_c[c][1] >= floor)
            out[m] = {"mce_stable": float(np.mean([per_c[c][0]
                                                   for c in stab])),
                      "n_stable_corruptions": len(stab)}
        ranked = sorted(out, key=lambda m: (out[m]["mce_stable"], m))
        for i, m in enumerate(ranked):
            out[m]["rank"] = i + 1
        return out

    floor_sens = {"definition": "full-sample mce_stable of the full-ladder "
                                "visual-10 block recomputed under stability "
                                "floors 0.15 / 0.25 / 0.35 (0.25 = the "
                                "registered floor).",
                  "full_ladder_visual10_tesseract_panel": {}}
    floor_rankings = {}
    for fl in MCE_FLOORS:
        blk = mce_floor_block(VIS10 + [MCE_BASE], (1, 2, 3, 4), TESS_PANEL, fl)
        floor_sens["full_ladder_visual10_tesseract_panel"]["floor_%s" % fl] = blk
        floor_rankings[fl] = [m for m in sorted(
            blk, key=lambda m: (blk[m]["mce_stable"], m))]
    floor_sens["ranking_invariant_across_floors"] = bool(
        floor_rankings[0.15] == floor_rankings[0.25] == floor_rankings[0.35])

    # ---------------- 9. OCR league repairs: tally + Surya macro variants
    def tally_block(ocr_model, extend_n_ge):
        cells_by_type = {}
        for (m, sub), e in sorted(data.items()):
            if m != ocr_model:
                continue
            for c in e["conds"]:
                if c == "clean":
                    continue
                cells_by_type.setdefault(_corr_of(c), []).append((sub, c))
        types = sorted(cells_by_type)
        o_pt, v_pt = {}, {}
        o_b, v_b = {}, {}
        for t in types:
            cells = cells_by_type[t]
            o_pt[t] = float(np.mean(
                [R_o[(ocr_model, sub, _corr_of(c), _sev_of(c))]
                 for (sub, c) in cells]))
            v_pt[t] = float(np.mean(
                [np.mean([R[(m, sub, _corr_of(c), _sev_of(c))]
                          for m in VIS10]) for (sub, c) in cells]))
            o_b[t] = np.mean([cellR_b(ocr_model, sub, c)
                              for (sub, c) in cells], axis=0)
            v_b[t] = np.mean([np.mean([cellR_b(m, sub, c) for m in VIS10],
                                      axis=0) for (sub, c) in cells], axis=0)
        n_ge = sum(1 for t in types if o_pt[t] >= v_pt[t])
        if n_ge != extend_n_ge:
            raise SystemExit("registered tally: n_ge %d != extend %d for %s"
                             % (n_ge, extend_n_ge, ocr_model))
        n_gt = sum(1 for t in types if o_pt[t] > v_pt[t])
        ties_1e3 = sum(1 for t in types if abs(o_pt[t] - v_pt[t]) <= 1e-3)
        tallies = np.sum([(o_b[t] >= v_b[t]) for t in types], axis=0)
        hist = {str(k): int(np.sum(tallies == k))
                for k in range(len(types) + 1) if np.any(tallies == k)}
        return {
            "n_types": len(types),
            "point_tally_ocr_ge_visual": n_ge,
            "point_tally_ocr_gt_visual_strict": n_gt,
            "n_types_within_0.001_R": ties_1e3,
            "per_type_diff_ocr_minus_visual": {t: o_pt[t] - v_pt[t]
                                               for t in types},
            "bootstrap_tally_ge": {
                "median": float(np.median(tallies)),
                "mean": float(np.mean(tallies)),
                "ci95": pct_ci(tallies.astype(np.float64)),
                "p_tally_ge_point": float(np.mean(tallies >= n_ge)),
                "histogram": hist,
            },
        }

    ext_league = extend["ocr_vs_visual_league"]
    tally_section = {
        "definition": "the §5.6 per-type pooled tally (OCR row R >= "
                      "visual-10 macro R on identically matched cells) with "
                      "its tie convention made explicit (>= is the paper's "
                      "'ties or beats'; strict > and a 0.001-R tie band "
                      "reported alongside) and REGISTERED per-query "
                      "bootstrap uncertainty on the tally count.",
        "ocr/bm25-surya": tally_block(
            "ocr/bm25-surya", ext_league["ocr/bm25-surya"]
            ["n_types_ocr_ge_visual"]),
        "ocr/bge-m3-surya": tally_block(
            "ocr/bge-m3-surya", ext_league["ocr/bge-m3-surya"]
            ["n_types_ocr_ge_visual"]),
        "ocr/bm25-tesseract": tally_block(
            "ocr/bm25-tesseract", ext_league["ocr/bm25-tesseract"]
            ["n_types_ocr_ge_visual"]),
    }

    def surya_variants(m):
        panel = sorted(s for (mm, s) in data if mm == m)
        cells = [(sub, c) for sub in panel
                 for c in data[(m, sub)]["conds"] if c != "clean"]
        pooled_pt = float(np.mean(
            [R_o[(m, sub, _corr_of(c), _sev_of(c))] for (sub, c) in cells]))
        pooled_b = np.mean([cellR_b(m, sub, c) for (sub, c) in cells], axis=0)
        no_tab = [s for s in panel if s != "tabfquad"]
        macro_nt_pt = float(np.mean(
            [np.mean([R_o[(m, sub, _corr_of(c), _sev_of(c))]
                      for c in data[(m, sub)]["conds"] if c != "clean"])
             for sub in no_tab]))
        macro_nt_b = np.mean(
            [np.mean([cellR_b(m, sub, c)
                      for c in data[(m, sub)]["conds"] if c != "clean"],
                     axis=0) for sub in no_tab], axis=0)
        return {
            "frozen_equal_subset_macro_R": extend["league_with_cis"]
                ["ocr_rows_never_pooled_with_visual"][m]["macro_mean_R"],
            "cell_weighted_pooled_R": pooled_pt,
            "cell_weighted_pooled_R_ci95": pct_ci(pooled_b),
            "n_corrupted_cells": len(cells),
            "macro_R_excluding_tabfquad": macro_nt_pt,
            "macro_R_excluding_tabfquad_ci95": pct_ci(macro_nt_b),
            "note": "repairs the disclosed artifact of the single tabfquad "
                    "jpeg:2 cell entering the equal-weight macro as a full "
                    "pseudo-subset",
        }

    surya_macro = {"ocr/bm25-surya": surya_variants("ocr/bm25-surya"),
                   "ocr/bge-m3-surya": surya_variants("ocr/bge-m3-surya")}

    # ---------------- 10. mediation sensitivity suite (cell-level, n=4800)
    cells10 = [(k, R[k], cal_ext[(k[2], k[3])]) for k in sorted(R)
               if k[0] in set(VIS10) and (k[2], k[3]) in cal_ext]
    xR = np.array([c[1] for c in cells10])
    xC = np.array([c[2]["cer"] for c in cells10])
    xM = np.array([c[2]["ms_ssim"] for c in cells10])
    sub_of = np.array([c[0][1] for c in cells10])
    fam_of = np.array([FAMILY[c[0][2]] for c in cells10])
    typ_of = np.array([c[0][2] for c in cells10])
    r_full = pearson_np(xR, xC)

    # condition-level r (n = 48 (corruption, severity) conditions)
    cond_pts = {}
    for (k, rv, cc) in cells10:
        cond_pts.setdefault((k[2], k[3]), []).append(rv)
    cond_keys = sorted(cond_pts)
    cR = np.array([float(np.mean(cond_pts[k])) for k in cond_keys])
    cC = np.array([cal_ext[k]["cer"] for k in cond_keys])
    cM = np.array([cal_ext[k]["ms_ssim"] for k in cond_keys])
    condition_level = {
        "n_conditions": len(cond_keys),
        "r_meanR_dCER": pearson_np(cR, cC),
        "r_meanR_MSSSIM": pearson_np(cR, cM),
        "partial_meanR_MSSSIM_given_CER": partial_r(
            pearson_np(cR, cM), pearson_np(cR, cC), pearson_np(cM, cC)),
    }

    # cluster-robust (subset clusters) SE for the pooled r
    zx = (xC - xC.mean()) / xC.std(ddof=1)
    zy = (xR - xR.mean()) / xR.std(ddof=1)
    e = zy - r_full * zx
    G = len(subs)
    n = len(zx)
    sxx = float(zx @ zx)
    meat = 0.0
    for sub in subs:
        msk = sub_of == sub
        meat += float(zx[msk] @ e[msk]) ** 2
    cfac = (G / (G - 1.0)) * ((n - 1.0) / (n - 2.0))
    se_cr1 = math.sqrt(cfac * meat) / sxx
    cluster_robust = {
        "pooled_r_visual10": r_full,
        "n_cells": n, "n_clusters_subsets": G,
        "cr1_se": se_cr1,
        "t_stat_df9": r_full / se_cr1,
        "ci95_t_df9": [r_full - T_975_DF9 * se_cr1,
                       r_full + T_975_DF9 * se_cr1],
        "note": "CR1 cluster-robust sandwich SE on the standardized OLS "
                "slope (= Pearson r), clusters = the 10 subsets; CI uses "
                "t_{.975, df=9} = %s" % T_975_DF9,
    }

    loo_family = {}
    for fam in FAMILIES:
        msk = fam_of != fam
        r_loo = pearson_np(xR[msk], xC[msk])
        loo_family[fam] = {"r_excluding_family": r_loo,
                           "delta_vs_full": r_loo - r_full,
                           "n_cells": int(np.sum(msk))}

    sat_types = sorted(t for t in set(FAMILY)
                       if min(cal_ext[(t, s)]["ms_ssim"]
                              for s in (1, 2, 3, 4)) >= MSSSIM_SAT_MIN)
    msk = ~np.isin(typ_of, sat_types)
    xRs, xCs, xMs = xR[msk], xC[msk], xM[msk]
    r_rc = pearson_np(xRs, xCs)
    r_rm = pearson_np(xRs, xMs)
    r_mc = pearson_np(xMs, xCs)
    saturated = {
        "rule": "type excluded iff min over s1..s4 of calibration "
                "ms_ssim_mean >= %s (MS-SSIM saturated: the pixel covariate "
                "barely moves for these types)" % MSSSIM_SAT_MIN,
        "excluded_types": sat_types,
        "n_cells_remaining": int(np.sum(msk)),
        "r_R_dCER": r_rc,
        "r_R_MSSSIM": r_rm,
        "partial_R_MSSSIM_given_CER": partial_r(r_rm, r_rc, r_mc),
        "partial_R_CER_given_MSSSIM": partial_r(r_rc, r_rm, r_mc),
    }
    mediation_suite = {
        "definition": "sensitivity suite for the §5.2 pooled mediation "
                      "correlation (visual-10 cells, R vs held-out docTR "
                      "dCER joined on (corruption, severity)); the frozen "
                      "pooled r is canonical mediation.visual10.r_R_dCER.",
        "pooled_r_visual10": r_full,
        "condition_level": condition_level,
        "cluster_robust_subset_clusters": cluster_robust,
        "leave_one_family_out": loo_family,
        "msssim_saturated_types_excluded": saturated,
    }

    # ---------------- 11. 3-seed sensitivity (registered check, §4.4)
    three_seed = {
        "status": "NOT_RUN_DATA_ABSENT",
        "registered_text": "§4.4: 'A 3-seed sensitivity check runs on the "
                           "noise corruptions only.'",
        "finding": "no alternate-seed artifacts exist anywhere in the frozen "
                   "resource: shard manifests (data_cache/shards_v1/*/"
                   "manifest.jsonl) record exactly ONE canonical seed per "
                   "(image, corruption, severity) — derive_seed(subset|image|"
                   "corruption|severity) — the calibration store "
                   "(docs/calibration/calibration_raw.jsonl) has one row per "
                   "(subset, image, corruption, severity) with no seed "
                   "variants, and the frozen result store has no seed-variant "
                   "conditions. The check was never run; reporting that "
                   "honestly rather than substituting a non-registered proxy.",
        "searched": ["data_cache/shards_v1/*/manifest.jsonl",
                     "docs/calibration/calibration_raw.jsonl",
                     "docs/calibration/calibration_table.csv",
                     "results/merged_v2/results.jsonl (condition grid)"],
    }
    rflags.append(
        "REGISTERED_3SEED_NOT_RUN: the pre-registered 3-seed sensitivity "
        "check on the noise corruptions has no data anywhere in the frozen "
        "resource (single canonical seed per condition); it remains not run "
        "and is disclosed as such.")

    # ---------------- flags for decisions & deviations
    rflags.append(
        "SIGNFLIP_MONTE_CARLO: per-query sign-flip permutations cannot be "
        "enumerated exactly (2^n_queries); 10,000 Monte-Carlo draws with the "
        "registered +1 smoothing are used (p floor 1/10001).")
    rflags.append(
        "H3_BM25_FROZEN: §4.5 [OPEN] decided as freeze-consistent "
        "composition from the FROZEN matrices (no BM25 corpus-statistics "
        "recompute); exact for embedding systems, approximate for the BM25 "
        "rows, which never enter the confirmatory statistic.")
    rflags.append(
        "H3_SCOPE_DECISIONS: confirmatory H3 = visual-10 fleet, unit = "
        "query, all 48 corrupted conditions pooled; mixed-rho curve at "
        "severities {2,4} with 3 replicates per rho; reduced-grid rows "
        "(nemotron/tomoro) not composed; OCR rows composed descriptively "
        "on their panels.")
    rflags.append(
        "MDE_POOLING_DECISION: the registered power spec does not pin the "
        "variance pool; primary = all 480 visual-10 corrupted cells per "
        "subset, with the 90-cell below-floor-s4 variant alongside; "
        "alpha=0.05 two-sided, power 0.80.")
    rflags.append(
        "MSSSIM_SATURATION_RULE: excluded types = min over severities of "
        "calibration ms_ssim_mean >= %s -> %s." % (MSSSIM_SAT_MIN, sat_types))
    rflags.append(
        "RNG_SPEC: numpy PCG64 Generators, seed = int(sha256(label)[:8], "
        "16) — same label->seed rule as extend (which used CPython "
        "random.Random for its subset-level draws); all labels enumerated "
        "in registered_provenance.")

    registered = {
        "registered_provenance": {
            "registered_version": REGISTERED_VERSION,
            "builder_version": REGISTERED_BUILDER_VERSION,
            "spec_source": "draft_v0.md §4.4 (per-query paired bootstrap: "
                           "10,000 within-subset resamples, percentile 95% "
                           "CIs, two-sided sign-flip permutation p with +1 "
                           "smoothing; per-subset MDE; Holm FWER 0.05 at "
                           "m=4; mCE full-ratio bootstrap 2,000 with one "
                           "shared draw per subset) and §4.5 (H3 "
                           "composition protocol)",
            "backbone": {
                "source": "per-query nDCG@5 recomputed from the frozen fp16 "
                          "score matrices (results/merged_v2/matrices) with "
                          "exact trec_eval semantics (ties docid "
                          "DESCENDING, linear gain, idcg cut at 5); "
                          "qrels/orderings from data_cache/corpora with the "
                          "runner's restriction; sidecar orderings "
                          "reindexed to sorted qids x sorted docids",
                "cache_dir": PQ_DIR_LABEL,
                "h3_cache_dir": H3_DIR_LABEL,
                "n_store_rows_validated": len(all_rows),
                "max_abs_diff_mean_perquery_vs_store": float(max_diff),
                "validation": "every store metrics.ndcg@5 value reproduced "
                              "bit-exactly (asserted <= 1e-12)",
            },
            "bootstrap_spec": {
                "rng": "numpy.random.Generator(PCG64(seed))",
                "seed": "int(first 8 hex chars of sha256(label), 16)",
                "labels": ["registered|boot|<subset> (B=10,000 multinomial "
                           "query-resample counts, shared across all "
                           "systems and blocks)",
                           "registered|mceboot|<subset> (B=2,000, shared "
                           "across cells and systems)",
                           "registered|h1flip|<contrast>|<subset> "
                           "(B=10,000 per-query model-label swaps)",
                           "registered|h3flip|<subset> (B=10,000 per-query "
                           "sign flips)",
                           "registered|h3mix|<subset>|<corruption>|s<sev>|"
                           "rho<rho>|rep<i> (mixed-rho page draws)"],
                "draw": "multinomial(n_q, uniform) counts per resample; "
                        "statistics recomputed as count-weighted means",
                "ci": "percentile nearest-rank: lo = sorted[ceil(.025*B)-1],"
                      " hi = sorted[ceil(.975*B)-1]",
                "p": "(1 + #{|T*| >= |T_obs| - 1e-12}) / (B + 1)  [+1 "
                     "smoothing per the registered spec]",
                "B": {"bootstrap": B_BOOT, "mce_full_ratio": B_MCE,
                      "sign_flip": B_FLIP},
            },
            "upgrade_note": "this section UPGRADES the extend section's "
                            "subset-level substitutes to the registered "
                            "per-query inference; extend stays in place and "
                            "the paper cites both with the upgrade noted",
        },
        "league_perquery": league,
        "hard_slice": hard_slice,       # canonical v1.3.0 (the only addition)
        "headline_drops_perquery": headline_pq_section,
        "confirmatory_holm_perquery": confirmatory,
        "h3": h3_section,
        "mde_perquery": mde_section,
        "retr_mce_perquery": retr_mce_pq,
        "mce_floor_sensitivity": floor_sens,
        "ocr_league_repairs": {"tally_conventions_and_bootstrap": tally_section,
                               "surya_macro_variants": surya_macro},
        "mediation_sensitivity": mediation_suite,
        "three_seed_sensitivity": three_seed,
        "_registered_flags": rflags,
    }
    return _to_py(registered)


def _to_py(o):
    """Convert numpy scalars/arrays to plain python for json round6."""
    if isinstance(o, dict):
        return {k: _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_py(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return [_to_py(v) for v in o.tolist()]
    return o
