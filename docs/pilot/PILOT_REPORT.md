# Real-Page Pilot Report (Week 1)

**Date:** 2026-07-01 · **Machine:** Windows 11 laptop (Phase-1 dev box)
**Scope:** first run of the corruption stack on REAL ViDoRe pages (everything before this ran on synthetic pages). Covers the pre-W4 storage pilot, an SSIM-only calibration pilot (W2-3 gate preview), warm throughput on real-size pages, and a visual QA sheet.

> **Note added 2026-07-02 (tier revision; original text below unchanged).** The redistributable-build projections in §2 and §4 assume the pre-demotion Tier-1 of 7 subsets / 6,943 pages. On 2026-07-02 the four syntheticDocQA subsets were demoted to loader-only (`audit/2026-07-01/AUDIT.md` addendum), so the hosted Tier-1 build is now ~2,943 pages ≈ **~53 GB at q85** (~63 GB q90) by the same per-page means. All measurements here are unaffected, and the storage decisions stand: the build still exceeds the ~30 GB local bound (chunked generate→upload→delete remains required), and the tatdqa chunk (≈ 30.2 GB) still needs splitting.

> **Addendum 2026-07-02 (evening) — the actual build supersedes the projections (original text below unchanged).** The Tier-1 shard set was **built locally the same day**: the W4 corpus export deduplicated tatdqa to 277 unique pages and tabfquad to 70 (pixel-checksum-verified), so Tier-1 is **1,347 pages**, and the full build came to **1,347 × 48 = 64,656 JPEG q85 images, 23.1 GB, zero failures**, with a `verify` CLI PASS on a 30-sample bit-identical regeneration check (`data_cache/shards_v1/`). Consequences for this report's conclusions: (i) the ~53 GB / ~63 GB projections above — and even the ~28 GB dedup estimate in §2's caveat — are **superseded** (tatdqa/tabfquad pages, absent from the pilot sample, encode smaller than the projection basis); (ii) the build fits inside the ~30 GB local bound, so the **chunked generate→upload→delete protocol was NOT needed** — the release ran as a straight local build followed by a resumable `upload_large_folder` push to the private staging repository on Hugging Face (tabfquad fully staged, 3,360/3,360 files; bulk upload in flight), and the tatdqa chunk-splitting concern is moot; (iii) the q85 pin from §7 was used as decided; (iv) dim_scan stays out of the built shard set per the separate-artifact recommendation. The per-corruption byte measurements (§2), throughput timings (§4), and SSIM findings (§3) are unaffected as measurements.

## 1. Page sample

Streamed via `datasets==5.0.0` (`streaming=True`, no multi-GB download), deduped by `image_filename`, first N unique pages in streaming order (deterministic). Saved as PNG under `data_cache/pilot_pages/<subset>/` (gitignored); manifest with dimensions at `data_cache/pilot_pages/manifest.csv`.

| subset | HF repo | pages saved | dimensions (W×H) | megapixels |
|---|---|---|---|---|
| shiftproject | vidore/shiftproject_test | 40 | 1654×2339 (all 40) | 3.87 |
| syntheticdocqa_energy | vidore/syntheticDocQA_energy_test | 40 | 1700×2200 ×25, 2200×1700 ×7, plus 1475×1850, 1200×1800, … | 2.16–3.87, median 3.74 |

Total on disk: 117.6 MB PNG (80 pages). Both repos are single-config, single-`test`-split with a decoded PIL `image` column — the page-image column used throughout.

Real pages are ~3.8 MP — roughly 5× the pixel count of the 1024×768 synthetic pages all previous numbers were measured on. Every conclusion below is at native real-page resolution.

## 2. Storage pilot (pre-W4 gate)

20 pages per subset × every corruption × severity (13 types × 4 sev) + clean, encoded in-memory with PIL at JPEG q85 and q90 (default 4:2:0 subsampling). Canonical seeding: `derive_seed(subset_key|image_id|corruption|severity)`.
Raw: `docs/pilot/size_survey_real.csv` (4,240 rows: subset, image_id, corruption, severity, quality, bytes). Aggregates: `docs/pilot/size_survey_real_summary.csv`.

### Bytes/page by corruption (KB, pooled over severities, 40 pages)

| corruption | family | q85 mean / p50 / p90 / max | q90 mean / p50 / p90 / max |
|---|---|---|---|
| clean | – | 447 / 413 / 672 / 757 | 512 / 465 / 775 / 877 |
| bad_photocopy | physical | 439 / 409 / 661 / 751 | 512 / 474 / 771 / 877 |
| brightness | photometric | 408 / 369 / 628 / 768 | 480 / 430 / 747 / 918 |
| contrast | photometric | 248 / 233 / 393 / 569 | 296 / 282 / 475 / 641 |
| defocus_blur | blur | 236 / 226 / 334 / 441 | 280 / 267 / 401 / 533 |
| **dim_scan** | compound | **2136 / 2142 / 2685 / 2726** | **2604 / 2599 / 3196 / 3242** |
| ink_bleed | physical | 473 / 444 / 698 / 809 | 562 / 528 / 835 / 978 |
| jpeg_compression | compression | 353 / 333 / 531 / 628 | 410 / 390 / 620 / 754 |
| motion_blur | blur | 331 / 313 / 481 / 604 | 399 / 378 / 595 / 728 |
| perspective | geometric | 342 / 321 / 494 / 596 | 405 / 381 / 589 / 711 |
| pixelate | compression | 416 / 395 / 639 / 738 | 490 / 462 / 763 / 877 |
| resolution_loss | geometric | 326 / 305 / 471 / 603 | 385 / 363 / 562 / 722 |
| rotation | geometric | 350 / 333 / 512 / 593 | 415 / 394 / 608 / 714 |
| shadow_lighting | physical | 397 / 372 / 590 / 689 | 470 / 438 / 688 / 842 |

Family means (q85): blur 283 KB · photometric 328 KB · geometric 339 KB · compression 384 KB · physical (noise) 436 KB · compound (dim_scan) 2,136 KB · clean 447 KB.

### Noise-family vs blur-family spread

- physical(noise)/blur mean ratio: **1.5×** at both q85 and q90 (436 vs 283 KB at q85).
- The real noise outlier is **dim_scan** (compound: dim + scanner noise): 2,136 KB mean at q85 = **4.8× clean, 7.5× the blur family**, and it grows with severity (sev1→4: 1,588 → 2,655 KB). Noisy gray background defeats JPEG exactly as the WEBP-inversion analysis predicted.
- Per-corruption-mean spread (q85): 236 KB (defocus) → 2,136 KB (dim_scan) ≈ 9×; single-file spread 77 KB → 2,726 KB ≈ 35× — consistent with the ~20× (85 KB–1.9 MB) spread measured in an earlier pilot on smaller pages.
- Within the 12 core types the spread is mild (236–473 KB mean): most corruptions cost *less* than clean to encode (blur/pixelate/contrast destroy high-frequency detail); only ink_bleed exceeds clean (+6%).

### Projected full redistributable build (6,943 Tier-1 pages × 49 conditions)

49 conditions = clean + 12 core types × 4 severities (dim_scan reported separately per taxonomy). Projection = 6,943 × Σ(mean bytes per condition), pooled over both subsets:

| quality | MB/page (49 cond.) | projected total | +dim_scan (53 cond.) |
|---|---|---|---|
| q85 | 18.14 | **126 GB** | 187 GB |
| q90 | 21.43 | **149 GB** | 223 GB |

Per-subset sensitivity (q85): shiftproject-like pages 132 GB, energy-like 120 GB. Caveat: tatdqa/tabfquad pages are not sampled here; if their resolution differs materially the projection shifts proportionally (both ViDoRe subsets sampled sit in a narrow 17–19 MB/page band, so ±20% is a reasonable envelope).

**Decisions informed:**
- **JPEG quality pin: q85.** q90 costs +18% (+23 GB) for no design benefit; q85 is inside the adopted q85–90 band and ImageNet-C-comparable. Remaining check before W4: verify q85 encode does not shift the noise-family calibration bands (re-run SSIM on decode(encode(q85)) vs in-memory for bad_photocopy/ink_bleed/dim_scan).
- **Storage plan vs the ~30 GB chunked-build bound:** the full build (126 GB at q85) is ~4× the peak-local bound and ~46% of current free disk — the chunked generate→upload→delete protocol is REQUIRED, not optional. Per-subset chunks fit under 30 GB for 6 of 7 Tier-1 subsets; **tatdqa (1,663 pages × 18.14 MB ≈ 30.2 GB) marginally exceeds the bound and must be split into ≥2 chunks** (or chunk by subset × corruption-family everywhere for uniformity).
- **dim_scan is a storage decision point:** shipping it adds +61 GB (q85, +48%) for 4 conditions. Recommend: generate/publish dim_scan as a separate optional artifact (it is already reported separately from the 12 core types), or regenerate-on-load for Tier-2-style access.

## 3. Calibration pilot (SSIM covariate only; no OCR engine installed)

`build_calibration_table` on 20 real pages (first 10 per subset), full 13×4 grid, canonical seeds (`dataset="calibration"`). Output: `docs/pilot/calibration_pilot.csv` (52 rows).

SSIM-vs-clean means by severity (monotonicity check — should strictly decrease):

| corruption | sev1 | sev2 | sev3 | sev4 | monotone? |
|---|---|---|---|---|---|
| bad_photocopy | 0.9835 | 0.9557 | 0.9314 | 0.8662 | OK |
| brightness | 0.9705 | 0.9583 | 0.9437 | 0.9282 | OK |
| contrast | 0.9290 | 0.9014 | 0.8689 | 0.8143 | OK |
| defocus_blur | 0.8839 | 0.8446 | 0.7947 | 0.7782 | OK |
| dim_scan | 0.3689 | 0.2488 | 0.1648 | 0.1061 | OK |
| ink_bleed | 0.9935 | 0.9630 | 0.8948 | 0.7911 | OK |
| jpeg_compression | 0.9686 | 0.9640 | 0.9620 | 0.9455 | OK |
| motion_blur | 0.8909 | 0.8482 | 0.8205 | 0.7945 | OK |
| **perspective** | 0.7091 | 0.7088 | 0.7142 | 0.7200 | **VIOLATION** (sev2→3, sev3→4) |
| pixelate | 0.9592 | 0.9503 | 0.9230 | 0.8745 | OK |
| resolution_loss | 0.9638 | 0.9413 | 0.9026 | 0.8607 | OK |
| **rotation** | 0.7103 | 0.7102 | 0.7135 | 0.7194 | **VIOLATION** (sev2→3, sev3→4) |
| shadow_lighting | 0.9797 | 0.9530 | 0.9176 | 0.8314 | OK |

**11/13 strictly monotone.** The two violations are both canvas-transforming geometric types and are structural, not parametric:

- On dense real text pages, any global misalignment immediately saturates single-scale SSIM to a ~0.71 floor (sev1 already sits there); further severity increases are invisible to SSIM. The upticks (+0.005–0.010) are far inside the per-page std (0.071–0.081) — a plateau with noise, not a real reversal. Larger rotations/warps also shrink page content under the expand-canvas→restore-shape geometry policy, adding white border that *raises* SSIM against the page's white margins.
- The QA sheet (§5) confirms the severity ladder is visually monotone for both types, so the corruption parameters are not wrong — the covariate is insensitive.

**Candidate fixes for the W2-3 calibration gate** (in preference order):
1. For the geometric family, rely on the held-out-engine delta-CER covariate (not yet runnable — no OCR engine installed on this box) as the monotonicity evidence; document SSIM as saturating for global geometric transforms.
2. If an image covariate is still wanted for geometric types: MS-SSIM or SSIM after coarse content re-alignment (registration-invariant), or report content-area-masked SSIM (excludes the white-border artifact).
3. Parameter option (only if 1–2 rejected): widen sev1↔sev4 magnitude spacing for rotation/perspective so even saturated SSIM separates — pilot data suggests this buys little (floor is hit at sev1).

## 4. Throughput on real-size pages

Warm timing (1 warm-up + 5 timed reps × 2 pages, median of 10) per corruption × severity on one 1654×2339 and one 1700×2200 page. Raw: `docs/pilot/throughput_pilot.csv`.

| corruption | median ms/page (sev1..4 medians) |
|---|---|
| resolution_loss | 5 (7/4/5/5) |
| rotation | 19 (17/18/19/21) |
| perspective | 20 (18/20/21/24) |
| jpeg_compression | 41 (42/41/42/39) |
| pixelate | 45 (49/46/44/38) |
| ink_bleed | 199 (199/198/199/226) |
| bad_photocopy | 255 (190/351/288/222) |
| contrast | 285 (241/274/297/302) |
| brightness | 316 (385/320/313/312) |
| shadow_lighting | 387 (383/380/419/391) |
| motion_blur | 391 (356/389/393/401) |
| defocus_blur | 494 (503/473/484/515) |
| dim_scan | 627 (607/614/641/650) |
| JPEG q85 encode (clean page) | 41 |

Corruption compute per page over the 48 core conditions: **9.9 s** (+0.4 s for 48 JPEG q85 encodes ≈ **10.3 s/page**).

**Extrapolation, full redistributable generation (6,943 pages × 48 corrupted conditions):**

| workers | wall-clock |
|---|---|
| 1 | **19.9 h** |
| 10 (linear scaling) | **2.0 h** |

**Overnight-run claim: HOLDS with margin.** At the planned 8–12 process workers, even assuming only ~50% parallel efficiency from spawn overhead + laptop thermals, the build lands at ~3.5–5 h — comfortably one overnight. A single worker (19.9 h) would NOT fit one night; parallel generation is load-bearing. I/O adds: writing ~126 GB at even 100 MB/s is ~21 min — negligible. Adding dim_scan (+4 conditions, 627 ms each) adds ~4.8 h single-worker / ~30 min at 10 workers.

Note: real-page brightness now times at 316 ms on 3.87 MP pages vs the pre-optimization 373 ms on 0.8 MP — the §7.5 numpy/cv2 reimplementation is visibly in effect.

## 5. QA sheet on a real page

`scripts/make_qa_sheet.py --image data_cache/pilot_pages/shiftproject/page_100.png --out qa_output/qa_sheet_real.jpg` → wrote `qa_output/qa_sheet_real.jpg` (1.0 MB, clean row + 13 corruptions × 4 severities). Visual inspection: all 53 cells rendered (no Augraphy failures — BadPhotoCopy noise_type pin holding), severity ladders visually monotone including rotation/perspective, no geometry-policy violations (all thumbnails same canvas), dim_scan clearly the perceptually harshest as intended.

## 6. Deliverables written by this pilot

- `data_cache/pilot_pages/{shiftproject,syntheticdocqa_energy}/*.png` + `manifest.csv` (80 pages, 117.6 MB, gitignored)
- `docs/pilot/size_survey_real.csv` (4,240 rows) + `size_survey_real_summary.csv`
- `docs/pilot/calibration_pilot.csv` (52 rows)
- `docs/pilot/throughput_pilot.csv` (53 rows incl. encode row)
- `qa_output/qa_sheet_real.jpg`

## 7. Decision summary

| decision | recommendation | evidence |
|---|---|---|
| JPEG quality pin (85–90 band) | **q85** | q90 = +18% storage (+23 GB) for no stated benefit; pending §7.4 noise-band encode check |
| Storage plan | **Chunked generate→upload→delete mandatory**; split tatdqa into ≥2 chunks; ship dim_scan as separate optional artifact | 126 GB q85 ≫ 30 GB local bound; tatdqa chunk ≈ 30.2 GB; dim_scan alone +61 GB |
| Overnight generation claim | **Holds at 8–12 workers** (~2–5 h); fails at 1 worker (19.9 h) | §4 timings |
| SSIM monotonicity | 11/13 pass; rotation+perspective saturate (~0.71 floor) — covariate insensitivity, not bad parameters; use delta-CER for geometric family at the W2-3 gate | §3 table, QA sheet |
