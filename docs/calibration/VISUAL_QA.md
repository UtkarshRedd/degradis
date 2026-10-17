# W2-3 Visual QA Gate — Severity Strip Review

**Date:** 2026-07-01
**Scope:** rubric-based visual inspection of all 13 corruption types (12 core + `dim_scan`) at severities 1-4 against their clean originals, on 3 contrasting real ViDoRe pages from the 175-page calibration corpus, plus the BadPhotoCopy `noise_type` open question.
**Reviewer protocol:** every strip below was rendered and then actually read at full resolution; verdicts are visual judgments, with grayscale mean and SSIM-to-clean (from `qa_output/strips/strip_stats.csv`) as quantitative aids only. Severity parameters referenced are the provisional values of the time; the locked values are in `configs/taxonomy.yaml`.

## 1. Method

- **Generation:** `scripts/make_strips.py` (run with the repo venv; originally generated the strips from `qa_output/strips/`, moved into `scripts/` at the 2026-07-02 parameter lock). Each corruption is applied through `docrobust.corruptions.apply_corruption` with the **canonical `derive_seed(dataset, image_id, corruption, severity)` seeding** — the strips show exactly the pixels the released benchmark would ship for these pages.
- **Strip layout:** one JPEG per (type, page): `[clean | s1 | s2 | s3 | s4]`, ~2000 px total width. For the two large pages each panel stacks the full page (downscaled) above a fixed **1:1 text-region crop**, so "is s1 perceptible at reading size" is judged on native-resolution glyphs, not on a thumbnail. The tiny tabfquad crop is rendered as a vertical strip at native resolution (a 5-across layout of a 680x184 image at 2000 px total would be unreadable).
- **Labels:** severity, key parameter values, panel gray mean (`m`), SSIM vs clean.

### Pages

| page | subset | size | why chosen |
|---|---|---|---|
| `shiftproject/page_35` | shiftproject | 1654x2339 | dense-text report scan (French), mixed body text + chart |
| `tatdqa/1bcc157b8f0fb5225f4f574489e4c8a1` | tatdqa | 1700x2200 | black-on-white financial-statement table (thin strokes, numerals) |
| `tabfquad/2129` | tabfquad | 680x184 | smallest-width table crop in the corpus; extreme 3.7:1 aspect, ~12 px x-height |

### tabfquad coverage (8 of 13 types)

The 8 most size/severity-sensitive types were rendered on the tiny crop: `rotation`, `resolution_loss`, `jpeg_compression`, `pixelate`, `defocus_blur`, `motion_blur`, `ink_bleed`, `bad_photocopy` — i.e., every type whose effect has a **fixed pixel scale** (blur kernels, JPEG 8x8 blocks, ink kernels, toner blob size) or exercises the expanded-canvas/`restore_shape` interpolation path. The 5 skipped types are **not degenerate on tiny crops**, just uninformative there: `brightness`, `contrast`, `dim_scan` are pixel-wise transfer functions whose appearance is scale-invariant (fully characterized by the two large pages), `shadow_lighting`'s gradient scales with canvas dimensions, and `perspective` shares the canvas/restore machinery already exercised by `rotation`.

## 2. Verdict table

Rubric: **monotone** (s1<s2<s3<s4 visibly ordered), **span** (s1 perceptible-but-mild; s4 severe-but-not-absurd, page still recognizable as a document), **artifacts** (rendering bugs: black wedges, wrong canvas, clipping, inversion), **plausible** (looks like something that happens to real documents).

| type | monotone | span | artifacts | plausible | overall |
|---|---|---|---|---|---|
| brightness | yes | ok (s4 mild by nature on white pages) | none | yes (overexposed scan) | **PASS** |
| contrast | yes | s3→s4 jump disproportionate; s4 near-ghost page | none | yes (toner fade) | **ADJUST** (judgment call) |
| rotation | yes | good; s1 1.5° clearly visible at reading size | none (white fill confirmed, no black wedges) | yes (skewed scan) | **PASS** |
| perspective | yes | good | none | yes (camera capture) | **PASS** |
| resolution_loss | yes | good | none | yes (low-dpi scan) | **PASS** |
| jpeg_compression | weakly (s2≈s3 visually tied) | s1 ok, s4 ok | none | yes | **ADJUST** (judgment call) |
| pixelate | yes on large pages (s1↔s2 near-tie on tiny crop) | good | none | yes | **PASS** (with note) |
| defocus_blur | yes | good (s4 body text gone — acceptable for blur) | none | yes | **PASS** |
| motion_blur | yes | good | none | yes (shake during capture) | **PASS** |
| ink_bleed | yes from s2 | **s1 invisible on all 3 pages** | none | yes | **ADJUST** (unambiguous) |
| shadow_lighting | yes in aggregate; per-step wobble from per-severity light placement | s1 fairly strong entry but acceptable | none | yes (uneven lighting) | **PASS** (with pinning recommendation) |
| bad_photocopy | yes (per-page side pin works) | good; large per-page effect-size variance | none | yes (dirty copier) | **PASS** |
| dim_scan | yes | good | none | yes (dim-light capture) | **PASS** |

No type earned INVESTIGATE: no rendering bugs were found anywhere in the 34 strips (no black corner wedges at any rotation/perspective severity on any page including the extreme-aspect crop, no canvas-size violations, no color inversion, no clipped content).

## 3. Per-type notes

File references are relative to `qa_output/strips/`.

### brightness — PASS
`brightness__shiftproject_page_35.jpg`, `brightness__tatdqa_1bcc157b.jpg`. Ordered whitening at every step on both pages (means 241→247 / 241→250; SSIM 0.970→0.935 / 0.981→0.910). s1 (+0.2 V) is perceptible at reading size mostly as lightened colored text and faded chart gridlines — mild, not invisible. s4 (+0.5) washes the page out but leaves text readable; on already-white document pages the additive V-shift saturates, so brightness is intrinsically the gentlest s4 in the grid. This matches the rationale for dropping IC level 1; no change proposed.

### contrast — ADJUST (judgment call)
`contrast__shiftproject_page_35.jpg`, `contrast__tatdqa_1bcc157b.jpg`. s1-s3 (0.4/0.3/0.2) form an even, clearly ordered fade; s4 (0.05) is a 4x parameter jump that leaves a near-white ghost page — headline and layout still faintly visible at 1:1 (so not the forbidden "fully white page", and the design asks for a "near-illegible 0.05 top end"), but the s3→s4 visual gap dwarfs every other step. **Proposal:** s4 factor 0.05 → **0.1** (IC level 4) for an evenly spaced ladder {0.4, 0.3, 0.2, 0.1}; keep 0.05 only if the near-illegible ceiling is wanted for the retrieval cliff. Author call — both defensible under IC precedent.

### rotation — PASS
`rotation__shiftproject_page_35.jpg`, `rotation__tatdqa_1bcc157b.jpg`, `rotation__tabfquad_2129.jpg`. s1 = 1.5° is unambiguously visible in the 1:1 crops (tilted baselines) — the "invisible s1" worry does not materialize. Ordered through 12°; the angle-dependent white-canvas pad works exactly as designed: zero black wedges, zero clipping, content shrinks gracefully into white margin. Two observations for the record, neither a defect:
1. **SSIM is non-monotone and useless for geometric types** (0.676→0.700 *rising* with severity on shiftproject; same on tatdqa): global misregistration saturates SSIM immediately. The calibration table should not expect an SSIM gradient for rotation/perspective; ΔCER is the informative covariate there.
2. **Extreme-aspect pages trade rotation for scale:** on the 680x184 crop the no-clip pad is dominated by the long side, so s4 shrinks content to ~60% height and the page mean jumps 210→241 (white margin). Inherent to the locked geometry policy; worth one sentence as a documented limitation for wide/short pages.

### perspective — PASS
`perspective__shiftproject_page_35.jpg`, `perspective__tatdqa_1bcc157b.jpg`. s1 (jitter 0.02) is a subtle but perceptible keystone; s2-s4 clearly ordered; s4 (0.13) strongly warped yet fully readable and document-like. White fill clean at all severities. Same SSIM caveat as rotation.

### resolution_loss — PASS
`resolution_loss__shiftproject_page_35.jpg`, `resolution_loss__tatdqa_1bcc157b.jpg`, `resolution_loss__tabfquad_2129.jpg`. Clean monotone softening on all three pages; s1 (x0.7) is mild-but-visible edge softening at 1:1; s4 (x0.25) heavily degrades body text while headers/large numerals stay legible. On the tabfquad crop s4 (170x46 effective) leaves digits barely readable — strong but not degenerate. Plausible low-dpi rescan. No change.

### jpeg_compression — ADJUST (judgment call)
`jpeg_compression__shiftproject_page_35.jpg`, `jpeg_compression__tatdqa_1bcc157b.jpg`, `jpeg_compression__tabfquad_2129.jpg`. s1 (q25) shows perceptible ringing at 1:1; s4 (q7) shows strong blocking/mosquito noise with text still readable — both ends are right. The problem is the middle: **q18 (s2) and q15 (s3) are visually near-indistinguishable at reading size on all three pages** (SSIM deltas 0.965→0.962, 0.948→0.944, 0.931→0.922). The ladder wastes a severity level on a repeat. **Proposal:** respace to **{25, 15, 10, 7}** (IC levels 1, 3, 4, 5 — swaps the dropped level from q10 to q18), giving each step a visible increment. Judgment call because the current {1,2,3,5} subset has cross-family consistency value (contrast/pixelate/defocus/motion use the same subset).

### pixelate — PASS (with note)
`pixelate__shiftproject_page_35.jpg`, `pixelate__tatdqa_1bcc157b.jpg`, `pixelate__tabfquad_2129.jpg`. Ordered on both large pages; s4 (x0.25) blocky but legible; plausible nearest-neighbor upscaling. Note: on the tiny crop, s1 (x0.6) and s2 (x0.5) are a near-tie with an **SSIM inversion** (0.901 vs 0.917) — x0.5 is an exact power-of-two factor that reconstructs more cleanly than fractional x0.6. Visually the two panels are almost interchangeable; at large page sizes the ordering is fine. Not worth breaking IC precedent over; record as a known bottom-rung wobble for small pages.

### defocus_blur — PASS
`defocus_blur__shiftproject_page_35.jpg`, `defocus_blur__tatdqa_1bcc157b.jpg`, `defocus_blur__tabfquad_2129.jpg`. Cleanly ordered; s1 (r3) is a distinctly soft but readable page; s4 (r10) destroys body text while headings and layout survive — within rubric for blur. **Resolution dependence note:** the disk radius is a fixed pixel size, so on the 680x184 crop (12 px x-height) s3 already erases all text and s4 leaves only colored table bands. Expected ImageNet-C-heritage behavior, not a bug; document that effective blur severity is higher for low-resolution pages (tabfquad sits ~1-2 rungs harsher than the nominal level).

### motion_blur — PASS
`motion_blur__shiftproject_page_35.jpg`, `motion_blur__tatdqa_1bcc157b.jpg`, `motion_blur__tabfquad_2129.jpg`. Ordered directional smear; s1 perceptible at 1:1; s4 (r20, σ15) heavy streaking, page still document-like; angle variation across cells (passed-rng draw) behaves as designed. Same fixed-pixel-scale note as defocus for tiny pages.

### ink_bleed — ADJUST (unambiguous, s1 only)
`ink_bleed__shiftproject_page_35.jpg`, `ink_bleed__tatdqa_1bcc157b.jpg`, `ink_bleed__tabfquad_2129.jpg`. s2-s4 are a well-ordered, realistic bleed ladder ending in heavy-but-readable crusty text. But **s1 (intensity 0.2-0.3, kernel 3x3) is invisible at reading size on all three pages** — SSIM 0.995 / 0.991 / 0.982, and the 1:1 crops are indistinguishable from clean. This violates rubric (b) directly: severity 1 currently measures nothing. **Proposal (fix required, exact values author's choice):** raise s1 to roughly the current s2, e.g. `intensity_range=(0.3, 0.45)`, `kernel_size=(5, 5)`, `severity=(0.25, 0.35)`, and optionally nudge s2 to `(0.5, 0.6)` to keep the s1-s2 gap; s3/s4 unchanged.

### shadow_lighting — PASS (with pinning recommendation)
`shadow_lighting__shiftproject_page_35.jpg`, `shadow_lighting__tatdqa_1bcc157b.jpg`. Aggregate darkness is monotone on both pages (means 199/190/164/159 and 199/183/179/149) and every severity keeps all text readable — good span, no artifacts, plausible uneven illumination. Two observations:
1. **Per-severity light-placement wobble.** `light_position`/`direction` are drawn from the seeded global stream, and `derive_seed` hashes severity — so the gradient placement is re-drawn *per (page, severity)*, the same mechanism that broke bad_photocopy monotonicity before the side pin. Here the min_brightness/transparency ladder dominates, so ordering survived on both sampled pages (and the mean is monotone), but the step sizes wobble (tatdqa s2→s3 is −4 grey levels while shiftproject's is −26). **Recommendation (judgment call):** checksum-pin the light position/direction per page, severity-invariant, exactly like `bad_photocopy_noise_side` — it removes placement variance from the severity axis at zero metadata cost. If left as-is, the published calibration table will absorb the wobble as ssim_std.
2. s1 already drops the page mean by ~42 grey levels — a fairly strong entry point, though clearly "mild" in legibility terms. Optional gentler entry: s1 `min_brightness` 96 → 128. Low priority.

### bad_photocopy — PASS
`bad_photocopy__shiftproject_page_35.jpg`, `bad_photocopy__tatdqa_1bcc157b.jpg`, `bad_photocopy__tabfquad_2129.jpg`. The two review pins (noise_type=3, checksum-derived per-page side) demonstrably work: on shiftproject (side=bottom) the toner clouds grow monotonically from the pinned side (means 220→194→181→151), look convincingly like a failing photocopier, and never make the page unrecognizable. No wedges, no inversion.
Effect-size variance across pages is large and should be stated in the calibration write-up: the same severity ladder moves tatdqa only 236→216 (noise landed on sparse table whitespace) and the tiny tabfquad crop only 206→200 (blob scale ~ page scale). Per-page monotonicity — the property the pin was built for — holds in every case; the cross-page spread is what the published ssim/CER bands are for.

### dim_scan — PASS
`dim_scan__shiftproject_page_35.jpg`, `dim_scan__tatdqa_1bcc157b.jpg`. Strictly ordered darker-and-noisier compound (means 191/167/143/119 on both pages — the pixel-wise transfer is page-independent, as expected); s1 is a plainly visible dim/noisy capture with fully readable text; s4 is dark and noisy with readable headings — recognizable document throughout. Chroma speckle at s3/s4 reads as real sensor noise. Note for the calibration table: SSIM collapses immediately (0.39 at s1) — SSIM is noise-dominated and uninformative for this family; ΔCER carries the signal.

## 4. BadPhotoCopy `noise_type` check (an open design question)

Sheet: `bad_photocopy_noise_types__shiftproject_page_35.jpg` (2x4: rows = severity-2/severity-4 parameter rows from `physical.BAD_PHOTOCOPY_PARAMS`; cols = noise_type 1, 2, 3, 5; pinned checksum side `bottom`; apply_corruption-style global seeding; noise_type 4/Worley untouched — it is the deterministic numba crash). Generator: `scripts/bpc_noise_types.py`.

Observed (page gray means s2-eq / s4-eq): nt1 239/185 — uniform fine speckle, reads as scanner static, side-anchoring barely visible, texture is page-wide grain; nt2 231/171 — speckle with wavy streaks that at s4-eq develops locally inverted, fabric-like texture, reads more like analog video noise than copier output; nt3 204/139 — soft low-frequency toner clouds growing from the pinned side, the classic toner-starvation look; nt5 237/207 — sparse blob clusters resembling water/mold spots, patchy coverage and the weakest, least uniform severity separation.

**Recommendation: keep the current pin, `noise_type=3` (Perlin).** It is the only pattern that simultaneously (i) *looks like photocopier degradation* — smooth side-anchored toner-starvation clouds, versus nt1's generic sensor grain, nt2's video-static streaks with implausible local inversion at high severity, and nt5's water-stain blobs; (ii) has the **widest, most uniform severity separability** — mean-darkness span 204→139 between the s2/s4 parameter rows (and 220→151 across the full shipped ladder), with every step visually distinguishable, where nt5 manages only 237→207 and nt1/nt2's fine grain changes density more than appearance; and (iii) is operationally safest — its low-frequency clouds are stable under the JPEG q85-90 encode policy (high-frequency speckle like nt1/nt2 is exactly the content that inflates the noise-family byte budget), and the pin already carries the Worley-crash and side-monotonicity regression tests. No change to `BAD_PHOTOCOPY_NOISE_TYPE`.

## 5. Consolidated parameter proposals for the calibration lock

### Unambiguous fixes
1. **ink_bleed s1 is a null condition** — invisible on all three pages (SSIM ≥ 0.982 everywhere, indistinguishable 1:1 crops). Raise s1 to approximately the current s2 (e.g. `intensity_range=(0.3, 0.45)`, `kernel_size=(5, 5)`, `severity=(0.25, 0.35)`), respacing s2 upward if the s1-s2 gap collapses. A severity level that changes no pixels a reader can see cannot anchor a severity-response curve.

### Judgment calls for the author
2. **contrast s4:** 0.05 → 0.1 for an even ladder; keep 0.05 only if a near-illegible ceiling is deliberately wanted (IC level-5 precedent). Current s4 is within-rubric but the s3→s4 jump is the largest single step in the grid.
3. **jpeg_compression mid-ladder:** {25, 18, 15, 7} → {25, 15, 10, 7}; q18 vs q15 is a visually duplicated level on every page tested. Cost: breaks the uniform IC-{1,2,3,5} subset convention shared with four other types.
4. **shadow_lighting placement pin:** derive light_position/direction from the pixel checksum (severity-invariant, mirroring `bad_photocopy_noise_side`) so gradient placement stops re-randomizing along the severity axis. Ordering survived on both sampled pages without it, so this is robustness hardening, not a defect fix. Optionally soften s1 (min_brightness 96 → 128).
5. **No parameter change, document as limitations:** (a) blur family severity is resolution-dependent (fixed pixel kernels) — tiny pages like tabfquad crops experience ~1-2 rungs harsher blur; conversely bad_photocopy's effect is weaker on tiny pages; (b) rotation/perspective on extreme-aspect pages convert angle into content shrink under the no-clip canvas policy; (c) for the published covariate table, SSIM is non-monotone for geometric types and saturated for noise types (dim_scan s1 ≈ 0.39) — ΔCER is the covariate that carries ordering information for those families.

## 6. Artifacts inventory

- 34 severity strips: `qa_output/strips/<type>__<page_key>.jpg` (13 types x 2 large pages + 8 types x tabfquad crop).
- 1 noise-type sheet: `qa_output/strips/bad_photocopy_noise_types__shiftproject_page_35.jpg`.
- Quantitative aid: `qa_output/strips/strip_stats.csv` (per-panel gray mean + SSIM-to-clean, canonical seeding).
- Generators (re-runnable with the repo venv): `scripts/make_strips.py`, `scripts/bpc_noise_types.py`.

## 7. Addendum — post-fix re-check (2026-07-01)

The §5 proposals were applied ahead of the full calibration run (all four; the optional shadow_lighting s1 softening was NOT taken):

1. **ink_bleed** (`physical.INK_BLEED_PARAMS`, still PROVISIONAL): s1 `(0.2-0.3, k3, sev 0.2-0.3)` → `(0.3-0.45, k5, sev 0.25-0.35)` (≈ old s2); s2 → `(0.5-0.6, k5, sev 0.35-0.45)`; s3 → `(0.65-0.75, k7, sev 0.45-0.6)`; s4 unchanged `(0.8-0.95, k9, sev 0.6-0.8)` — intensity midpoints now ~evenly spaced (0.375/0.55/0.70/0.875).
2. **shadow_lighting placement pin**: `light_position`/`direction` are now checksum-derived per page (`physical.shadow_lighting_placement`, severity-invariant, mirroring `bad_photocopy_noise_side`; ranges mirror augraphy's own inclusive draws) and passed explicitly to `LightingGradient`; only min_brightness/transparency remain on the severity axis. Regression test added (`test_shadow_lighting_placement_pinned_per_page`).
3. **contrast**: `CONTRAST_LEVELS` `(1,2,3,5)` → `(1,2,3,4)`, i.e. s4 factor 0.05 → 0.1 (even ladder {0.4, 0.3, 0.2, 0.1}).
4. **jpeg_compression**: `JPEG_LEVELS` `(1,2,3,5)` → `(1,3,4,5)`, i.e. qualities {25,18,15,7} → {25,15,10,7} (dropped level swaps q10 → q18).

Re-rendered strips (canonical seeding, regenerated in place; matching `strip_stats.csv` rows patched): `ink_bleed__shiftproject_page_35.jpg`, `contrast__shiftproject_page_35.jpg`, `jpeg_compression__shiftproject_page_35.jpg`, `shadow_lighting__shiftproject_page_35.jpg`, `shadow_lighting__tatdqa_1bcc157b.jpg`. Verdicts from reading them at full resolution:

- **ink_bleed — PASS.** s1 is now perceptible at reading size (visible edge fuzz on the 1:1 glyphs; SSIM 0.975 vs the old null 0.995) and the ladder is cleanly monotone through the unchanged s4 (SSIM 0.975/0.946/0.877/0.749).
- **contrast — PASS.** s4 (f0.1) is a faded but plainly legible page, no longer near-ghost; steps are even (SSIM 0.925/0.894/0.857/0.816 — the s3→s4 outlier jump is gone).
- **jpeg_compression — PASS.** Four visually distinct rungs: q25 mild ringing → q15 clear mosquito noise → q10 stronger blocking → q7 heavy blocking; the q18/q15 duplicate is eliminated (SSIM 0.969/0.962/0.952/0.942, even deltas).
- **shadow_lighting — PASS.** Gradient placement is now identical across s1-s4 on each page (checksum-pinned) with only intensity growing; means are monotone with regular steps on both pages (shiftproject 202/185/169/147; tatdqa 205/192/181/166 — the old −4 vs −26 step wobble is gone). All text readable at every severity.

Remaining strips for these types on other pages (`contrast__tatdqa`, `jpeg_compression__tatdqa`/`tabfquad`, `ink_bleed__tatdqa`/`tabfquad`) still show pre-fix parameters; they are superseded by this addendum and will be refreshed by the full calibration run. The locked values are in `configs/taxonomy.yaml`.
