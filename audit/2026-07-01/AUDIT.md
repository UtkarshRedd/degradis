# DocRobust Live License Audit — W1 Gate

- **Audit date:** 2026-07-01 (local; API calls executed ~2026-07-02T01:39 UTC)
- **Tool:** `scripts/license_audit.py` (huggingface_hub 1.21.0, unauthenticated), re-runnable:
  `python scripts/license_audit.py --out-dir audit/<date>`
- **Evidence:** per-repo `<repo_sanitized>.json` (structured metadata) + `<repo_sanitized>.card.md`
  (raw card snapshot, frontmatter + body) in this directory; machine-readable `audit_summary.json`.
- **Match rule:** live HF card `license` tag set must equal exactly {registry `license_tag`}.
- **Result: 10/10 audited subsets MATCH. Exit code 0. No repos 404'd, none gated, none private.**
  `rvl_cdip` and `tobacco3482` (Tier 3, eval-only) have no `hf_repo` and are out of scope by design.

## Results table

| subset | hf_repo | expected tag | live tag | verdict | revision SHA | last modified (UTC) | gated | downloads |
|---|---|---|---|---|---|---|---|---|
| arxivqa | vidore/arxivqa_test_subsampled | cc-by-sa-4.0 | cc-by-sa-4.0 | MATCH | `b8a106812c8682bab08935cf5d1b4566c82562de` | 2025-06-20 15:48:48 | no | 2294 |
| docvqa | vidore/docvqa_test_subsampled | mit | mit | MATCH | `49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6` | 2025-06-20 15:49:00 | no | 3022 |
| infovqa | vidore/infovqa_test_subsampled | mit | mit | MATCH | `f793e830aaeae1ceb8a2df626fc555b3fd04d3db` | 2025-06-20 15:42:06 | no | 2069 |
| shiftproject | vidore/shiftproject_test | mit | mit | MATCH | `6e6223b3839a3f4e62d676e70a1b715ee520cc66` | 2025-06-20 15:43:22 | no | 1693 |
| syntheticdocqa_artificial_intelligence | vidore/syntheticDocQA_artificial_intelligence_test | mit | mit | MATCH | `5694fec64c57f7380f918435f9234b96d817b82a` | 2025-06-20 15:43:33 | no | 1872 |
| syntheticdocqa_energy | vidore/syntheticDocQA_energy_test | mit | mit | MATCH | `a2f2f358463b03b84506849460ab5094a358526c` | 2025-06-20 15:43:42 | no | 1676 |
| syntheticdocqa_government_reports | vidore/syntheticDocQA_government_reports_test | mit | mit | MATCH | `91cf66572d89c9cccac0661de227acaf04b44f64` | 2025-06-20 15:43:50 | no | 1631 |
| syntheticdocqa_healthcare_industry | vidore/syntheticDocQA_healthcare_industry_test | mit | mit | MATCH | `d973f3da3e60c8eaf566efa2f7d2a1515cba40ed` | 2025-06-20 15:44:14 | no | 1669 |
| tabfquad | vidore/tabfquad_test_subsampled | mit | mit | MATCH | `16c8e633612fbda7400bfcbbc31d61a7534f580f` | 2025-06-20 15:42:42 | no | 2047 |
| tatdqa | vidore/tatdqa_test | cc-by-4.0 | cc-by-4.0 | MATCH | `b46fea43695e14697510104a3331d9e88683a416` | 2025-06-20 15:43:08 | no | 1987 |

All ten repos share a 2025-06-20 lastModified cluster (an org-wide card update — the live
frontmatter now carries the `visual-document-retrieval` task category); nothing has moved since.

## Tag vs. upstream rights — non-obvious subsets

Per LICENSING.md Principle 1, the HF tag covers ILLUIN's *compilation* (queries, qrels,
packaging), not necessarily the underlying page images. What the live cards actually say:

### docvqa (`mit` tag, loader-only) — tier confirmed

The live card states the images' origin explicitly: *"This is the test set taken from the
DocVQA dataset. It includes collected images from the UCSF Industry Documents Library.
Questions and answers were manually annotated."* The MIT tag cannot convey rights over
UCSF Industry Documents Library scans (litigation-released tobacco-industry documents with
their own library terms of use). The card carries no opt-out or terms language of its own.
The live card directly corroborates the registry's `upstream_note`. **Loader-only stands.**

### infovqa (`mit` tag, loader-only) — tier confirmed; registry note wording needs correction

The live card states: *"includes infographics collected from the Internet using the search
query 'infographics'. Questions and answers were manually annotated."* Web-scraped
infographics from unnamed publishers mean the MIT tag covers ILLUIN's packaging only; the
individual images have unknown, heterogeneous copyright. That alone justifies loader-only.
**However**, the registry `upstream_note` says "opt-out flags on upstream card" — the live
ViDoRe card (frontmatter, repo tags, and body all captured in evidence) contains **no
opt-out flags or opt-out language whatsoever**. If that claim referred to the ViDoRe HF
card, it is stale/wrong; if it referred to the original InfographicVQA distribution
(docvqa.org), it should say so. Recommended (not applied here): reword the note to
"web-scraped infographics, unknown per-image rights; tag covers ILLUIN compilation" —
a wording fix only, no tier change. **Loader-only stands** on the scraped-image rationale.

### arxivqa (`cc-by-sa-4.0` tag, loader-only) — tier confirmed

The live card: *"This is a VQA dataset based on figures extracted from arXiv publications
taken from ArXiVQA dataset from Multimodal ArXiv. The questions were generated synthetically
using GPT-4 Vision."* No mention of any license filtering of the source figures, which
matches the design doc's finding (upstream Multimodal ArXiv did no license filtering; the
mm-arxiv page claims CC BY-NC). arXiv figures are copyrighted by their paper authors under
assorted terms (most arXiv submissions grant only a non-exclusive distribution license), so
the repo-level CC-BY-SA-4.0 tag cannot be sound for the images — the tag conflicts with
upstream rights. A cosmetic oddity supports the "tag applied loosely" reading: the card's
`pretty_name` is literally *"Creative Commons Attribution-ShareAlike 4.0 International
License"*. Per the standing rule: **loader-only
stands; DocRobust ships no CC-BY-SA copyleft shard.**

### tatdqa (`cc-by-4.0` tag, Tier 1 redistributable) — tier confirmed

The live card: *"TAT-DQA is a large-scale Document VQA dataset that was constructed from
publicly available real-world financial reports... Questions and answers were manually
annotated by human experts in finance."* The CC-BY-4.0 tag matches the upstream TAT-DQA
project's own release license; the page images are renders of publicly filed/published
financial reports (factual disclosure documents companies publish for public consumption),
and upstream TAT-DQA and ViDoRe both redistribute them under that tag — DocRobust inherits
the same terms and precedent. No opt-out or restrictive terms language appears on the card.
**Redistributable stands**, with the CC-BY-4.0 §3(a)(1)(B) modification notice
(`modification_notice_required=True` in the registry) since corrupted pages are modified
works: the derivative card must indicate the images were modified and retain attribution.

### shiftproject (`mit` tag, Tier 1 redistributable) — tier confirmed

The live card: *"We collected 5 large documents from the Shift Project reports... We
associated these with 100 questions and answers generated using Claude-3 Sonnet"*, with
human annotators filtering for quality. The Shift Project (theshiftproject.org) publishes
its reports for free public distribution, and ILLUIN — which collected and released the
pages under MIT with the Shift Project named on the card — is the precedent DocRobust
inherits. No opt-out or terms language appears on the card. Provenance detail worth carrying
into the derivative card: queries are Claude-3 Sonnet generated (model-generated text, no
additional rights holder). **Redistributable stands.**

## Demotion decisions (standing rule: ambiguous tag → loader-only)

Checked honestly against the live cards; **no demotions required**:

- **No Tier-1 subset shows an ambiguous tag.** The four syntheticDocQA subsets, shiftproject,
  and tabfquad are `mit` live (ILLUIN's own synthetic/collected pages — tag holder and image
  provenance align); tatdqa is `cc-by-4.0` live matching upstream TAT-DQA's own license.
- The two known tag-vs-rights conflicts (**arxivqa**, and **docvqa/infovqa**'s
  compilation-only MIT tags) are *already* loader-only in the registry — the demotions were
  taken at design time and the live cards confirm they remain the right calls.
- No new opt-out flags, gating, or restrictive terms appeared on any live card that would
  force an existing Tier-1 subset down. The only correction flagged is the *wording* of the
  infovqa `upstream_note` (see above), which does not affect its tier.

## W4 pinning note

The revision SHAs recorded in the table above (and in each `<repo>.json` under
`revision_sha`) are **candidates for the W4 pinning gate**. Per the registry docstring,
`hf_revision` stays `None` until W4; **this audit did not edit the registry**, and
`scripts/license_audit.py` never writes to it. At W4, pin from a fresh re-run of this script
(same out-dir convention, new date) and diff against this snapshot to detect drift; all ten
repos were static since 2025-06-20 as of this audit.

---

## Addendum (2026-07-02): syntheticDocQA Tier-1 rationale corrected — 4 subsets demoted

The original text above is unchanged; this addendum records a correction found one day later.

**What was wrong.** The "Demotion decisions" section's Tier-1 rationale for the four
syntheticDocQA subsets — *"ILLUIN's own synthetic/collected pages — tag holder and image
provenance align"* — is **inaccurate**. Per the ColPali paper's construction methodology
(the authoritative description of how the `vidore/syntheticDocQA_*` sets were built),
the **page images are web-crawled**: topical PDFs collected from Google-search results via
GPT-3.5-seeded SerpAPI queries. Only the **queries** are ILLUIN-synthetic (LLM-generated,
human-filtered). "Synthetic" in the dataset name refers to the queries, not the pages. The
tag holder (ILLUIN) and the image provenance (unnamed web publishers) therefore do **not**
align; the MIT tag covers the compilation only — the same structure as infovqa, which this
audit kept loader-only on exactly that scraped-image rationale.

**How it was found.** A dedicated copyright risk review (2026-07-02; 3-agent verified web
check — ColPali paper methodology, live cards, Shift Project terms, HF takedown/precedent
scan) re-examined the Tier-1 subsets' image provenance beyond what the live HF cards state
(the syntheticDocQA cards do not describe page sourcing, which is why the W1 card-based
audit missed it).

**Outcome (researcher-approved).** All four syntheticDocQA subsets are demoted
redistributable → loader-only per the standing rule (ambiguous rights → loader-only) —
the same threshold that moved arxivqa at design time and would have moved these four had
the crawl provenance been on the cards. Applied 2026-07-02 in `data/registry.py`,
`LICENSING.md`, and the methods docs; tier split is now **3 redistributable / 7
loader-only / 2 eval-only**. `hf_revision` pins and all counts are unaffected; the
benchmark remains 100% bit-reproducible (Tier-2 subsets reproduce via the verified
deterministic loader).

**Corrected justification for the record.** syntheticDocQA_{artificial_intelligence,
energy, government_reports, healthcare_industry}: `mit` live tag (confirmed above, still
MATCH) covers ILLUIN's queries/qrels/packaging; page images are web-crawled topical PDFs
with unknown, heterogeneous per-image rights → **loader-only**.
