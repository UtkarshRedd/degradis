"""ViDoRe subset registry encoding the LICENSING.md tier structure.

Tier semantics (LICENSING.md is the authority; this module must mirror it exactly):
- "redistributable": corrupted derivatives shipped on HF under the upstream tag,
  with the full provenance chain in the dataset card.
- "loader_only": corruption script + deterministic on-the-fly loader only;
  page images are never redistributed.
- "eval_only": never redistributed in any form; published output is IDs + scores.

``license_tag`` is the upstream HF tag inherited verbatim (tag covers ILLUIN's
compilation, not necessarily the page images — see ``upstream_note``).

Tier split: 2 redistributable / 8 loader_only / 2 eval_only on the v1.0 grid
(plus 2 loader_only v1.1 hard-split subsets and 1 redistributable v1.1 generated
subset, see the end of this docstring). The 4 syntheticDocQA
subsets were demoted redistributable -> loader_only on 2026-07-02 (copyright risk
review): the ColPali paper's construction crawls topical PDFs from the web
(GPT-3.5-seeded search queries, SerpAPI) and synthesizes only the QUERIES, so the
MIT tag cannot convey rights over the page images — structurally identical to
infovqa, which was loader-only from the start. On 2026-09-25 tabfquad moved
redistributable -> loader_only as well (author decision): its MIT tag covers the
TabFQuAD/ViDoRe compilation, but the French table images are crops from unnamed
source documents whose per-image rights could not be established — the ground
that put infovqa and syntheticDocQA in the loader tier. The split was 3 / 7 / 2
from 2026-07-02 to 2026-09-25. tabfquad's 2026-07-02 shard manifest (seeds +
decoded-pixel checksums) stays valid as a loader-tier manifest; its corrupted
images are no longer redistributed.

``hf_revision``: upstream HF commit SHA per subset, pinned 2026-07-01 from the
W1 audit (audit/2026-07-01/audit_summary.json, W4 pinning gate). The two
eval-only placeholders have no hf_repo and stay None. Published scores
reference (upstream revision, corruption-code version, taxonomy version).

Counts — verified 2026-07-01 against the pinned revisions via the HF
datasets-server ``/size`` and ``/statistics`` APIs (full splits, partial=false;
repo heads still equalled the pinned SHAs at verification time); at that stage
NO numeric value changed. All 10 HF-backed subsets have since been
EXPORT-VERIFIED on 2026-07-02 (``scripts/export_corpus.py``: full download at
the pinned revisions, pages deduplicated by ``(image_filename, page)`` with
bit-identical pixel checksums enforced within every dedup group) — the 3
subsets then redistributable (tabfquad included) in the W4 corpus export, the
other 7 in the loader-tier corpus export — resolving every deduplicated unique-page count
the API could not observe. ``approx_queries`` and ``approx_corpus_pages`` are
now EXACT for all 10 HF-backed subsets:
- shiftproject: 1,000 rows -> 1,000 unique pages (1,000 distinct
  image_filenames, no pixel duplicates merged); exactly 100 rows carry a
  non-null query (900 nulls) => 100 queries.
- syntheticDocQA (4 subsets): 1,000 rows each, BUT repeated ``image_filename``
  values deduplicate (bit-identical pixels enforced within every group), so
  the pre-export "one page per row => 1,000 EXACT" reading of the API stats
  was wrong for these. Export-verified unique pages:
  artificial_intelligence 968, energy 977, government_reports 972,
  healthcare_industry 965. energy and healthcare_industry each carry 2
  cross-key pixel-identical pages (distinct filenames, identical pixels —
  kept as distinct corpus pages; the key is the identity). 100 non-null
  queries each (900 nulls) => ``approx_queries=100`` unchanged.
- docvqa / infovqa / arxivqa: 500 rows -> 500 unique pages each (500 distinct
  filenames, no dedup merges, no cross-key pixel duplicates) => the per-row
  count of 500 is now EXACT as a unique-page count; zero null queries =>
  500 queries each.
- tabfquad: 280 rows, zero null queries => ``approx_queries=280`` is EXACT.
  Export-verified 2026-07-02: the 280 row images deduplicate to exactly 70
  unique table pages (exactly 4 queries per page, pixel-checksum verified)
  => ``approx_corpus_pages=70`` is EXACT (was 280 per-row images).
- tatdqa: 1,663 rows = QA pairs with zero null queries =>
  ``approx_queries=1663`` is EXACT. Export-verified 2026-07-02: the rows
  deduplicate to exactly 277 unique pages — matching the 277 unique
  ``image_filename`` values the statistics API reported; the ``page`` column
  never splits a filename group, and 6 pages are pixel-identical under
  different filenames (kept as distinct corpus pages) =>
  ``approx_corpus_pages=277`` is EXACT (was ~1,663 pending the export).
- rvl_cdip / tobacco3482 (eval-only, no hf_repo): plan-table values, unaudited.
Full-corpus totals over the 10 HF-backed subsets (export-verified 2026-07-02):
6,729 unique pages, 3,943 queries.

v1.1 hard split (WS-D, PS-D.1-D.3 of docs/paper/V1_1_PRESPEC.md; pinned
2026-09-25 from docs/v1_1/ws_d/candidates.json): two loader-only subsets carry
``grid="v1.1"`` so that every v1.0 consumer (matrix driver defaults, merge
coverage, pod budget math, the 6,729 / 3,943 totals) keeps enumerating exactly
the ten v1.0 HF-backed subsets (``grid="v1.0"``, the default). Counts are
measured from the pinned parquet files by ``scripts/export_corpus.py``:
- vidore_v3_finance_en: 2,942 corpus rows = 2,942 unique (doc_id,
  page_number_in_doc) pages over six FY2024 10-K filings; 309 English queries
  (of 1,854 rows in six languages), every one with >= 1 relevant page; 1,461
  graded qrels (1 critically / 2 fully relevant).
- realmmrag_finslides: 2,593 rows -> 2,280 unique pages (2,280 distinct
  image_filenames, 65 decks); 1,052 rows carry a non-null query (1,541 nulls),
  one gold page each => 1,052 queries.

Generated subsets (v1.1; PS-C.a (e) of docs/paper/V1_1_PRESPEC.md): a subset whose
pages Degradis renders itself has no upstream repo to pin. Its ``SubsetSpec``
carries a ``GeneratedSource`` instead of ``hf_repo``/``hf_revision``: the
generator script and version, the master seed and seed schedule, the SHA-256 of
every font file the generator may draw with, and a content pin over the decoded
pixels (``pixel_manifest_sha256``, see ``pixel_manifest_digest``) -- the
counterpart of an upstream commit SHA. ``hf_repo=None`` is therefore allowed for
eval-only placeholders (no corpus) and for generated subsets (a local corpus
regenerated from the pin), never otherwise.
- template_collapse_v1_1 (WS-C, PS-C): 200 template families x 8 sibling pages =
  1,600 synthetic pages in five enterprise genres (fictitious entities, DejaVu
  fonts); 4,800 queries (one per page and evidence stratum) in two phrasings
  (primary with family cues, and the v1.0 pilot's style) => 9,600 query rows;
  redistributable (the pages are Degradis-authored); grid "v1.1".
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, Literal

Tier = Literal["redistributable", "loader_only", "eval_only"]

TIERS: tuple[Tier, ...] = ("redistributable", "loader_only", "eval_only")

# Which benchmark grid a subset belongs to. "v1.0" = the ten HF-backed subsets
# of the frozen v1.0 matrix (plus the two eval-only placeholders); "v1.1" = the
# hard-split additions of PS-D and the generated template-collapse split of PS-C,
# which are never pooled with the v1.0 macro.
Grid = Literal["v1.0", "v1.1"]

GRIDS: tuple[Grid, ...] = ("v1.0", "v1.1")

_SHA40 = re.compile(r"[0-9a-f]{40}")
_SHA64 = re.compile(r"[0-9a-f]{64}")


def pixel_manifest_digest(pairs: Iterable[tuple[str, str]]) -> str:
    """Content pin of a generated subset.

    SHA-256 over the UTF-8 lines ``"<image_id>\\t<pixel_checksum>\\n"`` sorted by
    image_id, where ``pixel_checksum`` is ``corruptions.base.pixel_checksum`` of
    the decoded RGB page (so the pin is independent of the PNG encoder, unlike a
    hash of the files). The WS-C generator writes the same digest into the
    export's ``meta.json``.
    """
    h = hashlib.sha256()
    for image_id, checksum in sorted(pairs):
        h.update(f"{image_id}\t{checksum}\n".encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class GeneratedSource:
    """Provenance of a generated subset (stands in for hf_repo + hf_revision).

    ``generator`` and ``config`` are repository-relative paths (the script and the
    committed generator config that spells out the full seed schedule and the
    library versions); ``font_sha256`` lists ``(font file name, SHA-256)`` for every
    face the generator may draw with, sorted by name; ``pixel_manifest_sha256``
    pins the page content (``pixel_manifest_digest``). Regenerating the subset
    with the same generator version, seed and fonts must reproduce the pin.
    """

    generator: str
    generator_version: str
    master_seed: int
    seed_schedule: str
    font_sha256: tuple[tuple[str, str], ...]
    pixel_manifest_sha256: str
    config: str | None = None

    def __post_init__(self) -> None:
        if not self.generator.endswith(".py") or "\\" in self.generator or self.generator.startswith("/"):
            raise ValueError(f"generator must be a repository-relative .py path, got {self.generator!r}")
        if self.config is not None and ("\\" in self.config or self.config.startswith("/")):
            raise ValueError(f"config must be a repository-relative path, got {self.config!r}")
        if not self.generator_version.strip():
            raise ValueError("generator_version must be non-empty")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int) or self.master_seed < 0:
            raise ValueError(f"master_seed must be a non-negative int, got {self.master_seed!r}")
        if not self.seed_schedule.strip():
            raise ValueError("seed_schedule must be non-empty")
        if not self.font_sha256:
            raise ValueError("font_sha256 must list every font file the generator may use")
        names = [name for name, _ in self.font_sha256]
        if names != sorted(set(names)):
            raise ValueError("font_sha256 must be sorted by file name without duplicates")
        for name, digest in self.font_sha256:
            if not name or "/" in name or "\\" in name:
                raise ValueError(f"font entry must be a bare file name, got {name!r}")
            if not _SHA64.fullmatch(digest):
                raise ValueError(f"font {name!r}: SHA-256 must be 64 lowercase hex chars, got {digest!r}")
        if not _SHA64.fullmatch(self.pixel_manifest_sha256):
            raise ValueError(
                f"pixel_manifest_sha256 must be 64 lowercase hex chars, got {self.pixel_manifest_sha256!r}"
            )

    @property
    def revision(self) -> str:
        """Human-readable pin stamped into result rows in place of an upstream revision."""
        return f"generated:{self.generator_version}:seed={self.master_seed}:pixels={self.pixel_manifest_sha256[:16]}"

# Upstream commit SHAs pinned 2026-07-01 from audit/2026-07-01/audit_summary.json
# (W4 pinning gate). Keyed by subset key; eval-only placeholders are absent.
_PINNED_REVISIONS: dict[str, str] = {
    "arxivqa": "b8a106812c8682bab08935cf5d1b4566c82562de",
    "docvqa": "49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6",
    "infovqa": "f793e830aaeae1ceb8a2df626fc555b3fd04d3db",
    "shiftproject": "6e6223b3839a3f4e62d676e70a1b715ee520cc66",
    "syntheticdocqa_artificial_intelligence": "5694fec64c57f7380f918435f9234b96d817b82a",
    "syntheticdocqa_energy": "a2f2f358463b03b84506849460ab5094a358526c",
    "syntheticdocqa_government_reports": "91cf66572d89c9cccac0661de227acaf04b44f64",
    "syntheticdocqa_healthcare_industry": "d973f3da3e60c8eaf566efa2f7d2a1515cba40ed",
    "tabfquad": "16c8e633612fbda7400bfcbbc31d61a7534f580f",
    "tatdqa": "b46fea43695e14697510104a3331d9e88683a416",
    # v1.1 hard split (WS-D): pinned 2026-09-25 from docs/v1_1/ws_d/candidates.json
    # (repo heads at verification time; the finance_en card's own evaluation
    # commit 0fe65080... is older and deliberately NOT the pin).
    "vidore_v3_finance_en": "7f432c176d82e27546501ad8064a713ac3071809",
    "realmmrag_finslides": "a4fafbf2868cddcc79c4ee522e59b8f8b993cdde",
}


@dataclass(frozen=True)
class SubsetSpec:
    key: str
    hf_repo: str | None  # None only for eval_only placeholders and generated subsets (``generated``)
    tier: Tier
    license_tag: str
    upstream_note: str
    approx_queries: int  # EXACT for all 10 HF-backed subsets (verified 2026-07-01; module docstring)
    # EXACT deduplicated unique-page count for all 10 HF-backed subsets —
    # export-verified at the pinned revisions 2026-07-02 (W4 corpus export for
    # the 3 subsets then redistributable, tabfquad included; loader-tier corpus
    # export for the other 7; module docstring). Plan-table values for the 2
    # eval-only placeholders (unaudited).
    approx_corpus_pages: int
    hf_revision: str | None = None  # upstream commit SHA (40-hex), pinned 2026-07-01 (W4); None => eval_only
    modification_notice_required: bool = False  # CC-BY-4.0 §3(a)(1)(B)
    grid: Grid = "v1.0"  # "v1.0" (frozen matrix, default) | "v1.1" (PS-D hard split, generated subsets)
    generated: GeneratedSource | None = None  # generated subset: pinned generator + seeds + fonts + pixels (PS-C.a (e))

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"unknown tier {self.tier!r}; expected one of {TIERS}")
        if self.grid not in GRIDS:
            raise ValueError(f"subset {self.key!r}: unknown grid {self.grid!r}; expected one of {GRIDS}")
        if self.generated is not None:
            if not isinstance(self.generated, GeneratedSource):
                raise ValueError(f"subset {self.key!r}: generated must be a GeneratedSource")
            if self.hf_repo is not None or self.hf_revision is not None:
                raise ValueError(f"subset {self.key!r}: a generated subset has no hf_repo / hf_revision")
            if self.tier == "eval_only":
                raise ValueError(f"subset {self.key!r}: a generated subset has a corpus; it cannot be eval_only")
        if self.hf_repo is None and self.tier != "eval_only" and self.generated is None:
            raise ValueError(
                f"subset {self.key!r}: hf_repo (or a generated source) required for tier {self.tier!r}"
            )
        if self.hf_revision is not None:
            if self.hf_repo is None:
                raise ValueError(f"subset {self.key!r}: hf_revision set without an hf_repo")
            if not _SHA40.fullmatch(self.hf_revision):
                raise ValueError(
                    f"subset {self.key!r}: hf_revision must be a 40-char lowercase hex "
                    f"commit SHA, got {self.hf_revision!r}"
                )

    @property
    def source_kind(self) -> Literal["hf", "generated", "none"]:
        """Where the clean pages come from: a pinned HF repo, a pinned generator, or nowhere (eval-only)."""
        if self.hf_repo is not None:
            return "hf"
        return "generated" if self.generated is not None else "none"

    @property
    def has_corpus(self) -> bool:
        """True when the subset has clean pages to corrupt and score (HF-backed or generated)."""
        return self.source_kind != "none"


# Export-verified 2026-07-02 (loader-tier corpus export, scripts/export_corpus.py):
# each syntheticDocQA test split has 1,000 rows, but repeated image_filename
# values deduplicate (bit-identical pixels enforced within every dedup group),
# so unique pages < rows — the earlier "one page per row => 1000" API reading
# was wrong for these subsets.
_SYNTHETIC_UNIQUE_PAGES: dict[str, int] = {
    "artificial_intelligence": 968,
    "energy": 977,
    "government_reports": 972,
    "healthcare_industry": 965,
}


def _synthetic(topic: str) -> SubsetSpec:
    return SubsetSpec(
        key=f"syntheticdocqa_{topic}",
        hf_repo=f"vidore/syntheticDocQA_{topic}_test",
        tier="loader_only",
        license_tag="mit",
        upstream_note=(
            "MIT tag covers ILLUIN's compilation (queries); pages are web-crawled "
            "topical PDFs with unknown per-image rights (ColPali paper crawl "
            "methodology) — demoted per the standing ambiguity rule, "
            "2026-07-02 risk review"
        ),
        approx_queries=100,
        approx_corpus_pages=_SYNTHETIC_UNIQUE_PAGES[topic],
        hf_revision=_PINNED_REVISIONS[f"syntheticdocqa_{topic}"],
    )


_SUBSET_LIST: tuple[SubsetSpec, ...] = (
    # --- Tier 1: redistributable derivatives (2) ---
    SubsetSpec(
        key="shiftproject",
        hf_repo="vidore/shiftproject_test",
        tier="redistributable",
        license_tag="mit",
        upstream_note="Shift Project reports via ViDoRe; MIT tag on card",
        approx_queries=100,
        approx_corpus_pages=1000,
        hf_revision=_PINNED_REVISIONS["shiftproject"],
    ),
    SubsetSpec(
        key="tatdqa",
        hf_repo="vidore/tatdqa_test",
        tier="redistributable",
        license_tag="cc-by-4.0",
        upstream_note="TAT-DQA financial reports; CC-BY-4.0 modification notice per §3(a)(1)(B)",
        approx_queries=1663,
        # Export-verified 2026-07-02 (W4 corpus export): 1,663 rows deduplicate to
        # exactly 277 unique pages (was ~1,663 per-row images pending the export).
        approx_corpus_pages=277,
        hf_revision=_PINNED_REVISIONS["tatdqa"],
        modification_notice_required=True,
    ),
    # --- Tier 2: loader-only (8) — corruption script + deterministic loader, no image redistribution ---
    # tabfquad moved here from Tier 1 on 2026-09-25: the per-image rights of its
    # table crops could not be established. Its 2026-07-02 shard manifest stays a
    # valid loader-tier manifest (seeds + decoded-pixel checksums).
    SubsetSpec(
        key="tabfquad",
        hf_repo="vidore/tabfquad_test_subsampled",
        tier="loader_only",
        license_tag="mit",
        upstream_note=(
            "TabFQuAD French tables via ViDoRe; MIT tag on card covers the TabFQuAD/ViDoRe "
            "compilation, but the table images are crops from unnamed source documents "
            "whose per-image rights could not be established — moved redistributable -> "
            "loader-only 2026-09-25 (author decision; same ground as infovqa and syntheticDocQA)"
        ),
        approx_queries=280,
        # Export-verified 2026-07-02 (W4 corpus export): 280 rows deduplicate to
        # exactly 70 unique table pages (4 queries per page; was 280 per-row images).
        approx_corpus_pages=70,
        hf_revision=_PINNED_REVISIONS["tabfquad"],
    ),
    # The 4 syntheticDocQA subsets were demoted from redistributable 2026-07-02:
    # only their QUERIES are ILLUIN-synthetic; the pages are web-crawled PDFs
    # (ColPali paper crawl) with unknown per-image rights — same structure as infovqa.
    _synthetic("artificial_intelligence"),
    _synthetic("energy"),
    _synthetic("government_reports"),
    _synthetic("healthcare_industry"),
    SubsetSpec(
        key="docvqa",
        hf_repo="vidore/docvqa_test_subsampled",
        tier="loader_only",
        license_tag="mit",
        upstream_note="Tag covers ILLUIN compilation; page images under UCSF Industry Documents Library terms",
        approx_queries=500,
        # Export-verified 2026-07-02 (loader-tier corpus export): 500 rows ->
        # 500 unique pages (500 distinct filenames, no dedup merges) => EXACT.
        approx_corpus_pages=500,
        hf_revision=_PINNED_REVISIONS["docvqa"],
    ),
    SubsetSpec(
        key="infovqa",
        hf_repo="vidore/infovqa_test_subsampled",
        tier="loader_only",
        license_tag="mit",
        upstream_note=(
            "Tag covers ILLUIN compilation; underlying infographics web-scraped "
            "('collected from the Internet' per card, audited 2026-07-01) with "
            "unknown per-image rights"
        ),
        approx_queries=500,
        # Export-verified 2026-07-02 (loader-tier corpus export): 500 rows ->
        # 500 unique pages (500 distinct filenames, no dedup merges) => EXACT.
        approx_corpus_pages=500,
        hf_revision=_PINNED_REVISIONS["infovqa"],
    ),
    SubsetSpec(
        key="arxivqa",
        hf_repo="vidore/arxivqa_test_subsampled",
        tier="loader_only",
        license_tag="cc-by-sa-4.0",
        upstream_note=(
            "HF cc-by-sa-4.0 tag conflicts with upstream arXiv-figure rights "
            "(no license filtering upstream) — loader-only, NOT a copyleft shard"
        ),
        approx_queries=500,
        # Export-verified 2026-07-02 (loader-tier corpus export): 500 rows ->
        # 500 unique pages (500 distinct filenames, no dedup merges) => EXACT.
        approx_corpus_pages=500,
        hf_revision=_PINNED_REVISIONS["arxivqa"],
    ),
    # --- v1.1 hard split (PS-D, WS-D): loader-only (2), grid="v1.1" — never pooled with the v1.0 ten ---
    SubsetSpec(
        key="vidore_v3_finance_en",
        hf_repo="vidore/vidore_v3_finance_en",
        tier="loader_only",
        license_tag="cc-by-4.0",
        upstream_note=(
            "ViDoRe V3 finance_en: six FY2024 10-K filings (JPM, WFC, C, GS, BAC, MS) "
            "whose pages are public-domain SEC filings (documents_metadata.license = "
            "'Public Domain (Website section of https://www.sec.gov/about/privacy-information)'); "
            "the CC-BY-4.0 tag covers ILLUIN's queries, graded qrels (1 critically / 2 fully "
            "relevant), content_type labels and bounding boxes. Loader-only under the v1.1 "
            "policy (nothing redistributed); English queries only (309 of 1,854 rows in six "
            "languages, every one with >= 1 relevant page)"
        ),
        # Measured 2026-09-25 from the pinned parquet files (scripts/export_corpus.py,
        # ViDoRe-V3 adapter): 2,942 corpus rows = 2,942 unique (doc_id, page_number_in_doc)
        # pages; 309 English queries with >= 1 relevant page over 1,461 graded qrels.
        approx_queries=309,
        approx_corpus_pages=2942,
        hf_revision=_PINNED_REVISIONS["vidore_v3_finance_en"],
        grid="v1.1",
    ),
    SubsetSpec(
        key="realmmrag_finslides",
        hf_repo="ibm-research/REAL-MM-RAG_FinSlides",
        tier="loader_only",
        license_tag="cdla-permissive-2.0",
        upstream_note=(
            "REAL-MM-RAG FinSlides (IBM Research): 65 IBM quarterly earnings-chart decks "
            "2008-2024, CDLA-Permissive-2.0 on the card, no redistribution restriction stated; "
            "loader-only under the v1.1 policy. Queries are VLM-written (Pixtral-12B, "
            "LLM-filtered) with three rephrase levels and exactly one verified gold page each "
            "(no evidence-element labels). Quarterly decks reuse slides, so unlabelled "
            "near-duplicate positives are possible: the export's duplicate-slide audit "
            "(duplicate_audit.json) must be reviewed before the split is frozen"
        ),
        # Measured 2026-09-25 from the pinned parquet (scripts/export_corpus.py,
        # REAL-MM-RAG adapter): 2,593 rows -> 2,280 unique pages (2,280 distinct
        # image_filenames = 2,280 (deck, page) keys); 1,052 rows with a non-null query,
        # one gold page each (1,541 null-query page rows).
        approx_queries=1052,
        approx_corpus_pages=2280,
        hf_revision=_PINNED_REVISIONS["realmmrag_finslides"],
        grid="v1.1",
    ),
    # --- v1.1 generated subset (PS-C, WS-C): redistributable, grid="v1.1" — Degradis-rendered pages ---
    SubsetSpec(
        key="template_collapse_v1_1",
        hf_repo=None,
        tier="redistributable",
        license_tag="cc-by-4.0",
        upstream_note=(
            "Degradis-generated template-collapse split (WS-C; PS-C / PS-C.a): 200 template families x 8 "
            "sibling pages that differ only in fine values, five enterprise genres (bank statement, invoice, "
            "purchase order, KPI sheet, certificate of analysis), fictitious entities and figures, footer "
            "disclaimer on every page; no third-party content. Rendered with PIL in the DejaVu fonts shipped "
            "with matplotlib (Bitstream Vera / DejaVu licence; glyphs rendered, no font file redistributed). "
            "Licence tag follows the Degradis data-artefact licence (LICENSING.md 3.1); PS-C leaves CC-BY-4.0 "
            "vs MIT to the project. Queries are template-generated (not LLM-written): 4,800, one per page and "
            "evidence stratum (table cell / chart label / body text), each in two phrasings — qids "
            "<subset>_q<row> (primary: two or more family cues + the value) and <subset>_p<row> (the v1.0 "
            "pilot's style, no entity names; within-family scoring only)"
        ),
        # Measured 2026-09-26 from the production render (docs/v1_1/ws_c/production/): 1,600 pages,
        # 4,800 queries x 2 phrasings = 9,600 query rows, one gold page each.
        approx_queries=9600,
        approx_corpus_pages=1600,
        grid="v1.1",
        generated=GeneratedSource(
            generator="docs/v1_1/ws_c/gen_families.py",
            generator_version="ws_c_gen-1.0.0",
            master_seed=20260926,
            seed_schedule=(
                "family f in 0..199: numpy default_rng([20260926, f]) draws the style, the template spec and the "
                "guarded sibling values; entity names: default_rng([20260926, 777]), prefix-stable; genre "
                "GENRES[f % 5]; 8 siblings F<f:03d>_S0..S7"
            ),
            font_sha256=(
                ("DejaVuSans-Bold.ttf", "b184b89e3c1075f22f6b71575b6fc20d4972b3cfd3b23322ca6fd596dcaef167"),
                ("DejaVuSans.ttf", "3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22"),
                ("DejaVuSansMono-Bold.ttf", "baada9a5172fe20886251aff0433fc38461912d5daf07287e7bee56620a8da96"),
                ("DejaVuSansMono.ttf", "602ec86b8948cfcd956482fe64f94c36c867770149ef2f791d4613f443bcecb3"),
                ("DejaVuSerif-Bold.ttf", "c3753f2ed6bc673f15846dc45addbeb3b9c872f32fb18fd53a21f1bef1ed7676"),
                ("DejaVuSerif.ttf", "107244956e9962b9e96faccdc551825e0ae0898ae13737133e1b921a2fd35ffa"),
            ),
            pixel_manifest_sha256="031db6deea418befe3d96660acbe26da9fda27753cd54050c76d210d9e390f08",
            config="docs/v1_1/ws_c/production/config.json",
        ),
    ),
    # --- Tier 3: evaluation-only placeholders (2) — real-degradation external-validity set ---
    SubsetSpec(
        key="rvl_cdip",
        hf_repo=None,
        tier="eval_only",
        license_tag="non-redistributable",
        upstream_note="RVL-CDIP / IIT-CDIP under UCSF Industry Documents Library terms; IDs + scores only",
        approx_queries=0,
        approx_corpus_pages=400000,
    ),
    SubsetSpec(
        key="tobacco3482",
        hf_repo=None,
        tier="eval_only",
        license_tag="non-redistributable",
        upstream_note="Tobacco3482 under UCSF Industry Documents Library terms; IDs + scores only",
        approx_queries=0,
        approx_corpus_pages=3482,
    ),
)

SUBSETS: dict[str, SubsetSpec] = {s.key: s for s in _SUBSET_LIST}
assert len(SUBSETS) == len(_SUBSET_LIST), "duplicate subset keys"
assert {k: s.hf_revision for k, s in SUBSETS.items() if s.hf_revision is not None} == (
    _PINNED_REVISIONS
), "every audited repo must carry its pinned revision (and only those)"


def get_subset(key: str) -> SubsetSpec:
    try:
        return SUBSETS[key]
    except KeyError:
        raise KeyError(f"unknown subset {key!r}; known: {sorted(SUBSETS)}") from None


def subset_keys() -> list[str]:
    return sorted(SUBSETS)


def by_tier(tier: Tier) -> list[SubsetSpec]:
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
    return [s for s in _SUBSET_LIST if s.tier == tier]


def redistributable_subsets() -> list[SubsetSpec]:
    return by_tier("redistributable")


def loader_only_subsets() -> list[SubsetSpec]:
    return by_tier("loader_only")


def eval_only_subsets() -> list[SubsetSpec]:
    return by_tier("eval_only")


def by_grid(grid: Grid) -> list[SubsetSpec]:
    """Subsets of one benchmark grid, registry order (eval-only placeholders included for v1.0)."""
    if grid not in GRIDS:
        raise ValueError(f"unknown grid {grid!r}; expected one of {GRIDS}")
    return [s for s in _SUBSET_LIST if s.grid == grid]


def hf_backed_subsets(grid: Grid | None = "v1.0") -> list[SubsetSpec]:
    """HF-backed subsets (those with a repo + pin) of ``grid``; ``None`` = every grid.

    The default is the v1.0 grid so that v1.0 tooling (matrix driver, merge
    coverage, pod budgets, the 6,729-page / 3,943-query totals) is unchanged by
    the v1.1 additions; pass ``"v1.1"`` for the hard split or ``None`` for all.
    """
    if grid is not None and grid not in GRIDS:
        raise ValueError(f"unknown grid {grid!r}; expected one of {GRIDS}")
    return [s for s in _SUBSET_LIST if s.hf_repo is not None and (grid is None or s.grid == grid)]


def generated_subsets(grid: Grid | None = None) -> list[SubsetSpec]:
    """Generated subsets (``GeneratedSource`` pins, no upstream repo) of ``grid``; ``None`` = every grid."""
    if grid is not None and grid not in GRIDS:
        raise ValueError(f"unknown grid {grid!r}; expected one of {GRIDS}")
    return [s for s in _SUBSET_LIST if s.generated is not None and (grid is None or s.grid == grid)]


def corpus_subsets(grid: Grid | None = "v1.0") -> list[SubsetSpec]:
    """Subsets with clean pages to corrupt and score (HF-backed or generated) of ``grid``.

    On the v1.0 grid this equals ``hf_backed_subsets("v1.0")``; on v1.1 it adds the
    generated subsets to the hard split. ``None`` = every grid.
    """
    if grid is not None and grid not in GRIDS:
        raise ValueError(f"unknown grid {grid!r}; expected one of {GRIDS}")
    return [s for s in _SUBSET_LIST if s.has_corpus and (grid is None or s.grid == grid)]
