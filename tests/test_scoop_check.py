"""Fast, network-free tests for scripts/scoop_check.py: query-URL
construction, Atom-feed parsing on a canned fixture, the submission-date
window, allowlist filtering, cross-query dedup, and --add-known round-trip.

The live arXiv API is never touched: run_queries is exercised with an
injected fetch stub and delay 0.
"""

import importlib.util
import json
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "scoop_check.py"
_spec = importlib.util.spec_from_file_location("scoop_check", _SCRIPT)
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

NOW = datetime(2026, 7, 8, 12, 0, 0, tzinfo=timezone.utc)

# Canned arXiv API Atom response: two entries, one recent, one old, with the
# namespaces / hard-wrapped whitespace / versioned ids the real API emits.
CANNED_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title type="html">ArXiv Query: search_query=test</title>
  <id>http://arxiv.org/api/canned</id>
  <updated>2026-07-08T00:00:00-04:00</updated>
  <entry>
    <id>http://arxiv.org/abs/2607.01234v2</id>
    <updated>2026-07-05T09:00:00Z</updated>
    <published>2026-07-03T17:59:04Z</published>
    <title>Corrupting the Archive: A Robustness
      Study of Document   Retrieval</title>
    <summary>  We study retrieval robustness under
      synthetic corruptions applied to page images.
    </summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Charles Babbage</name></author>
    <arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.IR" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.IR" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2505.05666v1</id>
    <updated>2025-05-09T00:00:00Z</updated>
    <published>2025-05-08T00:00:00Z</published>
    <title>Lost in OCR Translation?</title>
    <summary>Natural degradation study.</summary>
    <author><name>L. Alamos</name></author>
    <category term="cs.IR" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""


class TestQueryUrl:
    def test_six_preregistered_queries(self):
        assert [q["id"] for q in sc.QUERIES] == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
        # Q1 wording must match scoop_monitor.md section 1 verbatim.
        assert sc.QUERIES[0]["query"] == (
            'all:"visual document retrieval" AND (all:robustness OR '
            "all:corruption OR all:degradation OR all:perturbation)"
        )

    def test_url_shape(self):
        url = sc.build_query_url(sc.QUERIES[0]["query"])
        assert url.startswith("https://export.arxiv.org/api/query?")
        parsed = urllib.parse.urlparse(url)
        params = urllib.parse.parse_qs(parsed.query)
        assert params["sortBy"] == ["submittedDate"]
        assert params["sortOrder"] == ["descending"]
        assert params["max_results"] == ["100"]
        assert params["start"] == ["0"]
        # Round-trips through URL encoding: category filter is ANDed on, and
        # the pre-registered wording is preserved inside the wrapper parens.
        sq = params["search_query"][0]
        assert sq.endswith("AND (cat:cs.IR OR cat:cs.CV OR cat:cs.CL)")
        assert sc.QUERIES[0]["query"] in sq

    def test_url_is_ascii_encoded(self):
        for q in sc.QUERIES:
            url = sc.build_query_url(q["query"])
            assert " " not in url and '"' not in url
            url.encode("ascii")  # would raise if not fully encoded

    def test_max_results_override(self):
        url = sc.build_query_url("all:test", max_results=7)
        assert "max_results=7" in url


class TestStripVersion:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("http://arxiv.org/abs/2505.05666v2", "2505.05666"),
            ("2505.05666v13", "2505.05666"),
            ("2505.05666", "2505.05666"),
            ("https://arxiv.org/abs/2607.01234v1/", "2607.01234"),
        ],
    )
    def test_strip(self, raw, expected):
        assert sc.strip_version(raw) == expected


class TestParseFeed:
    def test_canned_feed(self):
        entries = sc.parse_feed(CANNED_FEED)
        assert len(entries) == 2
        e = entries[0]
        assert e["id"] == "2607.01234"  # versionless
        assert e["version_id"] == "2607.01234v2"
        # Hard-wrapped whitespace collapsed in title and summary.
        assert e["title"] == (
            "Corrupting the Archive: A Robustness Study of Document Retrieval"
        )
        assert "synthetic corruptions" in e["summary"]
        assert "\n" not in e["summary"]
        assert e["published"] == datetime(2026, 7, 3, 17, 59, 4, tzinfo=timezone.utc)
        assert e["categories"] == ["cs.IR", "cs.CV"]
        assert e["authors"] == ["Ada Lovelace", "Charles Babbage"]

    def test_empty_feed(self):
        empty = (
            '<?xml version="1.0"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom"><title>none</title></feed>'
        )
        assert sc.parse_feed(empty) == []


class TestWindow:
    def test_recent_kept_old_dropped(self):
        entries = sc.parse_feed(CANNED_FEED)
        windowed = sc.entries_in_window(entries, since_days=14, now=NOW)
        assert [e["id"] for e in windowed] == ["2607.01234"]

    def test_window_boundary(self):
        entries = sc.parse_feed(CANNED_FEED)
        # 2026-07-03 is 5 days before NOW: a 5-day window keeps it, 4 drops it.
        assert len(sc.entries_in_window(entries, since_days=5, now=NOW)) == 1
        assert len(sc.entries_in_window(entries, since_days=4, now=NOW)) == 0

    def test_missing_published_dropped(self):
        assert sc.entries_in_window([{"id": "x", "published": None}], 14, now=NOW) == []


class TestMergeAndAllowlist:
    def _entry(self, arxiv_id):
        return {
            "id": arxiv_id,
            "title": f"t-{arxiv_id}",
            "published": NOW - timedelta(days=1),
        }

    def test_dedupe_across_queries(self):
        e = self._entry("2607.01234")
        merged = sc.merge_candidates([("Q1", [e]), ("Q3", [e]), ("Q3", [e])])
        assert list(merged) == ["2607.01234"]
        assert merged["2607.01234"]["matched_queries"] == ["Q1", "Q3"]

    def test_known_filtered_new_kept(self):
        merged = sc.merge_candidates(
            [("Q1", [self._entry("2505.05666"), self._entry("2607.01234")])]
        )
        known = {"2505.05666": "LANL natural degradation prior"}
        new, filtered = sc.filter_known(merged, known)
        assert list(new) == ["2607.01234"]
        assert filtered == ["2505.05666"]

    def test_versioned_feed_id_matches_versionless_allowlist(self):
        # parse_feed strips v2; the allowlist entry must still suppress it.
        entries = sc.parse_feed(CANNED_FEED)
        merged = sc.merge_candidates([("Q1", entries)])
        new, filtered = sc.filter_known(merged, {"2607.01234": "already classified"})
        assert "2607.01234" not in new
        assert filtered == ["2607.01234"]

    def test_repo_allowlist_loads_and_covers_methods_priors(self):
        # docs/outreach/ stays private: the public tree has no allowlist file to check
        if not Path(sc.KNOWN_PAPERS_PATH).is_file():
            pytest.skip("docs/outreach/known_papers.json is not in this tree (private outreach notes)")
        known = sc.load_known(sc.KNOWN_PAPERS_PATH)
        for required in (
            "2505.05666", "2403.14442", "2412.02592", "2311.14837",
            "2505.07730", "2604.18508", "2602.19961",
        ):
            assert required in known, f"METHODS section 5 prior missing: {required}"
        assert all(isinstance(v, str) and v for v in known.values())


class TestAddKnown:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "known.json"
        stored = sc.add_known_paper(path, "2608.11111v3", "adjacent: OCR only")
        assert stored == "2608.11111"  # version stripped before storing
        assert sc.load_known(path) == {"2608.11111": "adjacent: OCR only"}
        sc.add_known_paper(path, "2608.22222", "model paper")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert set(data["papers"]) == {"2608.11111", "2608.22222"}
        assert "updated" in data


class TestRunQueriesOffline:
    def test_run_queries_with_stub_fetch(self):
        urls = []

        def fake_fetch(url):
            urls.append(url)
            return CANNED_FEED.encode("utf-8")

        merged, meta = sc.run_queries(
            since_days=14, fetch=fake_fetch, delay_s=0, now=NOW
        )
        assert len(urls) == 6  # exactly one request per pre-registered query
        assert len(meta) == 6 and all(m["error"] is None for m in meta)
        assert all(m["fetched"] == 2 and m["in_window"] == 1 for m in meta)
        # Same recent entry from all six queries dedupes to one candidate.
        assert list(merged) == ["2607.01234"]
        assert merged["2607.01234"]["matched_queries"] == [
            "Q1", "Q2", "Q3", "Q4", "Q5", "Q6",
        ]

    def test_fetch_error_is_recorded_not_raised(self):
        def broken_fetch(url):
            raise OSError("no network")

        merged, meta = sc.run_queries(
            since_days=14, fetch=broken_fetch, delay_s=0, now=NOW
        )
        assert merged == {}
        assert all(m["error"] is not None for m in meta)
        assert all("no network" in m["error"] for m in meta)


class TestTable:
    def test_empty(self):
        assert sc.format_table({}) == "No new candidates."

    def test_rows_sorted_newest_first(self):
        older = {
            "id": "2606.00001",
            "title": "Older paper",
            "published": NOW - timedelta(days=10),
            "matched_queries": ["Q4"],
        }
        newer = {
            "id": "2607.00002",
            "title": "Newer paper",
            "published": NOW - timedelta(days=1),
            "matched_queries": ["Q1", "Q2"],
        }
        table = sc.format_table({"2606.00001": older, "2607.00002": newer})
        assert table.index("2607.00002") < table.index("2606.00001")
        assert "Q1,Q2" in table
