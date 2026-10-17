"""Step 1: document structure per subset from corpus_manifest.csv + queries/qrels.

Writes doc_structure.json and prints a compact table. Read-only on the repo.
"""

from __future__ import annotations

import collections
import sys

import numpy as np

from common import ALL_SUBSETS, CORPORA, OUT, load_jsonl, load_manifest, write_json


def pages_hist(sizes: list[int]) -> dict[str, int]:
    b = collections.OrderedDict([("1", 0), ("2-5", 0), ("6-20", 0), ("21-100", 0), (">100", 0)])
    for s in sizes:
        if s == 1:
            b["1"] += 1
        elif s <= 5:
            b["2-5"] += 1
        elif s <= 20:
            b["6-20"] += 1
        elif s <= 100:
            b["21-100"] += 1
        else:
            b[">100"] += 1
    return dict(b)


def main() -> int:
    out: dict[str, dict] = {}
    for subset in ALL_SUBSETS:
        man = load_manifest(subset)
        ids = [r["image_id"] for r in man]
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{subset}: duplicate image ids in manifest")
        doc_of = {r["image_id"]: r["doc_key"] for r in man}
        pages_by_doc: dict[str, list[str]] = collections.defaultdict(list)
        for r in man:
            pages_by_doc[r["doc_key"]].append(r["image_id"])
        sizes = sorted((len(v) for v in pages_by_doc.values()), reverse=True)
        n_pages, n_docs = len(man), len(pages_by_doc)
        pages_in_multi = sum(s for s in sizes if s > 1)
        page_empty = sum(1 for r in man if not (r.get("page") or "").strip())
        # duplicated (doc_key, page) pairs would indicate the key is too coarse
        dup_pairs = n_pages - len({(r["doc_key"], r.get("page") or "") for r in man})

        queries = load_jsonl(CORPORA / subset / "queries.jsonl")
        qrels_rows = load_jsonl(CORPORA / subset / "qrels.jsonl")
        qrels: dict[str, dict[str, int]] = collections.defaultdict(dict)
        for row in qrels_rows:
            qrels[row["qid"]][row["image_id"]] = int(row.get("rel", 1))
        qids_with_gold = [q["qid"] for q in queries if q["qid"] in qrels]
        n_multi_gold_q = sum(1 for q in qids_with_gold if sum(1 for d, r in qrels[q].items() if r > 0) > 1)
        n_gold_in_multi = 0
        n_gold_pages_multi_doc_same_query = 0  # queries with >1 gold page inside ONE document
        n_docs_multi_gold_pairs = 0            # (query, doc) pairs where the doc holds >1 gold page of that query
        gold_docs_per_q = []
        sizes_of_gold_docs = []
        for q in qids_with_gold:
            gold_pages = [d for d, r in qrels[q].items() if r > 0]
            gold_docs = collections.Counter(doc_of[d] for d in gold_pages)
            gold_docs_per_q.append(len(gold_docs))
            if any(len(pages_by_doc[dk]) > 1 for dk in gold_docs):
                n_gold_in_multi += 1
            multi = [dk for dk, c in gold_docs.items() if c > 1]
            n_docs_multi_gold_pairs += len(multi)
            if multi:
                n_gold_pages_multi_doc_same_query += 1
            sizes_of_gold_docs.extend(len(pages_by_doc[dk]) for dk in gold_docs)
        # how many distinct queries point at each document (a proxy for topical redundancy of the pool)
        q_per_doc = collections.Counter()
        for q in qids_with_gold:
            for dk in {doc_of[d] for d, r in qrels[q].items() if r > 0}:
                q_per_doc[dk] += 1
        n_gold_docs = len(q_per_doc)

        rec = {
            "n_pages": n_pages,
            "n_documents": n_docs,
            "n_documents_multipage": sum(1 for s in sizes if s > 1),
            "n_pages_in_multipage_docs": pages_in_multi,
            "frac_pages_in_multipage_docs": pages_in_multi / n_pages,
            "pages_per_doc": {
                "min": int(min(sizes)), "median": float(np.median(sizes)), "mean": float(np.mean(sizes)),
                "max": int(max(sizes)), "top10": sizes[:10], "hist": pages_hist(sizes),
            },
            "page_field_empty_rows": page_empty,
            "duplicate_doc_page_pairs": dup_pairs,
            "n_queries": len(queries),
            "n_queries_with_gold": len(qids_with_gold),
            "n_qrels_rows": len(qrels_rows),
            "n_queries_multi_gold_pages": n_multi_gold_q,
            "n_queries_gold_in_multipage_doc": n_gold_in_multi,
            "frac_queries_gold_in_multipage_doc": n_gold_in_multi / max(1, len(qids_with_gold)),
            "n_queries_with_gt1_gold_page_in_same_doc": n_gold_pages_multi_doc_same_query,
            "n_query_doc_pairs_with_gt1_gold_page": n_docs_multi_gold_pairs,
            "gold_docs_per_query": {"max": int(max(gold_docs_per_q)), "mean": float(np.mean(gold_docs_per_q))},
            "n_distinct_gold_documents": n_gold_docs,
            "queries_per_gold_document": {"max": int(max(q_per_doc.values())), "mean": float(np.mean(list(q_per_doc.values())))},
            "size_of_gold_document": {"mean": float(np.mean(sizes_of_gold_docs)), "median": float(np.median(sizes_of_gold_docs)),
                                      "frac_singleton": float(np.mean([s == 1 for s in sizes_of_gold_docs]))},
            "example_doc_key": man[0]["doc_key"],
            "example_image_filename": man[0]["image_filename"],
        }
        if subset == "arxivqa":
            # aside: figures of the same arXiv paper (not pages of a document)
            import re
            papers = {re.sub(r"_\d+\.jpg$", "", r["image_filename"]) for r in man}
            rec["aside_distinct_arxiv_papers"] = len(papers)
        out[subset] = rec

    write_json(OUT / "doc_structure.json", out)
    print(f"{'subset':42s} {'pages':>6s} {'docs':>5s} {'multi':>5s} {'%pg_multi':>9s} {'max':>4s} {'med':>5s} "
          f"{'nq':>5s} {'q_gold_multi':>12s} {'multigoldq':>10s} {'q>1gold/doc':>11s}")
    for s, r in out.items():
        print(f"{s:42s} {r['n_pages']:6d} {r['n_documents']:5d} {r['n_documents_multipage']:5d} "
              f"{100*r['frac_pages_in_multipage_docs']:8.1f}% {r['pages_per_doc']['max']:4d} {r['pages_per_doc']['median']:5.1f} "
              f"{r['n_queries_with_gold']:5d} {r['n_queries_gold_in_multipage_doc']:12d} {r['n_queries_multi_gold_pages']:10d} "
              f"{r['n_query_doc_pairs_with_gt1_gold_page']:11d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
