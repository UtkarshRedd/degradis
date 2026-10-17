"""Join the local tatdqa queries to the upstream annotations and assign the
evidence stratum (TAT-QA/TAT-DQA `answer_from`: table / text / table-text).

Sources (all public, downloaded to ./upstream, sha256 in strata_results.json):
  * TAT-DQA test gold   next-tat/TAT-DQA @ bc46208 tatdqa_dataset_test_gold.json
      -> doc.uid, doc.page, question uid + text + answer_type + block_mapping
  * TAT-QA test gold    NExTplusplus/TAT-QA @ 870accc dataset_raw/tatqa_dataset_test_gold.json
      -> answer_from per question uid (question uids are shared 1:1 with TAT-DQA)

Join to data_cache/corpora/tatdqa/queries.jsonl:
  primary   : (doc uid, page) parsed from the gold image_id in qrels.jsonl
              + exact question text  -> unique
  fallbacks : exact text only (ambiguous for duplicated texts), whitespace/
              punctuation-normalized text; unmatched listed.

Output: query_strata.json (per qid) + join_report.json.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream"
REPO = Path(r"<home>\Downloads\GenAI Research Project\docrobust")
CORPUS = REPO / "data_cache" / "corpora" / "tatdqa"

IMG_RE = re.compile(r"^atasets_tatdqa_test_([0-9a-f]{32})_pdf_pg(\d+)_[0-9a-f]+$")


def norm(t: str) -> str:
    t = (t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"')
         .replace("\u201d", '"').replace("\u00a0", " "))
    t = t.lower()
    t = re.sub(r"[^\w\s%$]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    queries = [json.loads(l) for l in (CORPUS / "queries.jsonl").open(encoding="utf-8") if l.strip()]
    qrels = [json.loads(l) for l in (CORPUS / "qrels.jsonl").open(encoding="utf-8") if l.strip()]
    gold_img = collections.defaultdict(list)
    for r in qrels:
        gold_img[r["qid"]].append(r["image_id"])
    assert all(len(v) == 1 for v in gold_img.values()), "expected exactly one gold page per query"

    tatdqa = json.load((UP / "tatdqa_dataset_test_gold.json").open(encoding="utf-8"))
    tatqa = json.load((UP / "tatqa_dataset_test_gold.json").open(encoding="utf-8"))
    af_by_quid = {}
    for ctx in tatqa:
        for q in ctx["questions"]:
            af_by_quid[q["uid"]] = {"answer_from": q["answer_from"], "answer_type_tatqa": q["answer_type"],
                                    "tatqa_table_uid": ctx["table"]["uid"],
                                    "n_rel_paragraphs": len(q.get("rel_paragraphs") or [])}

    by_key = {}           # (uid, page, text) -> record
    by_text = collections.defaultdict(list)
    by_norm = collections.defaultdict(list)
    n_gold_q = 0
    for doc in tatdqa:
        uid, page = doc["doc"]["uid"], int(doc["doc"]["page"])
        for q in doc["questions"]:
            n_gold_q += 1
            rec = {"doc_uid": uid, "page": page, "source_pdf": doc["doc"]["source"], "tatdqa_quid": q["uid"],
                   "question": q["question"], "answer_type": q["answer_type"],
                   "n_blocks_mapped": len({list(m.keys())[0] for m in q.get("block_mapping") or []}),
                   **af_by_quid[q["uid"]]}
            key = (uid, page, q["question"])
            assert key not in by_key, f"duplicate question text within a page: {key}"
            by_key[key] = rec
            by_text[q["question"]].append(rec)
            by_norm[norm(q["question"])].append(rec)

    out, unmatched = {}, []
    stats = collections.Counter()
    text_counts = collections.Counter(q["text"] for q in queries)
    for q in queries:
        qid, text = q["qid"], q["text"]
        img = gold_img[qid][0]
        m = IMG_RE.match(img)
        assert m, img
        uid, page = m.group(1), int(m.group(2))
        # text-only join diagnostics (what a pure exact-text join would do)
        recs = by_text.get(text, [])
        if len(recs) == 1:
            stats["text_only_unique"] += 1
        elif len(recs) > 1:
            stats["text_only_ambiguous"] += 1
            if len({r["answer_from"] for r in recs}) > 1:
                stats["text_only_ambiguous_label_conflict"] += 1
        else:
            stats["text_only_miss"] += 1
        rec = by_key.get((uid, page, text))
        method = "uid_page_exact_text"
        if rec is None:
            cands = [r for r in by_norm.get(norm(text), []) if r["doc_uid"] == uid and r["page"] == page]
            if len(cands) == 1:
                rec, method = cands[0], "uid_page_normalized_text"
            elif len(recs) == 1:
                rec, method = recs[0], "exact_text_only"
        if rec is None:
            unmatched.append({"qid": qid, "text": text, "image_id": img})
            stats["unmatched"] += 1
            continue
        stats[method] += 1
        out[qid] = {"qid": qid, "text": text, "image_id": img, "match_method": method,
                    "duplicate_text_group_size": text_counts[text], **rec}

    strata = collections.Counter(v["answer_from"] for v in out.values())
    strata_x_type = collections.Counter((v["answer_from"], v["answer_type"]) for v in out.values())
    dup_texts = {t: n for t, n in text_counts.items() if n > 1}
    report = {
        "n_local_queries": len(queries), "n_gold_questions_tatdqa_test": n_gold_q,
        "n_tatqa_test_gold_questions": len(af_by_quid),
        "tatdqa_quids_with_tatqa_answer_from": sum(1 for d in tatdqa for q in d["questions"] if q["uid"] in af_by_quid),
        "match_stats": dict(stats), "n_matched": len(out), "match_rate": len(out) / len(queries),
        "unmatched": unmatched,
        "duplicate_texts": {"n_texts": len(dup_texts), "n_rows": sum(dup_texts.values()),
                            "n_extra_rows": sum(n - 1 for n in dup_texts.values()),
                            "texts": dup_texts,
                            "resolved_by_uid_page": sum(1 for v in out.values()
                                                        if v["duplicate_text_group_size"] > 1
                                                        and v["match_method"] == "uid_page_exact_text")},
        "stratum_counts": dict(strata),
        "stratum_x_answer_type": {f"{a}|{t}": n for (a, t), n in sorted(strata_x_type.items())},
        "pages_per_stratum": {s: len({v["image_id"] for v in out.values() if v["answer_from"] == s}) for s in strata},
        "upstream_files": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(UP.glob("*.json")) if p.name in {
                "tatdqa_dataset_test_gold.json", "tatdqa_dataset_dev.json",
                "tatqa_dataset_test_gold.json", "tatqa_dataset_dev.json", "tatqa_dataset_train.json"}
        },
    }
    (HERE / "query_strata.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "join_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("unmatched", "upstream_files")}, indent=1)[:4000])
    print("unmatched:", unmatched[:20])


if __name__ == "__main__":
    main()
