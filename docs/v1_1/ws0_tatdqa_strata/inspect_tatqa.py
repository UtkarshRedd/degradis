"""Inventory the TAT-QA annotation files and measure how the TAT-DQA test-gold
questions map onto them (by question uid, then by exact / normalized text)."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream"


def norm(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.lower()
    t = re.sub(r"[^\w\s%$]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main() -> None:
    tatqa = {}
    for split in ("train", "dev", "test_gold"):
        p = UP / f"tatqa_dataset_{split}.json"
        tatqa[split] = json.load(p.open(encoding="utf-8"))
    by_uid, by_text, by_norm = {}, collections.defaultdict(list), collections.defaultdict(list)
    for split, data in tatqa.items():
        top = collections.Counter(); qk = collections.Counter(); af = collections.Counter(); n = 0
        for ctx in data:
            top.update(ctx.keys())
            for q in ctx["questions"]:
                n += 1
                qk.update(q.keys())
                af[q.get("answer_from")] += 1
                rec = {"split": split, "table_uid": ctx["table"]["uid"], "quid": q["uid"],
                       "question": q["question"], "answer_from": q.get("answer_from"),
                       "answer_type": q.get("answer_type")}
                if q["uid"] in by_uid:
                    print("DUP uid across TAT-QA", q["uid"], split, by_uid[q["uid"]]["split"])
                by_uid[q["uid"]] = rec
                by_text[q["question"]].append(rec)
                by_norm[norm(q["question"])].append(rec)
        print(f"TAT-QA {split}: {len(data)} contexts, {n} questions; ctx keys {dict(top)}")
        print(f"   question keys {dict(qk)}")
        print(f"   answer_from {dict(af)}")

    gold = json.load((UP / "tatdqa_dataset_test_gold.json").open(encoding="utf-8"))
    n = 0; hit_uid = 0; hit_text = 0; hit_norm = 0; split_hits = collections.Counter()
    conflicts_text = 0; tuid_eq = 0; af_uid = collections.Counter(); unmatched = []
    for doc in gold:
        for q in doc["questions"]:
            n += 1
            r = by_uid.get(q["uid"])
            if r is not None:
                hit_uid += 1; split_hits[r["split"]] += 1; af_uid[r["answer_from"]] += 1
                if r["table_uid"] == doc["doc"]["uid"]:
                    tuid_eq += 1
                if r["question"] != q["question"]:
                    print("uid hit but text differs:", repr(q["question"]), "|", repr(r["question"]))
            recs = by_text.get(q["question"])
            if recs:
                hit_text += 1
                if len({x["answer_from"] for x in recs}) > 1:
                    conflicts_text += 1
            elif by_norm.get(norm(q["question"])):
                hit_norm += 1
            if r is None and not recs:
                unmatched.append((doc["doc"]["uid"], q["uid"], q["question"], q["answer_type"]))
    print(f"\nTAT-DQA test gold: {n} questions")
    print(f"  matched by question uid: {hit_uid} ({100*hit_uid/n:.2f}%), split of match {dict(split_hits)}; "
          f"table_uid == doc uid for {tuid_eq} of them")
    print(f"  answer_from among uid matches: {dict(af_uid)}")
    print(f"  matched by exact text: {hit_text} (text-conflicting answer_from: {conflicts_text}); "
          f"extra by normalized text: {hit_norm}")
    print(f"  unmatched by uid and exact text: {len(unmatched)}")
    for u in unmatched[:40]:
        print("   ", u)


if __name__ == "__main__":
    main()
