"""Write leaderboard/grid.json and the 15 paper entries under leaderboard/submissions/ (run once, from the repository).

The grid (subsets, query and page counts, pinned dataset revisions, conditions) is read from the frozen result
stores; the look-alike accuracies of the paper entries come from docs/paper/canonical_numbers.json. Model metadata
(checkpoint, pinned revision) is the paper's system roster (README) and the code's model registry.

Run: python leaderboard/tools/seed_paper_entries.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LB = ROOT / "leaderboard"

FAMILIES = {
    "brightness": "photometric", "contrast": "photometric",
    "rotation": "geometric", "perspective": "geometric", "resolution_loss": "geometric",
    "jpeg_compression": "compression", "pixelate": "compression",
    "defocus_blur": "blur", "motion_blur": "blur",
    "ink_bleed": "physical", "shadow_lighting": "physical", "bad_photocopy": "physical",
}
TESS_PANEL = ["shiftproject", "syntheticdocqa_artificial_intelligence", "syntheticdocqa_energy", "tabfquad", "tatdqa"]

PAPER = [  # slug, model_id, name, kind, vectors, backbone, params (billions), grid, license, revision, model url, paper url
    ("qwen3-vl-embedding-2b", "Qwen/Qwen3-VL-Embedding-2B", "Qwen3-VL-Embedding-2B", "visual", "single",
     "Qwen3-VL (2B)", 2.1, "full", "Apache-2.0", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
     "https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B", "https://arxiv.org/abs/2601.04720"),
    ("dse-qwen2-2b", "MrLight/dse-qwen2-2b-mrl-v1", "DSE", "visual", "single", "Qwen2-VL-2B", 2.21, "full",
     "Apache-2.0", "3fde4464ea72da2a863ed8fa51f0f1b8045f0426", "https://huggingface.co/MrLight/dse-qwen2-2b-mrl-v1",
     "https://aclanthology.org/2024.emnlp-main.373/"),
    ("colqwen2", "vidore/colqwen2-v1.0", "ColQwen2", "visual", "multi", "Qwen2-VL-2B", 2.21, "full",
     "Apache-2.0 / MIT", "83a0134c8f274b3688d8dbde26de8a5b109ad8b4", "https://huggingface.co/vidore/colqwen2-v1.0",
     "https://openreview.net/forum?id=ogjBpZ8uSi"),
    ("ops-colqwen3-4b", "OpenSearch-AI/Ops-Colqwen3-4B", "Ops-Colqwen3-4B", "visual", "multi", "Qwen3-VL (4B)", 4.4,
     "full", "Apache-2.0", "e9046ac9487626e3963f20e522dab882ac6d9ba6",
     "https://huggingface.co/OpenSearch-AI/Ops-Colqwen3-4B", ""),
    ("gme-qwen2-vl-2b", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "GME", "visual", "single", "Qwen2-VL-2B", 2.21, "full",
     "GME terms", "9cfa6413f704a7c1cf5064d240748e10c876b286",
     "https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "https://doi.org/10.1109/CVPR52734.2025.00866"),
    ("jina-v4-multi", "jinaai/jina-embeddings-v4#multi", "jina-v4 (multi)", "visual", "multi", "Qwen2.5-VL-3B", 3.8,
     "full", "Qwen Research derived", "853c867b65b749f3c3c72a06868140d842e04f06",
     "https://huggingface.co/jinaai/jina-embeddings-v4", "https://aclanthology.org/2025.mrl-main.36/"),
    ("jina-v4-single", "jinaai/jina-embeddings-v4#single", "jina-v4 (single)", "visual", "single", "Qwen2.5-VL-3B",
     3.8, "full", "Qwen Research derived", "853c867b65b749f3c3c72a06868140d842e04f06",
     "https://huggingface.co/jinaai/jina-embeddings-v4", "https://aclanthology.org/2025.mrl-main.36/"),
    ("colqwen2.5", "vidore/colqwen2.5-v0.2", "ColQwen2.5", "visual", "multi", "Qwen2.5-VL-3B", 3.75, "full",
     "Qwen Research / MIT", "6f6fcdfd1a114dfe365f529701b33d66b9349014", "https://huggingface.co/vidore/colqwen2.5-v0.2",
     "https://openreview.net/forum?id=ogjBpZ8uSi"),
    ("colpali-v1.3", "vidore/colpali-v1.3", "ColPali v1.3", "visual", "multi", "PaliGemma-3B", 2.92, "full",
     "Gemma terms / MIT", "1b5c8929330df1a66de441a9b5409a878f0de5b0", "https://huggingface.co/vidore/colpali-v1.3",
     "https://openreview.net/forum?id=ogjBpZ8uSi"),
    ("colmodernvbert", "ModernVBERT/colmodernvbert", "ColModernVBERT", "visual", "multi", "ModernVBERT (250M)", 0.25,
     "full", "MIT", "810a3ed07222eed11376ec516a5744394c7e0a0b", "https://huggingface.co/ModernVBERT/colmodernvbert",
     "https://openreview.net/forum?id=TyVJlSHke2"),
    ("nemotron-colembed-v2", "nvidia/llama-nemotron-colembed-vl-3b-v2", "Nemotron-ColEmbed-v2", "visual", "multi",
     "Llama-based (3B)", 4.4, "reduced", "NVIDIA Non-Commercial", "9907f8fdf1eae6802c5b9ee4287ef9009acfdae9",
     "https://huggingface.co/nvidia/llama-nemotron-colembed-vl-3b-v2", "https://arxiv.org/abs/2602.03992"),
    ("tomoro-colqwen3-8b", "TomoroAI/tomoro-colqwen3-embed-8b", "Tomoro-ColQwen3-8B", "visual", "multi",
     "Qwen3-based (8B)", 8.8, "reduced", "Apache-2.0", "49658433ec26b7d6ee8225972e2e33577db9f35f",
     "https://huggingface.co/TomoroAI/tomoro-colqwen3-embed-8b", ""),
    ("ocr-tesseract-bm25", "ocr/bm25-tesseract", "Tesseract → BM25", "ocr", "keyword",
     "Tesseract 4.1.1 + BM25", 0.0, "full", "Apache-2.0 / MIT", "", "https://github.com/tesseract-ocr/tesseract",
     "https://doi.org/10.1109/ICDAR.2007.4376991"),
    ("ocr-surya-bm25", "ocr/bm25-surya", "Surya → BM25", "ocr", "keyword", "surya-ocr 0.17.1 + BM25", 0.0,
     "reduced", "GPL-3.0 and OpenRAIL-M / MIT", "", "https://github.com/datalab-to/surya", ""),
    ("ocr-surya-bge-m3", "ocr/bge-m3-surya", "Surya → BGE-M3", "ocr", "single",
     "surya-ocr 0.17.1 + BGE-M3 (dense)", 0.6, "reduced", "GPL-3.0 and OpenRAIL-M / MIT",
     "5617a9f61b028005a4858fdac845db406aefb181", "https://huggingface.co/BAAI/bge-m3",
     "https://aclanthology.org/2024.findings-acl.137/"),
]


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def subset_facts(all_rows):
    facts = defaultdict(dict)
    for r in all_rows:
        if r["model_id"] == "vidore/colSmol-256M":
            continue
        f = facts[r["subset"]]
        for key in ("n_queries", "n_docs"):
            if r.get(key) is not None:
                f.setdefault(key, set()).add(int(r[key]))
        rev = (r.get("versions") or {}).get("upstream_revision")
        if rev:
            f.setdefault("upstream_revision", set()).add(rev)
    out = {}
    for s, f in sorted(facts.items()):
        entry = {}
        for key in ("n_queries", "n_docs", "upstream_revision"):
            vals = f.get(key, set())
            if len(vals) != 1:
                raise SystemExit(f"{s}: {key} is not unique in the stores: {sorted(vals)}")
            entry[key] = next(iter(vals))
        out[s] = entry
    return out


def toml_str(v):
    return json.dumps(v, ensure_ascii=False)


def main():
    v1 = rows(ROOT / "results" / "merged_v2" / "results.jsonl")
    hard = rows(ROOT / "results" / "v1_1" / "results.jsonl") + rows(ROOT / "results" / "v1_1_jpeg_control" / "results.jsonl")
    v1_facts, hard_facts = subset_facts(v1), subset_facts(hard)
    conds48 = [f"{c}:{s}" for c in FAMILIES for s in (1, 2, 3, 4)]
    grid = {
        "benchmark": "Degradis",
        "benchmark_version": "1.0.0",
        "taxonomy_version": "1.0",
        "corruption_code_version": "0.1.0",
        "corruptions": FAMILIES,
        "severities": [1, 2, 3, 4],
        "reduced_severities": [2, 4],
        "vidore_v1": {"label": "ViDoRe V1", "subsets": {s: v1_facts[s] for s in sorted(v1_facts)}},
        "hard_split": {"label": "financial pages (hard split)", "clean_baseline": "clean_jpeg:1",
                       "subsets": {"vidore_v3_finance_en": {"short": "D1", **hard_facts["vidore_v3_finance_en"]},
                                   "realmmrag_finslides": {"short": "D2", **hard_facts["realmmrag_finslides"]}}},
        "lookalike": {"label": "look-alike pages", "subset": "template_collapse_v1_1",
                      **hard_facts["template_collapse_v1_1"]},
        "anchor": {"model_id": "ocr/bm25-tesseract", "panel": TESS_PANEL, "denominator_floor": 0.25},
        "condition_count_full": len(conds48), "clean_sanity_min_ndcg5": 0.15,
    }
    (LB / "grid.json").write_text(json.dumps(grid, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tc = json.loads((ROOT / "docs" / "paper" / "canonical_numbers.json").read_text(encoding="utf-8"))
    tc = tc["v1_1"]["figures"]["tc_curves"]["per_row"]
    for (slug, mid, name, kind, vec, backbone, params, gridname, lic, rev, url, paper) in PAPER:
        d = LB / "submissions" / slug
        d.mkdir(parents=True, exist_ok=True)
        t = tc[mid]
        lines = [
            f"name = {toml_str(name)}",
            f"model_id = {toml_str(mid)}",
            f"revision = {toml_str(rev)}",
            f"kind = {toml_str(kind)}",
            f"vectors = {toml_str(vec)}",
            f"backbone = {toml_str(backbone)}",
            f"parameters_billion = {params}",
            f"license = {toml_str(lic)}",
            f"url = {toml_str(url)}",
            f"paper_url = {toml_str(paper)}",
            'submitted_by = "Degradis authors"',
            "date = 2026-12-12",
            f"grid = {toml_str(gridname)}",
            'results = "paper"',
            'verification = "paper"',
            'notes = "Evaluated in the Degradis paper; result rows are the frozen stores in results/."' if kind == "visual"
            else 'notes = "OCR reference pipeline from the Degradis paper; on ViDoRe V1 it ran on its own panel of subsets."',
            "",
            "[disclosure]",
            'vidore_v1_test_overlap = "unknown"',
            'corruption_augmented_training = "unknown"',
            "",
            "[lookalike]",
            f"clean = {t['clean_lossless']:.6f}",
            f"defocus_s2 = {t['defocus_blur:2']:.6f}",
            f"defocus_s4 = {t['defocus_blur:4']:.6f}",
            'source = "Degradis paper (canonical_numbers.json)"',
        ]
        (d / "submission.toml").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote grid.json and {len(PAPER)} paper entries")


if __name__ == "__main__":
    main()
