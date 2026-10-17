"""Model-assigned evidence labels for infovqa (PS-0.1c) and realmmrag_finslides (PS-D / PS-D.a),
with a local VLM outside the fleet's families (proposed PS-0.1d / PS-D.b; fixed before any label exists).

Model   OpenGVLab/InternVL2_5-8B @ e9e4c0dc1db56bfab10458671519b7fa3dd29463 (MIT; LM internlm2_5-7b-chat,
        vision InternViT-300M-448px-V2_5: neither the LM nor the vision tower belongs to the fleet's
        Qwen/Qwen-VL, Gemma/PaliGemma (SigLIP), Llama or SmolLM/ModernBERT families).
        Production: 4-bit NF4 (bitsandbytes, double quant, bf16 compute) for the language-model blocks;
        vision tower, projector and LM head in bf16; RTX 4070 Laptop 8 GB.
Input   the gold page image (the query's single qrels page), the question, and for FinSlides the upstream
        answer (queries.jsonl "answer"); the infovqa test split has no public answer, so the infovqa prompt
        asks the model to read its own short answer first (recorded, never scored).
Images  the model card's dynamic tiling: 448-px tiles, 1..12 tiles by closest aspect ratio, plus a
        thumbnail; bicubic resize; ImageNet mean/std.
Decode  greedy (do_sample=False, num_beams=1), max_new_tokens=128, the model's own chat template and
        default system message (model.chat()).
Parse   the first {...} JSON object; labels normalised by a fixed synonym map; if no JSON parses, a lenient
        scan for the allowed labels (parse_mode "lenient"); nothing found -> "unparseable" (excluded, counted).
Primary stratum (single label per query, for the strata): the first present label in the fixed precedence
        infovqa     map > figure > visual_object > table_list > text
        finslides   chart_figure_label > visual_only > table_cell > body_text
Prompt  prompts/<subset>_v1.txt; its SHA-256 (UTF-8, LF line endings, stripped) is recorded.

Outputs <DATA_ROOT>/data_cache/v1_1/labels/<run>/<subset>.jsonl (append-only, resumable by qid) and
        <run>/run_manifest_<subset>.json (model id, revision, weight/remote-code hashes, prompt hash,
        generation and quantisation settings, versions, device, timings).

  python label_evidence.py --subset infovqa --run internvl2_5-8b_nf4                  # GPU production
  python label_evidence.py --subset infovqa --check-only --limit 3                    # no weights: tokenizer,
                                                                                      #   template, tiling, tokens
  python label_evidence.py --subset infovqa --backend stub --run stub --limit 3       # pipeline dry run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT", r"<home>\Downloads\GenAI Research Project\docrobust"))
CORPORA = DATA_ROOT / "data_cache" / "corpora"
OUT_ROOT = DATA_ROOT / "data_cache" / "v1_1" / "labels"
Image.MAX_IMAGE_PIXELS = None  # trusted corpus files (tallest infographic 6875 x 24978)

MODEL_ID = "OpenGVLab/InternVL2_5-8B"
MODEL_REVISION = "e9e4c0dc1db56bfab10458671519b7fa3dd29463"
FALLBACK_MODEL = ("OpenGVLab/InternVL2_5-2B", "573169ee54df216786bb9a189e9a32a060a008cf")
SUBSETS = ("infovqa", "realmmrag_finslides")
VOCAB = {
    "infovqa": ["text", "table_list", "figure", "map", "visual_object"],
    "realmmrag_finslides": ["body_text", "table_cell", "chart_figure_label", "visual_only"],
}
PRECEDENCE = {
    "infovqa": ["map", "figure", "visual_object", "table_list", "text"],
    "realmmrag_finslides": ["chart_figure_label", "visual_only", "table_cell", "body_text"],
}
SYNONYMS = {
    "infovqa": {
        "text": "text", "textual": "text", "body text": "text", "plain text": "text",
        "table list": "table_list", "table": "table_list", "list": "table_list", "tables": "table_list",
        "lists": "table_list",
        "figure": "figure", "chart": "figure", "graph": "figure", "plot": "figure", "figures": "figure",
        "map": "map", "maps": "map",
        "visual object": "visual_object", "visual objects": "visual_object", "visual": "visual_object",
        "icon": "visual_object", "icons": "visual_object", "image": "visual_object", "picture": "visual_object",
    },
    "realmmrag_finslides": {
        "body text": "body_text", "text": "body_text", "body": "body_text",
        "table cell": "table_cell", "table": "table_cell", "table cells": "table_cell",
        "chart figure label": "chart_figure_label", "chart figure printed label": "chart_figure_label",
        "chart label": "chart_figure_label", "chart": "chart_figure_label", "figure": "chart_figure_label",
        "figure label": "chart_figure_label",
        "visual only": "visual_only", "visual": "visual_only",
    },
}
GEN = {"max_new_tokens": 128, "do_sample": False, "num_beams": 1}
IMAGE = {"input_size": 448, "min_num": 1, "max_num": 12, "use_thumbnail": True, "interpolation": "bicubic",
         "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
QUANT = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
         "bnb_4bit_compute_dtype": "bfloat16", "llm_int8_skip_modules": ["vision_model", "mlp1", "output"]}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ inputs
def load_items(subset: str) -> list[dict]:
    d = CORPORA / subset
    queries = [json.loads(l) for l in (d / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gold: dict[str, list[str]] = {}
    for l in (d / "qrels.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if int(r.get("rel", 1)) > 0:
                gold.setdefault(r["qid"], []).append(r["image_id"])
    items = []
    for q in sorted(queries, key=lambda q: q["qid"]):
        g = gold.get(q["qid"], [])
        if len(g) != 1:
            raise SystemExit(f"{subset}/{q['qid']}: expected one gold page, found {len(g)}")
        items.append({"qid": q["qid"], "question": q["text"], "upstream_answer": q.get("answer"),
                      "image_id": g[0], "image_path": d / f"{g[0]}.png"})
    return items


def prompt_template(subset: str) -> tuple[str, str]:
    raw = (HERE / "prompts" / f"{subset}_v1.txt").read_text(encoding="utf-8")
    text = raw.replace("\r\n", "\n").strip()
    return text, sha256_bytes(text.encode("utf-8"))


def build_prompt(template: str, item: dict) -> str:
    p = template.replace("{{QUESTION}}", item["question"])
    return p.replace("{{ANSWER}}", item["upstream_answer"] or "")


# ------------------------------------------------------------------ image tiling (model card, verbatim logic)
def _closest_ratio(aspect, ratios, width, height, size):
    best_diff, best = float("inf"), (1, 1)
    area = width * height
    for r in ratios:
        diff = abs(aspect - r[0] / r[1])
        if diff < best_diff:
            best_diff, best = diff, r
        elif diff == best_diff and area > 0.5 * size * size * r[0] * r[1]:
            best = r
    return best


def dynamic_preprocess(image: Image.Image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    w, h = image.size
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1)
                     for j in range(1, n + 1) if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    r = _closest_ratio(w / h, ratios, w, h, image_size)
    tw, th, blocks = image_size * r[0], image_size * r[1], r[0] * r[1]
    resized = image.resize((tw, th))
    tiles = []
    for i in range(blocks):
        box = ((i % (tw // image_size)) * image_size, (i // (tw // image_size)) * image_size,
               ((i % (tw // image_size)) + 1) * image_size, ((i // (tw // image_size)) + 1) * image_size)
        tiles.append(resized.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles, r


def pixel_values_for(path: Path, torch_dtype=None):
    import torch
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    tf = T.Compose([T.Resize((IMAGE["input_size"], IMAGE["input_size"]), interpolation=InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(mean=IMAGE["mean"], std=IMAGE["std"])])
    with Image.open(path) as im:
        img = im.convert("RGB")
        tiles, grid = dynamic_preprocess(img, IMAGE["min_num"], IMAGE["max_num"], IMAGE["input_size"],
                                         IMAGE["use_thumbnail"])
        pv = torch.stack([tf(t) for t in tiles])
        size = img.size
    return (pv.to(torch_dtype) if torch_dtype is not None else pv), {"grid": list(grid), "n_tiles": len(tiles),
                                                                      "page_size": list(size)}


# ------------------------------------------------------------------ parsing
def _norm(s: str) -> str:
    return re.sub(r"[\s_/\-]+", " ", s.strip().lower()).strip(" .\"'")


def parse_output(raw: str, subset: str) -> dict:
    syn = SYNONYMS[subset]
    out = {"labels": [], "model_answer": None, "parse_mode": "unparseable", "unknown_labels": []}
    m = re.search(r"\{.*\}", raw, flags=re.S)
    obj = None
    if m:
        for cand in (m.group(0), m.group(0).split("}")[0] + "}"):
            try:
                obj = json.loads(cand)
                break
            except json.JSONDecodeError:
                continue
    labels: list[str] = []
    if isinstance(obj, dict):
        ev = obj.get("evidence", [])
        ev = [ev] if isinstance(ev, str) else ev if isinstance(ev, list) else []
        for e in ev:
            k = syn.get(_norm(str(e)))
            (labels.append(k) if k else out["unknown_labels"].append(str(e)))
        if isinstance(obj.get("answer"), (str, int, float)):
            out["model_answer"] = str(obj["answer"])
        if labels:
            out["parse_mode"] = "json"
    if not labels:  # lenient scan: only the canonical label names printed in the prompt
        text = _norm(raw)
        canon = {_norm(k.replace("table_list", "table/list")): k for k in VOCAB[subset]}
        for key in sorted(canon, key=len, reverse=True):  # longest first
            if re.search(rf"\b{re.escape(key)}\b", text):
                labels.append(canon[key])
                text = re.sub(rf"\b{re.escape(key)}\b", " ", text)
        if labels:
            out["parse_mode"] = "lenient"
    out["labels"] = sorted(set(labels), key=VOCAB[subset].index)
    return out


def primary_stratum(labels: list[str], subset: str) -> str | None:
    for lab in PRECEDENCE[subset]:
        if lab in labels:
            return lab
    return None


# ------------------------------------------------------------------ backends
def model_snapshot(model_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, revision=revision, local_files_only=True))


def model_hashes(snap: Path, hash_weights: bool) -> dict:
    code = {p.name: sha256_file(p) for p in sorted(snap.glob("*.py"))}
    weights = {}
    for p in sorted(snap.glob("*.safetensors")):
        blob = p.resolve().name  # hub cache blob name = LFS SHA-256
        weights[p.name] = {"blob": blob, "sha256": sha256_file(p) if hash_weights else None}
        if hash_weights and weights[p.name]["sha256"] != blob:
            raise SystemExit(f"weight file {p.name}: sha256 {weights[p.name]['sha256']} != blob {blob}")
    cfg = {p.name: sha256_file(p) for p in sorted(snap.glob("*.json"))}
    return {"remote_code_sha256": code, "weights": weights, "json_sha256": cfg}


class InternVLBackend:
    def __init__(self, device: str, quant: str, model_id: str, revision: str, hash_weights: bool):
        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

        if device == "cpu" and torch.cuda.is_available():
            raise SystemExit("--device cpu but CUDA is visible: set CUDA_VISIBLE_DEVICES=-1 first")
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda but no CUDA device is visible")
        self.snap = model_snapshot(model_id, revision)
        self.hashes = model_hashes(self.snap, hash_weights)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.snap, trust_remote_code=True, use_fast=False)
        kw = {"low_cpu_mem_usage": True, "use_flash_attn": False, "trust_remote_code": True}
        if quant == "nf4":
            if device != "cuda":
                raise SystemExit("NF4 needs the GPU; use --quant none for CPU tests")
            q = dict(QUANT)
            q["bnb_4bit_compute_dtype"] = torch.bfloat16
            self.model = AutoModel.from_pretrained(self.snap, torch_dtype=torch.bfloat16, device_map={"": 0},
                                                   quantization_config=BitsAndBytesConfig(**q), **kw).eval()
        else:
            self.model = AutoModel.from_pretrained(self.snap, torch_dtype=torch.bfloat16, **kw).eval().to(device)
        self.dtype = torch.bfloat16
        self.device = device
        self.name = f"{model_id}@{revision}"
        self.system_message = self.model.system_message

    def generate(self, prompt: str, image_path: Path) -> tuple[str, dict]:
        pv, meta = pixel_values_for(image_path, self.dtype)
        pv = pv.to(self.model.device)
        with self.torch.inference_mode():
            raw = self.model.chat(self.tok, pv, prompt, generation_config=dict(GEN))
        return raw, meta


class StubBackend:
    """Deterministic stand-in for pipeline dry runs: labels drawn from a hash of the prompt (NOT data)."""

    def __init__(self, subset: str):
        self.subset = subset
        self.name = "stub"
        self.system_message = None
        self.hashes = {}

    def generate(self, prompt: str, image_path: Path) -> tuple[str, dict]:
        h = int(sha256_bytes(prompt.encode("utf-8"))[:8], 16)
        voc = VOCAB[self.subset]
        labs = [voc[h % len(voc)]] + ([voc[(h >> 8) % len(voc)]] if h % 5 == 0 else [])
        names = {"table_list": "table/list", "visual_object": "visual object"}
        ev = json.dumps([names.get(x, x) for x in labs])
        raw = ('{"answer": "STUB", "evidence": ' + ev + "}") if self.subset == "infovqa" else ('{"evidence": ' + ev + "}")
        with Image.open(image_path) as im:
            size = list(im.size)
        return raw, {"grid": None, "n_tiles": None, "page_size": size}


# ------------------------------------------------------------------ modes
def check_only(args, items: list[dict], template: str, phash: str) -> int:
    """No weights: real tokenizer (remote code), chat template, tiling and token counts for a few items."""
    from transformers import AutoConfig, AutoTokenizer

    snap = model_snapshot(args.model_id, args.revision)
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True, use_fast=False)
    sys.path.insert(0, str(snap))
    from conversation import get_conv_template  # the repo's own template module (reviewed; no side effects)

    n_img = int((cfg.vision_config.image_size // cfg.vision_config.patch_size) ** 2 * cfg.downsample_ratio ** 2)
    report = {"model": f"{args.model_id}@{args.revision}", "template": cfg.template, "num_image_token": n_img,
              "prompt_sha256": phash, "items": []}
    for it in items:
        pv, meta = pixel_values_for(it["image_path"])
        conv = get_conv_template(cfg.template)
        conv.append_message(conv.roles[0], build_prompt(template, it))
        conv.append_message(conv.roles[1], None)
        query = conv.get_prompt().replace("<image>", "<img>" + "<IMG_CONTEXT>" * n_img * meta["n_tiles"] + "</img>", 1)
        ids = tok(query, return_tensors="pt")["input_ids"]
        ctx = int((ids == tok.convert_tokens_to_ids("<IMG_CONTEXT>")).sum())
        report["items"].append({"qid": it["qid"], "page_size": meta["page_size"], "tile_grid": meta["grid"],
                                "n_tiles": meta["n_tiles"], "pixel_values": list(pv.shape),
                                "n_input_tokens": int(ids.shape[1]), "n_image_context_tokens": ctx,
                                "image_tokens_ok": ctx == n_img * meta["n_tiles"]})
    report["example_prompt_text"] = conv.get_prompt()
    out = args.out_dir / f"check_only_{args.subset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in report["items"]:
        print(f"  {r['qid']}: page {r['page_size']} -> grid {r['tile_grid']} ({r['n_tiles']} tiles) "
              f"{r['n_input_tokens']} input tokens, image tokens ok={r['image_tokens_ok']}")
    print(f"check-only report: {out}")
    return 0 if all(r["image_tokens_ok"] for r in report["items"]) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", required=True, choices=SUBSETS)
    ap.add_argument("--backend", default="internvl", choices=["internvl", "stub"])
    ap.add_argument("--run", default="internvl2_5-8b_nf4", help="output folder name under data_cache/v1_1/labels")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--hash-weights", action="store_true", help="re-hash the 16 GB of weights (pre-flight)")
    ap.add_argument("--limit", type=int, default=None, help="first N items in qid order (tests)")
    ap.add_argument("--qids", nargs="*", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    args.out_dir = args.out_dir or (OUT_ROOT / args.run)

    items = load_items(args.subset)
    if args.qids:
        items = [it for it in items if it["qid"] in set(args.qids)]
    if args.limit:
        items = items[:args.limit]
    template, phash = prompt_template(args.subset)
    if args.check_only:
        return check_only(args, items, template, phash)

    out_path = args.out_dir / f"{args.subset}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(l)["qid"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [it for it in items if it["qid"] not in done]
    print(f"[labels] {args.subset}: {len(items) - len(todo)}/{len(items)} done, {len(todo)} to go; run {args.run}",
          flush=True)
    t_load = time.monotonic()
    backend = StubBackend(args.subset) if args.backend == "stub" else InternVLBackend(
        args.device, args.quant, args.model_id, args.revision, args.hash_weights)
    t_load = time.monotonic() - t_load
    manifest_path = args.out_dir / f"run_manifest_{args.subset}.json"
    import torch

    manifest = {
        "subset": args.subset, "run": args.run, "backend": backend.name, "model_id": args.model_id,
        "model_revision": args.revision, "device": args.device, "quantisation": QUANT if args.quant == "nf4" else None,
        "generation": GEN, "image_preprocessing": IMAGE, "prompt_file": f"prompts/{args.subset}_v1.txt",
        "prompt_sha256": phash, "system_message": backend.system_message,
        "vocabulary": VOCAB[args.subset], "precedence": PRECEDENCE[args.subset],
        "script_sha256": sha256_file(Path(__file__)), "hashes": backend.hashes,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__,
                     "bitsandbytes": _version("bitsandbytes"), "cuda_device":
                         torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else None},
        "model_load_seconds": round(t_load, 1), "started": _now(),
    }
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for k in ("backend", "prompt_sha256", "generation", "image_preprocessing", "quantisation", "script_sha256"):
            if prev.get(k) != manifest.get(k):
                raise SystemExit(f"run settings changed since the first session ({k}); use a new --run name")
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    t0 = time.monotonic()
    with out_path.open("a", encoding="utf-8") as fh:
        for n, it in enumerate(todo, 1):
            t = time.monotonic()
            raw, meta = backend.generate(build_prompt(template, it), it["image_path"])
            parsed = parse_output(raw, args.subset)
            rec = {"qid": it["qid"], "subset": args.subset, "image_id": it["image_id"], "question": it["question"],
                   "upstream_answer": it["upstream_answer"], "model_answer": parsed["model_answer"],
                   "labels": parsed["labels"], "primary": primary_stratum(parsed["labels"], args.subset),
                   "parse_mode": parsed["parse_mode"], "unknown_labels": parsed["unknown_labels"], "raw": raw,
                   "tiles": meta, "seconds": round(time.monotonic() - t, 2), "prompt_sha256": phash,
                   "backend": backend.name, "ts": _now()}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 10 == 0 or n == len(todo):
                el = time.monotonic() - t0
                print(f"[labels] {n}/{len(todo)} | {el / n:.2f} s/query | ETA {(len(todo) - n) * el / n / 60:.1f} min",
                      flush=True)
    print(f"[labels] wrote {out_path}")
    return 0


def _version(pkg: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
