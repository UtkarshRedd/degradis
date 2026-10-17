"""Build the author's evidence-label review page: ONE self-contained local HTML file (inline CSS/JS,
page images embedded as base64 WebP, no external request of any kind) for the 200 + 200 sampled queries
of review_sample.json (infovqa PS-0.1c, realmmrag_finslides PS-D).

Each item shows the gold page image, the question, the upstream answer (FinSlides; the infovqa test split
has none, so the model's own reading is shown, marked as such), and the model's labels. The author marks
Correct / Wrong (with the right label set) or "cannot judge"; a blind-first mode hides the model's labels
and answer until the author locks their own labels. Marks autosave in the browser (localStorage, keyed by
the build id) and are exported as JSON (Export button) for compute_agreement.py; Import restores them.

The HTML embeds page images of loader-only subsets: it is written to the git-ignored data cache and must
never be committed, uploaded or published.

  python build_review_page.py --run internvl2_5-8b_nf4
  python build_review_page.py --run stub_dryrun --frozen-dir <scratch> --out <scratch>/review.html   # dry run
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT", r"<home>\Downloads\GenAI Research Project\docrobust"))
CORPORA = DATA_ROOT / "data_cache" / "corpora"
OUT_ROOT = DATA_ROOT / "data_cache" / "v1_1" / "labels"
Image.MAX_IMAGE_PIXELS = None
SUBSETS = ("infovqa", "realmmrag_finslides")
DISPLAY = {"text": "text", "table_list": "table/list", "figure": "figure", "map": "map",
           "visual_object": "visual object", "body_text": "body text", "table_cell": "table cell",
           "chart_figure_label": "chart/figure label", "visual_only": "visual only"}
TITLES = {"infovqa": "InfographicVQA (PS-0.1c)", "realmmrag_finslides": "REAL-MM-RAG FinSlides (PS-D)"}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def encode_image(path: Path, max_mp: float, quality: int) -> tuple[str, list[int], list[int]]:
    with Image.open(path) as im:
        img = im.convert("RGB")
    w, h = img.size
    scale = min(1.0, (max_mp * 1e6 / (w * h)) ** 0.5)
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii"), [w, h], list(img.size)


def definitions(subset: str) -> list[str]:
    text = (HERE / "prompts" / f"{subset}_v1.txt").read_text(encoding="utf-8")
    return [l[2:].strip() for l in text.splitlines() if l.startswith('- "')]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="label run folder (question/answer/model answer come from it)")
    ap.add_argument("--frozen-dir", type=Path, default=HERE / "frozen")
    ap.add_argument("--sample", type=Path, default=HERE / "review_sample.json")
    ap.add_argument("--out", type=Path, default=OUT_ROOT / "review" / "evidence_review.html")
    ap.add_argument("--max-mp", type=float, default=4.0, help="downscale embedded images above this many megapixels")
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--allow-sample-mismatch", action="store_true", help="tests only (e.g. a 3+3-item mini page)")
    args = ap.parse_args(argv)

    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    for s in SUBSETS:  # the sample actually used must be the committed, pre-registered one
        used = sha256_bytes("\n".join(sample["subsets"][s]["sample"]).encode())
        if used != sample["subsets"][s]["sample_sha256"] and not args.allow_sample_mismatch:
            raise SystemExit(f"{s}: sample list does not match its recorded sample_sha256")
        sample["subsets"][s]["sample_sha256"] = used
    manifest = json.loads((args.frozen_dir / "labels_manifest.json").read_text(encoding="utf-8"))
    stub = any("WARNING" in v for v in manifest["subsets"].values())
    items, images, label_sha = [], [], {}
    for s in SUBSETS:
        frozen_bytes = (args.frozen_dir / f"{s}_evidence_labels.jsonl").read_bytes()
        label_sha[s] = sha256_bytes(frozen_bytes)
        if label_sha[s] != manifest["subsets"][s]["labels_file_sha256"]:
            raise SystemExit(f"{s}: frozen labels do not match labels_manifest.json")
        frozen = {json.loads(l)["qid"]: json.loads(l) for l in frozen_bytes.decode("utf-8").splitlines() if l.strip()}
        raw = {}
        for l in (OUT_ROOT / args.run / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                raw[r["qid"]] = r
        for rank, qid in enumerate(sample["subsets"][s]["sample"]):
            f, r = frozen[qid], raw[qid]
            if f["labels"] != r["labels"]:
                raise SystemExit(f"{qid}: frozen labels differ from the run output")
            b64, native, shown = encode_image(CORPORA / s / f"{r['image_id']}.png", args.max_mp, args.quality)
            images.append(b64)
            items.append({"i": len(items), "subset": s, "qid": qid, "rank": rank + 1, "question": r["question"],
                          "upstream_answer": r["upstream_answer"], "model_answer": r.get("model_answer"),
                          "model_labels": f["labels"], "model_primary": f["primary"], "parse_mode": f["parse_mode"],
                          "image_id": r["image_id"], "native_size": native, "shown_size": shown})
    vocab = {s: manifest["subsets"][s]["run_manifest"]["vocabulary"] for s in SUBSETS}
    prec = {s: manifest["subsets"][s]["run_manifest"]["precedence"] for s in SUBSETS}
    build_id = sha256_bytes(json.dumps([sample["subsets"][s]["sample_sha256"] for s in SUBSETS] + [label_sha[s] for s in SUBSETS]
                                       + [sha256_bytes(Path(__file__).read_bytes())]).encode())[:12]
    data = {"build_id": build_id, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dry_run": stub, "run": args.run, "labels_sha256": label_sha,
            "sample_sha256": {s: sample["subsets"][s]["sample_sha256"] for s in SUBSETS},
            "model": f"{manifest['subsets']['infovqa']['run_manifest']['model_id']}@"
                     f"{manifest['subsets']['infovqa']['run_manifest']['model_revision']}",
            "subsets": {s: {"title": TITLES[s], "vocab": vocab[s], "precedence": prec[s],
                            "definitions": definitions(s)} for s in SUBSETS},
            "display": DISPLAY, "items": items}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    img_tags = "\n".join(f'<script type="text/plain" id="im{i}">{b}</script>' for i, b in enumerate(images))
    html = TEMPLATE.replace("__DATA__", payload).replace("__IMAGES__", img_tags).replace("__BUILD__", build_id)
    if re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", html):
        raise SystemExit("external reference found in the page; refusing to write")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    build = {"build_id": build_id, "html": str(args.out), "html_bytes": args.out.stat().st_size,
             "html_sha256": sha256_bytes(args.out.read_bytes()), "n_items": len(items), "dry_run": stub,
             "labels_sha256": label_sha, "sample_sha256": data["sample_sha256"], "max_mp": args.max_mp,
             "quality": args.quality}
    args.out.with_name("review_build.json").write_text(json.dumps(build, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({build['html_bytes'] / 1e6:.1f} MB, {len(items)} items, build {build_id}"
          f"{', DRY RUN (stub labels)' if stub else ''})")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence label check</title>
<style>
:root{--bg:#f7f7f5;--panel:#ffffff;--ink:#1d1d1b;--muted:#6b6b66;--line:#dcdcd6;--accent:#2f5d8a;--ok:#2e7d4f;--bad:#b3261e;--warn:#9a6700;--chip:#eef2f7}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecece8;--muted:#a3a39c;--line:#3a3a36;--accent:#8fb3d9;--ok:#6cc08f;--bad:#f08a80;--warn:#e3b341;--chip:#2a3440}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header h1{font-size:16px;margin:0 8px 0 0}
.muted{color:var(--muted)}
.banner{background:var(--bad);color:#fff;padding:6px 16px;font-weight:600}
button,select,input[type=number]{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}
button:hover{border-color:var(--accent)}
button.primary{background:var(--accent);color:var(--panel);border-color:var(--accent)}
button.on-ok{background:var(--ok);color:#fff;border-color:var(--ok)}
button.on-bad{background:var(--bad);color:#fff;border-color:var(--bad)}
main{display:grid;grid-template-columns:minmax(0,1fr) 400px;gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.imgwrap{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:auto;max-height:calc(100vh - 110px)}
.imgwrap img{display:block;width:100%;height:auto;cursor:zoom-in;background:#fff}
.imgwrap.zoom img{width:auto;max-width:none;cursor:zoom-out}
aside{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;align-self:start;position:sticky;top:64px}
aside h2{font-size:14px;margin:0 0 6px}
.q{font-size:16px;font-weight:600;margin:4px 0 10px}
.box{border:1px solid var(--line);border-radius:6px;padding:8px;margin:8px 0}
.chips span{display:inline-block;background:var(--chip);border-radius:12px;padding:2px 10px;margin:2px 4px 2px 0}
.labels label{display:block;padding:3px 0;cursor:pointer}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
textarea{width:100%;min-height:52px;font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px}
.status-ok{color:var(--ok);font-weight:600}.status-bad{color:var(--bad);font-weight:600}.status-cj{color:var(--warn);font-weight:600}
details{margin:0 16px 16px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 12px}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;font-size:12px}
.hidden{display:none}
</style>
</head>
<body>
<div id="banner" class="banner hidden">DRY RUN: stub labels, not model output. Do not review this build.</div>
<header>
  <h1>Evidence label check</h1>
  <span class="muted">build __BUILD__</span>
  <span id="progress"></span>
  <label>Show <select id="filter"><option value="all">all</option><option value="infovqa">infovqa</option><option value="realmmrag_finslides">FinSlides</option><option value="todo">not yet marked</option></select></label>
  <label title="Blind-first: the model's labels and answer stay hidden until you lock your own labels"><input type="checkbox" id="blind"> blind-first</label>
  <button id="export" class="primary">Export marks (JSON)</button>
  <label class="muted">Import <input type="file" id="import" accept="application/json,.json"></label>
</header>
<main>
  <section><div class="imgwrap" id="imgwrap"><img id="page" alt="gold page"></div></section>
  <aside>
    <h2 id="meta"></h2>
    <div class="q" id="question"></div>
    <div class="box" id="answer"></div>
    <div class="box" id="modelbox"><div class="muted">Model's labels</div><div class="chips" id="model"></div></div>
    <div class="row">
      <button id="bOk" title="C">Correct <kbd>C</kbd></button>
      <button id="bBad" title="W">Wrong <kbd>W</kbd></button>
      <button id="bCj" title="X">Cannot judge <kbd>X</kbd></button>
    </div>
    <div class="box labels" id="labelbox"><div class="muted" id="labelhint">Right labels (tick all that apply)</div><div id="checks"></div>
      <div class="row"><button id="bLock" class="hidden">Lock my labels <kbd>L</kbd></button><span id="derived" class="muted"></span></div></div>
    <div id="status"></div>
    <textarea id="note" placeholder="Note (optional)"></textarea>
    <div class="row">
      <button id="bPrev">&larr; Prev</button><button id="bNext">Next &rarr;</button><button id="bTodo">Next unmarked <kbd>N</kbd></button>
      <input type="number" id="jump" min="1" style="width:80px" title="go to item">
    </div>
    <div class="muted" style="font-size:12px">Keys: <kbd>C</kbd> correct, <kbd>W</kbd> wrong, <kbd>X</kbd> cannot judge, <kbd>1</kbd>-<kbd>5</kbd> toggle labels, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move, <kbd>N</kbd> next unmarked. Click the page to zoom.</div>
  </aside>
</main>
<details><summary>Label definitions (identical to the model's prompt)</summary><div id="defs"></div></details>
<script type="application/json" id="data">__DATA__</script>
__IMAGES__
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const KEY = 'degradis_evidence_review_' + D.build_id;
const $ = id => document.getElementById(id);
let marks = {};
try { marks = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { marks = {}; }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {} }
if (D.dry_run) $('banner').classList.remove('hidden');
let blind = false; try { blind = localStorage.getItem(KEY + ':blind') === '1'; } catch (e) {}
$('blind').checked = blind;
let order = D.items.map(it => it.i), pos = 0, zoom = false;
const disp = k => D.display[k] || k;
function primaryOf(labels, subset){ const p = D.subsets[subset].precedence; for (const k of p) if (labels.indexOf(k) >= 0) return k; return null; }
function isMarked(it){ const m = marks[it.qid]; return !!(m && m.verdict); }
function applyFilter(){
  const f = $('filter').value;
  order = D.items.filter(it => f === 'all' || (f === 'todo' ? !isMarked(it) : it.subset === f)).map(it => it.i);
  pos = Math.min(pos, Math.max(0, order.length - 1)); render();
}
function progress(){
  const parts = Object.keys(D.subsets).map(s => { const all = D.items.filter(it => it.subset === s); return s.replace('realmmrag_', '') + ' ' + all.filter(isMarked).length + '/' + all.length; });
  $('progress').textContent = parts.join('  |  ');
}
function current(){ return D.items[order[pos]]; }
function render(){
  progress();
  if (!order.length) { $('meta').textContent = 'Nothing to show for this filter.'; return; }
  const it = current(), m = marks[it.qid] || {};
  const img = $('page'); img.src = 'data:image/webp;base64,' + document.getElementById('im' + it.i).textContent;
  $('imgwrap').classList.toggle('zoom', zoom); $('imgwrap').scrollTop = 0;
  $('meta').textContent = D.subsets[it.subset].title + '  ·  ' + it.rank + '/200  ·  ' + it.qid + '  ·  page ' + it.native_size.join('×') + (it.native_size[0] !== it.shown_size[0] ? ' (shown ' + it.shown_size.join('×') + ')' : '');
  $('question').textContent = it.question;
  const hide = blind && !m.locked && !m.verdict;
  const ans = $('answer'); ans.innerHTML = '';
  const a1 = document.createElement('div');
  if (it.upstream_answer) { a1.innerHTML = '<span class="muted">Upstream answer</span><br>'; a1.appendChild(document.createTextNode(it.upstream_answer)); }
  else { a1.innerHTML = '<span class="muted">No public answer (InfographicVQA test split).</span>'; }
  ans.appendChild(a1);
  if (it.model_answer !== null && it.model_answer !== undefined && !it.upstream_answer) {
    const a2 = document.createElement('div'); a2.style.marginTop = '6px';
    a2.innerHTML = '<span class="muted">Model\'s own reading (not ground truth):</span> ';
    a2.appendChild(document.createTextNode(hide ? '(hidden until you lock your labels)' : it.model_answer)); ans.appendChild(a2);
  }
  const chips = $('model'); chips.innerHTML = '';
  if (hide) { chips.innerHTML = '<span>hidden (blind-first)</span>'; }
  else { (it.model_labels.length ? it.model_labels : ['(none: unparseable)']).forEach(k => { const s = document.createElement('span'); s.textContent = disp(k); chips.appendChild(s); });
         const pm = document.createElement('div'); pm.className = 'muted'; pm.textContent = 'primary stratum: ' + (it.model_primary ? disp(it.model_primary) : '-'); chips.appendChild(pm); }
  const vocab = D.subsets[it.subset].vocab, checks = $('checks'); checks.innerHTML = '';
  const cur = m.author_labels || (hide ? (pending[it.qid] || []) : it.model_labels.slice());
  vocab.forEach((k, j) => { const lab = document.createElement('label'); const cb = document.createElement('input'); cb.type = 'checkbox'; cb.value = k; cb.checked = cur.indexOf(k) >= 0;
    cb.addEventListener('change', onLabelChange); lab.appendChild(cb); lab.appendChild(document.createTextNode(' ' + (j + 1) + '  ' + disp(k))); checks.appendChild(lab); });
  const showLabels = hide || m.verdict === 'wrong' || !!m.locked;
  $('labelbox').classList.toggle('hidden', !showLabels);
  $('labelhint').textContent = hide ? 'Your labels (tick all that apply), then lock' : 'Right labels (tick all that apply)';
  $('bLock').classList.toggle('hidden', !hide);
  $('bOk').className = m.verdict === 'correct' ? 'on-ok' : ''; $('bBad').className = m.verdict === 'wrong' ? 'on-bad' : ''; $('bCj').className = m.verdict === 'cannot_judge' ? 'on-bad' : '';
  ['bOk', 'bBad'].forEach(id => $(id).disabled = hide);
  derived();
  const st = $('status');
  st.innerHTML = m.verdict ? ('<span class="' + (m.verdict === 'correct' ? 'status-ok' : m.verdict === 'wrong' ? 'status-bad' : 'status-cj') + '">' + m.verdict.replace('_', ' ') + '</span> <span class="muted">(' + m.mode + ')</span>') : '<span class="muted">not yet marked</span>';
  $('note').value = m.note || '';
  $('jump').max = order.length; $('jump').placeholder = (pos + 1) + '/' + order.length;
}
function selected(){ return Array.from(document.querySelectorAll('#checks input:checked')).map(x => x.value); }
function derived(){ const it = current(); const p = primaryOf(selected(), it.subset); $('derived').textContent = 'your primary stratum: ' + (p ? disp(p) : '-'); }
function setMark(upd){ const it = current(); marks[it.qid] = Object.assign({subset: it.subset, rank: it.rank, model_labels: it.model_labels}, marks[it.qid] || {}, upd, {ts: new Date().toISOString()}); save(); render(); }
const pending = {};   // blind-first selections not yet locked (never exported)
function hidden(it){ const m = marks[it.qid] || {}; return blind && !m.locked && !m.verdict; }
function onLabelChange(){
  const it = current(), m = marks[it.qid] || {}; derived();
  if (hidden(it)) { pending[it.qid] = selected(); return; }
  const sel = selected();
  if (m.locked && m.verdict !== 'cannot_judge') setMark({author_labels: sel, verdict: sameSet(sel, it.model_labels) ? 'correct' : 'wrong', overridden_after_reveal: !sameSet(sel, m.blind_labels || [])});
  else if (m.verdict === 'wrong') setMark({author_labels: sel});
}
function sameSet(a, b){ return a.length === b.length && a.every(x => b.indexOf(x) >= 0); }
function markCorrect(){ const it = current(); if (hidden(it)) return; const m = marks[it.qid] || {};
  setMark({verdict: 'correct', author_labels: it.model_labels.slice(), mode: m.mode || 'verify', overridden_after_reveal: m.locked ? !sameSet(it.model_labels, m.blind_labels || []) : undefined}); }
function markWrong(){ const it = current(); if (hidden(it)) return; const m = marks[it.qid] || {};
  const labs = (m.verdict === 'wrong' && m.author_labels) ? m.author_labels : selected();
  setMark({verdict: 'wrong', author_labels: labs, mode: m.mode || 'verify', overridden_after_reveal: m.locked ? !sameSet(labs, m.blind_labels || []) : undefined}); }
function markCj(){ const m = marks[current().qid] || {}; setMark({verdict: 'cannot_judge', author_labels: null, mode: m.mode || (blind ? 'blind' : 'verify')}); }
function lock(){ const it = current(), sel = selected(); if (!sel.length) { alert('Tick at least one label, or use "Cannot judge".'); return; }
  delete pending[it.qid];
  setMark({locked: true, blind_labels: sel, author_labels: sel, verdict: sameSet(sel, it.model_labels) ? 'correct' : 'wrong', mode: 'blind', overridden_after_reveal: false}); }
function move(d){ if (!order.length) return; pos = Math.max(0, Math.min(order.length - 1, pos + d)); zoom = false; render(); }
function nextTodo(){ for (let k = 1; k <= order.length; k++) { const j = (pos + k) % order.length; if (!isMarked(D.items[order[j]])) { pos = j; zoom = false; render(); return; } } alert('Every item in this view is marked.'); }
function exportMarks(){
  const out = {schema: 'degradis.evidence_review.marks.v1', build_id: D.build_id, run: D.run, model: D.model, dry_run: D.dry_run,
    labels_sha256: D.labels_sha256, sample_sha256: D.sample_sha256, exported_at: new Date().toISOString(),
    items: D.items.map(it => { const m = marks[it.qid] || {}; return {subset: it.subset, qid: it.qid, rank: it.rank, model_labels: it.model_labels,
      verdict: m.verdict || null, author_labels: m.author_labels || null, mode: m.mode || null,
      blind_labels: m.blind_labels || null, overridden_after_reveal: (m.overridden_after_reveal === undefined ? null : m.overridden_after_reveal),
      note: m.note || '', ts: m.ts || null}; })};
  return JSON.stringify(out, null, 1);
}
window.__exportMarks = exportMarks;
$('export').addEventListener('click', () => { const blob = new Blob([exportMarks()], {type: 'application/json'}); const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'evidence_review_marks_' + D.build_id + '_' + new Date().toISOString().replace(/[:.]/g, '-') + '.json';
  document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000); });
$('import').addEventListener('change', ev => { const f = ev.target.files[0]; if (!f) return; const rd = new FileReader();
  rd.onload = () => { try { const x = JSON.parse(rd.result); if (x.build_id !== D.build_id) { alert('This file belongs to build ' + x.build_id + ', not ' + D.build_id + '.'); return; }
    let n = 0; x.items.forEach(r => { if (r.verdict) { marks[r.qid] = {subset: r.subset, rank: r.rank, model_labels: r.model_labels, verdict: r.verdict, author_labels: r.author_labels, mode: r.mode,
      blind_labels: r.blind_labels, overridden_after_reveal: (r.overridden_after_reveal === null ? undefined : r.overridden_after_reveal), note: r.note, ts: r.ts, locked: !!r.blind_labels}; n++; } });
    save(); render(); alert('Imported ' + n + ' marks.'); } catch (e) { alert('Could not read that file: ' + e); } }; rd.readAsText(f); });
$('bOk').addEventListener('click', markCorrect); $('bBad').addEventListener('click', markWrong); $('bCj').addEventListener('click', markCj);
$('bLock').addEventListener('click', lock); $('bPrev').addEventListener('click', () => move(-1)); $('bNext').addEventListener('click', () => move(1)); $('bTodo').addEventListener('click', nextTodo);
$('jump').addEventListener('change', e => { const v = parseInt(e.target.value, 10); if (v >= 1 && v <= order.length) { pos = v - 1; zoom = false; render(); } e.target.value = ''; });
$('note').addEventListener('input', e => { const it = current(); const m = marks[it.qid]; if (m) { m.note = e.target.value; save(); } else { marks[it.qid] = {subset: it.subset, rank: it.rank, model_labels: it.model_labels, note: e.target.value}; save(); } });
$('filter').addEventListener('change', applyFilter);
$('blind').addEventListener('change', e => { blind = e.target.checked; try { localStorage.setItem(KEY + ':blind', blind ? '1' : '0'); } catch (x) {} render(); });
$('page').addEventListener('click', () => { zoom = !zoom; $('imgwrap').classList.toggle('zoom', zoom); });
document.addEventListener('keydown', e => { if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT' && e.target.type !== 'checkbox') return;
  const k = e.key.toLowerCase();
  if (k === 'arrowright') move(1); else if (k === 'arrowleft') move(-1); else if (k === 'c') markCorrect(); else if (k === 'w') markWrong(); else if (k === 'x') markCj();
  else if (k === 'n') nextTodo(); else if (k === 'l' && blind) lock();
  else if (/^[1-5]$/.test(k)) { const cbs = document.querySelectorAll('#checks input'); const cb = cbs[parseInt(k, 10) - 1]; if (cb && !$('labelbox').classList.contains('hidden')) { cb.checked = !cb.checked; onLabelChange(); } } });
const defs = $('defs'); Object.keys(D.subsets).forEach(s => { const h = document.createElement('h3'); h.textContent = D.subsets[s].title; defs.appendChild(h);
  const ul = document.createElement('ul'); D.subsets[s].definitions.forEach(t => { const li = document.createElement('li'); li.textContent = t; ul.appendChild(li); }); defs.appendChild(ul); });
render();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
