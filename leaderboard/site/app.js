/* Degradis leaderboard. Renders data/leaderboard.json (built by leaderboard/build_leaderboard.py).
   Everything that comes from a submission is inserted as text, never as HTML. */
"use strict";

const BIBTEX = `@misc{lal2026degradis,
  author       = {Lal, Utkarsh and Hegde, Anusha and Chikkankod, Arjun Vinayak},
  title        = {Degradis: A Severity-Controlled Corruption-Robustness Benchmark for
                  Visual Document Retrieval},
  year         = {2026},
  howpublished = {arXiv preprint},
  note         = {Data and code: doi:10.5281/zenodo.24406003}
}`;

const TYPE_LABEL = {
  defocus_blur: "Defocus blur", motion_blur: "Motion blur", ink_bleed: "Ink bleed", pixelate: "Pixelate",
  rotation: "Rotation", resolution_loss: "Resolution loss", contrast: "Contrast", perspective: "Perspective",
  brightness: "Brightness", jpeg_compression: "JPEG", shadow_lighting: "Shadow lighting", bad_photocopy: "Bad photocopy",
};
const VECTORS = { multi: "multi-vector", single: "single-vector", keyword: "keyword" };

// ---------------------------------------------------------------- small DOM helpers
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c);
  return node;
}
function safeLink(url, text) {
  if (typeof url !== "string" || !url.startsWith("https://")) return document.createTextNode(text || "");
  return el("a", { href: url, rel: "noopener", text: text || url });
}
const fmt = (v, d = 3) => (v === null || v === undefined ? "—" : v.toFixed(d));

// ---------------------------------------------------------------- tables
/* columns: {key, label, get(entry) -> number|null, num, left, render(entry) -> Node, title}
   options: {defaultKey, defaultDir, groupOf(entry) -> string|null, groupLabel(group), ranked(entry)} */
function sortableTable(host, entries, columns, options) {
  let sortKey = options.defaultKey, sortDir = options.defaultDir || "desc";
  const open = new Set();
  const table = el("table");
  if (options.caption) table.append(el("caption", { text: options.caption }));
  const thead = el("thead"), tbody = el("tbody");
  table.append(thead, tbody);
  host.replaceChildren(table);

  function header() {
    const tr = el("tr");
    for (const col of columns) {
      const th = el("th", { scope: "col", class: col.left ? "left" : null, title: col.title || null });
      if (col.get) {
        const b = el("button", { type: "button", text: col.label });
        b.addEventListener("click", () => {
          if (sortKey === col.key) sortDir = sortDir === "desc" ? "asc" : "desc";
          else { sortKey = col.key; sortDir = col.lowerIsBetter ? "asc" : "desc"; }
          draw();
        });
        th.append(b);
        if (sortKey === col.key) th.setAttribute("aria-sort", sortDir === "desc" ? "descending" : "ascending");
      } else th.textContent = col.label;
      tr.append(th);
    }
    thead.replaceChildren(tr);
  }

  function body() {
    const col = columns.find(c => c.key === sortKey);
    const cmp = (a, b) => {
      const va = col.get(a), vb = col.get(b);
      if (va === null && vb === null) return a.name.localeCompare(b.name);
      if (va === null) return 1;
      if (vb === null) return -1;
      return sortDir === "desc" ? vb - va : va - vb;
    };
    const groups = new Map();
    for (const e of entries) {
      const g = options.groupOf ? options.groupOf(e) : "";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(e);
    }
    const rows = [];
    for (const [g, list] of groups) {
      if (g && options.groupLabel) {
        rows.push(el("tr", { class: "group" }, el("td", { colspan: String(columns.length), text: options.groupLabel(g) })));
      }
      let rank = 0;
      for (const e of [...list].sort(cmp)) {
        const ranked = (!options.ranked || options.ranked(e)) && col.get(e) !== null;
        if (ranked) rank += 1;
        const tr = el("tr");
        for (const c of columns) {
          if (c.key === "rank") { tr.append(el("td", { class: "rank num", text: ranked ? String(rank) : "" })); continue; }
          if (c.key === "system") { tr.append(el("td", { class: "left" }, systemCell(e, open, draw))); continue; }
          if (c.render) { tr.append(el("td", { class: c.left ? "left" : null }, c.render(e))); continue; }
          const v = c.get(e);
          tr.append(el("td", { class: "num" + (v === null ? " na" : ""), text: fmt(v, c.digits ?? 3),
                               "aria-label": v === null ? "not available" : null }));
        }
        rows.push(tr);
        if (open.has(e.slug)) {
          rows.push(el("tr", { class: "details" }, el("td", { colspan: String(columns.length) }, details(e))));
        }
      }
    }
    tbody.replaceChildren(...rows);
  }

  function draw() { header(); body(); }
  draw();
}

function systemCell(e, open, redraw) {
  const isOpen = open.has(e.slug);
  const btn = el("button", { type: "button", class: "expand", "aria-expanded": isOpen ? "true" : "false",
                             "aria-label": `Details of ${e.name}`, text: isOpen ? "−" : "+" });
  btn.addEventListener("click", () => {
    if (open.has(e.slug)) open.delete(e.slug); else open.add(e.slug);
    redraw();
  });
  const parts = [btn, el("span", { class: "name", text: e.name })];
  if (e.grid === "reduced" && e.kind === "visual") parts.push(el("span", { class: "tag", text: "reduced grid" }));
  return el("div", { class: "sys" }, parts);
}

function statusTag(e) {
  const label = { paper: "paper", verified: "verified", "self-reported": "self-reported" }[e.verification] || e.verification;
  const title = {
    paper: "Run by the authors for the paper",
    verified: "Re-run and confirmed by the maintainers",
    "self-reported": "Submitted results; checked for completeness, not re-run",
  }[e.verification] || "";
  return el("span", { class: `tag ${e.verification}`, title, text: label });
}

function details(e) {
  const dl = el("dl");
  const add = (k, v) => { if (v !== null && v !== undefined && v !== "") dl.append(el("dt", { text: k }), el("dd", {}, v)); };
  add("Model", e.model_id);
  add("Backbone", e.backbone + (e.parameters_billion ? ` · ${e.parameters_billion}B parameters` : ""));
  add("Checkpoint", safeLink(e.url, e.url));
  if (e.revision) add("Revision", e.revision);
  if (e.paper_url) add("Paper", safeLink(e.paper_url, e.paper_url));
  add("License", e.license);
  add("Grid", e.grid === "full" ? "full: severities 1–4" : "reduced: severities 2 and 4");
  const d = e.disclosure || {};
  add("Trained on ViDoRe V1 test data", d.vidore_v1_test_overlap);
  add("Trained on corrupted pages", d.corruption_augmented_training);
  add("Submitted by", `${e.submitted_by} · ${e.date}`);
  if (e.lookalike) add("Look-alike source", e.lookalike.source);
  if (e.notes) add("Notes", e.notes);
  return el("div", { class: "details" }, dl);
}

// ---------------------------------------------------------------- views
function vidoreView(data) {
  const cols = [
    { key: "rank", label: "#" },
    { key: "system", label: "System", left: true },
    { key: "vectors", label: "Type", left: true, render: e => document.createTextNode(VECTORS[e.vectors] || e.vectors) },
    { key: "clean", label: "Clean nDCG@5", get: e => e.vidore.clean, title: "Retrieval quality on undamaged pages" },
    { key: "mean_r", label: "Mean R", get: e => (e.kind === "visual" ? e.vidore.mean_r : null),
      title: "Share of clean quality kept, averaged over all 48 corrupted conditions" },
    { key: "mean_r_s24", label: "Mean R (s2, s4)", get: e => e.vidore.mean_r_s24, title: "The same over severities 2 and 4 only" },
    { key: "r_def", label: "R, strongest defocus", get: e => e.vidore.r_defocus_s4, title: "R under defocus blur at severity 4" },
    { key: "mce", label: "retr-mCE", get: e => e.vidore.retr_mce, lowerIsBetter: true,
      title: "Error relative to Tesseract → BM25 (lower is better)" },
    { key: "rmce", label: "Rel. mCE", get: e => e.vidore.rel_mce, lowerIsBetter: true,
      title: "Added error relative to Tesseract → BM25 (lower is better)" },
    { key: "status", label: "Status", left: true, render: statusTag },
  ];
  const ocrCols = cols.map(c => (c.key === "mean_r" ? { ...c, get: e => e.vidore.mean_r } : c));
  sortableTable(document.getElementById("t-vidore"), data.entries, ocrCols, {
    defaultKey: "mean_r", groupOf: e => (e.kind === "ocr" ? "ocr" : "visual"),
    groupLabel: g => (g === "ocr" ? "OCR pipelines: on their own subsets of ViDoRe V1, not ranked with the visual systems" : "Visual retrievers"),
    ranked: e => e.kind === "visual",
  });
}

function financialView(data) {
  const entries = data.entries.filter(e => e.hard);
  const cols = [
    { key: "rank", label: "#" },
    { key: "system", label: "System", left: true },
    { key: "vectors", label: "Type", left: true, render: e => document.createTextNode(VECTORS[e.vectors] || e.vectors) },
    { key: "d1", label: "Clean nDCG@5, D1", get: e => e.hard.clean_d1 },
    { key: "d2", label: "Clean nDCG@5, D2", get: e => e.hard.clean_d2 },
    { key: "mean_r", label: "Mean R", get: e => e.hard.mean_r, title: "Share of clean quality kept, over the corrupted conditions" },
    { key: "r_def", label: "R, strongest defocus", get: e => e.hard.r_defocus_s4 },
    { key: "status", label: "Status", left: true, render: statusTag },
  ];
  sortableTable(document.getElementById("t-financial"), entries, cols, {
    defaultKey: "mean_r", groupOf: e => (e.kind === "ocr" ? "ocr" : "visual"),
    groupLabel: g => (g === "ocr" ? "OCR pipelines: seven conditions only" : "Visual retrievers"),
    ranked: e => e.kind === "visual",
  });
}

function lookalikeView(data) {
  const entries = data.entries.filter(e => e.lookalike);
  const bar = v => el("span", { class: "bar", style: `width:${Math.round(v * 60)}px`, "aria-hidden": "true" });
  const cols = [
    { key: "rank", label: "#" },
    { key: "system", label: "System", left: true },
    { key: "vectors", label: "Type", left: true, render: e => document.createTextNode(VECTORS[e.vectors] || e.vectors) },
    { key: "clean", label: "Accuracy, clean", get: e => e.lookalike.clean,
      render: e => el("span", {}, bar(e.lookalike.clean), el("span", { class: "num", text: fmt(e.lookalike.clean) })) },
    { key: "s2", label: "Defocus s2", get: e => e.lookalike.defocus_s2 },
    { key: "s4", label: "Defocus s4", get: e => e.lookalike.defocus_s4 },
    { key: "status", label: "Status", left: true, render: statusTag },
  ];
  sortableTable(document.getElementById("t-lookalike"), entries, cols, { defaultKey: "clean" });
}

function typesView(data) {
  const visual = data.entries.filter(e => e.kind === "visual");
  const types = data.corruptions.map(c => c.name);
  const fleet = t => {
    const v = visual.map(e => e.vidore.per_type_s4[t]).filter(x => x !== null);
    return v.reduce((a, b) => a + b, 0) / v.length;
  };
  types.sort((a, b) => fleet(a) - fleet(b));
  const shade = v => {
    const t = Math.min(1, Math.max(0, 1 - v));
    const s = getComputedStyle(document.documentElement);
    const c0 = s.getPropertyValue("--damage-0").split(",").map(Number);
    const c1 = s.getPropertyValue("--damage-1").split(",").map(Number);
    const mix = c0.map((x, i) => Math.round(x + (c1[i] - x) * Math.sqrt(t)));
    return [`rgb(${mix.join(",")})`, t > 0.45];
  };
  const cols = [
    { key: "system", label: "System", left: true },
    ...types.map(t => ({
      key: t, label: TYPE_LABEL[t] || t, get: e => e.vidore.per_type_s4[t],
      render: e => {
        const v = e.vidore.per_type_s4[t];
        const span = el("span", { text: fmt(v) });
        return span;
      },
    })),
  ];
  sortableTable(document.getElementById("t-types"), data.entries, cols, {
    defaultKey: types[0], groupOf: e => (e.kind === "ocr" ? "ocr" : "visual"),
    groupLabel: g => (g === "ocr" ? "OCR pipelines (own subsets)" : "Visual retrievers"),
  });
  // colour the cells after rendering (keeps the table logic generic)
  const paint = () => {
    for (const td of document.querySelectorAll("#t-types tbody td:not(.left)")) {
      const v = parseFloat(td.textContent);
      if (Number.isNaN(v)) continue;
      const [bg, dark] = shade(v);
      td.className = "heat" + (dark ? " dark" : "");
      td.style.background = bg;
    }
  };
  paint();
  new MutationObserver(paint).observe(document.querySelector("#t-types tbody"), { childList: true });
}

function submitView(data) {
  const host = document.getElementById("submit");
  host.replaceChildren(
    el("h2", { text: "Add your model to the leaderboard" }),
    el("p", { text: "Submissions are pull requests on GitHub. You run the benchmark yourself with the released harness; " +
      "an automatic check then validates your results and previews your row, and a maintainer reviews and merges." }),
    el("h3", { text: "Steps" }),
    el("ol", {},
      el("li", {}, "Wrap your retriever in the harness's ", el("code", { text: "Retriever" }), " interface (see ",
        safeLink(data.links.code + "#adding-a-retriever", "Adding a retriever"), ")."),
      el("li", {}, "Build the corrupted pages with ", el("code", { text: "scripts/build_shards.py" }),
        " at JPEG quality 85. Most page images may not be redistributed, so they are rebuilt from the originals; " +
        "the seeds are fixed, so the pixels match the paper's."),
      el("li", {}, "Run all ten ViDoRe V1 subsets on the full grid (clean and 12 types × 4 levels) with ",
        el("code", { text: "scripts/run_matrix.py" }), ". The financial and look-alike pages are optional."),
      el("li", {}, "Create your submission folder from the run:", el("pre", { text:
        "python leaderboard/build_leaderboard.py new my-retriever \\\n    --model-id org/my-retriever --results results/results.jsonl" })),
      el("li", { text: "Fill in submission.toml: name, checkpoint and revision, license, and the two disclosures " +
        "(training on ViDoRe V1 test data, training on corrupted pages)." }),
      el("li", {}, "Run the same check the pull request runs:", el("pre", { text: "python leaderboard/build_leaderboard.py" })),
      el("li", { text: "Open a pull request that adds only your folder under leaderboard/submissions/." }),
    ),
    el("h3", { text: "What the check verifies" }),
    el("ul", {},
      el("li", { text: "Every subset and condition of the grid is present, with exactly one row each." }),
      el("li", { text: "Query and page counts match the benchmark, so a shortened smoke run cannot enter." }),
      el("li", { text: "The dataset revisions, the corruption code and the taxonomy are the pinned versions." }),
      el("li", { text: "Scores are valid, the model is not already listed, and the metrics are computed the same way as for the paper's systems." }),
    ),
    el("h3", { text: "Status labels" }),
    el("ul", {},
      el("li", {}, statusTag({ verification: "paper" }), " run by the authors for the paper."),
      el("li", {}, statusTag({ verification: "verified" }), " re-run and confirmed by the maintainers."),
      el("li", {}, statusTag({ verification: "self-reported" }), " submitted results, checked for completeness but not re-run."),
    ),
    el("p", {}, "Full instructions: ", safeLink(data.links.submit, "CONTRIBUTING.md"), "."),
  );
}

function metricsView() {
  const host = document.getElementById("metrics");
  const item = (t, d) => [el("dt", { text: t }), el("dd", { text: d })];
  host.replaceChildren(
    el("h2", { text: "What the numbers mean" }),
    el("dl", {},
      item("nDCG@5", "How highly a system ranks the correct pages within its top five results, from 0 to 1."),
      item("Severity (s1–s4)", "Four strengths of each corruption type. The levels are fixed parameter settings, " +
        "checked with an independent OCR engine (docTR) that no evaluated system uses: its reading never improves as the level rises."),
      item("R (relative robustness)", "nDCG@5 on the corrupted pages divided by nDCG@5 on the clean pages. 1 means no loss."),
      item("Mean R", "R averaged over the corrupted conditions of each subset, then over subsets with equal weight."),
      item("retr-mCE", "Retrieval error (1 − nDCG@5) summed over the four levels and divided by that of Tesseract → BM25, " +
        "a weak reference pipeline; averaged over the corruption types where that reference's error is large enough to divide by. " +
        "It is computed on the five subsets the reference ran on. Lower is better; it reflects clean quality as well as robustness."),
      item("Relative mCE", "The same, counting only the error that the corruption adds to the clean error."),
      item("Within-family accuracy", "On the look-alike pages: how often the answering page outranks its seven look-alike siblings. Chance is 0.125."),
      item("Reduced grid", "Severities 2 and 4 only. Two systems were run this way; compare them with Mean R (s2, s4)."),
    ),
    el("p", { text: "Every value is computed from the released result files by leaderboard/build_leaderboard.py, " +
      "which also checks that the paper's systems reproduce the paper's tables." }),
  );
}

// ---------------------------------------------------------------- page
function masthead(data) {
  const L = data.links;
  const links = document.getElementById("links");
  const add = (url, text, cls) => { if (url) { const a = safeLink(url, text); if (cls) a.className = cls; links.append(a); } };
  add(L.paper, "Paper");
  add(L.code, "Code on GitHub");
  add(L.data, "Dataset on Hugging Face");
  add(L.archive, "Archive (DOI)");
  add(L.submit, "Submit a model", "primary");
  const facts = document.getElementById("facts");
  const fact = (k, v) => facts.append(el("div", {}, el("dt", { text: k }), el("dd", { text: v })));
  fact("Systems on the board", String(data.entries.length));
  fact("Corruption types × levels", `${data.benchmark.types} × ${data.benchmark.severities}`);
  fact("Pages", data.benchmark.pages.toLocaleString("en-US"));
  fact("ViDoRe V1 subsets", String(data.benchmark.subsets_vidore));
}

function tabs() {
  const list = [...document.querySelectorAll('[role="tab"]')];
  const show = (tab, focus) => {
    for (const t of list) {
      const on = t === tab;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
    history.replaceState(null, "", "#" + tab.id.replace("tab-", ""));
  };
  list.forEach((t, i) => {
    t.addEventListener("click", () => show(t, false));
    t.addEventListener("keydown", ev => {
      const k = ev.key;
      let j = null;
      if (k === "ArrowRight") j = (i + 1) % list.length;
      else if (k === "ArrowLeft") j = (i - 1 + list.length) % list.length;
      else if (k === "Home") j = 0;
      else if (k === "End") j = list.length - 1;
      if (j !== null) { ev.preventDefault(); show(list[j], true); }
    });
  });
  const fromHash = () => {
    const wanted = document.getElementById("tab-" + location.hash.slice(1));
    if (wanted && wanted.getAttribute("role") === "tab") show(wanted, false);
  };
  window.addEventListener("hashchange", fromHash);
  fromHash();
}

function footer(data) {
  document.getElementById("bibtex").textContent = BIBTEX;
  const btn = document.getElementById("copy-bibtex");
  btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(BIBTEX); btn.textContent = "Copied"; }
    catch { btn.textContent = "Select the text above to copy"; }
    setTimeout(() => (btn.textContent = "Copy BibTeX"), 2000);
  });
  const g = data.generated || {};
  document.getElementById("build").textContent =
    `Data built ${g.date || ""}${g.commit ? " from commit " + g.commit : ""}. ` +
    "Result data: CC BY 4.0. Site code: MIT.";
}

async function main() {
  tabs();
  let data;
  try {
    const res = await fetch("data/leaderboard.json", { cache: "no-cache" });
    if (!res.ok) throw new Error(res.status);
    data = await res.json();
  } catch (err) {
    document.getElementById("t-vidore").replaceChildren(
      el("p", { class: "note", text: "The leaderboard data could not be loaded. Please reload the page." }));
    return;
  }
  masthead(data);
  vidoreView(data);
  financialView(data);
  lookalikeView(data);
  typesView(data);
  submitView(data);
  metricsView();
  footer(data);
}
main();
