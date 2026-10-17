"""Build the arXiv package of the long paper (release plan, Phase 1 step 5).

Output (git-ignored): release_bundle/arxiv_long/  (sources)  and  release_bundle/arxiv_long.tar.gz
  main.tex        docs/paper/latex/main_long.tex with every comment removed (a line that is only a comment is
                  dropped; an inline comment keeps its '%' so line-end spacing does not change)
  main.bbl        the bibliography as built for main_long.tex (arXiv does not run BibTeX)
  figures/*.pdf   only the figures the paper includes
  llncs.cls, splncs04.bst
  abstract.txt    the abstract as plain text for the arXiv form (must be <= 1,920 characters)

Checks: the package compiles from a clean folder with pdflatex (two passes), has the same page count as
docs/paper/latex/main_long.pdf, and its extracted text matches the main PDF's text.
Run from the repository root:  .venv/Scripts/python.exe docs/release/build_arxiv_package.py
Nothing is uploaded; the author uploads the package by hand (release plan, step 28).
"""
import os
import re
import shutil
import subprocess
import sys
import tarfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SRC = os.path.join(REPO, "docs", "paper", "latex")
OUT = os.path.join(REPO, "release_bundle", "arxiv_long")
ABSTRACT_LIMIT = 1920


def strip_comments(text):
    out = []
    for line in text.split("\n"):
        i = 0
        cut = None
        while i < len(line):
            if line[i] == "\\":
                i += 2          # skip the escaped character (\% stays text)
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        if cut is None:
            out.append(line)
        elif line[:cut].strip() == "":
            continue            # comment-only line: drop it (never turns into a paragraph break)
        else:
            out.append(line[:cut + 1])
    return "\n".join(out)


def plain_abstract(tex):
    a = tex[tex.index("\\begin{abstract}") + len("\\begin{abstract}"): tex.index("\\keywords")]
    a = a.replace("{,}", ",").replace("$\\times$", "-by-").replace("\\%", "%").replace("~", " ")
    a = re.sub(r"\$([^$]*)\$", r"\1", a)
    a = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", a)
    return re.sub(r"\s+", " ", a).strip()


def pdftext(pdf):
    r = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return re.sub(r"\s+", " ", r.stdout).strip()


def pages(pdf):
    r = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"^Pages:\s+(\d+)", r.stdout, re.M)
    return int(m.group(1)) if m else None


def main():
    tex = open(os.path.join(SRC, "main_long.tex"), encoding="utf-8").read()
    bbl = os.path.join(SRC, "main_long.bbl")
    if not os.path.exists(bbl):
        sys.exit("main_long.bbl missing: build the paper first (latexmk -pdf main_long.tex)")
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "figures"))
    clean = strip_comments(tex)
    assert "%" not in re.sub(r"\\%|%$", "", clean, flags=re.M).replace("\\%", ""), "unstripped comment"
    open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8", newline="\n").write(clean)
    shutil.copy(bbl, os.path.join(OUT, "main.bbl"))
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    for f in figs:
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, f))
    for f in ("llncs.cls", "splncs04.bst"):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, f))
    abstract = plain_abstract(clean)
    open(os.path.join(OUT, "abstract.txt"), "w", encoding="utf-8", newline="\n").write(abstract + "\n")

    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            sys.exit("pdflatex failed in the package folder; see %s" % os.path.join(OUT, "main.log"))
    log = open(os.path.join(OUT, "main.log"), encoding="utf-8", errors="replace").read()
    undefined = re.findall(r"LaTeX Warning: (?:Reference|Citation) `[^']+' (?:on page \d+ )?undefined", log)

    ref_pdf = os.path.join(SRC, "main_long.pdf")
    new_pdf = os.path.join(OUT, "main.pdf")
    same_pages = pages(ref_pdf) == pages(new_pdf)
    same_text = pdftext(ref_pdf) == pdftext(new_pdf)

    # the tarball holds sources only (arXiv builds its own PDF)
    keep = ["main.tex", "main.bbl", "llncs.cls", "splncs04.bst"] + figs
    tar_path = OUT + ".tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for f in keep:
            tar.add(os.path.join(OUT, f), arcname=f)

    print("package:", OUT)
    print("files:", keep)
    print("abstract characters: %d (limit %d) -> %s" % (len(abstract), ABSTRACT_LIMIT,
                                                       "OK" if len(abstract) <= ABSTRACT_LIMIT else "TOO LONG"))
    print("undefined references/citations:", undefined or "none")
    print("pages: package %s, main PDF %s -> %s" % (pages(new_pdf), pages(ref_pdf), "same" if same_pages else "DIFFERENT"))
    print("extracted text identical to the main PDF:", same_text)
    print("tarball:", tar_path, os.path.getsize(tar_path), "bytes")
    ok = len(abstract) <= ABSTRACT_LIMIT and not undefined and same_pages and same_text
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
