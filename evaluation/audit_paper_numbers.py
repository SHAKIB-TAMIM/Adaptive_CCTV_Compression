#!/usr/bin/env python3
"""Consistency audit (task 6.8): trace every number in the paper to the claims matrix.

    python3 evaluation/audit_paper_numbers.py [--paper paper] [--claims docs/claims_matrix.md]
                                              [--out experiments/audit_<date>/audit.md]
                                              [--files chapter12.tex ...]   # instead of the paper

Each sentence of the paper is split into numbers. A number is traced when it
appears in a claims-matrix row the sentence's paragraph cites (C<n>), or else
anywhere in the matrix; a rounded paper value matches a more precise matrix
value (10.3 <- 10.28). Integers below 13 and LaTeX layout numbers are not
audited. Rows marked "**superseded by C<n>" in their claim cell and the Demoted
list do not count: a number found only there is reported as superseded, like an
untraced one. The report lists these numbers with their context, for a manual
check; exit status 1 if any number is untraced and not listed in
--accept (a file of "<file>:<number>  # reason" lines).
"""
import argparse
import glob
import os
import re
import sys

NUM = re.compile(r"(?<![A-Za-z0-9_.\\])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![A-Za-z0-9_.\\])[-−]?\d+(?:\.\d+)?")
CLAIM = re.compile(r"\bC(\d{1,3})\b")
# stripped before extraction: commands with numeric arguments that are not results
STRIP = [
    r"\\cite[pt]?\{[^}]*\}", r"\\(?:label|ref|eqref|pending|includegraphics)(?:\[[^]]*\])?\{[^}]*\}",
    r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?", r"\[[a-z]?!?[htbp]+\]", r"\\(?:v|h)space\{[^}]*\}",
    r"\d?\.?\d*\\(?:textwidth|linewidth|columnwidth)", r"\\resizebox\{[^}]*\}\{[^}]*\}",
    r"(?<!\\)%.*$", r"\bC\d{1,3}\b", r"\bG[123]\b", r"\b[A-Z]{1,4}\d+[a-z]?\b",   # C47, G1, R50, MP4, H264-like
    r"\bH\.26[45]\b", r"\bx26[45]\b", r"\bAV1\b", r"\bVP9\b", r"\bSHA-256\b", r"\bYOLOv8n?\b",
    r"\bAP@0\.5\b", r"\bResNet-\d+\b", r"\b(?:19|20)\d\d\b(?=[a-z]?[),;. ])",                   # years
    r"\\tau\b", r"Section~", r"Table~", r"Fig\.~",
]


def numbers(text):
    out = []
    for m in NUM.finditer(text):
        raw = m.group(0).replace("−", "-").replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        dec = len(raw.split(".")[1]) if "." in raw else 0
        out.append((raw, abs(v), dec))
    return out


def clean(tex):
    for pat in STRIP:
        tex = re.sub(pat, " ", tex, flags=re.M)
    tex = tex.replace("\\,", "").replace("{,}", "").replace("$", " ").replace("~", " ")
    return tex


def claim_rows(path):
    rows, allnums, old = {}, [], []
    demoted = False
    for line in open(path, encoding="utf-8"):
        if line.startswith("## "):
            demoted = line.startswith("## Demoted")
        m = re.match(r"\|\s*C(\d+)\s*\|([^|]*)\|", line)
        nums = [(v, dec) for _, v, dec in numbers(line.replace("\u2009", " "))]
        if demoted or (m and "**superseded by C" in m.group(2)):
            old.extend(nums)
            continue
        if m:
            rows[int(m.group(1))] = nums
        allnums.extend(nums)
    return rows, allnums, old


def traced(v, dec, pool):
    for c, cdec in pool:
        if abs(c - v) < 1e-9:
            return True
        if cdec > dec and abs(c - v) <= 0.5 * 10 ** -dec + 1e-9:   # v is c rounded
            return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--paper", default="paper")
    p.add_argument("--claims", default="docs/claims_matrix.md")
    p.add_argument("--out", default="experiments/audit_20261207/audit.md")
    p.add_argument("--accept", default="experiments/audit_20261207/accepted.txt")
    p.add_argument("--files", nargs="+", help="audit these .tex files instead of the paper")
    a = p.parse_args()
    rows, allnums, old = claim_rows(a.claims)
    accepted = set()
    if os.path.exists(a.accept):
        for line in open(a.accept):
            line = line.split("#")[0].strip()
            if line:
                accepted.add(line)
    files = a.files or [f"{a.paper}/main.tex"] + sorted(glob.glob(f"{a.paper}/sections/*.tex"))
    report, n_all, n_cited, n_matrix, untraced = [], 0, 0, 0, []
    for f in files:
        tex = open(f, encoding="utf-8").read()
        if f.endswith("main.tex"):        # only the abstract and title of main.tex
            m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
            tex = m.group(1) if m else ""
        for para in re.split(r"\n\s*\n", tex):
            cited = {int(c) for c in CLAIM.findall(para)}
            pool = [n for c in cited for n in rows.get(c, [])]
            body = clean(para)
            for raw, v, dec in numbers(body):
                if dec == 0 and v < 13:
                    continue
                n_all += 1
                if pool and traced(v, dec, pool):
                    n_cited += 1
                elif traced(v, dec, allnums):
                    n_matrix += 1
                else:
                    key = f"{os.path.basename(f)}:{raw}"
                    ctx = re.sub(r"\s+", " ", body)
                    i = ctx.find(raw.lstrip("-"))
                    snippet = ctx[max(0, i - 70): i + 50].strip()
                    if traced(v, dec, old):
                        snippet = "[SUPERSEDED] " + snippet
                    untraced.append((key, key in accepted, snippet))
    report.append(f"# Paper number audit\n\nNumbers audited: {n_all}; traced to a cited claims row: "
                  f"{n_cited}; traced elsewhere in the matrix: {n_matrix}; untraced: {len(untraced)} "
                  f"({sum(1 for _, ok, _ in untraced if ok)} accepted with a reason).\n")
    report.append("| file:number | accepted | context |\n|---|---|---|")
    for key, ok, snip in untraced:
        report.append(f"| `{key}` | {'yes' if ok else '**no**'} | …{snip.replace('|', '/')}… |")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(report) + "\n")
    print(report[0].strip().splitlines()[-1])
    bad = [k for k, ok, _ in untraced if not ok]
    for k, ok, snip in untraced:
        if not ok:
            print(f"  {k:28s} …{snip[:110]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
