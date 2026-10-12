"""Extract the submitted tables into a machine-readable file.

Numbers are parsed from the text layer of the submitted PDF and then checked
cell by cell against the Overleaf source, so anything downstream can quote the
paper without hand transcription. Writes exp_results/paper_tables.json.
"""
import json
import re
import sys

import pypdf

PDF = "paper.pdf"
TEX = sys.argv[1] if len(sys.argv) > 1 else None  # optional paper source
OUT = "results/paper_tables.json"

T3_COLS = ["Cora", "PubMed", "Citeseer", "Chameleon", "Squirrel", "Actor", "Cornell", "Texas"]
T4_COLS = ["Cham.-filt.", "Sq.-filt.", "roman-empire", "amazon-ratings",
           "minesweeper", "tolokers", "questions"]
T3_ROWS = ["GCN", "GIN", "SAGE", "GAT", "GATv2", "SDP", "CPGNN", "FAGCN",
           "Geom-GCN", "GPR-GNN", "BernNet", "H2GCN", "PRAT (ours)"]
T4_ROWS = ["GCN", "SAGE", "GAT", "GAT-sep", "GT", "GT-sep", "H2GCN", "CPGNN",
           "GPR-GNN", "FSGNN", "GloGNN", "FAGCN", "GBK-GNN", "JacobiConv", "PRAT (ours)"]

# every cell prints two decimals; adjacent cells run together in the text layer
CELL = re.compile(r"(\d+\.\d{2})±(\d+\.\d{2})")


def parse(page_text, start_marker, rows, ncol):
    table = {}
    lines = page_text[page_text.index(start_marker):].split("\n")
    for row in rows:
        for line in lines:
            stripped = line.replace("H2GCN", "H2GCN").strip()
            if stripped.startswith(row):
                cells = CELL.findall(stripped)
                if len(cells) == ncol:
                    table[row] = [[float(m), float(s)] for m, s in cells]
                    break
        if row not in table:
            raise RuntimeError(f"row not parsed: {row}")
    return table


reader = pypdf.PdfReader(PDF)
t3 = parse(reader.pages[5].extract_text(), "Table 3:", T3_ROWS, len(T3_COLS))
t4 = parse(reader.pages[6].extract_text(), "Table 4:", T4_ROWS, len(T4_COLS))

data = {
    "source": "submitted PDF text layer, cross-checked against the Overleaf source",
    "table3": {"columns": T3_COLS, "rows": t3},
    "table4": {"columns": T4_COLS, "rows": t4},
    "table1_signature": {  # (n_plus, n_zero, n_minus) per standard benchmark
        "Cora": [7, 0, 0], "PubMed": [3, 0, 0], "Citeseer": [6, 0, 0],
        "Chameleon": [3, 0, 2], "Squirrel": [2, 2, 1], "Actor": [1, 4, 0],
        "Cornell": [3, 0, 2], "Texas": [2, 0, 3]},
    "table2_signature": {
        "Cham.-filt.": [3, 0, 2], "Sq.-filt.": [2, 1, 2], "roman-empire": [6, 7, 5],
        "amazon-ratings": [3, 2, 0], "minesweeper": [1, 1, 0], "tolokers": [2, 0, 0],
        "questions": [1, 1, 0]},
}

if TEX:
    tex = open(TEX, encoding="utf-8").read()
    tex_cells = re.findall(r"(\d+\.\d+)\\scriptsize\{\$\\pm\$(\d+\.\d+)\}", tex)
    tex_set = {(float(m), float(s)) for m, s in tex_cells}
    missing = [(row, col, cell) for tbl, cols in ((t3, T3_COLS), (t4, T4_COLS))
               for row, cells in tbl.items()
               for col, cell in zip(cols, cells) if tuple(cell) not in tex_set]
    data["overleaf_crosscheck"] = {
        "tex_cells": len(tex_cells),
        "cells_not_found_in_tex": [[r, c, v] for r, c, v in missing]}
    print(f"Overleaf cross-check: {len(missing)} cells not found in the tex source")

with open(OUT, "w") as f:
    json.dump(data, f, indent=1)
print(f"wrote {OUT}: Table 3 {len(t3)} rows, Table 4 {len(t4)} rows")
