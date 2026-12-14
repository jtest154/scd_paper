#!/usr/bin/env python3
"""Write table_s3_genes.txt: the 'Gene symbol' column of sheet 'DGE of progenitors in vitro'
of Weinreb et al. 2020, Table S3 (aaw3381-weinreb-table-s3.xlsx, Science supplementary
materials; it has to be downloaded by hand).

    python table_s3_genes.py aaw3381-weinreb-table-s3.xlsx [table_s3_genes.txt]

Reads the .xlsx with the standard library only. Symbols are written exactly as
stored (unique, in order of first appearance, empty cells dropped), as
pandas.read_excel(...)['Gene symbol'].dropna().unique() gives them.
"""
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

SHEET, COLUMN = "DGE of progenitors in vitro", "Gene symbol"
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def read_sheet(path, name):
    """Rows of one sheet as lists of cell strings."""
    z = zipfile.ZipFile(path)
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.iter(M + "t")) for si in root.findall(M + "si")]
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    for sheet in ET.fromstring(z.read("xl/workbook.xml")).iter(M + "sheet"):
        if sheet.get("name") != name:
            continue
        target = rels[sheet.get(R + "id")].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        rows = []
        for row in ET.fromstring(z.read(target)).iter(M + "row"):
            cells = {}
            for c in row.findall(M + "c"):
                v, t = c.find(M + "v"), c.get("t")
                if t == "s" and v is not None:
                    s = strings[int(v.text)]
                elif t == "inlineStr":
                    s = "".join(x.text or "" for x in c.iter(M + "t"))
                else:
                    s = v.text if v is not None else ""
                col = 0
                for ch in re.match(r"[A-Z]+", c.get("r")).group():
                    col = col * 26 + ord(ch) - 64
                cells[col - 1] = s
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
        return rows
    raise KeyError(f"no sheet {name!r} in {path}")


def main(xlsx, out="table_s3_genes.txt"):
    rows = read_sheet(xlsx, SHEET)
    j = rows[0].index(COLUMN)
    genes = []
    for r in rows[1:]:
        g = r[j] if j < len(r) else ""
        if g != "" and g not in genes:
            genes.append(g)
    with open(out, "w") as f:
        f.write("".join(g + "\n" for g in genes))
    print(f"{len(genes)} gene symbols -> {out}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
