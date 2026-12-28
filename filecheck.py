"""Structural checks on deliverables. Runs inside the task container, so it uses only the standard library.

usage: python3 filecheck.py START_EPOCH PATH...   prints {"path": {"hard": [...], "soft": [...]}} as JSON
"""
import ast, csv, io, json, os, re, sys, zipfile
import xml.etree.ElementTree as ET

PLACEHOLDER = re.compile(r"\b(TODO|FIXME|TBD|XXX+|lorem ipsum)\b|\[(?:insert|enter|your|name|date)\b[^\]]{0,60}\]|<<[^<>]{1,60}>>|\{\{[^{}]{1,60}\}\}", re.I)
SS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def placeholders(text):
    found = sorted({m.group(0) for m in PLACEHOLDER.finditer(text)})
    return [f"possible unfilled placeholders: {found[:8]}"] if found else []


def xml_text(raw):
    return " ".join(t for t in ET.fromstring(raw).itertext() if t.strip())


def check_xlsx(z):
    soft, cells = [], 0
    for name in z.namelist():
        if not re.match(r"xl/worksheets/[^/]+\.xml$", name):
            continue
        uncached, errors = [], []
        for c in ET.fromstring(z.read(name)).iter(SS + "c"):
            v = c.find(SS + "v")
            if c.find(SS + "f") is not None and (v is None or v.text is None):
                uncached.append(c.get("r"))
            if c.get("t") == "e":
                errors.append(f"{c.get('r')}={v.text if v is not None else '?'}")
            cells += v is not None or c.find(SS + "is") is not None
        if uncached:
            soft.append(f"{name}: {len(uncached)} formulas have no stored value (e.g. {uncached[:4]}); a reader that does not recalculate sees blanks. Recalculate (e.g. LibreOffice headless) or store values")
        if errors:
            soft.append(f"{name}: error cells {errors[:6]}")
    if "xl/sharedStrings.xml" in z.namelist():
        soft += placeholders(xml_text(z.read("xl/sharedStrings.xml")))
    return ([] if cells else ["the workbook has no cell values"]), soft


def check(name, data, depth=0):
    ext, hard, soft = os.path.splitext(name)[1].lower(), [], []
    if not data.strip():
        return ["empty file"], []
    try:
        if ext in (".docx", ".xlsx", ".xlsm", ".pptx", ".zip"):
            z = zipfile.ZipFile(io.BytesIO(data))
            bad = z.testzip()
            if bad:
                hard.append(f"corrupt member {bad}")
            if ext == ".docx":
                text = xml_text(z.read("word/document.xml"))
                hard += [] if text.strip() else ["the document has no text"]
                soft += placeholders(text)
            elif ext in (".xlsx", ".xlsm"):
                h, s = check_xlsx(z)
                hard += h
                soft += s
            elif ext == ".zip":
                members = [m for m in z.namelist() if not m.endswith("/")]
                hard += [] if members else ["the archive is empty"]
                for m in members[:200] if depth == 0 else []:
                    h, s = check(m, z.read(m), depth + 1)
                    hard += [f"{m}: {x}" for x in h]
                    soft += [f"{m}: {x}" for x in s]
        elif ext == ".pdf":
            hard += [] if data[:1024].find(b"%PDF") >= 0 else ["not a PDF"]
            hard += [] if b"%%EOF" in data[-2048:] else ["truncated PDF (no %%EOF)"]
        elif ext == ".ifc":
            ok = data.lstrip()[:20].startswith(b"ISO-10303-21") and b"END-ISO-10303-21" in data[-200:]
            hard += [] if ok else ["not a complete STEP/IFC file"]
        elif ext == ".dxf":
            hard += [] if data.startswith(b"AutoCAD Binary DXF") or data.rstrip().endswith(b"EOF") else ["DXF does not end with EOF"]
        elif ext == ".json":
            json.loads(data)
        elif ext == ".py":
            ast.parse(data)
        elif ext == ".csv":
            rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
            hard += [] if len(rows) > 1 else ["the CSV has no data rows"]
            soft += placeholders(data.decode("utf-8-sig"))
        elif ext in (".md", ".txt", ".html"):
            soft += placeholders(data.decode("utf-8", "replace"))
    except Exception as exc:
        hard.append(f"does not open as {ext}: {type(exc).__name__}: {str(exc)[:160]}")
    return hard, soft


def main():
    start, out = float(sys.argv[1]), {}
    for path in sys.argv[2:]:
        files = [os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs] if os.path.isdir(path) else [path]
        if not files or not os.path.exists(files[0]):
            out[path] = {"hard": ["missing" if not os.path.isdir(path) else "the folder is empty"], "soft": []}
            continue
        hard, soft = [], []
        if max(os.path.getmtime(f) for f in files) < start:
            hard.append("unchanged since the task began")
        for f in files[:300]:
            with open(f, "rb") as fh:
                h, s = check(f, fh.read())
            tag = "" if f == path else os.path.relpath(f, path) + ": "
            hard += [tag + x for x in h]
            soft += [tag + x for x in s]
        out[path] = {"hard": hard, "soft": soft}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
