# extractor.py
import re, csv, sys
from docx import Document  # pip install python-docx

def read_text(path):
    if path.lower().endswith(".docx"):
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    else:
        return open(path, "r", encoding="utf-8").read()

LINE_RE = re.compile(r'^\s*(\d+)\s*([^\n\r]+)', re.IGNORECASE)  # captura "1 heladera" y "1heladera"
NO_ITEM_HINTS = {"dto", "descuento"}

def extract(path, out_csv="raw.csv"):
    text = read_text(path)
    rows = []
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        m = LINE_RE.match(line)
        if m:
            qty = int(m.group(1))
            desc = m.group(2).strip()
            rows.append({"line_id": i, "cantidad": qty, "descripcion_original": desc})
        else:
            low = line.lower()
            if any(h in low for h in NO_ITEM_HINTS):
                # opcional: guardar en otro archivo si querés
                pass

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["line_id","cantidad","descripcion_original"])
        w.writeheader()
        w.writerows(rows)

    suma_bruta = sum(r["cantidad"] for r in rows)
    print(f"[OK] Extraídas {len(rows)} líneas de ítems. Suma bruta = {suma_bruta}. Guardado en {out_csv}")

if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else "raw.csv")
