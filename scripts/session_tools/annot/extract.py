import sys, pymupdf
doc = pymupdf.open(sys.argv[1])
for pno, page in enumerate(doc, 1):
    for a in page.annots():
        t = a.type[1]; info = a.info; txt = ""
        if t in ("Highlight", "Underline", "StrikeOut", "Squiggly"):
            v = a.vertices; quads = [pymupdf.Quad(v[i:i + 4]).rect for i in range(0, len(v), 4)] if v else [a.rect]
            txt = " ".join(page.get_textbox(r + (-1, -1, 1, 1)).replace("\n", " ") for r in quads)
        else:
            txt = page.get_textbox(a.rect).replace("\n", " ")[:200]
        print(f"--- p{pno} {t} rect={tuple(round(x) for x in a.rect)}")
        print(f"  TEXT: {txt.strip()}")
        if info.get("content"): print(f"  COMMENT: {info['content']}")
print("pages", len(doc))
