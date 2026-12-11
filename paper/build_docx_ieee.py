"""Build FINORA_IEEE_Paper.docx by editing the official IEEE A4 conference Word template with python-docx.

Input : docx_build/trans.docx  (the official template, converted from ISO-strict to transitional OOXML by strict2trans.py)
        main.tex               (single source of truth for text and numbers)
Output: FINORA_IEEE_Paper.docx
No pandoc is used.
"""
import copy
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

P = Path(__file__).resolve().parent
TEMPLATE = P.parent / "docx_build" / "trans.docx"
OUT = P / "FINORA_IEEE_Paper.docx"
tex = (P / "main.tex").read_text()

# ---------------------------------------------------------------- LaTeX inline parsing
bib_keys = re.findall(r"\\bibitem\{([^}]+)\}", tex)
CITE = {k: i + 1 for i, k in enumerate(bib_keys)}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
labels = {}
_t = _f = 0
for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}.*?\\label\{([^}]+)\}", tex, re.S):
    if m.group(1).startswith("table"):
        labels[m.group(2)] = ROMAN[_t]; _t += 1
    else:
        _f += 1; labels[m.group(2)] = str(_f)

MATH = {r"\pm": "±", r"\times": "×", r"\ge": "≥", r"\le": "≤", r"\tau": "τ", r"\max": "max", r"\,": " "}


def math_runs(src):
    out, i = [], 0
    while i < len(src):
        c = src[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", src[i:])
            cmd = "\\" + m.group(1)
            out.append((MATH.get(cmd, ""), set())); i += len(cmd)
        elif c in "_^":
            if src[i + 1] == "{":
                j = src.index("}", i); arg = src[i + 2:j]; i = j + 1
            else:
                arg = src[i + 1]; i += 2
            out.append((arg, {"sub" if c == "_" else "sup", "mi"}))
        elif c.isalpha():
            out.append((c, {"mi"})); i += 1
        elif c == "=":
            out.append((" = ", set())); i += 1
        else:
            out.append((c, set())); i += 1
    return out


def read_arg(s, i):
    """s[i] == '{' -> (content, index after closing brace)."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{": depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced: " + s[i:i + 40])


def cite_text(keys):
    nums = sorted(CITE[k.strip()] for k in keys.split(","))
    groups, cur = [], [nums[0]]
    for n in nums[1:]:
        if n == cur[-1] + 1: cur.append(n)
        else: groups.append(cur); cur = [n]
    groups.append(cur)
    parts = []
    for g in groups:
        if len(g) >= 3: parts.append(f"[{g[0]}]–[{g[-1]}]")
        else: parts += [f"[{n}]" for n in g]
    return ", ".join(parts)


def inline(s, fmt=frozenset()):
    """LaTeX fragment -> list of (text, fmtset)."""
    runs, buf, i = [], "", 0
    def flush():
        nonlocal buf
        if buf: runs.append((buf, set(fmt))); buf = ""
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if m:
                name = m.group(1); i += len(m.group(0))
                if name in ("textbf", "emph", "textit", "texttt", "textsuperscript"):
                    while s[i] == " ": i += 1
                    arg, i = read_arg(s, i)
                    add = {"textbf": "b", "emph": "i", "textit": "i", "texttt": "tt", "textsuperscript": "sup"}[name]
                    flush(); runs += inline(arg, fmt | {add})
                elif name == "cite":
                    arg, i = read_arg(s, i); buf += cite_text(arg)
                elif name == "ref":
                    arg, i = read_arg(s, i); buf += labels[arg]
                elif name == "quad":
                    buf += "\u2003"
                else:
                    raise ValueError("macro " + name)
                continue
            nxt = s[i + 1]
            i += 2
            if nxt in "%&_$#": buf += nxt
            elif nxt == "-": pass
            elif nxt == ",": buf += "\u2009"
            elif nxt == "\\": buf += " "
            else: raise ValueError("esc " + nxt)
        elif c == "$":
            j = s.index("$", i + 1)
            flush()
            for t, f in math_runs(s[i + 1:j]):
                if t: runs.append((t, set(fmt) | f))
            i = j + 1
        elif s.startswith("``", i): buf += "\u201c"; i += 2
        elif s.startswith("''", i): buf += "\u201d"; i += 2
        elif s.startswith("---", i): buf += "—"; i += 3
        elif s.startswith("--", i): buf += "–"; i += 2
        elif c == "~": buf += "\u00a0"; i += 1
        elif c == "\n": buf += " "; i += 1
        elif c in "{}": i += 1
        else: buf += c; i += 1
    flush()
    return runs


def add_runs(par, runs, base_size=None):
    for text, f in runs:
        r = par.add_run(text)
        if "b" in f: r.bold = True
        if "i" in f or "mi" in f: r.italic = True
        if "sup" in f: r.font.superscript = True
        if "sub" in f: r.font.subscript = True
        if "tt" in f:
            r.font.name = "Courier New"; r.font.size = Pt(8.5)
            r._r.rPr.rFonts.set(qn("w:cs"), "Courier New")
        elif base_size:
            r.font.size = Pt(base_size)


# ---------------------------------------------------------------- open the template
doc = Document(TEMPLATE)
body = doc.element.body
kids = list(body)
tbl_proto = copy.deepcopy(kids[65].find(qn("w:tblPr")))
body_sect = None
for k in kids[10:]:
    pPr = k.find(qn("w:pPr"))
    if pPr is not None and pPr.find(qn("w:sectPr")) is not None and body_sect is None and k is kids[90]:
        body_sect = copy.deepcopy(pPr.find(qn("w:sectPr")))
assert body_sect is not None
author_sect_p = kids[8]            # paragraph carrying the author-section sectPr (3 columns in the template)
title_p = kids[0]

# 1) remove template body content (abstract ... guidance text), the sub-title note, spare author paragraphs
for k in kids[10:]:
    body.remove(k)
for k in (kids[1], kids[2], kids[4], kids[5], kids[6], kids[7], kids[9]):
    body.remove(k)
# final (body-level) section = the template's two-column continuous section

body.append(body_sect)
cols = body_sect.find(qn("w:cols"))
print("final section cols:", dict(cols.attrib))

# 2) title
from docx.text.paragraph import Paragraph
title = re.search(r"\\title\{(.*?)\}\s*\n", tex).group(1)
tp = Paragraph(title_p, doc._body)
for r in list(tp.runs):
    r._r.getparent().remove(r._r)
rr = tp.add_run(title)
rr._r.get_or_add_rPr().append(parse_xml('<w:kern %s w:val="48"/>' % nsdecls("w")))
# slightly more space between the title and the author row (+4 pt)
_tpr = title_p.find(qn("w:pPr"))
for _old in _tpr.findall(qn("w:spacing")): _tpr.remove(_old)
_tpr.append(parse_xml('<w:spacing %s w:before="100" w:beforeAutospacing="1" w:after="180" w:afterAutospacing="0"/>' % nsdecls("w")))

# 3) authors: IEEE Word template's side-by-side author columns, 4 equal columns in one row.
#    Each block: name, then 3 affiliation lines (the template's italic affiliation lines).
a_sect = author_sect_p.find(qn("w:pPr")).find(qn("w:sectPr"))
a_cols = a_sect.find(qn("w:cols"))
a_cols.set(qn("w:num"), "4"); a_cols.set(qn("w:space"), "240"); a_cols.set(qn("w:equalWidth"), "1")
for c in list(a_cols):
    a_cols.remove(c)
_ablocks = re.findall(r"\\begin\{tabular\}\[t\]\{@\{\}c@\{\}\}\n(.*?)\n\\end\{tabular\}", tex[:tex.index(r"\maketitle")], re.S)
authors = []
for blk in _ablocks:
    items = [x.strip() for x in blk.split("\\\\") if x.strip()]
    name = items[0]
    lines = []
    for it in items[1:]:
        it = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}", "", it).strip()
        it = re.sub(r"^\{\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont\s*", "", it)
        it = it[:-1] if it.endswith("}") and it.count("{") < it.count("}") else it
        ital = it.startswith(r"\textit{")
        txt = it[len(r"\textit{"):-1] if ital else it
        lines.append((txt.replace("\\&", "&"), ital))
    authors.append((name, lines))
assert len(authors) == 4, authors
anchor = author_sect_p
p = parse_xml('<w:p %s><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="100" w:beforeAutospacing="1"/></w:pPr></w:p>' % nsdecls("w"))
anchor.addprevious(p)
# slightly more space between the title and the author row: a 4 pt spacer paragraph above the author row
p.getprevious().addprevious(parse_xml('<w:p %s><w:pPr><w:spacing w:before="0" w:after="0" w:line="40" w:lineRule="exact"/><w:rPr><w:sz w:val="2"/></w:rPr></w:pPr></w:p>' % nsdecls("w")))
par = Paragraph(p, doc._body)
# slightly more line spacing inside each author block (name to affiliation lines), ~+1.5 pt per line
_apr = par._p.get_or_add_pPr()
for _old in _apr.findall(qn("w:spacing")): _apr.remove(_old)
_apr.append(parse_xml('<w:spacing %s w:before="100" w:beforeAutospacing="1" w:line="288" w:lineRule="auto"/>' % nsdecls("w")))
for idx, (n, lines) in enumerate(authors):
    add_runs(par, inline(n), 9)
    for txt, ital in lines:
        par.add_run().add_break()
        for t, f in inline(txt):
            r = par.add_run(t); r.font.size = Pt(9)
            if ital: r.italic = True
    if idx < 3:
        par.add_run().add_break(WD_BREAK.COLUMN)
# make sure the author section paragraph itself stays tiny
Paragraph(author_sect_p, doc._body)
# slightly more space between the author row and the abstract (+4 pt, plus a 7 pt spacer)
_sp = author_sect_p.find(qn("w:pPr"))
for _old in _sp.findall(qn("w:spacing")): _sp.remove(_old)
_sp.append(parse_xml('<w:spacing %s w:before="0" w:after="60" w:line="140" w:lineRule="exact"/>' % nsdecls("w")))
author_sect_p.addnext(parse_xml('<w:p %s><w:pPr><w:spacing w:before="0" w:after="0" w:line="140" w:lineRule="exact"/><w:rPr><w:sz w:val="2"/></w:rPr></w:pPr></w:p>' % nsdecls("w")))

# ---------------------------------------------------------------- content builders
def para(style, runs=None, text=None):
    p = doc.add_paragraph(style=style)
    if runs is not None: add_runs(p, runs)
    elif text is not None: p.add_run(text)
    return p


def section_break(ncols):
    """Empty paragraph that closes a continuous section with ncols columns (template page setup)."""
    sp = copy.deepcopy(body_sect)
    c = sp.find(qn("w:cols"))
    for a in list(c.attrib): del c.attrib[a]
    if ncols > 1:
        c.set(qn("w:num"), str(ncols)); c.set(qn("w:space"), "360")
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml('<w:spacing %s w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>' % nsdecls("w")))
    rpr = parse_xml('<w:rPr %s><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>' % nsdecls("w"))
    pPr.append(rpr)
    pPr.append(sp)
    return p


def cell_set(cell, text, style, jc=None, indent=False, bold=False, size=None):
    par = cell.paragraphs[0]
    par.style = doc.styles[style]
    if jc is not None: par.alignment = jc
    if indent: par.paragraph_format.left_indent = Pt(7)
    runs = inline(text)
    add_runs(par, runs, size)
    if bold:
        for r in par.runs: r.bold = True


from docx.enum.text import WD_ALIGN_PARAGRAPH as AL


def make_table(header_rows, rows, widths, left_cols=1, text_cols=(), size=None, margin=None, grid=True):
    """header_rows: list of rows; each row is list of (text, span). rows: list of list of str."""
    ncols = len(widths)
    t = doc.add_table(rows=len(header_rows) + len(rows), cols=ncols)
    tbl = t._tbl
    tbl.remove(tbl.tblPr)
    tbl.insert(0, copy.deepcopy(tbl_proto))
    if grid:
        # Table I: full grid, 0.5 pt single lines on every cell side
        b = tbl.tblPr.find(qn("w:tblBorders"))
        for e in b:
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000")
    else:
        # booktabs look: top and bottom rules, rule under the header, no vertical lines
        b = tbl.tblPr.find(qn("w:tblBorders"))
        for e in list(b):
            b.remove(e)
        for side, val, sz in (("top", "single", "8"), ("left", "nil", "0"), ("bottom", "single", "8"),
                              ("right", "nil", "0"), ("insideH", "nil", "0"), ("insideV", "nil", "0")):
            b.append(parse_xml('<w:%s %s w:val="%s" w:sz="%s" w:space="0" w:color="000000"/>' % (side, nsdecls("w"), val, sz)))
        _booktabs_tbl = t
    if margin:
        tbl.tblPr.append(parse_xml('<w:tblCellMar %s><w:left w:w="%d" w:type="dxa"/><w:right w:w="%d" w:type="dxa"/></w:tblCellMar>' % (nsdecls("w"), margin, margin)))
    grid = tbl.find(qn("w:tblGrid"))
    for g, w in zip(grid.findall(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(w))
    for r_i, hr in enumerate(header_rows):
        col = 0
        for text, span in hr:
            c = t.cell(r_i, col)
            if span > 1:
                c = c.merge(t.cell(r_i, col + span - 1))
            cell_set(c, text, "table col head", AL.CENTER if text else None, size=size)
            col += span
        trPr = parse_xml('<w:trPr %s><w:cantSplit/><w:tblHeader/><w:jc w:val="center"/></w:trPr>' % nsdecls("w"))
        t.rows[r_i]._tr.insert(0, trPr)
    off = len(header_rows)
    for r_i, row in enumerate(rows):
        for c_i, text in enumerate(row):
            ind = text.startswith(r"\quad")
            if ind: text = text.replace(r"\quad", "", 1).strip()
            if c_i < left_cols or c_i in text_cols:
                cell_set(t.cell(off + r_i, c_i), text, "table copy", AL.LEFT, indent=ind, size=size)
            else:
                cell_set(t.cell(off + r_i, c_i), text, "table copy", AL.CENTER, size=size)
        t.rows[off + r_i]._tr.insert(0, parse_xml('<w:trPr %s><w:cantSplit/><w:jc w:val="center"/></w:trPr>' % nsdecls("w")))
    for row in t.rows:
        for c, w in zip(row.cells, widths):
            pass
    for r in t.rows:
        for ci, tc in enumerate(r._tr.findall(qn("w:tc"))):
            pass
    if not grid:
        last_h = len(header_rows) - 1
        col = 0
        for tc in t.rows[last_h]._tr.findall(qn("w:tc")):
            tcPr = tc.get_or_add_tcPr()
            old = tcPr.find(qn("w:tcBorders"))
            if old is not None: tcPr.remove(old)
            tcPr.append(parse_xml('<w:tcBorders %s><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>' % nsdecls("w")))
    # cell widths
    for r in t.rows:
        col = 0
        for tc in r._tr.findall(qn("w:tc")):
            tcPr = tc.get_or_add_tcPr()
            gs = tcPr.find(qn("w:gridSpan"))
            span = int(gs.get(qn("w:val"))) if gs is not None else 1
            w = sum(widths[col:col + span]); col += span
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = parse_xml('<w:tcW %s w:w="0" w:type="dxa"/>' % nsdecls("w")); tcPr.insert(0, tcW)
            tcW.set(qn("w:w"), str(w)); tcW.set(qn("w:type"), "dxa")
            if tcPr.find(qn("w:vAlign")) is None:
                tcPr.append(parse_xml('<w:vAlign %s w:val="center"/>' % nsdecls("w")))
    return t


def parse_tabular(block):
    inner = re.search(r"\\begin\{tabular\}\{[^\n]*\}\n(.*?)\\end\{tabular\}", block, re.S).group(1)
    rows, seen_mid = [], 0
    hdr, data = [], []
    cur = hdr
    for line in inner.split("\n"):
        line = line.strip()
        if not line: continue
        if line.startswith(r"\toprule") or line.startswith(r"\hline"): continue
        if line.startswith(r"\midrule"):
            seen_mid += 1; cur = data if seen_mid == 1 else cur; continue
        if line.startswith(r"\bottomrule"): continue
        line = line.rstrip("\\").strip()
        if line.endswith("\\"): line = line[:-1]
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line)]
        cur.append(cells)
    if not data and hdr:  # grid table (Table I) has no \midrule: first row is the header
        hdr, data = hdr[:1], hdr[1:]
    return hdr, data


def caption_of(block):
    m = re.search(r"\\caption\{", block)
    arg, _ = read_arg(block, m.end() - 1)
    return arg


def add_caption_table(block):
    p = para("table head", runs=inline(caption_of(block)))
    p.paragraph_format.keep_with_next = True


def add_figure(block, width_in):
    fn = re.search(r"\\includegraphics\[[^\]]*\]\{figures/([^}]+)\.pdf\}", block).group(1)
    p = doc.add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(P / "figures" / (fn + ".png")), width=Inches(width_in))
    para("figure caption", runs=inline(caption_of(block)))


# ---------------------------------------------------------------- abstract + keywords
abs_txt = re.search(r"\\begin\{abstract\}\n(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
kw_txt = re.search(r"\\begin\{IEEEkeywords\}\n(.*?)\\end\{IEEEkeywords\}", tex, re.S).group(1).strip()
p = doc.add_paragraph(style="Abstract")
r = p.add_run("Abstract"); r.bold = True; r.italic = True
r = p.add_run("—"); r.bold = True
add_runs(p, [(t, f | {"b"}) for t, f in inline(abs_txt)])
p = doc.add_paragraph(style="Keywords")
r = p.add_run("Index Terms"); r.bold = True; r.italic = True
r = p.add_run("—"); r.bold = True
add_runs(p, [(t, f | {"b", "i"}) for t, f in inline(kw_txt)])

# ---------------------------------------------------------------- main body
main_txt = tex[tex.index(r"\section{Introduction}"):tex.index(r"\begin{thebibliography}")]
main_txt = "\n".join(l for l in main_txt.split("\n") if not l.lstrip().startswith("%"))
pos = 0
tokens = list(re.finditer(
    r"\\section\{([^}]*)\}|\\subsection\{([^}]*)\}|\\begin\{(itemize)\}.*?\\end\{itemize\}|"
    r"\\begin\{(table\*?)\}.*?\\end\{table\*?\}|\\begin\{(figure\*?)\}.*?\\end\{figure\*?\}", main_txt, re.S))


def text_paras(chunk):
    for blk in re.split(r"\n\s*\n", chunk):
        blk = blk.strip()
        if blk:
            para("Body Text", runs=inline(blk))


WIDTHS_REL = [1.0, 1.0, 1.0, 1.05, 0.9]
COL = 4880          # one text column of the template page, in twips
FULL = 10120
def emit_table(tk, blk):
    wide = tk.group(4).endswith("*")
    hdr, data = parse_tabular(blk)
    # header rows with \multicolumn
    hrows = []
    for row in hdr:
        hr = []
        for c in row:
            m = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c)
            hr.append((m.group(2), int(m.group(1))) if m else (c, 1))
        hrows.append(hr)
    n = len(data[0])
    label = re.search(r"\\label\{([^}]+)\}", blk).group(1)
    if wide:
        section_break(2)
        widths = [1700] + [int((FULL - 1700) / (n - 1))] * (n - 1)
        widths[-1] += FULL - sum(widths)
    elif label == "tab:rw":
        widths = [int(COL * w / sum(WIDTHS_REL)) for w in WIDTHS_REL]
        widths[-1] += COL - sum(widths)
    else:
        widths = {"tab:rq3": [560] + [720] * 6, "tab:abl": [740] + [828] * 5, "tab:paysim": [1300, 830, 640, 640, 640, 830]}[label]
        assert sum(widths) == COL, (label, sum(widths))
    add_caption_table(blk)
    make_table(hrows, data, widths, left_cols=1, text_cols=(1, 2, 3, 4) if label == "tab:rw" else (),
               size=None if wide else 7, margin=None if wide else 30, grid=(label == "tab:rw"))
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(4)
    if wide:
        section_break(1)


DEFER_MAIN_TABLE = "Experimental Setup"   # docx only: the wide Table II is emitted just before this heading so that it fits on its page
_main_tk = next(t for t in tokens if t.group(4) and "tab:main" in t.group(0))
for tk in tokens:
    text_paras(main_txt[pos:tk.start()])
    pos = tk.end()
    blk = tk.group(0)
    if tk.group(1):
        if tk.group(1) == DEFER_MAIN_TABLE:
            emit_table(_main_tk, _main_tk.group(0))
        para("Heading 1", runs=inline(tk.group(1)))
    elif tk.group(2):
        para("Heading 2", runs=inline(tk.group(2)))
    elif tk.group(3):
        for it in re.split(r"\\item\s*", blk)[1:]:
            it = re.sub(r"\\end\{itemize\}.*", "", it, flags=re.S).strip()
            para("bullet list", runs=inline(it))
    elif tk.group(4):
        if 'tab:main' in blk and DEFER_MAIN_TABLE:
            continue
        emit_table(tk, blk)
    elif tk.group(5):
        wide = tk.group(5).endswith("*")
        if wide:
            section_break(2)
            add_figure(blk, 6.3)
            section_break(1)
        else:
            w = 2.7 if "fig_architecture" in blk else 3.3
            add_figure(blk, w)
text_paras(main_txt[pos:])


# ---------------------------------------------------------------- references (template "references" style numbers them [1]...)
para("Heading 5", text="References")
bib = re.search(r"\\begin\{thebibliography\}\{00\}\n(.*?)\\end\{thebibliography\}", tex, re.S).group(1)
for key, txt in re.findall(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\Z)", bib, re.S):
    txt = txt.strip()
    txt = txt.replace("\\url{", "{")
    para("references", runs=inline(txt))

# ---------------------------------------------------------------- footer placeholder (copyright line) and properties
for fp in doc.sections[0].first_page_footer.paragraphs:
    for r in list(fp.runs):
        r._r.getparent().remove(r._r)
cp = doc.core_properties
cp.title = title
cp.author = "Ramitha Chowdary S, Rithika R, Arun Pradeep, M. Joel John"
cp.subject = ""
cp.keywords = ""
cp.comments = ""
cp.last_modified_by = ""

# drop unused external hyperlink relationships left over from the template
used = set(re.findall(r'r:id="(rId\d+)"', doc.element.xml))
part = doc.part
for rid, rel in list(part.rels.items()):
    if rel.is_external and rid not in used:
        del part.rels[rid]
doc.save(OUT)
print("saved", OUT)

# patch stale template title in docProps/app.xml
import shutil, zipfile
tmp = OUT.with_suffix(".tmp")
with zipfile.ZipFile(OUT) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == "docProps/app.xml":
            x = data.decode("utf8")
            x = x.replace("Paper Title (use style: paper title)", title.replace("&", "&amp;"))
            x = re.sub(r"<Pages>\d+</Pages>", "<Pages>6</Pages>", x)
            data = x.encode("utf8")
        zo.writestr(it, data)
shutil.move(tmp, OUT)
