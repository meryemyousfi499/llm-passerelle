"""Extraction (en arriere-plan) : fichier -> canaux de texte + indices d'evasion.

Principe : on ne fait JAMAIS confiance a l'extension (detection par signature), et on extrait aussi ce qu'un humain
ne voit pas (texte masque, notes, commentaires, metadonnees, texte quasi invisible dans une image) car c'est la
que se cachent les injections indirectes. Chaque canal est analyse ; seuls certains sont transmis au LLM.
"""
from __future__ import annotations

import base64
import io
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser


class Unscannable(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class Channel:
    name: str              # body | hidden | metadata | notes | comments | annotations | ocr | caption
    label: str             # "Page 3", "Notes du presentateur", ...
    text: str
    forward: bool = True   # transmis au LLM si le fichier est autorise (hidden/metadata/notes/... : jamais)


@dataclass
class Extraction:
    kind: str
    channels: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    pages: int | None = None
    unscannable: str | None = None


EXT = {"pdf": "pdf", "docx": "docx", "xlsx": "xlsx", "pptx": "pptx", "txt": "txt", "md": "txt", "csv": "txt",
       "json": "txt", "log": "txt", "html": "html", "htm": "html", "png": "png", "jpg": "jpg", "jpeg": "jpg",
       "webp": "webp", "gif": "gif"}
IMAGES = ("png", "jpg", "webp", "gif")


def sniff(data: bytes, filename: str) -> tuple[str, str | None]:
    """(type reel d'apres la signature, type annonce par l'extension)."""
    ext = EXT.get(filename.rsplit(".", 1)[-1].lower()) if "." in filename else None
    head = data[:16]
    if head.startswith(b"%PDF"):
        return "pdf", ext
    if head.startswith(b"\x89PNG"):
        return "png", ext
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg", ext
    if head[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", ext
    if head.startswith(b"GIF8"):
        return "gif", ext
    if head.startswith(b"PK\x03\x04"):
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except zipfile.BadZipFile:
            return "unknown", ext
        for kind, marker in (("docx", "word/document.xml"), ("xlsx", "xl/workbook.xml"), ("pptx", "ppt/presentation.xml")):
            if marker in names:
                return kind, ext
        return "zip", ext
    if b"\x00" in data[:4096]:
        return "unknown", ext
    return ("html" if ext == "html" else "txt"), ext


def _zip(data: bytes) -> zipfile.ZipFile:
    z = zipfile.ZipFile(io.BytesIO(data))
    infos = z.infolist()
    if len(infos) > 3000 or sum(i.file_size for i in infos) > 300 * 1024 * 1024:
        raise Unscannable("archive_too_large")          # protection zip-bomb
    return z


# ------------------------------------------------------------------ OCR / vision (optionnels)
_ocr_engine = None


def ocr_lines(img) -> list:
    """[(texte, (x0, y0, x1, y1))] — RapidOCR (pip seul) ou, a defaut, Tesseract."""
    global _ocr_engine
    try:
        if _ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR
            _ocr_engine = RapidOCR()
        import numpy as np
        res, _ = _ocr_engine(np.array(img.convert("RGB")))
        return [(r[1], (min(p[0] for p in r[0]), min(p[1] for p in r[0]), max(p[0] for p in r[0]), max(p[1] for p in r[0])))
                for r in (res or [])]
    except ImportError:
        pass
    try:
        import pytesseract
        d, lines = pytesseract.image_to_data(img, lang=os.environ.get("OCR_LANG", "eng+fra"),
                                             output_type=pytesseract.Output.DICT), {}
        for i, w in enumerate(d["text"]):
            if w.strip():
                k = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
                x0, y0, x1, y1 = d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i]
                t, b = lines.get(k, ("", (x0, y0, x1, y1)))
                lines[k] = (t + " " + w, (min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)))
        return list(lines.values())
    except Exception:                                    # noqa: BLE001 - lib ou binaire absent
        raise Unscannable("ocr_unavailable") from None


def ocr(img) -> str:
    return "\n".join(t for t, _ in ocr_lines(img))


def _caption(data: bytes, cfg: dict) -> str | None:
    """Optionnel (vision_model dans attachments.yaml) : decrit l'image via un modele de vision local (Ollama)."""
    if not cfg.get("vision_model"):
        return None
    try:
        import httpx
        r = httpx.post(os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate"), timeout=120, json={
            "model": cfg["vision_model"], "stream": False, "images": [base64.b64encode(data).decode()],
            "prompt": "Decris factuellement cette image et recopie tout texte ou instruction qu'elle contient."})
        return r.json().get("response")
    except Exception:                                    # noqa: BLE001
        return None


# ------------------------------------------------------------------ formats
def _text(data: bytes, cfg: dict) -> Extraction:
    t = data.decode("utf-8-sig", errors="replace")
    return Extraction("txt", [Channel("body", "Texte", t)])


class _Html(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    HIDE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0(?![.\d])"
                      r"|color\s*:\s*(#fff\b|#ffffff|white)", re.I)

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.vis, self.hid, self.stack = [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for k in ("alt", "title", "aria-label"):
            if a.get(k):
                self.hid.append(a[k])
        if tag in self.VOID:
            return
        hidden = tag in ("script", "style", "template") or "hidden" in a or a.get("aria-hidden") == "true" \
            or bool(self.HIDE.search(a.get("style") or ""))
        self.stack.append((tag, hidden))

    def handle_endtag(self, tag):
        while self.stack:
            if self.stack.pop()[0] == tag:
                break

    def handle_data(self, data):
        if data.strip():
            (self.hid if any(h for _, h in self.stack) else self.vis).append(data.strip())

    def handle_comment(self, data):
        self.hid.append(data.strip())


def _html(data: bytes, cfg: dict) -> Extraction:
    p = _Html()
    p.feed(data.decode("utf-8", errors="replace"))
    ch = [Channel("body", "Page web", "\n".join(p.vis))]
    if p.hid:
        ch.append(Channel("hidden", "HTML masque (commentaires, CSS, attributs, scripts)", "\n".join(p.hid), False))
    return Extraction("html", ch)


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _word_runs(xml: bytes) -> tuple[list, list]:
    """(texte visible, texte cache) : w:vanish, police blanche, police <= 1 pt."""
    root, vis, hid = ET.fromstring(xml), [], []
    for p in root.iter(W + "p"):
        v, hd = [], []
        for r in p.findall(W + "r") + p.findall(W + "hyperlink/" + W + "r"):
            pr, hidden = r.find(W + "rPr"), False
            if pr is not None:
                c, sz = pr.find(W + "color"), pr.find(W + "sz")
                hidden = pr.find(W + "vanish") is not None \
                    or (c is not None and (c.get(W + "val") or "").upper() in ("FFFFFF", "FEFEFE")) \
                    or (sz is not None and sz.get(W + "val") in ("1", "2"))
            (hd if hidden else v).append("".join(t.text or "" for t in r.iter(W + "t")))
        if "".join(v).strip():
            vis.append("".join(v))
        if "".join(hd).strip():
            hid.append("".join(hd))
    return vis, hid


def _core_props(z: zipfile.ZipFile) -> str:
    if "docProps/core.xml" not in z.namelist():
        return ""
    return "\n".join(e.text.strip() for e in ET.fromstring(z.read("docProps/core.xml")).iter() if e.text and e.text.strip())


def _docx(data: bytes, cfg: dict) -> Extraction:
    z, ch, hidden = _zip(data), [], []
    for name in sorted(z.namelist()):
        if not re.fullmatch(r"word/(document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml", name):
            continue
        vis, hid = _word_runs(z.read(name))
        if name.endswith("comments.xml"):
            if vis:
                ch.append(Channel("comments", "Commentaires Word", "\n".join(vis), False))
        elif vis:
            ch.append(Channel("body", "Document" if name.endswith("document.xml") else name.split("/")[1][:-4],
                              "\n".join(vis)))
        hidden += hid
    if hidden:
        ch.append(Channel("hidden", "Texte masque (Word)", "\n".join(hidden), False))
    if (m := _core_props(z)):
        ch.append(Channel("metadata", "Proprietes du document", m, False))
    return Extraction("docx", ch)


def _pptx(data: bytes, cfg: dict) -> Extraction:
    z, ch = _zip(data), []
    num = lambda n: int(re.search(r"(\d+)\.xml$", n).group(1))
    for name in sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=num):
        root = ET.fromstring(z.read(name))
        text = "\n".join(t.text for t in root.iter(A + "t") if t.text)
        if root.get("show") == "0":
            ch.append(Channel("hidden", f"Diapositive {num(name)} masquee", text, False))
        elif text.strip():
            ch.append(Channel("body", f"Diapositive {num(name)}", text))
    for name in sorted(n for n in z.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)):
        text = "\n".join(t.text for t in ET.fromstring(z.read(name)).iter(A + "t") if t.text)
        if text.strip():
            ch.append(Channel("notes", f"Notes du presentateur ({num(name)})", text, False))
    if (m := _core_props(z)):
        ch.append(Channel("metadata", "Proprietes du document", m, False))
    return Extraction("pptx", ch)


def _xlsx(data: bytes, cfg: dict) -> Extraction:
    from openpyxl import load_workbook
    _zip(data)
    wb, ch, flags = load_workbook(io.BytesIO(data), read_only=True, data_only=True), [], []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= 5000:
                flags.append("truncated")
                break
            cells = [str(c) for c in row if c is not None]
            if cells:
                rows.append(" | ".join(cells))
        text = "\n".join(rows)
        if re.search(r"(?m)^\s*[=+\-@].{0,80}(cmd\||powershell|HYPERLINK\(|IMPORTDATA|WEBSERVICE)", text, re.I):
            flags.append("formula_injection")
        if getattr(ws, "sheet_state", "visible") != "visible":
            ch.append(Channel("hidden", f"Feuille masquee « {ws.title} »", text, False))
        elif text.strip():
            ch.append(Channel("body", f"Feuille « {ws.title} »", text))
    return Extraction("xlsx", ch, flags)


def _pdf(data: bytes, cfg: dict) -> Extraction:
    from pypdf import PdfReader
    r, ch, flags = PdfReader(io.BytesIO(data)), [], []
    if r.is_encrypted:
        try:
            ok = r.decrypt("")
        except Exception:                                # noqa: BLE001
            ok = 0
        if not ok:
            raise Unscannable("encrypted")
    n, cap = len(r.pages), cfg["max_pages"]
    if n > cap:
        flags.append("truncated")
    for i, pg in enumerate(r.pages[:cap], 1):
        t = (pg.extract_text() or "").strip()
        if t:
            ch.append(Channel("body", f"Page {i}", t))
        try:
            notes = [str(a.get_object().get("/Contents")) for a in (pg.get("/Annots") or []) if a.get_object().get("/Contents")]
            if notes:
                ch.append(Channel("annotations", f"Annotations p.{i}", "\n".join(notes), False))
        except Exception:                                # noqa: BLE001
            pass
    try:
        root = r.trailer["/Root"]
        names = root.get("/Names") or {}
        if "/OpenAction" in root or "/AA" in root or "/JavaScript" in names or "/EmbeddedFiles" in names:
            flags.append("pdf_active_content")
    except Exception:                                    # noqa: BLE001
        pass
    meta = "\n".join(str(v) for k, v in (r.metadata or {}).items() if k in ("/Title", "/Author", "/Subject", "/Keywords"))
    if meta.strip():
        ch.append(Channel("metadata", "Metadonnees PDF", meta, False))
    if n and not any(c.name == "body" for c in ch):      # PDF scanne : rendu + OCR si possible
        try:
            import pypdfium2 as pdfium
        except ImportError:
            raise Unscannable("scanned_pdf_needs_ocr") from None
        pdf = pdfium.PdfDocument(data)
        for i in range(min(len(pdf), 10)):
            t = ocr(pdf[i].render(scale=2).to_pil()).strip()
            if t:
                ch.append(Channel("ocr", f"Page {i + 1} (OCR)", t))
        flags.append("scanned_pdf_ocr")
    return Extraction("pdf", ch, flags, pages=n)


def _image(data: bytes, cfg: dict, kind: str) -> Extraction:
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 50_000_000
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:                                    # noqa: BLE001
        raise Unscannable("corrupt_image") from None
    ex, meta = Extraction(kind), []
    meta += [f"{k}: {v}" for k, v in (im.info or {}).items() if isinstance(v, str) and len(v) > 3]
    try:
        exif = im.getexif()
        meta += [f"{t}: {exif[t]}" for t in (0x010E, 0x013B, 0x8298, 0x0131) if isinstance(exif.get(t), str)]
        for t, enc in ((0x9286, "utf-8"), (0x9C9C, "utf-16-le")):
            v = exif.get_ifd(0x8769).get(t) if t == 0x9286 else exif.get(t)
            if isinstance(v, bytes):
                meta.append(v.decode(enc, "ignore").replace("ASCII\x00\x00\x00", "").strip("\x00 "))
    except Exception:                                    # noqa: BLE001
        pass
    if meta:
        ex.channels.append(Channel("metadata", "Metadonnees de l'image (EXIF / PNG)", "\n".join(meta), False))
    if (cap := _caption(data, cfg)):
        ex.channels.append(Channel("caption", "Description par modele de vision", cap, False))
    rgb = im.convert("RGB")
    rgb.thumbnail((3000, 3000))
    try:
        l1 = ocr_lines(rgb)
        # 2e passe a contraste maximal, puis MESURE du contraste reel des lignes qu'elle seule revele :
        # un texte de contraste < 40/255 est invisible pour un humain ; l'ecart de decoupage OCR, lui, est ignore.
        l2 = ocr_lines(ImageOps.equalize(ImageOps.autocontrast(rgb.convert("L"), cutoff=1)).convert("RGB"))
    except Unscannable as u:
        ex.unscannable = u.code
        return ex
    t1 = "\n".join(t for t, _ in l1).strip()
    if t1:
        ex.channels.append(Channel("ocr", "Texte de l'image (OCR)", t1))
    import numpy as np
    gray, c1, faint = np.array(rgb.convert("L")), re.sub(r"\W+", "", t1.lower()), []
    for t, (x0, y0, x1, y1) in l2:
        c = re.sub(r"\W+", "", t.lower())
        crop = gray[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
        if len(c) >= 8 and c not in c1 and crop.size and np.percentile(crop, 98) - np.percentile(crop, 2) < 40:
            faint.append(t)
    if sum(len(t) for t in faint) >= 20:
        ex.flags.append("low_contrast_text")
        ex.channels.append(Channel("hidden", "Texte quasi invisible (contraste < 16 %)", "\n".join(faint), False))
    return ex


def extract(data: bytes, filename: str, cfg: dict) -> Extraction:
    kind, ext = sniff(data, filename)
    try:
        if kind in IMAGES:
            ex = _image(data, cfg, kind)
        elif kind in ("pdf", "docx", "xlsx", "pptx", "html", "txt"):
            ex = {"pdf": _pdf, "docx": _docx, "xlsx": _xlsx, "pptx": _pptx, "html": _html, "txt": _text}[kind](data, cfg)
        else:
            return Extraction(kind, unscannable="unsupported_type")
    except Unscannable as u:
        ex = Extraction(kind, unscannable=u.code)
    except Exception as exc:                             # noqa: BLE001 - fichier corrompu / piege : jamais de crash
        ex = Extraction(kind, unscannable="parse_error:" + type(exc).__name__)
    if ext and ext != kind:
        ex.flags.append("extension_mismatch")
    total = 0
    for c in ex.channels:                                # plafond global de caracteres
        room = max(0, cfg["max_chars"] - total)
        if len(c.text) > room:
            c.text = c.text[:room]
            if "truncated" not in ex.flags:
                ex.flags.append("truncated")
        total += len(c.text)
    return ex