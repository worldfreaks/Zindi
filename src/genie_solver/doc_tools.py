"""Deterministic document, PDF, HTML, XML, search, and tiled image OCR tools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from bs4 import BeautifulSoup
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from genie_solver.tabular_tools import read_xlsx_cells

_OCR_ENGINE: RapidOCR | None = None
_IMAGE_OCR_CACHE: dict[str, list[dict[str, Any]]] = {}
_SPREADSHEET_SEARCH_CACHE: dict[tuple[str, int, int], list[tuple[str, str, str]]] = {}
_EMBEDDER_CACHE: dict[str, Any] = {}


def get_dense_embedder(model_id: str = "BAAI/bge-small-en-v1.5") -> Any:
    """Return lazily loaded non-generative dense embedding model (<=34M params), preferring offline cache."""
    if model_id not in _EMBEDDER_CACHE:
        from sentence_transformers import SentenceTransformer

        try:
            _EMBEDDER_CACHE[model_id] = SentenceTransformer(model_id, device="cpu", local_files_only=True)
        except Exception:
            _EMBEDDER_CACHE[model_id] = SentenceTransformer(model_id, device="cpu")
    return _EMBEDDER_CACHE[model_id]


def get_ocr_engine() -> RapidOCR:
    """Return lazily initialized RapidOCR instance."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def read_text_lines(path: str | Path, start_line: int = 1, end_line: int = 120) -> str:
    """Read UTF-8 text/markdown/json/xml lines with 1-based line numbers."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig", errors="replace").lstrip("\ufeff")
    lines = text.splitlines()
    s = max(1, start_line)
    e = min(len(lines), max(s, end_line))
    out = [f"L{i}: {lines[i - 1]}" for i in range(s, e + 1)]
    return f"[{p.name} lines {s}-{e} of {len(lines)}]\n" + "\n".join(out)


def extract_html_text(path: str | Path) -> str:
    """Extract readable text from an HTML file while stripping scripts and styles."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
    return "\n".join(lines)


def read_pdf_pages(
    path: str | Path,
    start_page: int = 1,
    end_page: int = 5,
    page_map: dict[str, Any] | None = None,
) -> str:
    """Extract text (with OCR fallback for scanned pages) for 1-based PDF page range."""
    p = Path(path)
    doc = pymupdf.open(p)
    try:
        total = len(doc)
        s = max(1, start_page)
        e = min(total, max(s, end_page))
        chunks: list[str] = []
        for pg in range(s, e + 1):
            page = doc[pg - 1]
            txt = page.get_text("text").strip()
            used_ocr = False
            if len(txt) < 30:
                pix = page.get_pixmap(dpi=200)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    img = img[:, :, :3]
                res, _ = get_ocr_engine()(img)
                if res:
                    txt = "\n".join(item[1] for item in res)
                    used_ocr = True

            orig_note = ""
            if page_map and "excerpt_to_original" in page_map:
                orig = page_map["excerpt_to_original"].get(str(pg))
                if orig is not None:
                    orig_note = f" (original physical page {orig})"

            tag = " [OCR]" if used_ocr else ""
            chunks.append(f"--- {p.name} page {pg}/{total}{orig_note}{tag} ---\n{txt}")
        return "\n\n".join(chunks)
    finally:
        doc.close()


def ocr_image_tiles(
    path: str | Path,
    grid: tuple[int, int] = (3, 3),
    crop_box: tuple[int, int, int, int] | None = None,
    search_query: str | None = None,
) -> dict[str, Any]:
    """Run tiled RapidOCR (or targeted crop OCR) on high-resolution images with caching."""
    p = Path(path)
    with Image.open(p) as im:
        w, h = im.size
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            crop = im.crop((x0, y0, x1, y1)).convert("RGB")
            arr = np.asarray(crop)
            res, _ = get_ocr_engine()(arr)
            items = []
            for box, txt, conf in res or []:
                cx = int(sum(pt[0] for pt in box) / 4) + x0
                cy = int(sum(pt[1] for pt in box) / 4) + y0
                items.append({"text": txt, "conf": round(float(conf), 3), "xy": [cx, cy]})
            return {"file": p.name, "size": [w, h], "crop_box": [x0, y0, x1, y1], "items": items}

    cache_key = f"{p.resolve()}::{grid}"
    if cache_key not in _IMAGE_OCR_CACHE:
        rows_g, cols_g = grid
        all_items: list[dict[str, Any]] = []
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
            tile_w = w / cols_g
            tile_h = h / rows_g
            pad_x = int(tile_w * 0.08)
            pad_y = int(tile_h * 0.08)
            engine = get_ocr_engine()
            for r in range(rows_g):
                for c in range(cols_g):
                    x0 = max(0, int(c * tile_w) - pad_x)
                    y0 = max(0, int(r * tile_h) - pad_y)
                    x1 = min(w, int((c + 1) * tile_w) + pad_x)
                    y1 = min(h, int((r + 1) * tile_h) + pad_y)
                    arr = np.asarray(im_rgb.crop((x0, y0, x1, y1)))
                    res, _ = engine(arr)
                    for box, txt, conf in res or []:
                        cx = int(sum(pt[0] for pt in box) / 4) + x0
                        cy = int(sum(pt[1] for pt in box) / 4) + y0
                        all_items.append({
                            "tile": f"r{r+1}c{c+1}",
                            "text": txt,
                            "conf": round(float(conf), 3),
                            "xy": [cx, cy],
                        })
        _IMAGE_OCR_CACHE[cache_key] = all_items

    items = _IMAGE_OCR_CACHE[cache_key]
    if search_query:
        terms = [t.lower() for t in re.findall(r"\w+", search_query) if len(t) >= 2]
        filtered = [
            it for it in items
            if any(t in it["text"].lower() for t in terms)
        ]
        return {"file": p.name, "size": [w, h], "matched": len(filtered), "items": filtered[:120]}
    return {"file": p.name, "size": [w, h], "total_items": len(items), "items": items[:150]}


def _bm25_score_block(
    text: str,
    term_weights: dict[str, float],
    avg_dl: float,
    k1: float = 1.2,
    b: float = 0.25,
) -> float:
    low = text.lower()
    words = re.findall(r"[a-z0-9]+", low)
    dl = max(1, len(words))
    score = 0.0
    for term, idf in term_weights.items():
        tf = low.count(term)
        if tf > 0:
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
    return score


def _get_spreadsheet_rows_cached(path: Path) -> list[tuple[str, str, str]]:
    """Return cached (locator, searchable_text, snippet) tuples including a sheet-level overview."""
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if key in _SPREADSHEET_SEARCH_CACHE:
        return _SPREADSHEET_SEARCH_CACHE[key]

    rows_out: list[tuple[str, str, str]] = []
    ext = path.suffix.lower()
    if ext == ".ods":
        from odf.opendocument import load as _load_ods
        from odf.table import Table as _Table, TableCell as _TableCell, TableRow as _TableRow
        from genie_solver.tabular_tools import _extract_ods_cell_text, col_idx_to_excel

        doc = _load_ods(str(path))
        for tbl in doc.spreadsheet.getElementsByType(_Table):
            s_name = tbl.getAttribute("name")
            title_hint = ""
            unit_hint = ""
            header_hint = ""
            shorthand_hint = ""
            first_col_vals: list[str] = []
            sheet_rows: list[tuple[str, str, str]] = []
            for r_idx, tr in enumerate(tbl.getElementsByType(_TableRow)[:150], start=1):
                cells_txt: list[str] = []
                c_idx = 0
                for tc in tr.getElementsByType(_TableCell):
                    rep = int(tc.getAttribute("numbercolumnsrepeated") or 1)
                    disp = _extract_ods_cell_text(tc)
                    if disp:
                        cells_txt.append(f"{col_idx_to_excel(c_idx)}{r_idx}:{disp}")
                        if c_idx == 0 and r_idx > 4:
                            first_col_vals.append(disp)
                    c_idx += rep
                    if c_idx >= 30:
                        break
                if cells_txt:
                    joined = " | ".join(cells_txt)
                    if r_idx == 1:
                        title_hint = joined[:260]
                    elif r_idx in (2, 3, 4) and ("shorthand" in joined.lower() or "[" in joined or "=" in joined):
                        shorthand_hint = f"{shorthand_hint} {joined[:160]}".strip()
                    elif r_idx in (6, 7) and len(cells_txt) == 1:
                        unit_hint = joined[:80]
                    elif not header_hint and len(cells_txt) >= 3 and r_idx <= 20:
                        header_hint = joined
                    if r_idx > 1:
                        sheet_rows.append((f"sheet {s_name} row {r_idx}", f"{s_name} {joined}", joined[:750]))

            is_meta = s_name.lower() in {"cover_sheet", "table_of_contents", "contents"}
            if not is_meta and title_hint:
                years_sample = ", ".join(first_col_vals[:30])
                cols_clean = re.sub(r"\s*\[note\s+[\d,\s]+\]", "", header_hint, flags=re.IGNORECASE)
                cols_clean = re.sub(r"\s+", " ", cols_clean).strip()
                overview = f"{s_name} {title_hint} {shorthand_hint} {unit_hint} {header_hint} {years_sample}".strip()
                overview_snip = (
                    f"{title_hint[:140]} [{unit_hint}] | cols: {cols_clean[:460]} | rows: {years_sample[:90]}"
                )
                rows_out.append((f"sheet {s_name} overview", overview, overview_snip[:750]))
            elif title_hint:
                rows_out.append((f"sheet {s_name} row 1", f"{s_name} {title_hint}", title_hint[:750]))
            rows_out.extend(sheet_rows)
    else:
        info = read_xlsx_cells(path, max_rows=10, max_cols=10)
        for s_name in info["all_sheets"]:
            s_data = read_xlsx_cells(path, sheet=s_name, max_rows=150, max_cols=30)
            for row in s_data["rows"]:
                joined = " | ".join(f"{c['cell']}:{c['display']}" for c in row["cells"])
                rows_out.append((f"sheet {s_name} row {row['row']}", f"{s_name} {joined}", joined[:750]))

    _SPREADSHEET_SEARCH_CACHE[key] = rows_out
    return rows_out


def search_text_sources(
    query: str,
    source_items: list[dict[str, Any]],
    top_k: int = 8,
    reranker_model_id: str | None = None,
) -> list[dict[str, Any]]:
    """IDF-weighted keyword search across PDFs, HTML, MD/TXT, JSON, and spreadsheets."""
    raw_terms = re.findall(r"\[[A-Za-z0-9]\]|[A-Za-z0-9_.]+", query.lower())
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "what", "which", "are",
        "was", "were", "can", "how", "has", "have", "had", "not", "their", "either",
        "neither", "both", "each", "someone", "please", "explain", "tell", "could",
        "would", "should", "using", "based", "compare", "estimate", "publish", "non",
    }
    terms = [t.strip(".,?\"'") for t in dict.fromkeys(raw_terms)]
    terms = [t for t in terms if (len(t) >= 3 or "[" in t) and t not in stop]
    # Light plural stem expansion (e.g., journeys -> journey, kilometres -> kilometre)
    expanded: list[str] = []
    for t in terms:
        expanded.append(t)
        if t.endswith("s") and len(t) > 4 and not t.endswith("ss"):
            expanded.append(t[:-1])
    terms = list(dict.fromkeys(expanded))
    if not terms:
        terms = [t for t in raw_terms if len(t) >= 2][:6]

    candidates: list[dict[str, Any]] = []
    for item in source_items:
        sid = item["source_id"]
        path = Path(item["path"])
        ext = path.suffix.lower()

        if ext == ".pdf":
            doc = pymupdf.open(path)
            try:
                for pg_idx in range(len(doc)):
                    txt = doc[pg_idx].get_text("text")
                    if any(t in txt.lower() for t in terms):
                        candidates.append({
                            "source_id": sid,
                            "file": path.name,
                            "locator": f"page {pg_idx + 1}",
                            "text": txt,
                            "snippet": _best_snippet(txt, terms),
                        })
            finally:
                doc.close()

        elif ext in {".html", ".htm"}:
            txt = extract_html_text(path)
            lines = txt.splitlines()
            for i in range(0, len(lines), 15):
                block = "\n".join(lines[i : i + 20])
                if any(t in block.lower() for t in terms):
                    candidates.append({
                        "source_id": sid,
                        "file": path.name,
                        "locator": f"lines {i + 1}-{min(len(lines), i + 20)}",
                        "text": block,
                        "snippet": _best_snippet(block, terms),
                    })

        elif ext in {".md", ".txt", ".json"} and path.stat().st_size <= 2_500_000:
            txt = path.read_text(encoding="utf-8-sig", errors="replace").lstrip("\ufeff")
            lines = txt.splitlines()
            step = 20 if len(lines) > 40 else max(1, len(lines))
            for i in range(0, len(lines), step):
                block = "\n".join(lines[i : i + 25])
                if any(t in block.lower() for t in terms):
                    candidates.append({
                        "source_id": sid,
                        "file": path.name,
                        "locator": f"lines {i + 1}-{min(len(lines), i + 25)}",
                        "text": block,
                        "snippet": _best_snippet(block, terms),
                    })

        elif ext in {".ods", ".xlsx"} and path.stat().st_size <= 2_000_000:
            try:
                for loc, srch_txt, snip in _get_spreadsheet_rows_cached(path):
                    if any(t in srch_txt.lower() for t in terms):
                        candidates.append({
                            "source_id": sid,
                            "file": path.name,
                            "locator": loc,
                            "text": srch_txt,
                            "snippet": snip,
                        })
            except Exception:
                pass

    n_docs = max(1, len(candidates))
    avg_dl = sum(len(re.findall(r"[a-z0-9]+", c["text"].lower())) for c in candidates) / n_docs
    term_weights: dict[str, float] = {}
    for t in terms:
        df = sum(1 for c in candidates if t in c["text"].lower())
        term_weights[t] = float(np.log((n_docs + 1.0) / (df + 0.5)) + 1.0) if df > 0 else 1.0

    hits: list[dict[str, Any]] = []
    q_low = re.sub(r"[-/]+", " ", query.lower())
    raw_words = [w for w in re.findall(r"[a-z0-9]+", q_low) if len(w) >= 3 and w not in stop]
    bigrams = [f"{raw_words[i]} {raw_words[i + 1]}" for i in range(len(raw_words) - 1)]
    unasked_qualifiers = (
        "concessionary", "elderly", "disabled", "per head", "per vehicle",
        "per passenger", "government support", "fares index", "local authority",
        "youth scheme", "occupancy", "operating cost", "operating revenue",
        "revenue type", "fare receipt", "fare cap", "bsog", "grant",
        "year of manufacture", "bus age", "accessibility", "electric",
        "zero emission", "vehicle mile", "vehicle kilometre", "passenger mile",
        "passenger kilometre", "fleet",
    )
    for c in candidates:
        sc = _bm25_score_block(c["text"], term_weights, avg_dl=avg_dl)
        loc_low = c["locator"].lower()
        txt_low = re.sub(r"\s+", " ", re.sub(r"[-/]+", " ", c["text"].lower()))
        for bg in bigrams:
            if bg in txt_low:
                sc += 6.0
        if "cover_sheet" in loc_low or "table_of_contents" in loc_low or "contents" in loc_low:
            sc *= 0.35
        if "overview" in loc_low:
            head_txt = c["snippet"].split("| cols:")[0].lower()
            for qual in unasked_qualifiers:
                if qual in head_txt and qual not in q_low:
                    sc *= 0.65
        sc = round(sc, 3)
        if sc > 0:
            hits.append({
                "score": sc,
                "source_id": c["source_id"],
                "file": c["file"],
                "locator": c["locator"],
                "snippet": c["snippet"],
            })

    hits.sort(key=lambda x: (-x["score"], x["file"], x["locator"]))
    if reranker_model_id and len(hits) > 1:
        try:
            pool = hits[: max(top_k * 3, 24)]
            embedder = get_dense_embedder(reranker_model_id)
            q_vec = embedder.encode([query], normalize_embeddings=True)[0]
            doc_vecs = embedder.encode(
                [f"{h['file']} {h['locator']} {h['snippet']}" for h in pool],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            max_bm25 = max(h["score"] for h in pool) or 1.0
            for idx, h in enumerate(pool):
                cos = float(np.dot(q_vec, doc_vecs[idx]))
                bm25_norm = h["score"] / max_bm25
                h["dense_score"] = round(cos, 4)
                h["score"] = round(0.65 * h["score"] + 0.35 * (max(0.0, cos) * max_bm25), 3)
            pool.sort(key=lambda x: (-x["score"], x["file"], x["locator"]))
            hits = pool + hits[len(pool) :]
        except Exception:
            pass

    diversified: list[dict[str, Any]] = []
    per_file_counts: dict[str, int] = {}
    sheet_counts: dict[tuple[str, str], int] = {}
    for h in hits:
        sheet_key = (h["source_id"], h["locator"].replace(" overview", "").split(" row ")[0])
        if "sheet " in h["locator"] and sheet_counts.get(sheet_key, 0) >= 2:
            continue
        is_html = h["file"].lower().endswith((".html", ".htm"))
        file_cap = 1 if is_html else 2
        cnt = per_file_counts.get(h["source_id"], 0)
        if cnt < file_cap:
            diversified.append(h)
            per_file_counts[h["source_id"]] = cnt + 1
            sheet_counts[sheet_key] = sheet_counts.get(sheet_key, 0) + 1
        if len(diversified) >= top_k:
            break
    return diversified


def _best_snippet(text: str, terms: list[str], radius: int = 240) -> str:
    low = text.lower()
    best_pos = 0
    for t in terms:
        idx = low.find(t)
        if idx >= 0:
            best_pos = idx
            break
    start = max(0, best_pos - radius // 2)
    end = min(len(text), start + radius * 2)
    snippet = re.sub(r"\s+", " ", text[start:end]).strip()
    return snippet
