"""Source resolution, manifest loading, and automatic zero-call case briefing."""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from genie_solver.doc_tools import extract_html_text, read_pdf_pages, search_text_sources
from genie_solver.spatial_tools import (
    inspect_geojson_summary,
    inspect_image_summary,
    inspect_laz_summary,
    inspect_raster_summary,
)
from genie_solver.tabular_tools import (
    inspect_csv_summary,
    inspect_spreadsheet_summary,
    inspect_sqlite_summary,
    read_spreadsheet_formatted,
)

_GUIDE_KEYWORDS = (
    "guide",
    "analysis",
    "readme",
    "attribution",
    "pagemap",
    "projection",
    "derivation",
    "metadata",
    "productnotes",
    "guidance",
    "understanding",
    "publisher",
)

_SUMMARY_CACHE: dict[tuple[str, int, int], str] = {}


@dataclass(frozen=True, slots=True)
class SourceItem:
    """Represents a resolved competition source file."""

    source_id: str
    filename: str
    path: Path

    @property
    def ext(self) -> str:
        return self.path.suffix.lower()

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size

    def is_guide(self) -> bool:
        low = self.filename.lower()
        if any(k in low for k in _GUIDE_KEYWORDS) and self.ext in {
            ".txt",
            ".md",
            ".json",
            ".html",
        }:
            return True
        return False


class SourceRegistry:
    """Resolves SRC_* IDs from either SRC_<id>__filename dirs or SourceManifest.csv."""

    def __init__(self, sources_dir: str | Path, manifest_csv: str | Path | None = None) -> None:
        self.sources_dir = Path(sources_dir)
        self._by_id: dict[str, SourceItem] = {}
        self._load_directory()
        if manifest_csv and Path(manifest_csv).exists():
            self._load_manifest(Path(manifest_csv))

    def _load_directory(self) -> None:
        if not self.sources_dir.exists():
            raise FileNotFoundError(f"Sources directory not found: {self.sources_dir}")
        for p in sorted(self.sources_dir.iterdir()):
            if not p.is_file():
                continue
            if "__" in p.name:
                sid, fname = p.name.split("__", 1)
            else:
                sid, fname = p.stem, p.name
            self._by_id[sid] = SourceItem(source_id=sid, filename=fname, path=p)

    def _load_manifest(self, manifest_path: Path) -> None:
        with manifest_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sid = (row.get("Source_ID") or row.get("source_id") or "").strip()
                rel = (row.get("Filename") or row.get("filename") or row.get("Path") or "").strip()
                if not sid or not rel:
                    continue
                if sid in self._by_id:
                    continue
                cand = self.sources_dir / rel
                if not cand.exists():
                    matches = list(self.sources_dir.glob(f"{sid}__*"))
                    if matches:
                        cand = matches[0]
                if cand.exists():
                    self._by_id[sid] = SourceItem(source_id=sid, filename=Path(rel).name, path=cand)

    def resolve(self, source_ids: list[str]) -> list[SourceItem]:
        """Resolve a list of Source_IDs to SourceItem objects."""
        items: list[SourceItem] = []
        for sid in source_ids:
            if sid not in self._by_id:
                raise KeyError(f"Source_ID {sid!r} not found in {self.sources_dir}")
            items.append(self._by_id[sid])
        return items

    def get(self, source_id: str) -> SourceItem:
        if source_id not in self._by_id:
            raise KeyError(f"Source_ID {source_id!r} not found in {self.sources_dir}")
        return self._by_id[source_id]

    def all_items(self) -> list[SourceItem]:
        """Return all discovered SourceItems sorted by source_id."""
        return [self._by_id[k] for k in sorted(self._by_id)]


def summarize_source_item(item: SourceItem) -> str:
    """Produce a cached, concise, deterministic schema/metadata line for one SourceItem."""
    p = item.path
    st = p.stat()
    cache_key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if cache_key in _SUMMARY_CACHE:
        return f"- {item.source_id} ({item.filename}, {st.st_size / 1024:.1f} KB): {_SUMMARY_CACHE[cache_key]}"

    ext = item.ext
    kb = st.st_size / 1024
    prefix = f"- {item.source_id} ({item.filename}, {kb:.1f} KB): "
    try:
        detail = _compute_source_summary(p, item.filename, ext)
    except Exception as exc:
        detail = f"metadata unavailable ({exc})"
    _SUMMARY_CACHE[cache_key] = detail
    return prefix + detail


def _compute_source_summary(p: Path, filename: str, ext: str) -> str:
    if ext in {".csv", ".txt"} and any(
        h in filename.lower()
        for h in (
            "day",
            "hour",
            "collision",
            "casualty",
            "vehicle",
            "station",
            "equipment",
            "stops",
            "stop_times",
            "trips",
            "routes",
            "pathways",
            "levels",
            "transfers",
            "calendar",
            "agency",
            "shapes",
            "revisions",
        )
    ):
        return inspect_csv_summary(p)
    if ext == ".csv":
        return inspect_csv_summary(p)
    if ext in {".ods", ".xlsx"}:
        return inspect_spreadsheet_summary(p)
    if ext == ".sqlite":
        return inspect_sqlite_summary(p)
    if ext == ".tif":
        return inspect_raster_summary(p)
    if ext == ".laz":
        return inspect_laz_summary(p)
    if ext == ".geojson":
        return inspect_geojson_summary(p)
    if ext in {".jpg", ".jpeg", ".png"}:
        return inspect_image_summary(p)
    if ext == ".zip":
        with zipfile.ZipFile(p) as zf:
            return f"ZIP archive: entries={zf.namelist()}"
    if ext == ".pdf":
        doc = pymupdf.open(p)
        try:
            pgs = len(doc)
        finally:
            doc.close()
        return f"PDF document ({pgs} physical pages)"
    if ext == ".xml":
        with p.open("rb") as f:
            for _, elem in ET.iterparse(f, events=("start",)):
                return f"XML root={elem.tag}"
        return "XML document"
    if ext == ".json":
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            return f"JSON object keys={list(data.keys())[:10]}"
        return f"JSON array len={len(data)}"
    if ext in {".html", ".htm"}:
        txt = extract_html_text(p)
        return f"HTML ({len(txt):,} extracted text chars)"
    return f"{ext or 'file'}"


def format_extension_hints(items: list[SourceItem]) -> str:
    """Return concise, format-specific helper recipes conditioned strictly on file extensions."""
    exts = {it.ext for it in items}
    hints: list[str] = []
    if ".ods" in exts:
        hints.append(
            "- ODS workbooks: in ` ```python `, call `print(read_spreadsheet('name.ods', sheet='...'))` (auto-attaches headers & matching Notes!) "
            "or `df = read_ods_df('name.ods', sheet='...')` (uses visible formatted text; convert comma-formatted numbers via `to_num(df['col'])`)."
        )
    if ".xlsx" in exts:
        hints.append(
            "- XLSX workbooks: in ` ```python `, call `print(read_spreadsheet('name.xlsx', sheet='...'))` or `pd.read_excel(FILES['name.xlsx'], sheet_name=...)`."
        )
    if ".csv" in exts or ".txt" in exts:
        hints.append(
            "- CSV/TXT tables: `df = read_csv_smart('name.csv', dtype_str=True)` (handles double BOMs and `;`/`,` delimiters) "
            "or `load_gtfs_table('stops.txt', 'stops.txt')` + `gtfs_time_to_seconds`."
        )
    if ".zip" in exts:
        hints.append("- GTFS ZIPs: `load_gtfs_table('archive.zip', 'stops.txt')` (or trips/stop_times/routes/calendar).")
    if ".sqlite" in exts:
        hints.append("- SQLite graph: `query_sqlite('db.sqlite', 'SELECT ...')`; parse JSON columns with `json.loads`.")
    if ".tif" in exts or ".laz" in exts or ".geojson" in exts:
        hints.append(
            "- Geospatial/LiDAR: `rasterio.open(...)`, `wgs84_raster_row_areas_m2(ds)`, `laspy.read(...)`, "
            "`gpd.read_file(...)`, `WGS84_GEOD`, and `wgs84_distance_m(lat1, lon1, lat2, lon2)`."
        )
    if ".pdf" in exts or ".html" in exts:
        hints.append("- Documents: call `print(search_sources('query'))`, `print(read_pdf('doc.pdf', 1, 4))`, or `print(read_text('doc.html', 1, 120))`.")
    if ".xml" in exts:
        hints.append("- XML: parse with `ET.parse(FILES['file.xml'])` or `lxml.etree` (handle XML namespaces).")
    if ".jpg" in exts or ".png" in exts or ".jpeg" in exts:
        hints.append("- Images: `print(ocr_image('img.jpg', search_query='...'))` or `ocr_image('img.jpg', crop_box=[x0,y0,x1,y1])`.")
    return "\n".join(hints)


def _score_summaries_idf(summaries: list[tuple[SourceItem, str]], query: str) -> list[tuple[float, SourceItem, str]]:
    import math
    import re

    stop = {
        "the", "and", "for", "with", "that", "this", "from", "what", "which",
        "are", "was", "were", "can", "how", "has", "have", "their", "local",
        "bus", "services", "year", "ending", "march", "england", "great", "britain",
    }
    raw_terms = re.findall(r"\[[A-Za-z0-9]\]|[A-Za-z0-9_.]+", query.lower())
    terms = [t.strip(".,?\"'") for t in dict.fromkeys(raw_terms)]
    terms = [t for t in terms if (len(t) >= 3 or "[" in t) and t not in stop]
    expanded = []
    for t in terms:
        expanded.append(t)
        if t.endswith("s") and len(t) > 4 and not t.endswith("ss"):
            expanded.append(t[:-1])
    terms = list(dict.fromkeys(expanded))
    n_docs = max(1, len(summaries))
    idf = {
        t: math.log((n_docs + 1.0) / (sum(1 for _, s in summaries if t in s.lower()) + 0.5)) + 1.0
        for t in terms
    }
    scored: list[tuple[float, SourceItem, str]] = []
    for it, s in summaries:
        low = s.lower()
        sc = sum(idf[t] for t in terms if t in low)
        scored.append((sc, it, s))
    scored.sort(key=lambda x: (-x[0], x[1].filename))
    return scored


def build_case_briefing(
    items: list[SourceItem],
    *,
    query: str = "",
    max_chars: int = 9500,
    reranker_model_id: str | None = None,
) -> str:
    """Build deterministic Step-0 briefing ensuring guides, recipes, and hits fit comfortably inside context."""
    summaries = [(it, summarize_source_item(it)) for it in items]
    if query and len(summaries) > 4:
        ranked = _score_summaries_idf(summaries, query)
        ordered_summaries = [(it, s) for _, it, s in ranked]
    else:
        ordered_summaries = summaries

    sections: list[str] = []

    guides = [it for it in items if it.is_guide() and it.size_bytes <= 40_000]
    if guides:
        g_lines = ["### Included Guides & Method Notes"]
        for g in guides:
            if g.ext in {".html", ".htm"}:
                content = extract_html_text(g.path)
            else:
                content = g.path.read_text(encoding="utf-8-sig", errors="replace").lstrip("\ufeff")
            content = content.strip()
            if len(content) > 1200:
                content = content[:1200] + "\n...[truncated; inspect full file with read_text]"
            g_lines.append(f"[{g.source_id} | {g.filename}]\n{content}")
        sections.append("\n".join(g_lines))

    hints = format_extension_hints(items)
    if hints:
        sections.append("### Format Tooling Recipes\n" + hints)

    if query:
        try:
            src_dicts = [{"source_id": it.source_id, "path": str(it.path)} for it in items]
            top_hits = search_text_sources(query, src_dicts, top_k=5, reranker_model_id=reranker_model_id)
            if top_hits:
                h_lines = ["### Initial Keyword Search Hits (inspect exact sheets/pages before citing)"]
                for h in top_hits:
                    h_lines.append(
                        f"- {h['source_id']} ({h['file']}) | {h['locator']}: {h['snippet'][:450]}"
                    )
                sections.append("\n".join(h_lines))

                # Auto-preview up to 3 top matching ODS/XLSX sheets or PDF pages at Step 0
                by_sid = {it.source_id: it for it in items}
                q_terms = re.findall(r"[A-Za-z0-9]{3,}", query)
                year_tokens = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", query)))
                row_filt = ",".join(year_tokens) if year_tokens else None
                preview_blocks: list[str] = []
                seen_sheets: set[tuple[str, str]] = set()
                for h in top_hits:
                    if len(preview_blocks) >= 3:
                        break
                    it = by_sid.get(h["source_id"])
                    if it is None:
                        continue
                    loc = h["locator"]
                    if it.ext == ".pdf":
                        m_pg = re.match(r"page\s+(\d+)", loc)
                        if m_pg:
                            pg = int(m_pg.group(1))
                            key = (it.source_id, f"page_{pg}")
                            if key not in seen_sheets:
                                seen_sheets.add(key)
                                try:
                                    pg_txt = read_pdf_pages(it.path, start_page=pg, end_page=pg)
                                    preview_blocks.append(
                                        f"[{it.source_id} ({it.filename}) | page {pg}]\n{pg_txt[:1800]}"
                                    )
                                except Exception:
                                    pass
                        continue
                    if it.ext not in {".ods", ".xlsx"}:
                        continue
                    m_sh = re.match(r"sheet\s+(.+?)(?:\s+overview|\s+row\s+\d+)$", loc)
                    if not m_sh:
                        continue
                    s_name = m_sh.group(1).strip()
                    if s_name.lower() in {"notes", "footnote", "footnotes", "cover_sheet", "table_of_contents", "contents"}:
                        continue
                    key = (it.source_id, s_name)
                    if key in seen_sheets:
                        continue
                    seen_sheets.add(key)
                    try:
                        prev = read_spreadsheet_formatted(
                            it.path,
                            sheet=s_name,
                            row_filter=row_filt,
                            query_terms=q_terms,
                            max_chars=1800,
                        )
                        preview_blocks.append(f"[{it.source_id} ({it.filename}) | sheet={s_name}]\n{prev}")
                    except Exception:
                        pass
                if preview_blocks:
                    sections.append(
                        "### Top Matching Table Previews (verify & compute from full data in ```python)\n"
                        + "\n\n".join(preview_blocks)
                    )
        except Exception:
            pass

    inv_lines = ["### Source Inventory (most relevant to question first)"]
    per_item_cap = 550 if len(ordered_summaries) > 6 else 1800
    for _, summary in ordered_summaries:
        if len(summary) > per_item_cap:
            summary = summary[:per_item_cap] + " ...[use read_spreadsheet/run_python to list all sheets]"
        inv_lines.append(summary)
    sections.append("\n".join(inv_lines))

    joined = "\n\n".join(sections)
    if len(joined) > max_chars:
        return joined[:max_chars] + "\n...[briefing truncated]"
    return joined
