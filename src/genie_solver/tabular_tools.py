"""Deterministic readers for CSV, ODS (visible + raw values), XLSX, and SQLite."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
from odf.opendocument import load as load_ods
from odf.table import Table, TableCell, TableRow
from odf.text import P

_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def col_idx_to_excel(idx: int) -> str:
    """Convert 0-based column index to Excel column letters (0 -> A, 7 -> H)."""
    letters: list[str] = []
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def excel_to_col_idx(letters: str) -> int:
    """Convert Excel column letters to 0-based index (A -> 0, H -> 7)."""
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def parse_cell_range(cell_range: str) -> tuple[int, int, int, int]:
    """Parse 'A1:D20' or 'H23' into 0-based inclusive (r0, c0, r1, c1)."""
    parts = [p.strip() for p in cell_range.split(":") if p.strip()]
    if not parts or len(parts) > 2:
        raise ValueError(f"Invalid cell range: {cell_range!r}")

    def _parse_single(ref: str) -> tuple[int, int]:
        m = _CELL_REF_RE.match(ref)
        if not m:
            raise ValueError(f"Invalid cell reference: {ref!r}")
        return int(m.group(2)) - 1, excel_to_col_idx(m.group(1))

    r0, c0 = _parse_single(parts[0])
    if len(parts) == 1:
        return r0, c0, r0, c0
    r1, c1 = _parse_single(parts[1])
    return min(r0, r1), min(c0, c1), max(r0, r1), max(c0, c1)


def detect_csv_delimiter(path: Path) -> tuple[str, str]:
    """Detect encoding (handling double BOMs) and delimiter for CSV/TSV/TXT files."""
    with path.open("rb") as f:
        raw = f.read(8192)
    encoding = "utf-8-sig"
    try:
        sample = raw.decode("utf-8-sig").lstrip("\ufeff")
    except UnicodeDecodeError:
        encoding = "latin-1"
        sample = raw.decode("latin-1")

    lines = [ln for ln in sample.splitlines() if ln.strip()][:5]
    first_line = lines[0] if lines else ""
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        counts = {d: first_line.count(d) for d in (";", ",", "\t", "|")}
        delim = max(counts, key=counts.get) if max(counts.values()) > 0 else ","
    return encoding, delim


def read_csv_smart(
    path: str | Path,
    *,
    nrows: int | None = None,
    dtype_str: bool = False,
) -> pd.DataFrame:
    """Read CSV/TXT cleanly, stripping single or double UTF-8 BOMs and auto-detecting delimiter."""
    p = Path(path)
    encoding, delim = detect_csv_delimiter(p)
    kwargs: dict[str, Any] = {
        "sep": delim,
        "encoding": encoding,
        "low_memory": False,
    }
    if nrows is not None:
        kwargs["nrows"] = nrows
    if dtype_str:
        kwargs["dtype"] = str
    df = pd.read_csv(p, **kwargs)
    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    return df


def inspect_csv_summary(path: Path) -> str:
    """Return a concise schema summary of a CSV/TXT table without loading giant files fully."""
    encoding, delim = detect_csv_delimiter(path)
    df_head = read_csv_smart(path, nrows=3, dtype_str=True)
    with path.open("rb") as f:
        line_count = sum(1 for _ in f)
    rows_est = max(0, line_count - 1)
    sample_row = df_head.iloc[0].to_dict() if len(df_head) > 0 else {}
    sample_str = ", ".join(f"{k}={repr(v)[:40]}" for k, v in list(sample_row.items())[:8])
    return (
        f"CSV/TXT (~{rows_est:,} rows, sep={delim!r}, enc={encoding}): "
        f"cols={list(df_head.columns)}; row1=[{sample_str}]"
    )


def _extract_ods_cell_text(cell: Any) -> str:
    parts: list[str] = []
    for p_el in cell.getElementsByType(P):
        txt_chunks: list[str] = []
        for node in p_el.childNodes:
            if hasattr(node, "data"):
                txt_chunks.append(node.data)
            elif hasattr(node, "childNodes"):
                for sub in node.childNodes:
                    if hasattr(sub, "data"):
                        txt_chunks.append(sub.data)
        parts.append("".join(txt_chunks))
    return "\n".join(parts).strip()


def read_ods_cells(
    path: str | Path,
    sheet: str | None = None,
    cell_range: str | None = None,
    max_rows: int = 80,
    max_cols: int = 30,
    **_ignored_kwargs: Any,
) -> dict[str, Any]:
    """Read ODS sheet preserving both visible formatted text and raw stored cell values."""
    sheet = sheet or _ignored_kwargs.get("sheet_name")
    p = Path(path)
    if p.suffix.lower() != ".ods":
        raise ValueError(
            f"{p.name} has suffix {p.suffix!r}, not '.ods'. "
            "Use read_pdf(...) for PDF, read_text(...) for TXT/HTML/MD, read_csv_smart(...) for CSV/TXT, "
            "json.load(open(...)) for JSON, zipfile.ZipFile(...) for ZIP, query_sqlite(...) for SQLite, or gpd.read_file(...) for GeoJSON."
        )
    doc = load_ods(str(p))
    tables = doc.spreadsheet.getElementsByType(Table)
    sheet_names = [t.getAttribute("name") for t in tables]
    if sheet is None:
        target = tables[0]
        sheet = sheet_names[0]
    else:
        matches = [t for t in tables if t.getAttribute("name") == sheet]
        if not matches:
            raise ValueError(f"Sheet {sheet!r} not found in {p.name}. Available: {sheet_names}")
        target = matches[0]

    bounds = parse_cell_range(cell_range) if cell_range else (0, 0, max_rows - 1, max_cols - 1)
    r0, c0, r1, c1 = bounds

    extracted_rows: list[dict[str, Any]] = []
    cur_r = 0
    for tr in target.getElementsByType(TableRow):
        row_rep = int(tr.getAttribute("numberrowsrepeated") or 1)
        row_end = cur_r + row_rep - 1
        if row_end < r0:
            cur_r += row_rep
            continue
        if cur_r > r1:
            break

        cur_c = 0
        row_cells: list[dict[str, Any]] = []
        for tc in tr.getElementsByType(TableCell):
            col_rep = int(tc.getAttribute("numbercolumnsrepeated") or 1)
            col_end = cur_c + col_rep - 1
            if col_end < c0:
                cur_c += col_rep
                continue
            if cur_c > c1:
                break

            disp = _extract_ods_cell_text(tc)
            raw_val = tc.getAttribute("value")
            if disp or raw_val is not None:
                eff_c_start = max(cur_c, c0)
                eff_c_end = min(col_end, c1)
                for cc in range(eff_c_start, eff_c_end + 1):
                    item: dict[str, Any] = {
                        "cell": f"{col_idx_to_excel(cc)}{cur_r + 1}",
                        "col": cc + 1,
                        "display": disp,
                    }
                    if raw_val is not None and str(raw_val) != disp:
                        item["raw"] = raw_val
                    row_cells.append(item)
            cur_c += col_rep

        if row_cells:
            eff_r_start = max(cur_r, r0)
            eff_r_end = min(row_end, r1)
            for rr in range(eff_r_start, eff_r_end + 1):
                if rr == cur_r:
                    extracted_rows.append({"row": rr + 1, "cells": row_cells})
                else:
                    cloned = [
                        {**c, "cell": f"{col_idx_to_excel(c['col'] - 1)}{rr + 1}"}
                        for c in row_cells
                    ]
                    extracted_rows.append({"row": rr + 1, "cells": cloned})
                if len(extracted_rows) >= max_rows and not cell_range:
                    break
        cur_r += row_rep

    return {
        "file": p.name,
        "sheet": sheet,
        "all_sheets": sheet_names,
        "rows": extracted_rows,
    }


def read_xlsx_cells(
    path: str | Path,
    sheet: str | None = None,
    cell_range: str | None = None,
    max_rows: int = 80,
    max_cols: int = 25,
    **_ignored_kwargs: Any,
) -> dict[str, Any]:
    """Read XLSX sheet values with A1 coordinates."""
    sheet = sheet or _ignored_kwargs.get("sheet_name")
    p = Path(path)
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    try:
        sheet_names = wb.sheetnames
        if sheet is None:
            sheet = sheet_names[0]
        if sheet not in sheet_names:
            raise ValueError(f"Sheet {sheet!r} not found in {p.name}. Available: {sheet_names}")
        ws = wb[sheet]
        r0, c0, r1, c1 = (
            parse_cell_range(cell_range) if cell_range else (0, 0, max_rows - 1, max_cols - 1)
        )
        extracted_rows: list[dict[str, Any]] = []
        for r_idx, row in enumerate(
            ws.iter_rows(
                min_row=r0 + 1,
                max_row=r1 + 1,
                min_col=c0 + 1,
                max_col=c1 + 1,
                values_only=True,
            ),
            start=r0 + 1,
        ):
            row_cells = []
            for offset, val in enumerate(row):
                if val is not None and str(val) != "":
                    c_idx = c0 + offset
                    row_cells.append({
                        "cell": f"{col_idx_to_excel(c_idx)}{r_idx}",
                        "display": str(val),
                    })
            if row_cells:
                extracted_rows.append({"row": r_idx, "cells": row_cells})
        return {
            "file": p.name,
            "sheet": sheet,
            "all_sheets": sheet_names,
            "rows": extracted_rows,
        }
    finally:
        wb.close()


def inspect_spreadsheet_summary(path: Path) -> str:
    """Summarize sheets and row-1 titles for ODS or XLSX files in a single open pass."""
    if path.suffix.lower() == ".ods":
        doc = load_ods(str(path))
        tables = doc.spreadsheet.getElementsByType(Table)
        entries: list[str] = []
        for tbl in tables[:14]:
            name = tbl.getAttribute("name")
            title_parts: list[str] = []
            for tr in tbl.getElementsByType(TableRow)[:3]:
                for tc in tr.getElementsByType(TableCell)[:4]:
                    txt = _extract_ods_cell_text(tc)
                    if txt:
                        title_parts.append(txt)
                if title_parts:
                    break
            preview = " ".join(title_parts).replace("\n", " ").strip()
            if len(preview) > 95:
                preview = preview[:92] + "..."
            entries.append(f"sheet='{name}' -> \"{preview}\"" if preview else f"sheet='{name}'")
        extra = f" (+{len(tables) - 14} more)" if len(tables) > 14 else ""
        return f"ODS sheets{extra}: " + "; ".join(entries)

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        entries = []
        for name in wb.sheetnames[:14]:
            ws = wb[name]
            cols = []
            for row in ws.iter_rows(min_row=1, max_row=2, max_col=6, values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    cols.append(" | ".join(vals[:5]))
            preview = " / ".join(cols)[:95]
            entries.append(f"sheet='{name}' -> \"{preview}\"" if preview else f"sheet='{name}'")
        return "XLSX sheets: " + "; ".join(entries)
    finally:
        wb.close()


def format_sheet_with_headers(
    data: dict[str, Any],
    full_headers: list[str] | None = None,
    row_filter: str | None = None,
    query_terms: list[str] | None = None,
) -> str:
    """Format spreadsheet rows with inline '[Cell Header]=Value' on relevant rows to prevent column drift."""
    rows = data.get("rows", [])
    header_map: dict[int, str] = {}
    header_row_num = -1
    for row in rows[:20]:
        cells = row["cells"]
        text_cells = [c for c in cells if not re.match(r"^-?[\d,.\s]+$", c["display"])]
        if len(cells) >= 3 and len(text_cells) >= 2:
            header_map = {c["col"]: c["display"] for c in cells}
            header_row_num = row["row"]
            break

    hdrs = full_headers or (
        [f"[{col_idx_to_excel(c - 1)}] {header_map[c]}" for c in sorted(header_map)]
        if header_map
        else []
    )

    filter_tokens: list[str] = []
    if row_filter:
        filter_tokens = [t.strip().lower() for t in re.split(r"[,|\s]+", row_filter) if t.strip()]

    # Always keep banner/notes/header rows; filter data rows if row_filter given or table is wide/long
    selected_rows: list[dict[str, Any]] = []
    data_rows = [r for r in rows if header_row_num < 0 or r["row"] > header_row_num]
    pre_rows = [r for r in rows if header_row_num > 0 and r["row"] <= header_row_num]

    if filter_tokens:
        matched = [
            r for r in data_rows
            if any(tok in " ".join(c["display"].lower() for c in r["cells"]) for tok in filter_tokens)
        ]
        selected_rows = pre_rows + (matched if matched else data_rows[-10:])
    elif len(rows) > 32 or (len(header_map) >= 12 and len(rows) > 16):
        q_toks = [t.lower() for t in (query_terms or []) if len(t) >= 3]
        matched = [
            r for r in data_rows
            if q_toks and any(tok in " ".join(c["display"].lower() for c in r["cells"]) for tok in q_toks)
        ]
        keep_ids = {r["row"] for r in (data_rows[:2] + matched + data_rows[-6:])}
        selected_rows = pre_rows + [r for r in data_rows if r["row"] in keep_ids]
    else:
        selected_rows = rows

    lines = [f"[{data['file']} | sheet={data['sheet']} | all_sheets={data['all_sheets']}]"]
    if hdrs:
        lines.append("All columns in sheet: " + " | ".join(hdrs))
    if len(selected_rows) < len(rows):
        lines.append(
            f"(Showing {len(selected_rows)}/{len(rows)} rows; pass cell_range or row_filter e.g. '2019,2025' for others)"
        )

    for row in selected_rows:
        r_num = row["row"]
        cell_strs = []
        for c in row["cells"]:
            hdr = header_map.get(c["col"]) if (header_row_num > 0 and r_num > header_row_num) else None
            if hdr:
                short_hdr = hdr if len(hdr) <= 34 else hdr[:31] + "..."
                cell_strs.append(f"[{c['cell']} {short_hdr}]={c['display']}")
            else:
                cell_strs.append(f"[{c['cell']}] {c['display']}")
        lines.append(f"[r{r_num}] " + " | ".join(cell_strs))
    return "\n".join(lines)


def get_sheet_column_headers(
    path: str | Path,
    sheet: str | None = None,
    **_ignored_kwargs: Any,
) -> list[str]:
    """Return formatted '[ColLetter] HeaderName' list for the detected header row of an ODS/XLSX sheet."""
    sheet = sheet or _ignored_kwargs.get("sheet_name")
    p = Path(path)
    reader = read_ods_cells if p.suffix.lower() == ".ods" else read_xlsx_cells
    head = reader(p, sheet=sheet, max_rows=20, max_cols=60)
    for row in head.get("rows", []):
        cells = row["cells"]
        text_cells = [c for c in cells if not re.match(r"^-?[\d,.\s]+$", c["display"])]
        if len(cells) >= 3 and len(text_cells) >= 2:
            return [
                f"[{col_idx_to_excel(c['col'] - 1)}] {c['display']}"
                for c in cells
            ]
    return []


def to_num(val: Any) -> Any:
    """Parse formatted display numbers (e.g. '2,478') or Series/DataFrame safely to float, preserving text label columns."""
    if isinstance(val, pd.DataFrame):
        out = val.copy()
        for col in out.columns:
            s = out[col]
            non_empty = s.dropna().astype(str).str.strip()
            non_sym = non_empty[~non_empty.isin(["", "[z]", "[x]", "[c]", "[u]", "[w]", "nan", "None", "..", "-"])]
            if len(non_sym) == 0:
                continue
            conv = pd.to_numeric(non_empty.str.replace(",", "", regex=False), errors="coerce")
            # Only convert columns that are predominantly numeric (avoid turning 'Area'/'Type' into all-NaN)
            if conv.loc[non_sym.index].notna().mean() >= 0.5:
                out[col] = to_num(s)
        return out
    if isinstance(val, pd.Series):
        return pd.to_numeric(val.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
    if isinstance(val, bool):
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    if val is None:
        return float("nan")
    s = str(val).replace(",", "").strip()
    num = pd.to_numeric(s, errors="coerce")
    return float(num) if pd.notna(num) else float("nan")


def _extract_referenced_notes(
    path: Path,
    *,
    notes_sheet: str,
    rendered_text: str,
    query_terms: list[str] | None = None,
    max_notes: int = 8,
) -> list[str]:
    """Return matching footnote rows from a workbook Notes sheet referenced by rendered_text or query_terms."""
    reader = read_ods_cells if path.suffix.lower() == ".ods" else read_xlsx_cells
    notes_data = reader(path, sheet=notes_sheet, max_rows=120, max_cols=10)
    ref_nums = set(re.findall(r"\[note\s+(\d+)\]", rendered_text, re.IGNORECASE))
    bracket_syms = set(re.findall(r"\[[A-Za-z0-9]{1,3}\]", rendered_text)) - {"[r1]", "[r2]", "[r3]"}
    q_toks = [t.lower() for t in (query_terms or []) if len(t) >= 4]

    scored: list[tuple[int, int, str]] = []
    for row in notes_data.get("rows", []):
        cells = row["cells"]
        if len(cells) < 2:
            continue
        col1 = cells[0]["display"].strip()
        row_txt = " | ".join(f"{c['cell']}:{c['display']}" for c in cells)
        low = row_txt.lower()
        score = 0
        if col1 in ref_nums and re.fullmatch(r"\d+", col1):
            score += 4
        if any(sym.lower() in low for sym in bracket_syms):
            score += 3
        score += 2 * sum(1 for qt in q_toks if qt in low)
        if score > 0:
            scored.append((score, row["row"], f"[Notes r{row['row']}] {row_txt}"))

    scored.sort(key=lambda x: (-x[0], x[1]))
    seen: set[int] = set()
    out: list[str] = []
    for _, rnum, line in scored:
        if rnum not in seen:
            seen.add(rnum)
            out.append(line if len(line) <= 450 else line[:447] + "...")
        if len(out) >= max_notes:
            break
    return out


def read_spreadsheet_formatted(
    path: str | Path,
    sheet: str | None = None,
    cell_range: str | None = None,
    row_filter: str | None = None,
    query_terms: list[str] | None = None,
    max_chars: int = 8400,
    **_ignored_kwargs: Any,
) -> str:
    """Read an ODS/XLSX sheet with header annotations and referenced Notes rows."""
    p = Path(path)
    if p.suffix.lower() not in {".ods", ".xlsx", ".xlsm", ".xltx", ".xltm"}:
        raise ValueError(
            f"{p.name} has suffix {p.suffix!r}, not a spreadsheet (.ods/.xlsx). "
            "Use read_pdf(...) for PDF, read_text(...) for TXT/HTML/MD, read_csv_smart(...) for CSV/TXT, "
            "json.load(open(...)) for JSON, or zipfile.ZipFile(...) for ZIP."
        )
    sheet_arg = sheet or _ignored_kwargs.get("sheet_name")
    range_arg = cell_range
    if isinstance(range_arg, str) and (
        range_arg == sheet_arg or not re.match(r"^[A-Za-z]+\d+(?::[A-Za-z]+\d+)?$", range_arg.strip())
    ):
        range_arg = None

    reader = read_ods_cells if p.suffix.lower() == ".ods" else read_xlsx_cells
    data = reader(p, sheet=sheet_arg, cell_range=range_arg)
    full_hdrs = get_sheet_column_headers(p, sheet=data["sheet"])
    txt = format_sheet_with_headers(
        data,
        full_headers=full_hdrs,
        row_filter=row_filter,
        query_terms=query_terms,
    )

    notes_footer = ""
    all_sheets = data.get("all_sheets", [])
    notes_sheet = next((s for s in all_sheets if s.lower() in {"notes", "footnote", "footnotes"}), None)
    if notes_sheet and data["sheet"] != notes_sheet:
        matched_notes = _extract_referenced_notes(
            p,
            notes_sheet=notes_sheet,
            rendered_text=txt,
            query_terms=query_terms,
        )
        if matched_notes:
            notes_footer = "\n[Referenced Footnotes from Notes sheet]\n" + "\n".join(matched_notes)
        else:
            notes_footer = f"\n[TIP: Also check sheet={notes_sheet!r} for footnote/symbol definitions if relevant.]"

    if data["sheet"].lower() in {"cover_sheet", "table_of_contents", "contents"} and len(all_sheets) > 1:
        notes_footer += f"\n[TIP: Pass a data sheet name via sheet=... from all_sheets={all_sheets}]"

    avail_body = max(1000, max_chars - len(notes_footer))
    if len(txt) > avail_body:
        head_keep = max(400, avail_body // 2 - 40)
        tail_keep = max(400, avail_body - head_keep - 80)
        txt = (
            txt[:head_keep]
            + "\n\n...[middle rows omitted; pass cell_range or row_filter]...\n\n"
            + txt[-tail_keep:]
        )
    return txt + notes_footer


def read_ods_df(
    path: str | Path,
    sheet: str | None = None,
    use_display: bool = True,
    **_ignored_kwargs: Any,
) -> pd.DataFrame:
    """Load an ODS sheet into a clean DataFrame by auto-detecting the header row."""
    sheet = sheet or _ignored_kwargs.get("sheet_name")
    data = read_ods_cells(path, sheet=sheet, max_rows=500, max_cols=50)
    rows = data["rows"]
    if not rows:
        return pd.DataFrame()

    header_idx = 0
    for i, row in enumerate(rows[:25]):
        cells = row["cells"]
        text_cells = [c for c in cells if not re.match(r"^-?[\d,.\s]+$", c["display"])]
        if len(cells) >= 3 and len(text_cells) >= 2:
            header_idx = i
            break

    hdr_row = rows[header_idx]
    col_map = {c["col"]: c["display"] for c in hdr_row["cells"]}
    sorted_cols = sorted(col_map)
    col_names: list[str] = []
    seen_names: dict[str, int] = {}
    for c in sorted_cols:
        cleaned = re.sub(r"\s*\[note\s+[\d,\s]+\]", "", col_map[c], flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,") or col_map[c]
        if cleaned in seen_names:
            seen_names[cleaned] += 1
            cleaned = f"{cleaned}_{seen_names[cleaned]}"
        else:
            seen_names[cleaned] = 1
        col_names.append(cleaned)

    records: list[dict[str, Any]] = []
    for row in rows[header_idx + 1 :]:
        by_col = {c["col"]: c for c in row["cells"]}
        rec: dict[str, Any] = {}
        has_val = False
        for c_idx, name in zip(sorted_cols, col_names):
            cell = by_col.get(c_idx)
            if cell is None:
                rec[name] = None
            else:
                val = cell["display"] if use_display else cell.get("raw", cell["display"])
                rec[name] = val
                if str(val).strip() != "":
                    has_val = True
        if has_val:
            records.append(rec)
    return pd.DataFrame(records)


def inspect_sqlite_summary(path: Path) -> str:
    """Summarize SQLite tables, row counts, and schema read-only."""
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")
        parts: list[str] = []
        for name, sql in cur.fetchall():
            cur.execute(f'SELECT COUNT(*) FROM "{name}"')
            cnt = cur.fetchone()[0]
            parts.append(f"{name} ({cnt:,} rows): {sql}")
        return "SQLite (read-only): " + " | ".join(parts)
    finally:
        con.close()


def query_sqlite(path: str | Path, sql: str, limit: int = 100) -> list[dict[str, Any]]:
    """Execute a read-only SQL query against SQLite."""
    p = Path(path)
    stripped = sql.strip().upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH") or stripped.startswith("PRAGMA")):
        raise ValueError("Only SELECT, WITH, or PRAGMA read-only queries are permitted.")
    con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        cur = con.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(limit)
        return [dict(r) for r in rows]
    finally:
        con.close()
