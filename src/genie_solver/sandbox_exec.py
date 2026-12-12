"""Timeout-protected per-question Python execution sandbox preloaded with domain tools."""

from __future__ import annotations

import ast
import builtins
import contextlib
import csv
import io
import json
import math
import re
import sqlite3
import threading
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import duckdb
import geopandas as gpd
import laspy
import numpy as np
import openpyxl
import pandas as pd
import pymupdf
import pyproj
import rasterio
import shapely
from bs4 import BeautifulSoup
from PIL import Image

from genie_solver.doc_tools import (
    extract_html_text,
    ocr_image_tiles,
    read_pdf_pages,
    read_text_lines,
    search_text_sources,
)
from genie_solver.sources import SourceItem
from genie_solver.spatial_tools import (
    WGS84_GEOD,
    gtfs_time_to_seconds,
    load_gtfs_table,
    seconds_to_gtfs_time,
    wgs84_distance_m,
    wgs84_raster_row_areas_m2,
)
from genie_solver.tabular_tools import (
    inspect_spreadsheet_summary,
    query_sqlite,
    read_csv_smart,
    read_ods_cells,
    read_ods_df,
    read_spreadsheet_formatted,
    read_xlsx_cells,
    to_num,
)


class _SmartPathDict(dict[str, Path]):
    """Dictionary resolving SRC_id, filename, SRC_id__filename, or unambiguous substrings."""

    def __getitem__(self, key: str) -> Path:
        if super().__contains__(key):
            return super().__getitem__(key)
        k = str(key).strip()
        if "__" in k:
            sid, fname = k.split("__", 1)
            for cand in (sid, sid.upper(), fname):
                if super().__contains__(cand):
                    return super().__getitem__(cand)
        m_src = re.match(r"^(src_[0-9a-f]{8,16})(?:_+(.*))?$", k, re.IGNORECASE)
        if m_src:
            canon_sid = "SRC_" + m_src.group(1)[4:].lower()
            if super().__contains__(canon_sid):
                return super().__getitem__(canon_sid)
        low = k.lower()
        stem = k.rsplit(".", 1)[0].lower()
        for existing_k, path_val in self.items():
            if existing_k.lower() == low or path_val.name.lower() == low:
                return path_val
        for existing_k, path_val in self.items():
            if existing_k.lower().endswith(stem) and len(stem) >= 8:
                return path_val
        raise KeyError(
            f"{key!r} not found. Available filenames/IDs: {sorted({p.name for p in self.values()})}"
        )


class PythonSandbox:
    """Persistent per-question Python namespace with preloaded libraries and source paths."""

    def __init__(
        self,
        source_items: list[SourceItem],
        *,
        timeout_s: int = 60,
        max_output_chars: int = 16000,
        query_terms: list[str] | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars
        self.query_terms = query_terms
        self.source_items = source_items
        self.files_accessed: set[str] = set()
        self.search_calls: int = 0
        self._io_ops: int = 0
        self.last_call_did_io: bool = False
        self.last_call_did_search: bool = False
        self.sources_by_id = _SmartPathDict()
        self.sources_by_name = _SmartPathDict()
        page_map: dict[str, Any] | None = None
        for it in source_items:
            self.sources_by_id[it.source_id] = it.path
            self.sources_by_id[it.path.name] = it.path
            self.sources_by_name[it.filename] = it.path
            self.sources_by_name[it.path.name] = it.path
            self.sources_by_name[it.source_id] = it.path
            if "pagemap" in it.filename.lower() and it.ext == ".json" and page_map is None:
                try:
                    page_map = json.loads(it.path.read_text(encoding="utf-8-sig"))
                except Exception:
                    page_map = None

        src_dicts = [{"source_id": it.source_id, "path": str(it.path)} for it in source_items]

        def _mark_access(resolved: str | Path) -> None:
            self.files_accessed.add(Path(resolved).name)
            self._io_ops += 1

        def _resolve_arg(path_or_id: str | Path) -> str | Path:
            if isinstance(path_or_id, Path):
                if path_or_id.exists():
                    _mark_access(path_or_id)
                return path_or_id
            s = str(path_or_id)
            try:
                found = self.sources_by_name[s]
                _mark_access(found)
                return found
            except KeyError:
                pass
            p = Path(s)
            if p.exists():
                _mark_access(p)
                return p
            return path_or_id

        def _wrap_reader(fn: Any) -> Any:
            def _wrapped(path_or_id: str | Path, *args: Any, **kwargs: Any) -> Any:
                return fn(_resolve_arg(path_or_id), *args, **kwargs)
            return _wrapped

        def _wrap_read_excel(fn: Any) -> Any:
            def _wrapped(path_or_id: str | Path, *args: Any, **kwargs: Any) -> Any:
                resolved = _resolve_arg(path_or_id)
                if Path(resolved).suffix.lower() == ".ods":
                    skip = kwargs.get("skiprows")
                    hdr = kwargs.get("header")
                    is_bad_header = (
                        ("skiprows" not in kwargs and "names" not in kwargs)
                        or (isinstance(skip, int) and skip <= 6)
                        or (isinstance(hdr, int) and hdr <= 6)
                    )
                    if is_bad_header:
                        sheet_name = kwargs.get("sheet_name")
                        if isinstance(sheet_name, str) or sheet_name is None:
                            return read_ods_df(resolved, sheet=sheet_name)
                df = fn(resolved, *args, **kwargs)
                if isinstance(df, pd.DataFrame) and len(df.columns) >= 3 and Path(resolved).suffix.lower() == ".ods":
                    unnamed = sum(1 for c in df.columns if str(c).startswith("Unnamed:"))
                    banner_col = any(
                        "contains one table" in str(c).lower() or "statistics" in str(c).lower()
                        for c in df.columns[:3]
                    )
                    if unnamed >= len(df.columns) / 2 or banner_col:
                        sheet_name = kwargs.get("sheet_name")
                        if isinstance(sheet_name, str) or sheet_name is None:
                            return read_ods_df(resolved, sheet=sheet_name)
                return df
            return _wrapped

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 240)
        pd.set_option("display.max_rows", 60)

        class _PandasProxy:
            """Proxies pandas while auto-resolving source IDs/filenames and clean ODS headers."""

            def __getattr__(self, name: str) -> Any:
                if name == "read_csv_smart":
                    return _wrap_reader(read_csv_smart)
                attr = getattr(pd, name)
                if name == "read_excel":
                    return _wrap_read_excel(attr)
                if name in {"read_csv", "read_json", "read_table"}:
                    return _wrap_reader(attr)
                return attr

        pandas_proxy = _PandasProxy()
        orig_import = builtins.__import__

        def _smart_import(
            name: str,
            globals_dict: Any = None,
            locals_dict: Any = None,
            fromlist: Any = (),
            level: int = 0,
        ) -> Any:
            if name == "pandas" and not fromlist:
                return pandas_proxy
            return orig_import(name, globals_dict, locals_dict, fromlist, level)

        def _smart_open(file: str | Path, *args: Any, **kwargs: Any) -> Any:
            mode = str(kwargs.get("mode", args[0] if args else "r"))
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                raise PermissionError("PythonSandbox only allows read-only file access; compute and print() results.")
            return builtins.open(_resolve_arg(file), *args, **kwargs)

        def _submit_hint(*_a: Any, **_kw: Any) -> None:
            raise RuntimeError(
                "Do NOT call submit_answer() inside python! Finish printing values first, then emit ` ```answer {...} ``` `."
            )

        def _py_read_spreadsheet(
            file_or_id: str | Path,
            sheet: str | None = None,
            cell_range: str | None = None,
            row_filter: str | None = None,
            **kwargs: Any,
        ) -> str:
            return read_spreadsheet_formatted(
                _resolve_arg(file_or_id),
                sheet=sheet,
                cell_range=cell_range,
                row_filter=row_filter,
                query_terms=self.query_terms,
                **kwargs,
            )

        def _py_list_sheets(file_or_id: str | Path) -> str:
            return inspect_spreadsheet_summary(Path(_resolve_arg(file_or_id)))

        def _py_search_sources(query: str, top_k: int = 6) -> list[dict[str, Any]]:
            self.search_calls += 1
            self._io_ops += 1
            return search_text_sources(query, src_dicts, top_k=int(top_k))

        def _py_read_pdf(file_or_id: str | Path, start_page: int = 1, end_page: int = 4) -> str:
            return read_pdf_pages(_resolve_arg(file_or_id), start_page=int(start_page), end_page=int(end_page), page_map=page_map)

        def _py_read_text(file_or_id: str | Path, start_line: int = 1, end_line: int = 120) -> str:
            return read_text_lines(_resolve_arg(file_or_id), start_line=int(start_line), end_line=int(end_line))

        def _py_ocr_image(
            file_or_id: str | Path,
            crop_box: list[int] | tuple[int, int, int, int] | None = None,
            search_query: str | None = None,
        ) -> list[dict[str, Any]]:
            crop_tup = tuple(int(v) for v in crop_box) if crop_box and len(crop_box) == 4 else None
            return ocr_image_tiles(_resolve_arg(file_or_id), crop_box=crop_tup, search_query=search_query)  # type: ignore[arg-type]

        # Wrap common spatial/xml/sqlite readers too so any direct call records file access
        orig_rasterio_open = rasterio.open
        orig_gpd_read = gpd.read_file
        orig_laspy_read = laspy.read
        orig_et_parse = ET.parse
        orig_sqlite_connect = sqlite3.connect

        def _wrap_direct_reader(fn: Any) -> Any:
            def _wrapped(path_or_id: Any, *args: Any, **kwargs: Any) -> Any:
                return fn(_resolve_arg(path_or_id), *args, **kwargs)
            return _wrapped

        class _ModuleProxy:
            def __init__(self, mod: Any, overrides: dict[str, Any]) -> None:
                self._mod = mod
                self._overrides = overrides

            def __getattr__(self, item: str) -> Any:
                if item in self._overrides:
                    return self._overrides[item]
                return getattr(self._mod, item)

        self.namespace: dict[str, Any] = {
            "SOURCES": self.sources_by_id,
            "FILES": self.sources_by_name,
            "submit_answer": _submit_hint,
            "__builtins__": {**vars(builtins), "__import__": _smart_import, "open": _smart_open},
            "open": _smart_open,
            "json": json,
            "csv": csv,
            "re": re,
            "math": math,
            "Path": Path,
            "pd": pandas_proxy,
            "np": np,
            "duckdb": duckdb,
            "sqlite3": _ModuleProxy(sqlite3, {"connect": _wrap_direct_reader(orig_sqlite_connect)}),
            "pymupdf": pymupdf,
            "ET": _ModuleProxy(ET, {"parse": _wrap_direct_reader(orig_et_parse)}),
            "BeautifulSoup": BeautifulSoup,
            "openpyxl": openpyxl,
            "shapely": shapely,
            "pyproj": pyproj,
            "WGS84_GEOD": WGS84_GEOD,
            "rasterio": _ModuleProxy(rasterio, {"open": _wrap_direct_reader(orig_rasterio_open)}),
            "gpd": _ModuleProxy(gpd, {"read_file": _wrap_direct_reader(orig_gpd_read)}),
            "laspy": _ModuleProxy(laspy, {"read": _wrap_direct_reader(orig_laspy_read)}),
            "Image": Image,
            "read_csv_smart": _wrap_reader(read_csv_smart),
            "read_ods_cells": _wrap_reader(read_ods_cells),
            "read_ods_df": _wrap_reader(read_ods_df),
            "read_xlsx_cells": _wrap_reader(read_xlsx_cells),
            "read_spreadsheet": _py_read_spreadsheet,
            "list_sheets": _py_list_sheets,
            "search_sources": _py_search_sources,
            "read_pdf": _py_read_pdf,
            "read_text": _py_read_text,
            "ocr_image": _py_ocr_image,
            "to_num": to_num,
            "query_sqlite": _wrap_reader(query_sqlite),
            "read_text_lines": _wrap_reader(read_text_lines),
            "read_pdf_pages": _wrap_reader(read_pdf_pages),
            "extract_html_text": _wrap_reader(extract_html_text),
            "ocr_image_tiles": _wrap_reader(ocr_image_tiles),
            "wgs84_distance_m": wgs84_distance_m,
            "wgs84_raster_row_areas_m2": wgs84_raster_row_areas_m2,
            "gtfs_time_to_seconds": gtfs_time_to_seconds,
            "seconds_to_gtfs_time": seconds_to_gtfs_time,
            "load_gtfs_table": _wrap_reader(load_gtfs_table),
        }
        # Bind SRC_* IDs directly as Python string variables in case model forgets quotes
        for it in source_items:
            if it.source_id.isidentifier():
                self.namespace[it.source_id] = str(it.path)

    def run(self, code: str) -> str:
        """Execute Python snippet in persistent namespace, auto-printing final expression."""
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        assigned_names: list[str] = []
        ops_before = self._io_ops
        searches_before = self.search_calls
        self.last_call_did_io = False
        self.last_call_did_search = False

        def _worker() -> None:
            try:
                tree = ast.parse(code, mode="exec")
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and not node.id.startswith("_"):
                        if node.id not in assigned_names:
                            assigned_names.append(node.id)
                last_expr: ast.Expression | None = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_node = tree.body.pop()
                    last_expr = ast.Expression(body=last_node.value)  # type: ignore[attr-defined]
                    ast.fix_missing_locations(last_expr)

                with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                    if tree.body:
                        exec(compile(tree, "<sandbox>", "exec"), self.namespace, self.namespace)
                    if last_expr is not None:
                        val = eval(compile(last_expr, "<sandbox>", "eval"), self.namespace, self.namespace)
                        if val is not None:
                            print(repr(val) if not isinstance(val, (pd.DataFrame, pd.Series)) else val.to_string())
            except BaseException as exc:  # noqa: BLE001
                tb_full = traceback.format_exc()
                sb_frames = [
                    f"  line {fr.lineno}: {fr.line}"
                    for fr in traceback.extract_tb(exc.__traceback__)
                    if fr.filename == "<sandbox>"
                ]
                tb_header = "\n".join(sb_frames[-2:]) if sb_frames else ""
                with contextlib.redirect_stderr(buf_err):
                    if tb_header:
                        print(tb_header, file=buf_err)
                    print(f"{type(exc).__name__}: {exc}", file=buf_err)
                    if isinstance(exc, KeyError):
                        df_cols = {
                            k: list(v.columns)
                            for k, v in self.namespace.items()
                            if isinstance(v, pd.DataFrame) and not k.startswith("_")
                        }
                        if "_get_value" in tb_full or "indexing.py" in tb_full:
                            print(
                                f"\n[DIAGNOSIS] `.loc[{exc}, ...]` failed on ROW INDEX (DataFrames use 0,1,2... integer index after filtering, NOT label keys!). Use `df.loc[mask, col]` or `df[col].iloc[0]`.",
                                file=buf_err,
                            )
                        elif re.fullmatch(r"[A-Za-z]{1,2}\d+", str(exc).strip("\"' ")):
                            clean_k = str(exc).strip("\"' ")
                            print(
                                f"\n[DIAGNOSIS] KeyError {clean_k!r}: that is a spreadsheet cell coordinate (col+row), NOT a pandas column name! "
                                f"Pass the column header name shown in AVAILABLE DATAFRAME COLUMNS below (e.g. 'England', 'London'), NEVER {clean_k!r}.",
                                file=buf_err,
                            )
                        if df_cols:
                            print(f"[AVAILABLE DATAFRAME COLUMNS]: {df_cols}", file=buf_err)
                    elif isinstance(exc, ValueError) and "not found in" in str(exc):
                        m_sheet = re.search(r"Sheet '([^']+)' not found", str(exc))
                        if m_sheet:
                            wanted_sheet = m_sheet.group(1)
                            matches: list[str] = []
                            for it in self.source_items:
                                if it.ext in {".ods", ".xlsx"}:
                                    try:
                                        if wanted_sheet in inspect_spreadsheet_summary(it.path):
                                            matches.append(it.path.name)
                                    except Exception:
                                        pass
                            if matches:
                                print(
                                    f"\n[FOUND IN ANOTHER FILE]: Sheet {wanted_sheet!r} exists in {matches}!",
                                    file=buf_err,
                                )
                    elif isinstance(exc, TypeError) and "string indices" in str(exc):
                        print(
                            "\n[DIAGNOSIS] `read_spreadsheet(...)`, `read_pdf(...)`, and `read_text(...)` return formatted TEXT strings (for `print(...)`), not DataFrames! "
                            "To load a spreadsheet DataFrame and index columns, use `df = read_ods_df('file.ods', sheet='...')` and `to_num(df['Col'])`.",
                            file=buf_err,
                        )
                    elif isinstance(exc, (NameError, AttributeError)):
                        msg = str(exc)
                        if "'str' object has no attribute" in msg:
                            print(
                                "\n[DIAGNOSIS] `read_spreadsheet(...)` returns formatted TEXT, not a pandas DataFrame! Use `df = read_ods_df('file.ods', sheet='...')` to get a DataFrame with `.loc`/column indexing.",
                                file=buf_err,
                            )
                        else:
                            print(
                                f"\n[HINT] Quote filenames as strings e.g. {sorted({p.name for p in self.sources_by_name.values()})[:5]}. "
                                "Functions like `read_ods_df`, `read_csv_smart`, `read_spreadsheet`, `to_num`, `search_sources` are top-level (not `pd.*`).",
                                file=buf_err,
                            )

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        thread.join(timeout=self.timeout_s)

        self.last_call_did_io = self._io_ops > ops_before
        self.last_call_did_search = self.search_calls > searches_before

        if thread.is_alive():
            return f"[ERROR] Execution timed out after {self.timeout_s}s."

        out = buf_out.getvalue().strip()
        err = buf_err.getvalue().strip()
        combined_parts = []
        if out:
            combined_parts.append(out)
        if err:
            combined_parts.append(f"[STDERR]\n{err}")
        if not combined_parts:
            var_note = f" (saved variables: {assigned_names[:8]})" if assigned_names else " (comments/no-op only)"
            combined_parts.append(
                f"[NO STDOUT] Code ran{var_note}, but NOTHING was printed. Always call `print(...)` to view results!"
            )

        result = "\n".join(combined_parts)
        if len(result) > self.max_output_chars:
            half = self.max_output_chars // 2
            result = (
                result[:half]
                + f"\n\n... [truncated {len(result) - self.max_output_chars} chars] ...\n\n"
                + result[-half:]
            )
        return result
