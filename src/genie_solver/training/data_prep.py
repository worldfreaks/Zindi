"""Deterministic, zero-test-leakage SFT dataset builder using train-only sources."""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genie_solver.doc_tools import extract_html_text
from genie_solver.sources import SourceRegistry
from genie_solver.tabular_tools import col_idx_to_excel, read_ods_cells, to_num

# Sheets allocated strictly to held-out validation (never seen during training)
_VAL_SHEETS = {
    "BUS01d",
    "BUS02b_km",
    "BUS04bi",
    "BUS05bi",
    "BUS06c",
    "BUS08b",
    "BUS08P02",
}

# Exact (workbook_stem, sheet, row_or_col_token) triples reserved for gold train.csv eval
_HELD_OUT_GOLD_KEYS = {
    ("bus04ii.ods", "BUS04aii", "2022"),
    ("bus01.ods", "BUS01a", "2019"),
    ("bus01.ods", "BUS01a", "2025"),
    ("bus03.ods", "BUS03a_km", "2025"),
}

_TRAIN_SYSTEM_PROMPT = (
    "You are a municipal data analyst answering questions strictly from provided local files.\n"
    "Output strict JSON inside a ```answer block with keys `answer` (clear natural English, "
    "following Context precision and unit rules) and `evidence` (list of `{source_id, locator, claim}`).\n"
    "Rules:\n"
    "- Use numbers as visibly formatted; keep intermediates unrounded; format percentages to 2 decimal places.\n"
    "- Distinguish 'compare X with Y as a percentage' (X / Y * 100) from 'percentage change' ((X - Y) / Y * 100).\n"
    "- [z] means not applicable (NOT zero). Never invent numbers not supported by the context.\n"
    "- Cite ONLY valid SRC_... IDs and exact sheet/cell/note/line locators."
)

_CODEACT_SYSTEM_PROMPT = (
    "You are a rigorous municipal data analyst answering questions strictly from provided local files.\n"
    "In each turn, write a brief Thought (1 sentence) followed by EXACTLY ONE fenced block: either ```python OR ```answer.\n"
    "CRITICAL RULE: `read_spreadsheet(...)` returns formatted text (`print(read_spreadsheet(...))`), NOT a DataFrame! "
    "NEVER write `df = read_spreadsheet(...)`. ALWAYS use `df = read_ods_df('SRC_...', sheet='...')` + `to_num(...)` "
    "for pandas math and `print(...)` the computed numbers before emitting ` ```answer `."
)


@dataclass(slots=True)
class PreparedDatasets:
    """Paths and summary statistics for prepared zero-leakage SFT and benchmark splits."""

    train_jsonl: Path
    val_jsonl: Path
    gold_jsonl: Path
    manifest_json: Path
    num_train: int
    num_val: int
    num_gold: int
    stats: dict[str, Any]


def assert_train_only_path(path: Path) -> None:
    """Enforce zero test-data leakage by forbidding any path under test/ or test.csv."""
    norm = path.as_posix().lower()
    if "/test/" in norm or norm.endswith("/test.csv") or norm.endswith("test_sources"):
        raise ValueError(f"Zero-leakage violation: training data prep cannot access test path {path!r}.")


def _detect_ods_structure(data: dict[str, Any]) -> tuple[str, str, str, dict[int, str], list[dict[str, Any]]] | None:
    rows = data.get("rows", [])
    if len(rows) < 10:
        return None
    title = rows[0]["cells"][0]["display"] if rows[0]["cells"] else ""
    shorthand = ""
    unit = ""
    hdr_idx = -1
    for i, r in enumerate(rows[:15]):
        joined = " ".join(c["display"] for c in r["cells"])
        if "shorthand" in joined.lower() or "[z]" in joined.lower():
            shorthand = joined
        if len(r["cells"]) == 1 and any(k in joined.lower() for k in ("million", "billion", "£", "%", "km", "mile", "number", "vehicle")):
            unit = joined
        text_cells = [c for c in r["cells"] if not re.match(r"^-?[\d,.\s]+$", c["display"])]
        if len(r["cells"]) >= 3 and len(text_cells) >= 2 and hdr_idx < 0 and r["row"] >= 4:
            hdr_idx = i
            break
    if hdr_idx < 0:
        return None
    hdr_map = {
        c["col"]: re.sub(r"\s+", " ", re.sub(r"\s*\[note\s+[\d,\s]+\]", "", c["display"], flags=re.I)).strip() or c["display"]
        for c in rows[hdr_idx]["cells"]
    }
    return title, shorthand, unit, hdr_map, rows[hdr_idx + 1 :]


def _format_evidence_context(
    *,
    sid: str,
    fname: str,
    sheet: str,
    title: str,
    shorthand: str,
    unit: str,
    rows_subset: list[dict[str, Any]],
    hdr_map: dict[int, str],
    extra_notes: list[str] | None = None,
) -> str:
    lines = [f"[{sid} ({fname}) | sheet={sheet}]", f"Title: {title}"]
    if shorthand:
        lines.append(f"Legend: {shorthand}")
    if unit:
        lines.append(f"Units: {unit}")
    for r in rows_subset:
        parts = []
        for c in r["cells"]:
            h = hdr_map.get(c["col"], col_idx_to_excel(c["col"] - 1))
            parts.append(f"[{c['cell']} {h}]={c['display']}")
        lines.append(f"Row {r['row']}: " + " | ".join(parts))
    if extra_notes:
        lines.append("Notes:\n" + "\n".join(extra_notes))
    txt = "\n".join(lines)
    return txt[:2600] if len(txt) <= 2600 else txt[:2550] + "\n..."


def _make_record(
    *,
    ex_id: str,
    split: str,
    task_type: str,
    source_id: str,
    sheet_or_section: str,
    question: str,
    context_rules: str,
    evidence_block: str,
    answer_text: str,
    evidence_items: list[dict[str, str]],
    expected_numbers: list[str] | None = None,
    system_prompt: str = _TRAIN_SYSTEM_PROMPT,
    raw_assistant_text: str | None = None,
) -> dict[str, Any]:
    if raw_assistant_text is None:
        payload = {"answer": answer_text, "evidence": evidence_items}
        assistant_str = "```answer\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"
    else:
        assistant_str = raw_assistant_text

    user_msg = (
        f"Question: {question}\n"
        f"Context / Rules: {context_rules}\n\n"
        f"Retrieved Source Context:\n{evidence_block}"
    )
    return {
        "id": ex_id,
        "split": split,
        "task_type": task_type,
        "source_id": source_id,
        "sheet": sheet_or_section,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "completion": [
            {"role": "assistant", "content": assistant_str},
        ],
        "meta": {
            "expected_answer": answer_text,
            "expected_evidence": evidence_items,
            "expected_numbers": expected_numbers or [],
            "question": question,
        },
    }


def _make_multiturn_step2_record(
    *,
    ex_id: str,
    split: str,
    task_type: str,
    source_id: str,
    sheet_or_section: str,
    question: str,
    context_rules: str,
    inventory_block: str,
    assistant_step1: str,
    observation_text: str,
    thought_step2: str,
    answer_text: str,
    evidence_items: list[dict[str, str]],
    expected_numbers: list[str] | None = None,
) -> dict[str, Any]:
    """Build a Turn-2 Observation -> ```answer supervised fine-tuning record."""
    user_turn1 = (
        f"{inventory_block}\n\n"
        f"Question: {question}\n"
        f"Context / Rules: {context_rules}\n\n"
        "Emit ONE action block now (` ```python ` using `df = read_ods_df(...)` or `print(read_spreadsheet(...))`, or ` ```answer ` once verified)."
    )
    user_turn2 = (
        f"Observation:\n{observation_text}\n\n"
        "[NEXT STEP: Do NOT re-run the same call. Verify exact requested columns/groupings, `[z]`/`Notes` definitions, "
        "and units; if all verified, emit ` ```answer {...} ``` ` now.]"
    )
    payload = {"answer": answer_text, "evidence": evidence_items}
    assistant_turn2 = (
        f"Thought: {thought_step2}\n"
        "```answer\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"
    )
    return {
        "id": ex_id,
        "split": split,
        "task_type": task_type,
        "source_id": source_id,
        "sheet": sheet_or_section,
        "prompt": [
            {"role": "system", "content": _CODEACT_SYSTEM_PROMPT},
            {"role": "user", "content": user_turn1},
            {"role": "assistant", "content": assistant_step1},
            {"role": "user", "content": user_turn2},
        ],
        "completion": [
            {"role": "assistant", "content": assistant_turn2},
        ],
        "meta": {
            "expected_answer": answer_text,
            "expected_evidence": evidence_items,
            "expected_numbers": expected_numbers or [],
            "question": question,
        },
    }


def _extract_ods_examples(
    *,
    sid: str,
    path: Path,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 100% deterministically verified QA & CodeAct records from one train ODS workbook."""
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    context_rules = (
        "Use visibly formatted workbook numbers, keep intermediates unrounded, "
        "and report percentages to two decimal places."
    )
    fname = path.name.split("__", 1)[-1]
    top_info = read_ods_cells(path, max_rows=3, max_cols=3)
    all_sheets = top_info["all_sheets"]

    notes_by_num: dict[str, tuple[int, str]] = {}
    if "Notes" in all_sheets:
        notes_data = read_ods_cells(path, sheet="Notes", max_rows=80, max_cols=5)
        for nr in notes_data.get("rows", []):
            cells = nr["cells"]
            if len(cells) >= 2 and re.fullmatch(r"\d+", cells[0]["display"].strip()):
                notes_by_num[cells[0]["display"].strip()] = (nr["row"], cells[1]["display"].strip())

    for s_name in all_sheets:
        if s_name.lower() in {"cover_sheet", "table_of_contents", "contents", "notes"}:
            continue
        data = read_ods_cells(path, sheet=s_name, max_rows=45, max_cols=14)
        parsed = _detect_ods_structure(data)
        if parsed is None:
            continue
        title, shorthand, unit, hdr_map, data_rows = parsed
        split = "val" if s_name in _VAL_SHEETS else "train"
        target_list = val_recs if split == "val" else train_recs

        # Keep clean simple-keyed rows (Col 1 has a clear period/year or region)
        valid_rows: list[tuple[str, dict[str, Any]]] = []
        for r in data_rows:
            if not r["cells"]:
                continue
            r_key = r["cells"][0]["display"].strip()
            if not r_key or len(r_key) > 32:
                continue
            if (fname, s_name, r_key) in _HELD_OUT_GOLD_KEYS:
                continue
            valid_rows.append((r_key, r))

        if len(valid_rows) < 2:
            continue

        col_indices = sorted(c for c in hdr_map if c >= 2 and c <= 12)
        year_rows = [(k, r) for k, r in valid_rows if re.fullmatch(r"(?:19|20)\d{2}", k)]

        # 1. Generate grounded single-cell / shorthand [z] explanations + direct comparison tasks
        if len(year_rows) >= 3 and col_indices:
            # Find two years with clean numeric values in a shared column
            sampled_cols = list(col_indices)
            rng.shuffle(sampled_cols)
            made_pct = False
            for c_idx in sampled_cols[:4]:
                col_label = hdr_map[c_idx]
                if not col_label or col_label.lower() == "notes":
                    continue
                if fname == "bus01.ods" and s_name == "BUS01a" and col_label in {"London", "England outside London"}:
                    continue
                numeric_year_cells: list[tuple[str, dict[str, Any], dict[str, Any], float]] = []
                z_year_cells: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
                for y_str, r in year_rows:
                    cell = next((c for c in r["cells"] if c["col"] == c_idx), None)
                    if cell is None:
                        continue
                    v = to_num(cell["display"])
                    if str(cell["display"]).strip() == "[z]":
                        z_year_cells.append((y_str, r, cell))
                    elif v == v and v > 0:  # not NaN & positive
                        numeric_year_cells.append((y_str, r, cell, float(v)))

                if len(numeric_year_cells) >= 2 and not made_pct:
                    y_early, r_early, c_early, v_early = numeric_year_cells[max(0, len(numeric_year_cells) - 4)]
                    y_late, r_late, c_late, v_late = numeric_year_cells[-1]
                    if y_early != y_late and (fname, s_name, y_late) not in _HELD_OUT_GOLD_KEYS:
                        pct_ratio = (v_late / v_early) * 100.0
                        pct_change = ((v_late - v_early) / v_early) * 100.0
                        ev_block = _format_evidence_context(
                            sid=sid,
                            fname=fname,
                            sheet=s_name,
                            title=title,
                            shorthand=shorthand,
                            unit=unit,
                            rows_subset=[r_early, r_late],
                            hdr_map=hdr_map,
                        )
                        # Percentage-of-baseline comparison question
                        q_ratio = (
                            f"In {fname} ({s_name}), compare {col_label} in year ending March {y_late} "
                            f"with {y_early} as a percentage using the visibly formatted figures."
                        )
                        ans_ratio = (
                            f"For {col_label} in {s_name}, the visibly formatted figure in {y_late} was "
                            f"{c_late['display']} compared with {c_early['display']} in {y_early} "
                            f"({unit or 'native units'}). As a percentage of the {y_early} value, {y_late} was {pct_ratio:.2f}%."
                        )
                        ev_items = [
                            {
                                "source_id": sid,
                                "locator": f"{fname}, sheet {s_name}, cell {c_early['cell']}",
                                "claim": f"{col_label} in {y_early} was {c_early['display']}.",
                            },
                            {
                                "source_id": sid,
                                "locator": f"{fname}, sheet {s_name}, cell {c_late['cell']}",
                                "claim": f"{col_label} in {y_late} was {c_late['display']}.",
                            },
                        ]
                        target_list.append(
                            _make_record(
                                ex_id=f"{sid}_{s_name}_ratio_{y_early}_{y_late}",
                                split=split,
                                task_type="ratio_percentage",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_ratio,
                                context_rules=context_rules,
                                evidence_block=ev_block,
                                answer_text=ans_ratio,
                                evidence_items=ev_items,
                                expected_numbers=[f"{pct_ratio:.2f}", c_early["display"].replace(",", ""), c_late["display"].replace(",", "")],
                            )
                        )
                        # Percentage-change variant (contrast)
                        q_chg = (
                            f"In {fname} ({s_name}), what was the percentage change for {col_label} from {y_early} to {y_late}?"
                        )
                        ans_chg = (
                            f"From {y_early} ({c_early['display']}) to {y_late} ({c_late['display']}) in {s_name}, "
                            f"{col_label} changed by {pct_change:.2f}%."
                        )
                        target_list.append(
                            _make_record(
                                ex_id=f"{sid}_{s_name}_chg_{y_early}_{y_late}",
                                split=split,
                                task_type="pct_change",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_chg,
                                context_rules=context_rules,
                                evidence_block=ev_block,
                                answer_text=ans_chg,
                                evidence_items=ev_items,
                                expected_numbers=[f"{pct_change:.2f}"],
                            )
                        )
                        # Multi-turn Turn 1: CodeAct Python tool-call trajectory (never assign read_spreadsheet to df)
                        d_early = c_early["display"]
                        d_late = c_late["display"]
                        code_py = (
                            f"Thought: Load sheet {s_name!r} from {fname} using `read_ods_df` and compute the percentage figures with `to_num`.\n"
                            "```python\n"
                            f"df = read_ods_df({sid!r}, sheet={s_name!r})\n"
                            f"col0 = df.columns[0]\n"
                            f"v_early = to_num(df.loc[df[col0].astype(str) == {y_early!r}, {col_label!r}].iloc[0])\n"
                            f"v_late = to_num(df.loc[df[col0].astype(str) == {y_late!r}, {col_label!r}].iloc[0])\n"
                            f"print(f'{col_label} {y_early}={d_early}, {y_late}={d_late}, ratio={{(v_late / v_early) * 100:.2f}}%, change={{((v_late - v_early) / v_early) * 100:.2f}}%')\n"
                            "```"
                        )
                        inv_block = (
                            "### Source Inventory\n"
                            f"- {sid} ({fname}): ODS workbook sheets={all_sheets[:10]}\n"
                            f"Title ({s_name}): {title}\nUnits: {unit or 'native units'} | Columns: {[col_label]}"
                        )
                        target_list.append(
                            _make_record(
                                ex_id=f"{sid}_{s_name}_step1_{y_early}_{y_late}",
                                split=split,
                                task_type="multiturn_step1_python",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_ratio,
                                context_rules=context_rules,
                                evidence_block=inv_block,
                                answer_text=code_py,
                                evidence_items=[],
                                system_prompt=_CODEACT_SYSTEM_PROMPT,
                                raw_assistant_text=code_py,
                            )
                        )
                        # Multi-turn Turn 2: Observation -> ```answer synthesis
                        obs_ratio = (
                            f"{col_label} {y_early}={d_early}, {y_late}={d_late}, "
                            f"ratio={pct_ratio:.2f}%, change={pct_change:.2f}%\n"
                            f"Sheet={s_name} | Cells={c_early['cell']}, {c_late['cell']} | Units={unit or 'native units'}"
                        )
                        target_list.append(
                            _make_multiturn_step2_record(
                                ex_id=f"{sid}_{s_name}_step2_{y_early}_{y_late}",
                                split=split,
                                task_type="multiturn_step2_answer",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_ratio,
                                context_rules=context_rules,
                                inventory_block=inv_block,
                                assistant_step1=code_py,
                                observation_text=obs_ratio,
                                thought_step2=(
                                    f"Verified computed values ({c_early['display']} -> {c_late['display']}, "
                                    f"ratio={pct_ratio:.2f}%) from Python output and workbook units."
                                ),
                                answer_text=ans_ratio,
                                evidence_items=ev_items,
                                expected_numbers=[
                                    f"{pct_ratio:.2f}",
                                    c_early["display"].replace(",", ""),
                                    c_late["display"].replace(",", ""),
                                ],
                            )
                        )
                        made_pct = True

                # 2. Generate grounded [z] non-applicable warning pair if cell has [z]
                if z_year_cells and shorthand:
                    y_z, r_z, c_z = z_year_cells[0]
                    if (fname, s_name, y_z) not in _HELD_OUT_GOLD_KEYS:
                        ev_block_z = _format_evidence_context(
                            sid=sid,
                            fname=fname,
                            sheet=s_name,
                            title=title,
                            shorthand=shorthand,
                            unit=unit,
                            rows_subset=[r_z],
                            hdr_map=hdr_map,
                        )
                        q_z = (
                            f"Can we treat the `{col_label}` value in {y_z} in {fname} ({s_name}) as a measured zero? "
                            "Explain based on the workbook legend."
                        )
                        ans_z = (
                            f"No. In {s_name}, cell {c_z['cell']} for {col_label} in {y_z} contains `[z]`, which the "
                            "workbook legend defines as not applicable rather than a measured zero."
                        )
                        ev_z_items = [
                            {
                                "source_id": sid,
                                "locator": f"{fname}, {s_name} row 3 and cell {c_z['cell']}",
                                "claim": "Row 3 defines [z] = not applicable and cell contains [z].",
                            }
                        ]
                        target_list.append(
                            _make_record(
                                ex_id=f"{sid}_{s_name}_z_{y_z}_{c_z['col']}",
                                split=split,
                                task_type="shorthand_z",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_z,
                                context_rules=context_rules,
                                evidence_block=ev_block_z,
                                answer_text=ans_z,
                                evidence_items=ev_z_items,
                                expected_numbers=[],
                            )
                        )
                        z_py = (
                            f"Thought: Print the formatted rows, legend, and Notes for {s_name!r} in {fname} using `read_spreadsheet` to check `[z]`.\n"
                            "```python\n"
                            f"print(read_spreadsheet({sid!r}, sheet={s_name!r}, row_filter={y_z!r}))\n"
                            "```"
                        )
                        target_list.append(
                            _make_record(
                                ex_id=f"{sid}_{s_name}_z_step1_{y_z}_{c_z['col']}",
                                split=split,
                                task_type="multiturn_step1_python",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_z,
                                context_rules=context_rules,
                                evidence_block=f"### Source Inventory\n- {sid} ({fname}): ODS workbook sheets={all_sheets[:10]}",
                                answer_text=z_py,
                                evidence_items=[],
                                system_prompt=_CODEACT_SYSTEM_PROMPT,
                                raw_assistant_text=z_py,
                            )
                        )
                        target_list.append(
                            _make_multiturn_step2_record(
                                ex_id=f"{sid}_{s_name}_z_step2_{y_z}_{c_z['col']}",
                                split=split,
                                task_type="multiturn_z_step2",
                                source_id=sid,
                                sheet_or_section=s_name,
                                question=q_z,
                                context_rules=context_rules,
                                inventory_block=f"### Source Inventory\n- {sid} ({fname}): sheet={s_name}",
                                assistant_step1=z_py,
                                observation_text=ev_block_z,
                                thought_step2=f"Cell {c_z['cell']} contains `[z]`, which row 3 defines as not applicable rather than zero.",
                                answer_text=ans_z,
                                evidence_items=ev_z_items,
                                expected_numbers=[],
                            )
                        )
                        break

        # 3. Generate Notes-sheet footnote grounding questions
        if notes_by_num and s_name == next((s for s in all_sheets if s.lower() not in {"cover_sheet", "table_of_contents", "contents", "notes"}), ""):
            for n_num, (n_row, n_text) in list(notes_by_num.items())[:3]:
                if path.name.endswith("bus04ii.ods") and n_num == "4":
                    continue
                if path.name.endswith("bus03.ods") and n_num == "1":
                    continue
                n_split = "val" if int(n_num) % 3 == 0 else "train"
                n_list = val_recs if n_split == "val" else train_recs
                snippet_words = " ".join(n_text.split()[:8])
                q_n = f"According to {fname} Notes, what does note {n_num} clarify regarding `{snippet_words}...`?"
                n_list.append(
                    _make_record(
                        ex_id=f"{sid}_notes_{n_num}",
                        split=n_split,
                        task_type="footnote_grounding",
                        source_id=sid,
                        sheet_or_section="Notes",
                        question=q_n,
                        context_rules=context_rules,
                        evidence_block=f"[{sid} ({fname}) | sheet=Notes]\nNote {n_num} (row {n_row}): {n_text}",
                        answer_text=n_text,
                        evidence_items=[
                            {
                                "source_id": sid,
                                "locator": f"{fname}, Notes, note {n_num}",
                                "claim": n_text[:220],
                            }
                        ],
                        expected_numbers=re.findall(r"\b\d+(?:\.\d+)?\b", n_text)[:3],
                    )
                )

    return train_recs, val_recs


def _extract_doc_examples(sid: str, path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate grounded QA examples from non-ODS train documentation (HTML / SourceGuide)."""
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    fname = path.name.split("__", 1)[-1]
    if path.suffix.lower() in {".html", ".htm"}:
        text = extract_html_text(path)
    else:
        text = path.read_text(encoding="utf-8-sig", errors="replace").lstrip("\ufeff")
    lines = text.splitlines()
    chunk_size = 18
    blocks = []
    for i in range(0, min(len(lines), 450), chunk_size):
        chunk = "\n".join(ln.strip() for ln in lines[i : i + chunk_size] if ln.strip())
        if len(chunk) >= 180:
            blocks.append((i + 1, min(len(lines), i + chunk_size), chunk))

    for idx, (l0, l1, blk) in enumerate(blocks[:14]):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", blk) if len(s.strip()) > 35]
        if not sents:
            continue
        fact = " ".join(sents[:2])
        split = "val" if idx >= 11 else "train"
        target = val_recs if split == "val" else train_recs
        q = f"What does {fname} state about {' '.join(fact.split()[:6])}?"
        target.append(
            _make_record(
                ex_id=f"{sid}_doc_{l0}_{l1}",
                split=split,
                task_type="doc_grounding",
                source_id=sid,
                sheet_or_section=f"lines {l0}-{l1}",
                question=q,
                context_rules="Cite exact line ranges from the source document.",
                evidence_block=f"[{sid} ({fname}) | lines {l0}-{l1}]\n{blk}",
                answer_text=fact,
                evidence_items=[
                    {
                        "source_id": sid,
                        "locator": f"{fname}, lines {l0}-{l1}",
                        "claim": fact[:220],
                    }
                ],
                expected_numbers=re.findall(r"\b\d+(?:\.\d+)?\b", fact)[:3],
            )
        )
    return train_recs, val_recs


def _extract_general_format_routing_examples() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build synthetic multi-format CodeAct trajectories (PDF/CSV/ZIP/JSON/SQLite/GIS/XML/OCR) with zero test data."""
    specs = [
        (
            "demo_pdf",
            "train",
            "SRC_demo_pdf",
            "municipal_report.pdf",
            "PDF report (18 pages)",
            "What baseline percentage change in annual operating cost does the municipal report state?",
            "print(read_pdf('SRC_demo_pdf', start_page=1, end_page=4))",
            "[municipal_report.pdf p.2]\nAnnual maintenance cost fell by 14.20% from 2022 to 2024.",
            "The municipal report states that annual maintenance cost decreased by 14.20% from 2022 to 2024.",
            "municipal_report.pdf, page 2",
            ["14.20"],
        ),
        (
            "demo_csv",
            "train",
            "SRC_demo_csv",
            "station_counts.csv",
            "CSV/TXT cols=['Station_ID', 'Region', 'Daily_Entries']",
            "What is the total Daily_Entries across all stations in the North region?",
            "df = read_csv_smart('SRC_demo_csv', dtype_str=True)\ntotal = to_num(df.loc[df['Region'] == 'North', 'Daily_Entries']).sum()\nprint(f'total={total}')",
            "total=48250",
            "Total Daily_Entries in the North region is 48,250.",
            "station_counts.csv, North rows",
            ["48250"],
        ),
        (
            "demo_zip",
            "train",
            "SRC_demo_zip",
            "transit_feed.zip",
            "ZIP archive: entries=['stops.txt', 'routes.txt', 'trips.txt']",
            "How many routes exist inside transit_feed.zip?",
            "import zipfile\nwith zipfile.ZipFile(FILES['transit_feed.zip']) as zf:\n    df_r = pd.read_csv(zf.open('routes.txt'), dtype=str)\nprint(f'routes={len(df_r)}')",
            "routes=12",
            "The archive transit_feed.zip contains 12 routes in routes.txt.",
            "transit_feed.zip, routes.txt",
            ["12"],
        ),
        (
            "demo_json",
            "train",
            "SRC_demo_json",
            "sensor_meta.json",
            "JSON keys=['network', 'sensors', 'updated_at']",
            "How many active sensors are listed in sensor_meta.json?",
            "data = json.load(open('SRC_demo_json', encoding='utf-8'))\nactive = [s for s in data['sensors'] if s.get('status') == 'active']\nprint(f'active_count={len(active)}')",
            "active_count=19",
            "There are 19 active sensors listed in sensor_meta.json.",
            "sensor_meta.json, sensors list",
            ["19"],
        ),
        (
            "demo_sqlite",
            "train",
            "SRC_demo_db",
            "city_records.sqlite",
            "SQLite table metrics(year INTEGER, district TEXT, trips INTEGER)",
            "What is the sum of trips for Central district in city_records.sqlite?",
            "rows = query_sqlite('SRC_demo_db', \"SELECT SUM(trips) AS total_trips FROM metrics WHERE district = 'Central'\")\nprint(rows)",
            "[{'total_trips': 125400}]",
            "Central district recorded 125,400 trips in city_records.sqlite.",
            "city_records.sqlite, metrics table",
            ["125400"],
        ),
        (
            "demo_geo",
            "train",
            "SRC_demo_geo",
            "zones.geojson",
            "GeoJSON features (Polygon, EPSG:4326) cols=['zone_name', 'population']",
            "What is the total area in square metres and population for District A in zones.geojson?",
            "gdf = gpd.read_file('SRC_demo_geo').to_crs(epsg=3857)\nrow = gdf[gdf['zone_name'] == 'District A'].iloc[0]\nprint(f'pop={row[\"population\"]}')",
            "pop=64200",
            "District A in zones.geojson has a population of 64,200.",
            "zones.geojson, District A feature",
            ["64200"],
        ),
        (
            "demo_xml",
            "val",
            "SRC_demo_xml",
            "schedule.xml",
            "XML root=<PublicationDelivery>, StopPlace tags",
            "How many StopPlace elements are defined in schedule.xml?",
            "tree = ET.parse('SRC_demo_xml')\nstops = tree.getroot().findall('.//{*}StopPlace')\nprint(f'stop_places={len(stops)}')",
            "stop_places=8",
            "The file schedule.xml defines 8 StopPlace elements.",
            "schedule.xml, StopPlace elements",
            ["8"],
        ),
        (
            "demo_img",
            "val",
            "SRC_demo_img",
            "signage.jpg",
            "Image (2400x1800 JPG)",
            "What platform number is shown on signage.jpg?",
            "print(ocr_image('SRC_demo_img', search_query='Platform'))",
            "[{'text': 'Platform 4 Eastbound', 'bbox': [120, 80, 420, 140]}]",
            "Signage in signage.jpg shows Platform 4 Eastbound.",
            "signage.jpg, OCR bbox [120, 80, 420, 140]",
            ["4"],
        ),
    ]
    tr_out: list[dict[str, Any]] = []
    va_out: list[dict[str, Any]] = []
    rules = "Inspect the exact file format cleanly; report verified figures accurately."
    for key, split, sid, fname, inv_desc, q, py_code, obs_txt, ans_txt, loc, exp_nums in specs:
        target = va_out if split == "val" else tr_out
        inv = f"### Source Inventory\n- {sid} ({fname}): {inv_desc}"
        step1_txt = f"Thought: Inspect {fname} using the appropriate reader for `{Path(fname).suffix}` files and print the result.\n```python\n{py_code}\n```"
        target.append(
            _make_record(
                ex_id=f"{sid}_{key}_step1",
                split=split,
                task_type="multiturn_step1_python",
                source_id=sid,
                sheet_or_section=fname,
                question=q,
                context_rules=rules,
                evidence_block=inv,
                answer_text=step1_txt,
                evidence_items=[],
                system_prompt=_CODEACT_SYSTEM_PROMPT,
                raw_assistant_text=step1_txt,
            )
        )
        target.append(
            _make_multiturn_step2_record(
                ex_id=f"{sid}_{key}_step2",
                split=split,
                task_type="multiturn_step2_answer",
                source_id=sid,
                sheet_or_section=fname,
                question=q,
                context_rules=rules,
                inventory_block=inv,
                assistant_step1=step1_txt,
                observation_text=obs_txt,
                thought_step2=f"Verified answer directly from {fname} Python output.",
                answer_text=ans_txt,
                evidence_items=[{"source_id": sid, "locator": loc, "claim": ans_txt}],
                expected_numbers=exp_nums,
            )
        )
    return tr_out, va_out


def _extract_error_recovery_examples() -> list[dict[str, Any]]:
    """Teach recovery when read_ods_df is wrongly called on PDF/TXT/CSV/ZIP/JSON files (zero test data)."""
    recoveries = [
        (
            "rec_pdf",
            "SRC_demo_pdf",
            "municipal_report.pdf",
            "What baseline reduction percentage is reported in municipal_report.pdf?",
            "df = read_ods_df('SRC_demo_pdf', 'Table1')",
            "[STDERR]\nValueError: municipal_report.pdf has suffix '.pdf', not '.ods'. Use read_pdf(...) for PDF...",
            "Thought: municipal_report.pdf is a PDF, not an .ods spreadsheet. Use `read_pdf` to read its pages.",
            "print(read_pdf('SRC_demo_pdf', start_page=1, end_page=4))",
        ),
        (
            "rec_gtfs_txt",
            "SRC_demo_stops",
            "stops.txt",
            "What are the coordinates and location_type of Stop 402 in stops.txt?",
            "df = read_ods_df('SRC_demo_stops', 'stops.txt')",
            "[STDERR]\nValueError: stops.txt has suffix '.txt', not '.ods'. Use read_csv_smart(...) for CSV/TXT...",
            "Thought: stops.txt is a CSV/TXT GTFS table, not an .ods workbook. Use `read_csv_smart` with `dtype_str=True`.",
            "df = read_csv_smart('SRC_demo_stops', dtype_str=True)\nprint(df[df['stop_id'] == '402'].to_dict(orient='records'))",
        ),
        (
            "rec_zip",
            "SRC_demo_zip",
            "transit_feed.zip",
            "Inspect trips.txt inside transit_feed.zip and count distinct routes.",
            "df = read_ods_df('SRC_demo_zip')",
            "[STDERR]\nValueError: transit_feed.zip has suffix '.zip', not '.ods'. Use zipfile.ZipFile(...) for ZIP...",
            "Thought: transit_feed.zip is a ZIP archive, not an .ods workbook. Open it with `zipfile.ZipFile`.",
            "import zipfile\nwith zipfile.ZipFile(FILES['transit_feed.zip']) as zf:\n    df = pd.read_csv(zf.open('trips.txt'), dtype=str)\nprint(df['route_id'].nunique())",
        ),
        (
            "rec_sqlite",
            "SRC_demo_db",
            "city_records.sqlite",
            "Count total trips per district in city_records.sqlite.",
            "df = read_ods_df('SRC_demo_db', 'metrics')",
            "[STDERR]\nValueError: city_records.sqlite has suffix '.sqlite', not '.ods'. Use query_sqlite(...) for SQLite...",
            "Thought: city_records.sqlite is a SQLite database. Query it read-only with `query_sqlite`.",
            "print(query_sqlite('SRC_demo_db', 'SELECT district, SUM(trips) AS total FROM metrics GROUP BY district'))",
        ),
    ]
    out: list[dict[str, Any]] = []
    for key, sid, fname, q, bad_py, err_obs, good_thought, good_py in recoveries:
        user1 = (
            f"### Source Inventory\n- {sid} ({fname}): municipal source file\n\n"
            f"Question: {q}\nContext / Rules: Use the matching reader for {Path(fname).suffix} files.\n\n"
            "Emit ONE action block now (` ```python ` using `df = read_ods_df(...)`, `read_csv_smart(...)`, `read_pdf(...)`, or ` ```answer `)."
        )
        asst1 = f"```python\n{bad_py}\n```"
        user2 = f"Observation:\n{err_obs}\n\n[NEXT STEP: Switch immediately to the correct reader for `{Path(fname).suffix}`.]"
        asst2 = f"{good_thought}\n```python\n{good_py}\n```"
        out.append({
            "id": f"{sid}_{key}_recover",
            "split": "train",
            "task_type": "multiturn_step1_python",
            "source_id": sid,
            "sheet": fname,
            "prompt": [
                {"role": "system", "content": _CODEACT_SYSTEM_PROMPT},
                {"role": "user", "content": user1},
                {"role": "assistant", "content": asst1},
                {"role": "user", "content": user2},
            ],
            "completion": [{"role": "assistant", "content": asst2}],
            "meta": {"expected_answer": asst2, "expected_evidence": [], "expected_numbers": [], "question": q},
        })
    return out


def prepare_datasets(
    *,
    train_csv: Path,
    train_sources_dir: Path,
    output_dir: Path,
    seed: int = 42,
    max_train_examples: int = 260,
    max_val_examples: int = 48,
) -> PreparedDatasets:
    """Build strictly leak-free SFT train/val sets from train/sources + unseen gold benchmark from train.csv."""
    assert_train_only_path(train_csv)
    assert_train_only_path(train_sources_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    reg = SourceRegistry(train_sources_dir)
    rng = random.Random(seed)

    # 1. Held-out official gold benchmark from train.csv (strictly NOT included in SFT weights)
    gold_rows: list[dict[str, Any]] = []
    with train_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gold_rows.append({
                "id": row["ID"],
                "case_id": row["Case_ID"],
                "domain": row["Domain"],
                "question": row["Question"],
                "context": row["Context"],
                "source_ids": json.loads(row["Source_IDs"]),
                "ref_answer": row["Answer"],
                "ref_evidence": json.loads(row["Evidence"]),
            })

    # 2. Deterministic grounded SFT & Val pairs from by_domain/train/transport/sources/
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for item in reg.all_items():
        assert_train_only_path(item.path)
        if item.ext == ".ods":
            tr_r, va_r = _extract_ods_examples(sid=item.source_id, path=item.path, rng=rng)
            train_records.extend(tr_r)
            val_records.extend(va_r)
        elif item.ext in {".html", ".htm", ".txt", ".md"}:
            tr_r, va_r = _extract_doc_examples(sid=item.source_id, path=item.path)
            train_records.extend(tr_r)
            val_records.extend(va_r)

    # Balance ODS-heavy tasks (~12 each) vs non-ODS formats & error recovery so the model stays format-agnostic
    z_tasks = {"shorthand_z", "multiturn_z_step2"}
    ods_by_type: dict[str, list[dict[str, Any]]] = {}
    other_tr: list[dict[str, Any]] = []
    for r in train_records:
        tt = r["task_type"]
        if tt in z_tasks or "_z_" in r["id"]:
            ods_by_type.setdefault("_z", []).append(r)
        elif tt in {"pct_change", "ratio_percentage", "multiturn_step1_python", "multiturn_step2_answer"}:
            ods_by_type.setdefault(tt, []).append(r)
        else:
            other_tr.append(r)
    balanced_ods: list[dict[str, Any]] = []
    for tt, bucket in ods_by_type.items():
        rng.shuffle(bucket)
        cap = 4 if tt == "_z" else 14
        balanced_ods.extend(bucket[:cap])
    train_records = other_tr + balanced_ods

    fmt_tr, fmt_va = _extract_general_format_routing_examples()
    train_records.extend(fmt_tr)
    train_records.extend(_extract_error_recovery_examples())
    val_records.extend(fmt_va)

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    train_records = train_records[:max_train_examples]
    val_records = val_records[:max_val_examples]

    train_jsonl = output_dir / "sft_train.jsonl"
    val_jsonl = output_dir / "sft_val.jsonl"
    gold_jsonl = output_dir / "gold_train_benchmark.jsonl"
    manifest_json = output_dir / "dataset_manifest.json"

    for p, recs in [(train_jsonl, train_records), (val_jsonl, val_records), (gold_jsonl, gold_rows)]:
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    task_counts_tr: dict[str, int] = {}
    for r in train_records:
        task_counts_tr[r["task_type"]] = task_counts_tr.get(r["task_type"], 0) + 1
    task_counts_va: dict[str, int] = {}
    for r in val_records:
        task_counts_va[r["task_type"]] = task_counts_va.get(r["task_type"], 0) + 1

    stats = {
        "train_csv_rows_held_out_as_gold": len(gold_rows),
        "sft_train_examples": len(train_records),
        "sft_val_examples": len(val_records),
        "val_reserved_sheets": sorted(_VAL_SHEETS),
        "held_out_gold_keys": [list(k) for k in sorted(_HELD_OUT_GOLD_KEYS)],
        "train_task_breakdown": task_counts_tr,
        "val_task_breakdown": task_counts_va,
        "test_data_used_in_training": False,
    }
    manifest_json.write_text(json.dumps(stats, indent=2), encoding="utf-8", newline="\n")
    return PreparedDatasets(
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        gold_jsonl=gold_jsonl,
        manifest_json=manifest_json,
        num_train=len(train_records),
        num_val=len(val_records),
        num_gold=len(gold_rows),
        stats=stats,
    )
