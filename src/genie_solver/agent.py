"""Budgeted CodeAct 3B agent for evidence-grounded municipal QA."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

from genie_solver.config import BudgetExceededError, QuestionBudget, SolverConfig
from genie_solver.doc_tools import (
    ocr_image_tiles,
    read_pdf_pages,
    read_text_lines,
    search_text_sources,
)
from genie_solver.sandbox_exec import PythonSandbox
from genie_solver.sources import SourceItem, build_case_briefing
from genie_solver.tabular_tools import read_spreadsheet_formatted

_SYSTEM_PROMPT = """You are a rigorous municipal data analyst answering questions strictly from provided local files.

How to act:
In each turn, write a short Thought (1-2 sentences) followed by EXACTLY ONE fenced block: either ` ```python ` OR ` ```answer `.

1. Run Python (` ```python `) for ALL file inspection, searching, reading tables/PDFs/HTML/images, and calculations:
Available objects & helpers inside ` ```python ` (ALWAYS `print(...)` what you want to read!):
- `FILES['name.ext']` or `SOURCES['SRC_...']` (or pass `'name.ext'` / `'SRC_...'` directly)
- Spreadsheets (ODS/XLSX):
  - `print(read_spreadsheet('file.ods', sheet='...', row_filter='2019,2025'))` (prints headers, rows, and matching `Notes` footnotes!)
  - `print(list_sheets('file.ods'))`
  - `df = read_ods_df('file.ods', sheet='...')` (uses visible formatted text & auto-detects headers; use `to_num(df['col'])` to convert comma-formatted strings like `'2,478'` to numbers, coercing `'[z]'` to `NaN`!)
  - Also preloaded: `read_ods_cells(...)`, `read_xlsx_cells(...)`, `pd`, `np`, `duckdb`
- CSV / GTFS / SQLite / Geospatial / Docs / Images:
  - `df = read_csv_smart('file.csv', dtype_str=True)`
  - `load_gtfs_table('stops.txt', 'stops.txt')`, `gtfs_time_to_seconds`, `seconds_to_gtfs_time`, `query_sqlite('db.sqlite', 'SELECT ...')`
  - `print(search_sources('keywords', top_k=6))`
  - `print(read_pdf('doc.pdf', start_page=1, end_page=4))`, `print(read_text('page.html', start_line=1, end_line=120))`
  - `print(ocr_image('img.jpg', search_query='...'))`
  - Geospatial: `WGS84_GEOD`, `wgs84_distance_m`, `wgs84_raster_row_areas_m2`, `rasterio`, `gpd`, `laspy`, `shapely`, `pyproj`, `ET`, `BeautifulSoup`

2. Submit final verified answer (` ```answer `, ONLY after verifying real `print(...)` outputs):
```answer
{
  "answer": "Concise, complete natural English answer directly addressing EVERY part of the question.",
  "evidence": [
    {"source_id": "SRC_...", "locator": "sheet/cell/page/line/note", "claim": "Exact supported fact"}
  ]
}
```

Strict Analytical Rules:
- NEVER print hardcoded numbers or prose summaries without calling a real file reader (`read_spreadsheet`, `read_ods_df`, `read_csv_smart`, `read_pdf`, `search_sources`, etc.) FIRST!
- `read_spreadsheet(...)` returns formatted TEXT (`print(read_spreadsheet(...))`), NOT a DataFrame. NEVER assign `df = read_spreadsheet(...)`! For pandas filtering/math ALWAYS use `df = read_ods_df('file.ods', 'Sheet1')` indexed by HEADER NAMES like `'England'` / `'London'` (NEVER Excel cell refs like `'E8'` or `'H8'`). Example: `val = to_num(df.loc[df.iloc[:,0].astype(str)=='2025', 'England'].iloc[0])`.
- Pick tables whose EXACT title & units (`A7:` e.g. billions vs millions, passenger journeys vs operating revenue vs concessionary) match the question; check ALL relevant `Initial Keyword Search Hits` including `Notes` sheets.
- Read `Notes` sheets and shorthand legends: `[z]` means NOT APPLICABLE, never zero! Answer Yes/No questions clearly ("Yes." / "No.") with explanation.
- Distinguish `"compare X with Y as a percentage"` (`X / Y * 100`) from `"percentage change"` (`(X - Y) / Y * 100`). Keep intermediates unrounded; format percentages/pp changes to 2 decimals unless asked otherwise.
- When citing evidence, include exact `SRC_...`, sheet, cell range/coordinates, and Note number (e.g. `Notes, note 4`). Only cite `SRC_...` IDs from the Source Inventory."""

_FINAL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "locator": {"type": "string"},
                    "claim": {"type": "string"},
                },
                "required": ["source_id", "locator", "claim"],
            },
        },
    },
    "required": ["answer", "evidence"],
}

_QUANT_CUES_RE = re.compile(
    r"\b(calculate|percentage|percent|ratio|average|compare|estimate|how many|how much|total|difference|distance|area|count|earliest|latest|duration|what share|percentage share|rate|mean|median|percentile)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class EvidenceItem:
    source_id: str
    locator: str
    claim: str


@dataclass(slots=True)
class QuestionResult:
    question_id: str
    case_id: str
    answer: str
    evidence: list[EvidenceItem]
    calls_used: int
    generated_tokens: int
    prompt_tokens: int
    elapsed_s: float
    trace: list[dict[str, Any]] = field(default_factory=list)


class QuestionSolver:
    """Solves single questions using a <=3B HF generative backend + deterministic tools."""

    def __init__(
        self,
        config: SolverConfig,
        *,
        client: Any = None,
        reranker_model_id: str | None = None,
    ) -> None:
        if client is None:
            raise ValueError("An HFGenerativeClient or compatible chat client must be provided.")
        self.config = config
        self.client = client
        self.reranker_model_id = reranker_model_id

    def solve(
        self,
        *,
        question_id: str,
        case_id: str,
        question: str,
        context: str,
        source_items: list[SourceItem],
    ) -> QuestionResult:
        """Run budgeted CodeAct loop for one question and return verified QuestionResult."""
        budget = QuestionBudget(
            max_calls=self.config.max_calls_per_question,
            max_generated_tokens=self.config.max_generated_tokens_per_question,
        )
        query_terms = re.findall(r"[A-Za-z0-9]{3,}", question)
        sandbox = PythonSandbox(
            source_items,
            timeout_s=self.config.python_timeout_s,
            max_output_chars=self.config.max_tool_output_chars,
            query_terms=query_terms,
        )
        briefing = build_case_briefing(
            source_items,
            query=question,
            max_chars=self.config.max_briefing_chars,
            reranker_model_id=self.reranker_model_id,
        )
        page_map = self._load_page_map(source_items)
        by_id = {it.source_id: it for it in source_items}
        by_name = {it.filename: it for it in source_items}

        user_prompt = (
            f"{briefing}\n\n"
            f"Question ID: {question_id}\n"
            f"Case ID: {case_id}\n"
            f"Question: {question}\n"
            f"Context / Rules: {context}\n\n"
            "Emit ONE action block now (` ```python ` using `df = read_ods_df(...)` or `print(read_spreadsheet(...))`, or ` ```answer ` once verified)."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        trace: list[dict[str, Any]] = []
        final_payload: dict[str, Any] | None = None
        saw_tool_output = False
        saw_python_calc = False
        did_self_verify = False
        needs_quant = bool(_QUANT_CUES_RE.search(question))
        executed_sigs: set[str] = set()
        failed_sigs: set[str] = set()
        consecutive_errors = 0
        last_error_summary = ""
        observed_texts: list[str] = [question, context, briefing]

        while budget.can_call():
            if budget.remaining_calls <= 1 or budget.remaining_generated_tokens < 900:
                break

            temp_override = None
            if consecutive_errors == 1:
                temp_override = 0.35
            elif consecutive_errors >= 2:
                temp_override = 0.65
            try:
                compacted = self._compact_messages(messages)
                resp = self.client.chat(
                    compacted,
                    budget=budget,
                    temperature_override=temp_override,
                    stop=["\nObservation:", "\nObservation\n"],
                )
            except BudgetExceededError:
                break

            content = (resp.get("message", {}).get("content") or "").strip()
            trace.append({"call": budget.calls_used, "content_preview": content[:450]})
            if not content:
                consecutive_errors += 1
                messages.append({
                    "role": "user",
                    "content": "Empty reply. Emit ONE fenced ` ```python ` (with `print(...)`) or ` ```answer ` block.",
                })
                continue

            messages.append({"role": "assistant", "content": content})
            action = self._parse_action_block(content)
            if action is None:
                consecutive_errors += 1
                messages.append({
                    "role": "user",
                    "content": (
                        "Observation: No valid action block found. Emit ONE fenced block: "
                        "` ```python ... ``` ` (with `print(...)`) or ` ```answer {...} ``` `."
                    ),
                })
                continue

            kind, payload = action
            if kind == "answer":
                rejection = self._check_answer_gates(
                    payload=payload,
                    saw_tool_output=saw_tool_output,
                    needs_quant=needs_quant,
                    saw_python_calc=saw_python_calc,
                    did_self_verify=did_self_verify,
                    observed_texts=observed_texts,
                    remaining_calls=budget.remaining_calls,
                )
                if rejection is not None:
                    if rejection.startswith("Observation: [SELF-CHECK"):
                        did_self_verify = True
                    messages.append({"role": "user", "content": rejection})
                    continue
                final_payload = payload
                break

            if kind == "python":
                tool_name = "run_python"
                args: dict[str, Any] = {"code": str(payload)}
                norm_code = "\n".join(
                    ln.rstrip()
                    for ln in str(payload).splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ).strip() or str(payload).strip()
                sig = f"run_python:{norm_code}"
            else:
                tool_name = str(payload.get("name", ""))
                raw_args = payload.get("args") or payload.get("arguments") or {}
                args = raw_args if isinstance(raw_args, dict) else {}
                sig = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"

            if sig in failed_sigs or sig in executed_sigs:
                consecutive_errors += 1
                read_files = sorted(sandbox.files_accessed)
                unread_files = [it.filename for it in source_items if it.filename not in sandbox.files_accessed]
                if sig in failed_sigs:
                    obs = (
                        "[ERROR: REPEATED FAILING CODE BLOCKED] Change your approach completely! "
                        + (f"Previous failure: {last_error_summary} | " if last_error_summary else "")
                        + f"Available files: {[it.filename for it in source_items[:8]]}."
                    )
                elif needs_quant and not saw_python_calc:
                    obs = (
                        f"[ALREADY EXECUTED] Stop re-reading that sheet! Files already read: {read_files}. "
                        f"Other unread files: {unread_files[:6]}. "
                        "Now load the exact data table(s) using `df = read_ods_df('file.ods', 'sheet')` (or `read_csv_smart`), "
                        "compute the answer with `to_num(...)`, and `print(...)` the computed numbers!"
                    )
                else:
                    obs = (
                        f"[ALREADY EXECUTED] Stop repeating that exact call! Files already read: {read_files}. "
                        f"Unread files: {unread_files[:6]}. Inspect a DIFFERENT needed file or emit ` ```answer {{...}} ``` ` now."
                    )
            else:
                obs = self._dispatch_tool(
                    name=tool_name,
                    args=args,
                    sandbox=sandbox,
                    source_items=source_items,
                    by_id=by_id,
                    by_name=by_name,
                    page_map=page_map,
                    query_terms=query_terms,
                )
                is_error = obs.startswith("[ERROR]") or "[STDERR]" in obs
                is_empty = obs.startswith("[NO STDOUT]") or obs.startswith("[OK] Executed with no stdout.")
                no_source_yet = (
                    tool_name == "run_python"
                    and not sandbox.files_accessed
                    and not sandbox.last_call_did_search
                )
                if no_source_yet and not is_error:
                    consecutive_errors += 1
                    obs = (
                        "[NO SOURCE READ] Your Python code printed hardcoded text/comments WITHOUT opening or searching ANY source file! "
                        f"You MUST inspect real files first using `print(read_spreadsheet(...))`, `read_ods_df(...)`, `read_csv_smart(...)`, `read_pdf(...)`, or `search_sources(...)`. "
                        f"Available files: {[it.filename for it in source_items[:8]]}."
                    )
                elif is_error:
                    failed_sigs.add(sig)
                    consecutive_errors += 1
                    err_lines = [ln for ln in obs.splitlines() if ln.strip() and not ln.startswith("  File ")]
                    last_error_summary = " / ".join(err_lines[-3:])[:280]
                elif is_empty:
                    consecutive_errors += 1
                else:
                    executed_sigs.add(sig)
                    saw_tool_output = True
                    consecutive_errors = 0
                    observed_texts.append(obs)
                    if tool_name == "run_python" and not self._is_pure_read_code(args["code"]):
                        saw_python_calc = True

            trace.append({"tool": tool_name, "args": args, "output_preview": str(obs)[:550]})
            trailer = ""
            if consecutive_errors == 0:
                if needs_quant and not saw_python_calc:
                    trailer = (
                        "\n\n[NEXT STEP: Do NOT re-run the same call. Next, compute exact figures in Python "
                        "using `df = read_ods_df(...)` + `to_num(...)` and `print(...)` them, or inspect a different needed file.]"
                    )
                else:
                    trailer = (
                        "\n\n[NEXT STEP: Do NOT re-run the same call. Verify exact requested columns/groupings, `[z]`/`Notes` definitions, "
                        "and units; if all verified, emit ` ```answer {...} ``` ` now.]"
                    )
            messages.append({"role": "user", "content": f"Observation:\n{obs}{trailer}"})
            if consecutive_errors >= 3 or (budget.calls_used >= 4 and not saw_tool_output):
                break

        if final_payload is None and budget.can_call():
            final_payload = self._synthesize_structured_json(messages, budget, source_items)

        if final_payload is None:
            final_payload = {
                "answer": "Insufficient verified computation within budget to produce a complete answer.",
                "evidence": [],
            }

        answer_text, evidence_list = self._normalize_final_output(final_payload, source_items)
        return QuestionResult(
            question_id=question_id,
            case_id=case_id,
            answer=answer_text,
            evidence=evidence_list,
            calls_used=budget.calls_used,
            generated_tokens=budget.generated_tokens,
            prompt_tokens=budget.prompt_tokens,
            elapsed_s=round(budget.elapsed_s, 2),
            trace=trace,
        )

    def _check_answer_gates(
        self,
        *,
        payload: dict[str, Any],
        saw_tool_output: bool,
        needs_quant: bool,
        saw_python_calc: bool,
        did_self_verify: bool,
        observed_texts: list[str],
        remaining_calls: int,
    ) -> str | None:
        if not saw_tool_output and remaining_calls >= max(1, self.config.max_calls_per_question - 2):
            return "Observation: [REJECTED] You have not inspected/verified any real source file yet. Read actual source files in ` ```python ` first."
        if needs_quant and not saw_python_calc and remaining_calls >= max(2, self.config.max_calls_per_question - 3):
            return (
                "Observation: [VERIFY WITH PYTHON] You only read tables so far without computing the numbers in Python! "
                "Write a short ` ```python ` calculation using `df = read_ods_df(...)` + `to_num(...)` (or `read_csv_smart(...)`) "
                "to extract the exact numbers, compute the answer, and `print(...)` it before emitting ` ```answer `."
            )
        ungrounded = self._find_ungrounded_numbers(str(payload.get("answer", "")), observed_texts)
        if ungrounded and remaining_calls >= 1:
            return (
                f"Observation: [GROUNDING ERROR] Number(s) {ungrounded} in your answer never appeared in any file output! "
                "Never invent or guess numbers—extract values via `read_ods_df` / `read_spreadsheet`, compute in ` ```python `, and `print(...)` them."
            )
        if not did_self_verify and remaining_calls > 4 and not saw_python_calc:
            return (
                "Observation: [SELF-CHECK BEFORE FINALIZING] Verify all 3 checks before re-submitting ` ```answer `:\n"
                "1. Are every number, unit (millions vs billions, occupancy vs journeys), and column header verified from printed outputs?\n"
                "2. Do formulas match exact question wording (`compare X with Y as %` = X/Y*100 vs `% change` = (X-Y)/Y*100)?\n"
                "3. Did you check relevant `Notes` footnotes / special symbols (`[z]` = not applicable, NOT zero) and cite exact `SRC_*` + sheet/cell/note?\n"
                "If anything is missing or wrong, run a ` ```python ` check now; otherwise emit the final ` ```answer ` block."
            )
        return None

    @staticmethod
    def _is_pure_read_code(code: str) -> bool:
        """Return True when code only prints inspection tools (`read_spreadsheet`, etc.) with zero data math."""
        read_only_funcs = {"print", "read_spreadsheet", "list_sheets", "search_sources", "read_pdf", "read_text", "ocr_image"}
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.For, ast.While, ast.BinOp, ast.ListComp, ast.Subscript)):
                return False
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name and name not in read_only_funcs:
                    return False
        return True

    @staticmethod
    def _parse_action_block(content: str) -> tuple[str, Any] | None:
        """Extract executable action block cleanly, preferring runnable python/tool over unexecuted answer guesses."""
        candidates: list[tuple[int, str, Any]] = []

        for py_m in re.finditer(r"```python\s*(.*?)```", content, re.DOTALL | re.IGNORECASE):
            code = py_m.group(1).strip()
            has_stmt = any(ln.strip() and not ln.strip().startswith("#") for ln in code.splitlines())
            if code and has_stmt:
                if code.startswith("{") and code.endswith("}"):
                    for parser in (json.loads, ast.literal_eval):
                        try:
                            obj = parser(code)
                            if isinstance(obj, dict) and "answer" in obj:
                                candidates.append((py_m.start(), "answer", obj))
                                code = ""
                                break
                        except Exception:
                            pass
                    if not code:
                        continue
                candidates.append((py_m.start(), "python", code))

        for tool_m in re.finditer(r"```tool\s*(\{.*?\})\s*```", content, re.DOTALL | re.IGNORECASE):
            try:
                obj = json.loads(tool_m.group(1))
                if isinstance(obj, dict) and "name" in obj:
                    candidates.append((tool_m.start(), "tool", obj))
            except json.JSONDecodeError:
                pass

        for ans_m in re.finditer(r"```(?:answer|json)\s*(\{.*?\})\s*```", content, re.DOTALL | re.IGNORECASE):
            try:
                obj = json.loads(ans_m.group(1))
                if isinstance(obj, dict) and "answer" in obj:
                    candidates.append((ans_m.start(), "answer", obj))
                elif isinstance(obj, dict) and "name" in obj:
                    candidates.append((ans_m.start(), "tool", obj))
            except json.JSONDecodeError:
                pass

        if candidates:
            exec_cands = [c for c in candidates if c[1] in {"python", "tool"}]
            if exec_cands:
                exec_cands.sort(key=lambda c: c[0])
                _, kind, payload = exec_cands[0]
                return (kind, payload)
            candidates.sort(key=lambda c: c[0])
            _, kind, payload = candidates[0]
            return (kind, payload)

        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and "answer" in obj:
                    return ("answer", obj)
                if isinstance(obj, dict) and "name" in obj:
                    return ("tool", obj)
            except json.JSONDecodeError:
                pass
        tail_json = re.search(
            r"(?:```(?:answer|json)|#\s*answer|answer\s*:)\s*(\{.*\})\s*(?:```)?\s*$",
            stripped,
            re.DOTALL | re.IGNORECASE,
        )
        if not tail_json:
            tail_json = re.search(r"(\{\s*\"answer\"\s*:.*\})\s*$", stripped, re.DOTALL)
        if tail_json:
            try:
                obj = json.loads(tail_json.group(1))
                if isinstance(obj, dict) and "answer" in obj:
                    return ("answer", obj)
            except json.JSONDecodeError:
                pass
        return None

    @staticmethod
    def _find_ungrounded_numbers(answer: str, observed_texts: list[str]) -> list[str]:
        """Return multi-digit/decimal numbers in answer that never appeared in observed tool outputs."""
        corpus = "\n".join(observed_texts)
        corpus_clean = corpus.replace(",", "")
        corpus_floats: list[float] = []
        for m in re.findall(r"-?\d+(?:\.\d+)?", corpus_clean):
            try:
                corpus_floats.append(float(m))
            except ValueError:
                pass

        missing: list[str] = []
        for raw_num in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", answer):
            norm = raw_num.replace(",", "")
            if len(norm) == 1 and "." not in norm:
                continue
            if norm in corpus_clean:
                continue
            try:
                val = float(norm)
                if any(abs(val - cf) <= 0.015 for cf in corpus_floats):
                    continue
            except ValueError:
                pass
            missing.append(raw_num)
        return missing[:5]

    @staticmethod
    def _compact_messages(messages: list[dict[str, Any]], max_chars: int = 12000) -> list[dict[str, Any]]:
        """Drop redundant failed/blocked pairs cleanly, keeping recent context well within 4608 tokens."""
        out: list[dict[str, Any]] = []
        keep_from = max(2, len(messages) - 4)
        err_seen = 0
        i = 0
        while i < len(messages):
            if (
                2 <= i < keep_from - 1
                and messages[i].get("role") == "assistant"
                and messages[i + 1].get("role") == "user"
            ):
                u_content = str(messages[i + 1].get("content", ""))
                if any(
                    tag in u_content
                    for tag in ("[ERROR: REPEATED FAILING", "[ALREADY EXECUTED]", "[NO STDOUT]", "[NO SOURCE READ]", "[STDERR]")
                ):
                    err_seen += 1
                    # Keep the first occurrence of an error so the model remembers what failed; prune older duplicates
                    if err_seen > 1:
                        i += 2
                        continue
            out.append(messages[i])
            i += 1

        total = sum(len(str(m.get("content", ""))) for m in out)
        if total <= max_chars or len(out) <= 8:
            return out
        compacted: list[dict[str, Any]] = []
        cutoff = len(out) - 6
        for idx, m in enumerate(out):
            c = str(m.get("content", ""))
            if 2 <= idx < cutoff and m.get("role") == "user" and c.startswith("Observation:") and len(c) > 1500:
                compacted.append({**m, "content": c[:1400] + "\n...[older observation compacted]..."})
                continue
            compacted.append(m)
        return compacted

    def _synthesize_structured_json(
        self,
        messages: list[dict[str, Any]],
        budget: QuestionBudget,
        source_items: list[SourceItem],
    ) -> dict[str, Any] | None:
        valid_ids = ", ".join(f"{it.source_id} ({it.filename})" for it in source_items)
        # Keep system prompt + initial question/Step-0 briefing + valid non-error observations cleanly
        clean_msgs: list[dict[str, Any]] = list(messages[:2])
        err_tags = ("[ERROR: REPEATED FAILING", "[ALREADY EXECUTED]", "[NO STDOUT]", "[NO SOURCE READ]", "[STDERR]", "[ERROR]")
        i = 2
        while i < len(messages) - 1:
            u_msg = messages[i + 1]
            u_txt = str(u_msg.get("content", ""))
            if not any(tag in u_txt for tag in err_tags):
                clean_msgs.extend([messages[i], u_msg])
            i += 2
        synth_messages = self._compact_messages(clean_msgs) + [
            {
                "role": "user",
                "content": (
                    "Synthesize the final answer ONLY from the retrieved context and valid Observations above as strict JSON "
                    "matching keys `answer` (clear natural English, no markdown headers) and "
                    "`evidence` (array of `{source_id, locator, claim}`). "
                    f"Valid `source_id` values: {valid_ids}."
                ),
            }
        ]
        try:
            resp = self.client.chat(synth_messages, budget=budget, format_schema=_FINAL_JSON_SCHEMA)
            txt = (resp.get("message", {}).get("content") or "").strip()
            for pat in (
                r"```(?:answer|json)\s*(\{.*\})\s*```",
                r"(\{\s*\"answer\".*\})",
            ):
                m = re.search(pat, txt, re.DOTALL | re.IGNORECASE)
                if m:
                    try:
                        obj = json.loads(m.group(1))
                        if isinstance(obj, dict) and "answer" in obj:
                            return obj
                    except Exception:
                        pass
            return json.loads(txt)
        except Exception:
            return None

    def _dispatch_tool(
        self,
        *,
        name: str,
        args: dict[str, Any],
        sandbox: PythonSandbox,
        source_items: list[SourceItem],
        by_id: dict[str, SourceItem],
        by_name: dict[str, SourceItem],
        page_map: dict[str, Any] | None,
        query_terms: list[str] | None = None,
    ) -> str:
        try:
            if name == "run_python":
                code_str = args.get("code")
                if not isinstance(code_str, str) or not code_str.strip():
                    return "[ERROR] `run_python` requires a non-empty `code` string."
                return sandbox.run(code_str)

            if name == "search_sources":
                query = str(args.get("query", ""))
                top_k = int(args.get("top_k") or 6)
                src_dicts = [{"source_id": it.source_id, "path": str(it.path)} for it in source_items]
                hits = search_text_sources(query, src_dicts, top_k=top_k)
                return json.dumps(hits, ensure_ascii=False, indent=2)

            sid = self._resolve_sid(str(args.get("source_id", "")), by_id, by_name)
            if sid is None:
                return f"[ERROR] Unknown source_id {args.get('source_id')!r}. Valid IDs: {list(by_id)}"
            item = by_id[sid]

            if name == "read_pdf":
                return read_pdf_pages(
                    item.path,
                    start_page=int(args.get("start_page") or 1),
                    end_page=int(args.get("end_page") or 4),
                    page_map=page_map,
                )

            if name == "read_text":
                return read_text_lines(
                    item.path,
                    start_line=int(args.get("start_line") or 1),
                    end_line=int(args.get("end_line") or 120),
                )

            if name == "read_spreadsheet":
                return read_spreadsheet_formatted(
                    item.path,
                    sheet=args.get("sheet"),
                    cell_range=args.get("cell_range"),
                    row_filter=args.get("row_filter"),
                    query_terms=query_terms,
                )

            if name == "ocr_image":
                crop = args.get("crop_box")
                crop_tup = tuple(int(v) for v in crop) if isinstance(crop, list) and len(crop) == 4 else None
                res = ocr_image_tiles(
                    item.path,
                    crop_box=crop_tup,  # type: ignore[arg-type]
                    search_query=args.get("search_query"),
                )
                txt = json.dumps(res, ensure_ascii=False)
                if len(txt) > self.config.max_tool_output_chars:
                    return txt[: self.config.max_tool_output_chars] + "... [truncated; pass search_query or crop_box]"
                return txt

            return f"[ERROR] Unknown tool {name!r}"
        except Exception as exc:  # noqa: BLE001
            return f"[ERROR] Tool {name} failed: {exc}"

    @staticmethod
    def _resolve_sid(
        raw_sid: str,
        by_id: dict[str, SourceItem],
        by_name: dict[str, SourceItem],
    ) -> str | None:
        s = raw_sid.strip()
        if s in by_id:
            return s
        if "__" in s:
            prefix = s.split("__", 1)[0]
            if prefix in by_id:
                return prefix
        if s in by_name:
            return by_name[s].source_id
        for it in by_id.values():
            if it.filename.lower() == s.lower() or s.lower() in it.filename.lower():
                return it.source_id
        return None

    @staticmethod
    def _load_page_map(source_items: list[SourceItem]) -> dict[str, Any] | None:
        for it in source_items:
            if "pagemap" in it.filename.lower() and it.ext == ".json":
                try:
                    return json.loads(it.path.read_text(encoding="utf-8-sig"))
                except Exception:
                    return None
        return None

    def _normalize_final_output(
        self,
        payload: dict[str, Any],
        source_items: list[SourceItem],
    ) -> tuple[str, list[EvidenceItem]]:
        by_id = {it.source_id: it for it in source_items}
        by_name = {it.filename: it for it in source_items}

        raw_ans = str(payload.get("answer") or "").strip()
        raw_ans = re.sub(r"\s+", " ", raw_ans).strip()
        if not raw_ans:
            raw_ans = "Unable to verify a complete answer from the provided sources."

        normalized_ev: list[EvidenceItem] = []
        for ev in payload.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            sid = self._resolve_sid(str(ev.get("source_id") or ""), by_id, by_name)
            if sid is None:
                continue
            locator = str(ev.get("locator") or by_id[sid].filename).replace("|", "/").replace("\n", " ").strip()
            claim = str(ev.get("claim") or "").replace("|", "/").replace("\n", " ").strip()
            if not claim:
                claim = "Supporting observation from source."
            normalized_ev.append(EvidenceItem(source_id=sid, locator=locator, claim=claim))

        if not normalized_ev and source_items:
            normalized_ev.append(
                EvidenceItem(
                    source_id=source_items[0].source_id,
                    locator=source_items[0].filename,
                    claim="Referenced source pack.",
                )
            )
        return raw_ans, normalized_ev
