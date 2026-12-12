"""Zindi Markdown submission generator and strict format/compliance validator."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from genie_solver.agent import EvidenceItem, QuestionResult

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_markdown_text(text: str) -> str:
    """Normalize non-breaking spaces, CRLF, and control characters for Zindi parser safety."""
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    return text.strip()


def format_result_block(res: QuestionResult) -> str:
    """Format one QuestionResult into Zindi's required Markdown section."""
    ans = clean_markdown_text(res.answer)
    lines = [
        f"## {res.question_id}",
        ans,
        "",
        "### Evidence",
    ]
    for ev in res.evidence:
        loc = clean_markdown_text(ev.locator).replace("|", "/")
        claim = clean_markdown_text(ev.claim).replace("|", "/")
        lines.append(f"- {ev.source_id} | {loc} | {claim}")
    return "\n".join(lines)


def write_submission_md(
    results: Iterable[QuestionResult],
    output_path: str | Path,
    *,
    ordered_ids: list[str] | None = None,
    include_header: bool = True,
) -> Path:
    """Write UTF-8 (no BOM) LF-only Markdown submission matching SampleSubmission.md."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_id = {r.question_id: r for r in results}

    if ordered_ids is not None:
        seq: list[QuestionResult] = []
        for qid in ordered_ids:
            if qid not in by_id:
                raise KeyError(f"Missing prediction for required Test ID {qid!r}")
            seq.append(by_id[qid])
    else:
        seq = list(by_id.values())

    body = "\n\n".join(format_result_block(r) for r in seq) + "\n"
    if include_header:
        body = "# Submission\n\n" + body
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    return out


def merge_sample_submission_md(
    results: Iterable[QuestionResult],
    sample_submission_path: str | Path,
    output_path: str | Path,
) -> tuple[Path, int, int]:
    """Overlay solved QuestionResults onto SampleSubmission.md in exact SampleSubmission ID order."""
    by_id = {r.question_id: r for r in results}
    sample_text = clean_markdown_text(Path(sample_submission_path).read_text(encoding="utf-8-sig"))
    sample_body = re.sub(r"^\s*#\s+[^\n]*\n*", "", sample_text, count=1)

    sections = re.split(r"(?m)^##\s+", sample_body)
    rendered_blocks: list[str] = []
    filled = 0
    placeholders = 0
    for sec in sections:
        sec_clean = sec.strip()
        if not sec_clean:
            continue
        qid = sec_clean.splitlines()[0].strip()
        if qid in by_id:
            rendered_blocks.append(format_result_block(by_id[qid]))
            filled += 1
        else:
            rendered_blocks.append(f"## {sec_clean}")
            placeholders += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    full_md = "# Submission\n\n" + "\n\n".join(rendered_blocks) + "\n"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(full_md)
    return out, filled, placeholders


def parse_sample_submission_ids(sample_path: str | Path) -> list[str]:
    """Extract ordered Test IDs from Zindi's SampleSubmission.md."""
    text = Path(sample_path).read_text(encoding="utf-8")
    return re.findall(r"(?m)^##\s+([^\s]+)\s*$", text)


@dataclass(slots=True)
class ValidationReport:
    ok: bool
    total_expected: int
    total_found: int
    errors: list[str]
    warnings: list[str]


def validate_submission_md(
    submission_path: str | Path,
    test_csv_path: str | Path,
    sample_submission_path: str | Path | None = None,
) -> ValidationReport:
    """Strictly verify UTF-8 (no BOM), LF line endings, Test ID coverage, and Evidence syntax."""
    p = Path(submission_path)
    errors: list[str] = []
    warnings: list[str] = []

    raw = p.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("File starts with UTF-8 BOM (must be UTF-8 without BOM).")
    if b"\r" in raw:
        errors.append("File contains CR (\\r) characters (must use LF-only line endings).")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ValidationReport(False, 0, 0, [f"Invalid UTF-8 encoding: {exc}"], warnings)

    if "\u00a0" in text:
        warnings.append("File contains non-breaking space (\\u00a0) characters.")

    expected_sources: dict[str, set[str]] = {}
    csv_ids: list[str] = []
    with Path(test_csv_path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qid = row["ID"].strip()
            csv_ids.append(qid)
            expected_sources[qid] = set(json.loads(row["Source_IDs"]))

    expected_ids = (
        parse_sample_submission_ids(sample_submission_path)
        if sample_submission_path
        else csv_ids
    )

    body_text = re.sub(r"^\s*#\s+[^\n]*\n*", "", text, count=1)
    sections = re.split(r"(?m)^##\s+", body_text)
    found_ids: list[str] = []
    seen_ids: set[str] = set()
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        qid = lines[0].strip()
        found_ids.append(qid)
        if qid in seen_ids:
            errors.append(f"Duplicate Test ID section: {qid}")
        seen_ids.add(qid)

        rest = "\n".join(lines[1:])
        parts = re.split(r"(?m)^###\s+Evidence\s*$", rest, maxsplit=1)
        if len(parts) != 2:
            errors.append(f"[{qid}] Missing '### Evidence' subheading.")
            continue
        ans_body, ev_body = parts[0].strip(), parts[1].strip()
        if not ans_body:
            errors.append(f"[{qid}] Empty answer paragraph.")
        bullets = [ln.strip() for ln in ev_body.splitlines() if ln.strip().startswith("- ")]
        if not bullets:
            errors.append(f"[{qid}] No '- SOURCE_ID | locator | claim' bullets found.")
            continue

        allowed_sids = expected_sources.get(qid)
        for b in bullets:
            cols = [c.strip() for c in b[2:].split("|")]
            if len(cols) != 3 or any(not c for c in cols):
                errors.append(f"[{qid}] Malformed evidence bullet (must have 3 non-empty fields): {b!r}")
            elif allowed_sids is not None and cols[0] not in allowed_sids:
                errors.append(f"[{qid}] Cited Source_ID {cols[0]!r} not in allowed Source_IDs.")

    missing = [q for q in expected_ids if q not in seen_ids]
    extra = [q for q in found_ids if q not in set(expected_ids)]
    if missing:
        errors.append(f"Missing {len(missing)} expected Test ID(s): {missing[:5]}")
    if extra:
        errors.append(f"Unexpected {len(extra)} extra Test ID(s): {extra[:5]}")

    return ValidationReport(
        ok=(len(errors) == 0),
        total_expected=len(expected_ids),
        total_found=len(found_ids),
        errors=errors,
        warnings=warnings,
    )


def results_from_jsonl(jsonl_path: str | Path) -> list[QuestionResult]:
    """Load saved QuestionResult records from a checkpoint JSONL file."""
    results: list[QuestionResult] = []
    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            results.append(
                QuestionResult(
                    question_id=d["question_id"],
                    case_id=d["case_id"],
                    answer=d["answer"],
                    evidence=[EvidenceItem(**ev) for ev in d["evidence"]],
                    calls_used=int(d["calls_used"]),
                    generated_tokens=int(d["generated_tokens"]),
                    prompt_tokens=int(d.get("prompt_tokens", 0)),
                    elapsed_s=float(d.get("elapsed_s", 0.0)),
                    trace=d.get("trace", []),
                )
            )
    return results
