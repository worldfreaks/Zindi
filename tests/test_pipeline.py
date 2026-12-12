"""Unit tests for data readers, competition budget caps, and Zindi submission validator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from genie_solver.agent import EvidenceItem, QuestionResult, QuestionSolver
from genie_solver.config import BudgetExceededError, QuestionBudget
from genie_solver.sandbox_exec import PythonSandbox
from genie_solver.sources import SourceRegistry, build_case_briefing
from genie_solver.submission import (
    merge_sample_submission_md,
    validate_submission_md,
    write_submission_md,
)
from genie_solver.tabular_tools import (
    format_sheet_with_headers,
    read_csv_smart,
    read_ods_cells,
    read_spreadsheet_formatted,
)


class PipelineTests(unittest.TestCase):
    def test_ods_visible_vs_raw_values(self) -> None:
        reg = SourceRegistry("by_domain/train/transport/sources")
        bus01 = reg.get("SRC_f9068c4ee468")
        h23 = read_ods_cells(bus01.path, sheet="BUS01a", cell_range="H23:H23")
        h29 = read_ods_cells(bus01.path, sheet="BUS01a", cell_range="H29:H29")
        disp_2019 = int(h23["rows"][0]["cells"][0]["display"].replace(",", ""))
        disp_2025 = int(h29["rows"][0]["cells"][0]["display"].replace(",", ""))
        self.assertEqual(disp_2019, 2198)
        self.assertEqual(disp_2025, 1821)
        self.assertAlmostEqual(round((disp_2025 / disp_2019) * 100, 2), 82.85)

    def test_csv_double_bom_and_semicolon(self) -> None:
        reg = SourceRegistry("by_domain/test/transport/sources")
        station_hours = reg.get("SRC_fe5a1ab1b0b3")
        df = read_csv_smart(station_hours.path, nrows=5, dtype_str=True)
        self.assertEqual(df.columns[0], "UIC")
        self.assertEqual(len(df.columns), 5)

    def test_case_briefing_completeness(self) -> None:
        reg = SourceRegistry("by_domain/train/transport/sources")
        items = reg.resolve(["SRC_f9068c4ee468", "SRC_d8e99441762f"])
        brief = build_case_briefing(items)
        self.assertIn("SRC_f9068c4ee468", brief)
        self.assertIn("visibly formatted", brief)

    def test_budget_hard_cap(self) -> None:
        budget = QuestionBudget(max_calls=15, max_generated_tokens=12000)
        budget.calls_used = 15
        with self.assertRaises(BudgetExceededError):
            budget.ensure_can_call()
        budget_tok = QuestionBudget(max_calls=15, max_generated_tokens=12000)
        budget_tok.generated_tokens = 12000
        with self.assertRaises(BudgetExceededError):
            budget_tok.ensure_can_call()

    def test_submission_writer_and_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_csv = tmp_path / "mini_test.csv"
            test_csv.write_text(
                'ID,Case_ID,Domain,Question,Context,Source_IDs\n'
                'id-1,case-a,transport,Q1,C1,"[""SRC_aaa""]"\n'
                'id-2,case-a,transport,Q2,C2,"[""SRC_bbb""]"\n',
                encoding="utf-8",
                newline="\n",
            )
            results = [
                QuestionResult(
                    question_id="id-1",
                    case_id="case-a",
                    answer="Answer\u00a0one.",
                    evidence=[EvidenceItem("SRC_aaa", "page 1", "Claim one")],
                    calls_used=2,
                    generated_tokens=200,
                    prompt_tokens=500,
                    elapsed_s=1.2,
                ),
                QuestionResult(
                    question_id="id-2",
                    case_id="case-a",
                    answer="Answer two.",
                    evidence=[EvidenceItem("SRC_bbb", "row 4", "Claim two")],
                    calls_used=1,
                    generated_tokens=150,
                    prompt_tokens=400,
                    elapsed_s=0.9,
                ),
            ]
            out_md = write_submission_md(results, tmp_path / "sub.md", ordered_ids=["id-1", "id-2"])
            raw = out_md.read_bytes()
            self.assertTrue(raw.startswith(b"# Submission\n\n"))
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r", raw)
            rep = validate_submission_md(out_md, test_csv)
            self.assertTrue(rep.ok, msg=f"Unexpected errors: {rep.errors}")

            # Overlaying partial domain results onto a larger SampleSubmission preserves all ordered headings
            sample_md = tmp_path / "SampleSubmission.md"
            sample_md.write_text(
                "# Submission\n\n"
                "## id-1\n\nWrite your answer here.\n\n### Evidence\n- SOURCE_ID | locator | supported claim\n\n"
                "## id-3\n\nWrite your answer here.\n\n### Evidence\n- SOURCE_ID | locator | supported claim\n\n"
                "## id-2\n\nWrite your answer here.\n\n### Evidence\n- SOURCE_ID | locator | supported claim\n",
                encoding="utf-8",
                newline="\n",
            )
            merged_md, filled, placeholders = merge_sample_submission_md(results, sample_md, tmp_path / "merged.md")
            self.assertEqual(filled, 2)
            self.assertEqual(placeholders, 1)
            merged_rep = validate_submission_md(merged_md, test_csv, sample_submission_path=sample_md)
            self.assertTrue(merged_rep.ok, msg=f"Merged errors: {merged_rep.errors}")

            # Corrupt with BOM + wrong Source_ID -> validator must reject
            bad_md = tmp_path / "bad.md"
            bad_md.write_bytes(b"\xef\xbb\xbf" + raw.replace(b"SRC_aaa", b"SRC_wrong"))
            bad_rep = validate_submission_md(bad_md, test_csv)
            self.assertFalse(bad_rep.ok)
            self.assertGreaterEqual(len(bad_rep.errors), 2)


    def test_sandbox_smart_paths_and_ast_autoprint(self) -> None:
        reg = SourceRegistry("by_domain/train/transport/sources")
        items = reg.resolve(["SRC_f9068c4ee468"])
        sb = PythonSandbox(items)
        out = sb.run(
            "import pandas as pd\n"
            "df = pd.read_excel('SRC_f9068c4ee468__bus01.ods', sheet_name='BUS01a')\n"
            "r2025 = df[df['Year ending March'] == '2025'].iloc[0]\n"
            "r2025['London']"
        )
        self.assertIn("1,821", out)
        self.assertNotIn("STDERR", out)

    def test_header_paired_sheet_display_and_step0_search(self) -> None:
        reg = SourceRegistry("by_domain/train/transport/sources")
        bus01 = reg.get("SRC_f9068c4ee468")
        formatted = format_sheet_with_headers(
            read_ods_cells(bus01.path, sheet="BUS01a", cell_range="A1:U30"),
            query_terms=["2019", "2025", "London"],
        )
        self.assertIn("[H23 London]=2,198", formatted)
        self.assertIn("[H29 London]=1,821", formatted)
        self.assertIn("[T29 England outside London]=", formatted)
        self.assertLess(len(formatted), 7200)
        brief = build_case_briefing(
            reg.resolve(["SRC_f9068c4ee468", "SRC_275feba90619"]),
            query="average stage length National Travel Survey passenger kilometres",
        )
        self.assertIn("Initial Keyword Search Hits", brief)
        self.assertIn("SRC_275feba90619", brief)

    def test_number_grounding_gate(self) -> None:
        ungrounded = QuestionSolver._find_ungrounded_numbers(
            "London was 82.85% and hallucinated 37.48%.",
            ["London 2025/2019 ratio = 82.84804367"],
        )
        self.assertEqual(ungrounded, ["37.48"])

    def test_codeact_action_parser(self) -> None:
        self.assertEqual(
            QuestionSolver._parse_action_block("Thought: run\n```python\nprint(1+1)\n```"),
            ("python", "print(1+1)"),
        )
        self.assertEqual(
            QuestionSolver._parse_action_block('Thought: read\n```tool\n{"name": "read_spreadsheet", "args": {"source_id": "SRC_1"}}\n```'),
            ("tool", {"name": "read_spreadsheet", "args": {"source_id": "SRC_1"}}),
        )
        self.assertEqual(
            QuestionSolver._parse_action_block('```answer\n{"answer": "Done.", "evidence": []}\n```'),
            ("answer", {"answer": "Done.", "evidence": []}),
        )
        # Executable python must take precedence over premature hallucinated answer; comments-only python yields to answer
        self.assertEqual(
            QuestionSolver._parse_action_block(
                '```python\nprint(42)\n```\n```answer\n{"answer": "fake", "evidence": []}\n```'
            )[0],
            "python",
        )
        self.assertEqual(
            QuestionSolver._parse_action_block(
                '```python\n# submit answer\n```\n```answer\n{"answer": "ok", "evidence": []}\n```'
            )[0],
            "answer",
        )
        self.assertEqual(
            QuestionSolver._parse_action_block('# answer\n{"answer": "ok", "evidence": []}')[0],
            "answer",
        )
        self.assertEqual(
            QuestionSolver._parse_action_block('```python\n{"answer": "wrapped", "evidence": []}\n```')[0],
            "answer",
        )
        self.assertTrue(QuestionSolver._is_pure_read_code("print(read_spreadsheet('bus01.ods', 'BUS01a'))"))
        self.assertFalse(QuestionSolver._is_pure_read_code("df = read_ods_df('bus01.ods', 'BUS01a')\nprint(df.shape)"))

    def test_sandbox_embedded_tools_and_notes(self) -> None:
        reg = SourceRegistry("by_domain/train/transport/sources")
        items = reg.resolve(["SRC_8512b6d57ce4", "SRC_f9068c4ee468", "SRC_275feba90619", "SRC_91e9cd9bb89c"])
        sb = PythonSandbox(items, query_terms=["operating", "revenue", "metropolitan", "2022", "[z]"])
        no_out = sb.run("x = 123")
        self.assertIn("[NO STDOUT]", no_out)
        sb.run("print('hardcoded pretend output 999')")
        self.assertEqual(len(sb.files_accessed), 0)
        sheet_out = sb.run("print(read_spreadsheet('bus04ii.ods', 'BUS04aii', row_filter='2022'))")
        self.assertTrue(sb.last_call_did_io)
        self.assertIn("SRC_8512b6d57ce4__bus04ii.ods", sb.files_accessed)
        self.assertIn("Referenced Footnotes", sheet_out)
        self.assertIn("Notes r7", sheet_out)
        self.assertIn("[C26", sheet_out)
        self.assertIn("=[z]", sheet_out)
        # Clean column names in read_ods_df (note tags stripped) + to_num preserves text columns
        cols_out = sb.run(
            "df5 = to_num(read_ods_df('bus05i.ods', 'BUS05ai'))\n"
            "print('Area' in df5.columns, 'Total estimated operating revenue' in df5.columns, str(df5['Area'].dropna().iloc[0]))"
        )
        self.assertIn("True True", cols_out)
        self.assertNotIn("nan", cols_out.splitlines()[0].lower())
        cell_ref_err = sb.run("df5['E8']")
        self.assertIn("cell coordinate", cell_ref_err)
        calc_out = sb.run(
            "df = read_ods_df('bus01.ods', 'BUS01a')\n"
            "v19 = to_num(df[df['Year ending March']=='2019']['London'].iloc[0])\n"
            "v25 = to_num(df[df['Year ending March']=='2025']['London'].iloc[0])\n"
            "round(v25 / v19 * 100, 2)"
        )
        self.assertIn("82.85", calc_out)
        brief = build_case_briefing(items, query="National Travel Survey average stage length")
        self.assertIn("calendar year 2024", brief)

        txt = read_spreadsheet_formatted(reg.get("SRC_275feba90619").path, sheet="BUS03a_km", row_filter="2025")
        self.assertIn("calendar year 2024", txt)


if __name__ == "__main__":
    unittest.main()
