"""Baseline vs fine-tuned evaluation, competition metric proxy, and experiment comparison."""

from __future__ import annotations

import gc
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from genie_solver.agent import QuestionSolver
from genie_solver.config import QuestionBudget, SolverConfig
from genie_solver.sources import SourceRegistry
from genie_solver.submission import validate_submission_md, write_submission_md
from genie_solver.training.config import ExperimentConfig
from genie_solver.training.hf_runner import HFGenerativeClient
from genie_solver.training.trainer import load_adapter_for_eval


def _compute_eval_loss(model: Any, tokenizer: Any, val_jsonl: Path, max_length: int) -> tuple[float, float]:
    """Compute exact token-level cross-entropy validation loss & perplexity on held-out SFT examples."""
    rows = [json.loads(ln) for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    device = next(model.parameters()).device
    losses: list[float] = []
    supports_system = True
    if rows:
        try:
            tokenizer.apply_chat_template(rows[0]["prompt"], tokenize=False, add_generation_prompt=True)
        except Exception:
            supports_system = False

    with torch.inference_mode():
        for r in rows:
            prompt_msgs = [dict(m) for m in r["prompt"]]
            if not supports_system:
                sys_txt = "\n\n".join(m["content"] for m in prompt_msgs if m["role"] == "system")
                prompt_msgs = [m for m in prompt_msgs if m["role"] != "system"]
                if sys_txt and prompt_msgs and prompt_msgs[0]["role"] == "user":
                    prompt_msgs[0]["content"] = sys_txt + "\n\n" + prompt_msgs[0]["content"]
            comp_msgs = [dict(m) for m in r["completion"]]
            prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_str = tokenizer.apply_chat_template(prompt_msgs + comp_msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"]
            full_ids = tokenizer(full_str, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
            labels = full_ids.clone()
            p_len = min(int(p_ids.shape[1]), int(full_ids.shape[1]))
            labels[:, :p_len] = -100
            if (labels != -100).sum().item() == 0:
                continue
            out = model(input_ids=full_ids, labels=labels)
            if out.loss is not None and torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))

    if not losses:
        return float("nan"), float("nan")
    mean_loss = sum(losses) / len(losses)
    ppl = math.exp(min(mean_loss, 20.0))
    return round(mean_loss, 4), round(ppl, 3)


def _score_val_generation(record: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Deterministically grade a single val generation against exact cell/citation ground truth."""
    task_type = record["task_type"]
    meta = record["meta"]

    if task_type in {"codeact_python", "multiturn_step1_python"}:
        has_py = bool(re.search(r"```python\s*.+?```", raw_output, re.DOTALL | re.I))
        has_bad_df = bool(re.search(r"df\s*=\s*read_spreadsheet", raw_output))
        readers = (
            "read_ods_df",
            "to_num",
            "print(read_spreadsheet",
            "read_pdf",
            "read_text",
            "read_csv_smart",
            "load_gtfs_table",
            "query_sqlite",
            "zipfile",
            "json.load",
            "gpd.read_file",
            "rasterio",
            "laspy",
            "ET.parse",
            "ocr_image",
            "search_sources",
        )
        has_reader = (not has_bad_df) and any(fn in raw_output for fn in readers)
        c_score = 1.0 if (has_py and has_reader) else (0.5 if has_py else 0.0)
        e_score = 1.0 if record["source_id"] in raw_output else 0.5
        return {
            "json_valid": True,
            "correctness": c_score,
            "evidence": e_score,
            "score": round(0.8 * c_score + 0.2 * (c_score * e_score), 3),
        }

    parsed: dict[str, Any] | None = None
    m = re.search(r"```(?:answer|json)?\s*(\{.*\})\s*```", raw_output, re.DOTALL | re.I)
    cand_json = m.group(1) if m else raw_output.strip()
    try:
        obj = json.loads(cand_json)
        if isinstance(obj, dict) and "answer" in obj:
            parsed = obj
    except Exception:
        parsed = None

    json_valid = parsed is not None
    ans_txt = str(parsed["answer"]) if parsed else raw_output
    ev_list = parsed.get("evidence", []) if (parsed and isinstance(parsed.get("evidence"), list)) else []
    ev_blob = json.dumps(ev_list, ensure_ascii=False)

    # Correctness component (80%)
    exp_nums: list[str] = meta.get("expected_numbers") or []
    ans_clean = ans_txt.replace(",", "")
    if task_type in {"shorthand_z", "multiturn_z_step2"}:
        has_no = bool(re.search(r"\bno\b|not applicable|never zero", ans_txt.lower()))
        has_z = "[z]" in ans_txt.lower()
        c_score = 1.0 if (has_no and has_z) else (0.5 if (has_no or has_z) else 0.0)
    elif exp_nums:
        hits = 0
        for num_s in exp_nums:
            if num_s in ans_clean:
                hits += 1
            else:
                try:
                    target_f = float(num_s)
                    found_floats = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", ans_clean)]
                    if any(abs(target_f - f) <= 0.02 for f in found_floats):
                        hits += 1
                except ValueError:
                    pass
        c_score = round(min(1.0, hits / len(exp_nums)), 3)
    else:
        exp_words = {w for w in re.findall(r"[a-z]{5,}", meta["expected_answer"].lower())}
        got_words = {w for w in re.findall(r"[a-z]{5,}", ans_txt.lower())}
        c_score = round(min(1.0, len(exp_words & got_words) / max(1, min(8, len(exp_words)))), 3)

    # Evidence component (20% with Zindi correctness multiplier)
    sid = record["source_id"]
    sheet = record["sheet"].lower()
    has_sid = sid in ev_blob or sid in raw_output
    has_loc = sheet in ev_blob.lower() or sheet in raw_output.lower()
    e_score = 1.0 if (ev_list and has_sid and has_loc) else (0.5 if (has_sid or has_loc) else 0.0)
    total = round(0.8 * c_score + 0.2 * (c_score * e_score), 3)
    return {
        "json_valid": json_valid,
        "correctness": c_score,
        "evidence": e_score,
        "score": total,
    }


def _score_gold_train_row(row_id: str, ans_text: str, evidence_items: list[Any]) -> dict[str, Any]:
    """Deterministic gold rubric checks for the 3 held-out train.csv cases."""
    low = ans_text.lower().replace(",", "")
    ev_str = json.dumps(
        [{"source_id": e.source_id, "locator": e.locator, "claim": e.claim} for e in evidence_items],
        ensure_ascii=False,
    ).lower()
    if row_id == "0840316b-4488-43bb-9a16-de9ffa445d7c":
        c = (
            1.0
            if (re.search(r"\bno\b|cannot|does not support", low) and "not applicable" in low and "[z]" in low)
            else (0.5 if ("not applicable" in low or "[z]" in low) else 0.0)
        )
        e = 1.0 if ("src_8512b6d57ce4" in ev_str and ("bus04aii" in ev_str or "note" in ev_str)) else (0.5 if ("bus04" in ev_str) else 0.0)
    elif row_id == "2e0fb2b9-99d3-4f21-bf7a-a56489ce351a":
        has_lon = "82.85" in low
        has_eng = "87.60" in low or "87.6" in low
        c = 1.0 if (has_lon and has_eng and "england outside london" in low) else (0.5 if (has_lon or has_eng) else 0.0)
        e = 1.0 if ("src_f9068c4ee468" in ev_str and "bus01a" in ev_str) else 0.0
    else:
        has_dist = "6.07" in low
        has_yr = "2024" in low
        c = 1.0 if (has_dist and has_yr) else (0.5 if (has_dist or has_yr) else 0.0)
        e = 1.0 if (("src_275feba90619" in ev_str or "src_f9068c4ee468" in ev_str) and ("bus03" in ev_str or "note" in ev_str)) else 0.0
    return {
        "correctness": c,
        "evidence": e,
        "score": round(0.8 * c + 0.2 * (c * e), 3),
    }


def evaluate_model_variant(
    exp_cfg: ExperimentConfig,
    *,
    variant_name: str,
    adapter_dir: Path | None,
    val_jsonl: Path,
    gold_jsonl: Path,
    run_gold_end_to_end: bool = True,
    max_val_gen: int = 18,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Evaluate either Base (baseline) or Fine-Tuned adapter on held-out val set + unseen gold benchmark."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # 1. Held-out validation loss & perplexity
    model, tokenizer, param_report = load_adapter_for_eval(
        exp_cfg.model,
        adapter_dir=adapter_dir,
        local_files_only=local_files_only,
    )
    eval_loss, eval_ppl = _compute_eval_loss(
        model,
        tokenizer,
        val_jsonl,
        max_length=exp_cfg.model.max_sequence_length,
    )
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Held-out validation generation grading (strictly no gold/train overlap)
    client = HFGenerativeClient(
        exp_cfg.model,
        adapter_dir=adapter_dir,
        max_tokens_per_call=550,
        local_files_only=local_files_only,
    )
    val_rows = [json.loads(ln) for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_val_gen]

    val_scores: list[dict[str, Any]] = []
    t_gen0 = time.perf_counter()
    for r in val_rows:
        b = QuestionBudget(max_calls=1, max_generated_tokens=550)
        resp = client.chat(r["prompt"], budget=b)
        txt = resp["message"]["content"]
        s = _score_val_generation(r, txt)
        s["id"] = r["id"]
        s["task_type"] = r["task_type"]
        val_scores.append(s)
    val_gen_s = round(time.perf_counter() - t_gen0, 2)

    val_summary = {
        "n_eval": len(val_scores),
        "eval_loss": eval_loss,
        "eval_perplexity": eval_ppl,
        "json_valid_rate": round(sum(1 for x in val_scores if x["json_valid"]) / max(1, len(val_scores)), 3),
        "mean_correctness": round(sum(x["correctness"] for x in val_scores) / max(1, len(val_scores)), 3),
        "mean_evidence": round(sum(x["evidence"] for x in val_scores) / max(1, len(val_scores)), 3),
        "competition_proxy_score": round(sum(x["score"] for x in val_scores) / max(1, len(val_scores)), 3),
        "inference_time_s": val_gen_s,
        "avg_s_per_example": round(val_gen_s / max(1, len(val_scores)), 2),
        "items": val_scores,
    }

    # 3. Unseen Gold train.csv benchmark using full retrieval + Python sandbox + <=3B LLM
    gold_summary: dict[str, Any] = {"skipped": True}
    if run_gold_end_to_end and gold_jsonl.exists():
        gold_rows = [json.loads(ln) for ln in gold_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        reg = SourceRegistry(exp_cfg.train_sources_dir)
        s_cfg = SolverConfig(
            model=exp_cfg.model.model_id,
            max_tokens_per_call=750,
            max_calls_per_question=15,
            max_generated_tokens_per_question=12000,
        )
        client.max_tokens_per_call = 750
        reranker = exp_cfg.retrieval.embedding_model_id if exp_cfg.retrieval.use_dense_reranker else None
        solver = QuestionSolver(s_cfg, client=client, reranker_model_id=reranker)
        gold_items: list[dict[str, Any]] = []
        gold_results = []
        for gr in gold_rows:
            items = reg.resolve(gr["source_ids"])
            res = solver.solve(
                question_id=gr["id"],
                case_id=gr["case_id"],
                question=gr["question"],
                context=gr["context"],
                source_items=items,
            )
            gold_results.append(res)
            gs = _score_gold_train_row(gr["id"], res.answer, res.evidence)
            gold_items.append({
                "id": gr["id"],
                "calls_used": res.calls_used,
                "generated_tokens": res.generated_tokens,
                "elapsed_s": res.elapsed_s,
                "pred_answer": res.answer,
                "ref_answer": gr["ref_answer"],
                "pred_evidence": [{"source_id": e.source_id, "locator": e.locator, "claim": e.claim} for e in res.evidence],
                **gs,
            })

        gold_md_path = exp_cfg.experiment_path() / f"{variant_name}_gold_submission.md"
        write_submission_md(gold_results, gold_md_path, ordered_ids=[gr["id"] for gr in gold_rows])
        rep = validate_submission_md(gold_md_path, exp_cfg.train_csv)
        gold_summary = {
            "n_gold": len(gold_items),
            "mean_correctness": round(sum(x["correctness"] for x in gold_items) / max(1, len(gold_items)), 3),
            "mean_evidence": round(sum(x["evidence"] for x in gold_items) / max(1, len(gold_items)), 3),
            "competition_proxy_score": round(sum(x["score"] for x in gold_items) / max(1, len(gold_items)), 3),
            "total_elapsed_s": round(sum(x["elapsed_s"] for x in gold_items), 2),
            "submission_format_valid": rep.ok,
            "items": gold_items,
        }

    peak_vram = client.peak_vram_mib()
    client.close()
    return {
        "variant": variant_name,
        "model_id": exp_cfg.model.model_id,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "param_report": asdict(param_report),
        "peak_vram_mib": peak_vram,
        "validation": val_summary,
        "gold_train_benchmark": gold_summary,
    }


def evaluate_experiment_baseline_vs_finetuned(
    exp_cfg: ExperimentConfig,
    *,
    adapter_dir: Path | None = None,
    run_gold_end_to_end: bool = True,
    max_val_gen: int = 18,
) -> dict[str, Any]:
    """Run controlled Base vs Fine-Tuned comparison for one experiment and save evaluation report."""
    exp_dir = exp_cfg.experiment_path()
    val_jsonl = exp_cfg.data_dir / "sft_val.jsonl"
    gold_jsonl = exp_cfg.data_dir / "gold_train_benchmark.jsonl"
    best_adapter = adapter_dir or (exp_dir / "best_adapter")

    baseline = evaluate_model_variant(
        exp_cfg,
        variant_name="baseline",
        adapter_dir=None,
        val_jsonl=val_jsonl,
        gold_jsonl=gold_jsonl,
        run_gold_end_to_end=run_gold_end_to_end,
        max_val_gen=max_val_gen,
    )
    finetuned = evaluate_model_variant(
        exp_cfg,
        variant_name="finetuned",
        adapter_dir=best_adapter,
        val_jsonl=val_jsonl,
        gold_jsonl=gold_jsonl,
        run_gold_end_to_end=run_gold_end_to_end,
        max_val_gen=max_val_gen,
    )

    deltas = {
        "eval_loss_delta": round(finetuned["validation"]["eval_loss"] - baseline["validation"]["eval_loss"], 4),
        "val_score_delta": round(
            finetuned["validation"]["competition_proxy_score"] - baseline["validation"]["competition_proxy_score"],
            3,
        ),
        "json_valid_rate_delta": round(
            finetuned["validation"]["json_valid_rate"] - baseline["validation"]["json_valid_rate"],
            3,
        ),
    }
    if not finetuned["gold_train_benchmark"].get("skipped") and not baseline["gold_train_benchmark"].get("skipped"):
        deltas["gold_score_delta"] = round(
            finetuned["gold_train_benchmark"]["competition_proxy_score"]
            - baseline["gold_train_benchmark"]["competition_proxy_score"],
            3,
        )

    train_metrics_file = exp_dir / "training_metrics.json"
    train_metrics = json.loads(train_metrics_file.read_text(encoding="utf-8")) if train_metrics_file.exists() else {}
    report = {
        "experiment_name": exp_cfg.experiment_name,
        "model_id": exp_cfg.model.model_id,
        "training_summary": {
            "train_loss": train_metrics.get("train_loss"),
            "best_eval_loss": train_metrics.get("best_eval_loss"),
            "training_time_s": train_metrics.get("training_time_s"),
            "peak_vram_mib": train_metrics.get("peak_vram_mib"),
            "trainable_parameters": train_metrics.get("param_report", {}).get("trainable_parameters"),
            "total_logical_parameters": train_metrics.get("param_report", {}).get("total_logical_parameters"),
        },
        "baseline": baseline,
        "finetuned": finetuned,
        "deltas": deltas,
    }
    out_path = exp_dir / "evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    return report


def compare_experiments(experiment_dirs: list[Path], output_dir: Path) -> dict[str, Any]:
    """Compare multiple model experiments fairly and select the best checkpoint."""
    rows: list[dict[str, Any]] = []
    for d in experiment_dirs:
        eval_file = d / "evaluation_report.json"
        if not eval_file.exists():
            raise FileNotFoundError(f"Missing evaluation_report.json in {d}")
        rep = json.loads(eval_file.read_text(encoding="utf-8"))
        ft_val = rep["finetuned"]["validation"]
        ft_gold = rep["finetuned"].get("gold_train_benchmark", {})
        base_val = rep["baseline"]["validation"]
        rows.append({
            "experiment_name": rep["experiment_name"],
            "experiment_dir": str(d),
            "model_id": rep["model_id"],
            "total_logical_parameters": rep["training_summary"].get("total_logical_parameters"),
            "trainable_parameters": rep["training_summary"].get("trainable_parameters"),
            "train_loss": rep["training_summary"].get("train_loss"),
            "training_time_s": rep["training_summary"].get("training_time_s"),
            "train_peak_vram_mib": rep["training_summary"].get("peak_vram_mib"),
            "baseline_eval_loss": base_val.get("eval_loss"),
            "finetuned_eval_loss": ft_val.get("eval_loss"),
            "baseline_val_score": base_val.get("competition_proxy_score"),
            "finetuned_val_score": ft_val.get("competition_proxy_score"),
            "finetuned_gold_score": ft_gold.get("competition_proxy_score"),
            "finetuned_avg_s_per_ex": ft_val.get("avg_s_per_example"),
            "eval_peak_vram_mib": rep["finetuned"].get("peak_vram_mib"),
            "adapter_dir": rep["finetuned"].get("adapter_dir"),
        })

    # Rank primarily by (gold_score if present + val_score) then lowest finetuned_eval_loss
    rows.sort(
        key=lambda x: (
            -(float(x["finetuned_gold_score"] or 0.0) + float(x["finetuned_val_score"] or 0.0)),
            float(x["finetuned_eval_loss"] or 99.0),
        )
    )
    winner = rows[0]
    comparison = {"winner": winner, "experiments": rows}

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "experiment_comparison.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    md_lines = [
        "# Experiment Comparison Report",
        "",
        f"**Selected Best Model:** `{winner['experiment_name']}` (`{winner['model_id']}`, `{winner['total_logical_parameters']:,}` params)",
        "",
        "| Experiment | Model ID | Params | Train Loss | Val Loss (Base -> FT) | Val Score (Base -> FT) | Gold Score | Train Time (s) | Peak VRAM (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['experiment_name']} | `{r['model_id']}` | {r['total_logical_parameters']:,} | {r['train_loss']} | "
            f"{r['baseline_eval_loss']} -> {r['finetuned_eval_loss']} | "
            f"{r['baseline_val_score']} -> {r['finetuned_val_score']} | {r['finetuned_gold_score']} | "
            f"{r['training_time_s']} | {r['train_peak_vram_mib']} |"
        )
    (output_dir / "experiment_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    return comparison
