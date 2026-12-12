"""CLI entry point for the dynamic <=3B LLM training, evaluation, and submission pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from genie_solver.agent import QuestionSolver
from genie_solver.config import SolverConfig
from genie_solver.sources import SourceRegistry
from genie_solver.submission import (
    merge_sample_submission_md,
    parse_sample_submission_ids,
    results_from_jsonl,
    validate_submission_md,
    write_submission_md,
)
from genie_solver.training.config import ExperimentConfig
from genie_solver.training.data_prep import prepare_datasets
from genie_solver.training.evaluator import (
    compare_experiments,
    evaluate_experiment_baseline_vs_finetuned,
)
from genie_solver.training.hf_runner import HFGenerativeClient
from genie_solver.training.model_registry import resolve_model_config, verify_model_config
from genie_solver.training.trainer import run_hp_search, train_qlora


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    res = prepare_datasets(
        train_csv=Path(args.train_csv),
        train_sources_dir=Path(args.train_sources),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    )
    print(json.dumps(res.stats, indent=2))
    return 0


def _cmd_verify_model(args: argparse.Namespace) -> int:
    cfg = resolve_model_config(args.model_id)
    if args.max_params is not None:
        cfg.max_parameter_limit = args.max_params
    verified, report = verify_model_config(cfg)
    print(
        json.dumps(
            {
                "compliant": report.compliant,
                "model_id": verified.model_id,
                "verified_parameters": report.total_logical_parameters,
                "max_parameter_limit": report.max_parameter_limit,
                "verification_source": report.verification_source,
            },
            indent=2,
        )
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.load(
        args.config,
        model_id_override=args.model_id,
        experiment_name_override=args.experiment_name,
        max_parameter_limit_override=args.max_params,
    )
    if args.epochs is not None:
        cfg.training.num_train_epochs = args.epochs
    if args.lr is not None:
        cfg.training.learning_rate = args.lr
    res = train_qlora(cfg)
    print(
        json.dumps(
            {
                "experiment_name": res.experiment_name,
                "model_id": res.model_id,
                "train_loss": res.train_loss,
                "best_eval_loss": res.best_eval_loss,
                "eval_perplexity": res.eval_perplexity,
                "training_time_s": res.training_time_s,
                "peak_vram_mib": res.peak_vram_mib,
                "param_report": res.param_report,
                "best_adapter_dir": str(res.final_adapter_dir),
            },
            indent=2,
        )
    )
    return 0


def _cmd_hp_search(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.load(
        args.config,
        model_id_override=args.model_id,
        experiment_name_override=args.experiment_name,
        max_parameter_limit_override=args.max_params,
    )
    summary = run_hp_search(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    exp_dir = Path(args.experiment_dir)
    resolved_cfg = exp_dir / "resolved_config.json"
    cfg = ExperimentConfig.load(
        resolved_cfg if resolved_cfg.exists() else args.config,
        model_id_override=args.model_id,
        experiment_name_override=exp_dir.name,
    )
    rep = evaluate_experiment_baseline_vs_finetuned(
        cfg,
        adapter_dir=exp_dir / "best_adapter",
        run_gold_end_to_end=not args.skip_gold,
        max_val_gen=args.max_val_gen,
    )
    print(json.dumps({"experiment": rep["experiment_name"], "deltas": rep["deltas"]}, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    dirs = [Path(d) for d in args.experiment_dirs]
    comp = compare_experiments(dirs, Path(args.output_dir))
    print(json.dumps(comp, indent=2))
    return 0


def _cmd_predict_submission(args: argparse.Namespace) -> int:
    import csv

    exp_dir = Path(args.experiment_dir)
    resolved_cfg = exp_dir / "resolved_config.json"
    cfg = ExperimentConfig.load(
        resolved_cfg if resolved_cfg.exists() else args.config,
        model_id_override=args.model_id,
        experiment_name_override=exp_dir.name,
    )
    adapter_dir = exp_dir / "best_adapter"
    if not adapter_dir.exists() and not args.allow_base:
        raise FileNotFoundError(f"Fine-tuned adapter not found at {adapter_dir}")

    client = HFGenerativeClient(
        cfg.model,
        adapter_dir=adapter_dir if adapter_dir.exists() else None,
        max_tokens_per_call=int(args.max_tokens_per_call),
        local_files_only=bool(args.local_files_only),
    )
    solver_cfg = SolverConfig(
        model=cfg.model.model_id,
        max_tokens_per_call=int(args.max_tokens_per_call),
        max_calls_per_question=int(args.max_calls),
        max_generated_tokens_per_question=12000,
        max_briefing_chars=int(args.max_briefing_chars),
    )
    reranker = cfg.retrieval.embedding_model_id if cfg.retrieval.use_dense_reranker else None
    solver = QuestionSolver(solver_cfg, client=client, reranker_model_id=reranker)

    test_csv = Path(args.test_csv)
    sources_dir = Path(args.sources_dir)
    out_md = Path(args.output)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_md.with_suffix(".checkpoints.jsonl")
    manifest = Path(args.manifest_csv) if args.manifest_csv else None

    reg = SourceRegistry(sources_dir, manifest_csv=manifest)
    with test_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.case_id:
        rows = [r for r in rows if r["Case_ID"] == args.case_id]
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    completed = (
        {r.question_id: r for r in results_from_jsonl(ckpt_path)}
        if (args.resume and ckpt_path.exists())
        else {}
    )
    sample_md = Path(args.sample_submission) if args.sample_submission else None
    row_id_set = {r["ID"] for r in rows}
    if sample_md and sample_md.exists():
        sample_order = parse_sample_submission_ids(sample_md)
        ordered_ids = [qid for qid in sample_order if qid in row_id_set]
        seen_ord = set(ordered_ids)
        ordered_ids.extend(r["ID"] for r in rows if r["ID"] not in seen_ord)
    else:
        ordered_ids = [r["ID"] for r in rows]
    results = []
    mode = "a" if (args.resume and ckpt_path.exists()) else "w"
    with ckpt_path.open(mode, encoding="utf-8", newline="\n") as ckpt_f:
        for idx, row in enumerate(rows, 1):
            qid = row["ID"]
            if qid in completed:
                results.append(completed[qid])
                continue
            items = reg.resolve(json.loads(row["Source_IDs"]))
            res = solver.solve(
                question_id=qid,
                case_id=row["Case_ID"],
                question=row["Question"],
                context=row["Context"],
                source_items=items,
            )
            ckpt_f.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
            ckpt_f.flush()
            results.append(res)
            print(
                f"[{idx}/{len(rows)}] {qid} | calls={res.calls_used}/{solver_cfg.max_calls_per_question} tok={res.generated_tokens}/12000 ({res.elapsed_s}s)",
                flush=True,
            )

    write_submission_md(results, out_md, ordered_ids=ordered_ids)
    is_partial = bool(args.case_id or args.limit)
    report = validate_submission_md(
        out_md,
        test_csv_path=test_csv,
        sample_submission_path=None,
    )
    if is_partial and report.errors:
        filtered_errs = [e for e in report.errors if not e.startswith("Missing ")]
        valid_flag = len(filtered_errs) == 0
    else:
        filtered_errs = report.errors
        valid_flag = report.ok

    merged_info: dict[str, Any] = {}
    if sample_md and sample_md.exists() and args.merged_sample_output:
        merged_path, filled_cnt, placeholder_cnt = merge_sample_submission_md(
            results, sample_md, args.merged_sample_output
        )
        merged_rep = validate_submission_md(
            merged_path,
            test_csv_path=test_csv,
            sample_submission_path=sample_md,
        )
        merged_info = {
            "merged_submission_file": str(merged_path),
            "merged_filled_ids": filled_cnt,
            "merged_template_placeholders": placeholder_cnt,
            "merged_validation_ok": merged_rep.ok,
            "merged_validation_errors": merged_rep.errors,
            "merged_total_found": merged_rep.total_found,
            "merged_total_expected": merged_rep.total_expected,
        }

    meta_out = out_md.with_suffix(".report.json")
    meta_payload: dict[str, Any] = {
        "model_id": cfg.model.model_id,
        "adapter_dir": str(adapter_dir) if adapter_dir.exists() else None,
        "verified_logical_parameters": client.param_report.total_logical_parameters,
        "trainable_lora_parameters": client.param_report.trainable_parameters,
        "peak_vram_mib": client.peak_vram_mib(),
        "rows_predicted": len(results),
        "submission_file": str(out_md),
        "validation_ok": valid_flag,
        "validation_errors": filtered_errs,
        "validation_warnings": report.warnings,
        "total_expected": report.total_expected,
        "total_found": report.total_found,
        **merged_info,
    }
    meta_out.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8", newline="\n")
    client.close()
    print(f"Submission written: {out_md} | valid={valid_flag} ({report.total_found}/{report.total_expected}) | errors={filtered_errs}")
    if merged_info:
        print(
            f"Merged SampleSubmission written: {merged_info['merged_submission_file']} | "
            f"filled={merged_info['merged_filled_ids']}/{merged_info['merged_total_expected']} "
            f"(placeholders={merged_info['merged_template_placeholders']}) | valid={merged_info['merged_validation_ok']}"
        )
    return 0 if valid_flag else 2


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="genie-train")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_prep = sub.add_parser("prepare-data", help="Build leak-free SFT train/val JSONL and gold holdout.")
    sp_prep.add_argument("--train-csv", default="by_domain/train/transport/train.csv")
    sp_prep.add_argument("--train-sources", default="by_domain/train/transport/sources")
    sp_prep.add_argument("--output-dir", default="outputs/data")
    sp_prep.add_argument("--seed", type=int, default=42)
    sp_prep.set_defaults(func=_cmd_prepare_data)

    sp_ver = sub.add_parser("verify-model", help="Verify HF model parameter count against strict <=3B cap.")
    sp_ver.add_argument("--model-id", required=True)
    sp_ver.add_argument("--max-params", type=int, default=None)
    sp_ver.set_defaults(func=_cmd_verify_model)

    sp_tr = sub.add_parser("train", help="Run QLoRA fine-tuning from a config or MODEL_ID.")
    sp_tr.add_argument("--config", default="configs/qwen25_1_5b.json")
    sp_tr.add_argument("--model-id", default=None)
    sp_tr.add_argument("--experiment-name", default=None)
    sp_tr.add_argument("--max-params", type=int, default=None)
    sp_tr.add_argument("--epochs", type=float, default=None)
    sp_tr.add_argument("--lr", type=float, default=None)
    sp_tr.set_defaults(func=_cmd_train)

    sp_hp = sub.add_parser("hp-search", help="Run hyperparameter trials and select best checkpoint.")
    sp_hp.add_argument("--config", default="configs/qwen25_1_5b.json")
    sp_hp.add_argument("--model-id", default=None)
    sp_hp.add_argument("--experiment-name", default=None)
    sp_hp.add_argument("--max-params", type=int, default=None)
    sp_hp.set_defaults(func=_cmd_hp_search)

    sp_ev = sub.add_parser("evaluate", help="Compare Baseline vs Fine-Tuned adapter on Val & unseen Gold benchmark.")
    sp_ev.add_argument("--config", default="configs/qwen25_1_5b.json")
    sp_ev.add_argument("--experiment-dir", required=True)
    sp_ev.add_argument("--model-id", default=None)
    sp_ev.add_argument("--max-val-gen", type=int, default=18)
    sp_ev.add_argument("--skip-gold", action="store_true")
    sp_ev.set_defaults(func=_cmd_evaluate)

    sp_cmp = sub.add_parser("compare", help="Compare multiple evaluated experiments and pick overall winner.")
    sp_cmp.add_argument("--experiment-dirs", nargs="+", required=True)
    sp_cmp.add_argument("--output-dir", default="outputs/experiments")
    sp_cmp.set_defaults(func=_cmd_compare)

    sp_pred = sub.add_parser("predict-submission", help="Generate and validate competition submission.md.")
    sp_pred.add_argument("--experiment-dir", required=True)
    sp_pred.add_argument("--config", default=None)
    sp_pred.add_argument("--model-id", default=None)
    sp_pred.add_argument("--test-csv", default="by_domain/test/transport/test.csv")
    sp_pred.add_argument("--sources-dir", default="by_domain/test/transport/sources")
    sp_pred.add_argument("--manifest-csv", default=None)
    sp_pred.add_argument("--sample-submission", default="SampleSubmission.md")
    sp_pred.add_argument("--output", default="outputs/test/transport_submission.md")
    sp_pred.add_argument("--merged-sample-output", default="submission.md")
    sp_pred.add_argument("--max-calls", type=int, default=6)
    sp_pred.add_argument("--max-tokens-per-call", type=int, default=480)
    sp_pred.add_argument("--max-briefing-chars", type=int, default=6200)
    sp_pred.add_argument("--local-files-only", action="store_true")
    sp_pred.add_argument("--case-id", default=None)
    sp_pred.add_argument("--limit", type=int, default=0)
    sp_pred.add_argument("--resume", action="store_true")
    sp_pred.add_argument("--allow-base", action="store_true")
    sp_pred.set_defaults(func=_cmd_predict_submission)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
