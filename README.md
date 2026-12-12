# GENIE Cities Solver — `<= 3B` QLoRA Fine-Tuning & Submission Pipeline

Reproducible, model-agnostic **4-bit NF4 QLoRA fine-tuning, evaluation, experiment comparison, and competition submission pipeline** built for the **Zindi GenAI for Good Challenge: Cities Edition (Phase 1 Technical Assessment)** on an **NVIDIA RTX 5060 Laptop GPU (8,151 MiB VRAM)**.

---

## 1. Competition Rules & Strict Parameter Constraint (`<= 3,000,000,000`)

* **Hard 3B Total Parameter Ceiling:** The competition allows one generative model with **`<= 3,000,000,000` raw total parameters** (quantization does not reduce parameter count).
* **Automatic Pre-Download Verification:** [model_registry.py](file:///c:/Users/khati/OneDrive/Desktop/Zindi/src/genie_solver/training/model_registry.py) enforces `MAX_PARAMETER_LIMIT = 3_000_000_000` programmatically via cached/Hub `safetensors` and Hugging Face config metadata plus live tensor verification (including decoding packed 4-bit BnB shapes).
  * `Qwen/Qwen2.5-3B-Instruct` (**`3,085,938,688`** params) is **rejected** (`ParameterLimitError`).
  * `Qwen/Qwen2.5-1.5B-Instruct` (**`1,543,714,304`** params) -> **Compliant (Selected)**.
  * `HuggingFaceTB/SmolLM2-1.7B-Instruct` (**`1,711,376,384`** params) -> **Compliant**.
  * `google/gemma-2-2b-it` (**`2,614,341,888`** params) -> **Compliant (config supported; gated on HF)**.
* **Dynamic Model Selection:** Override models cleanly without editing source code using `configs/*.json`, `MODEL_ID` / `MAX_PARAMETER_LIMIT` / `MAX_SEQUENCE_LENGTH` environment variables, or `--model-id`.
* **Per-Question Inference Budgets & Metric:** Hard-capped at **`<= 15` LLM calls** and **`<= 12,000` generated tokens** per question (`QuestionBudget`). Scored `0.8 * correctness + 0.2 * (correctness * evidence)`.

---

## 2. Dataset Structure, Zero Test Leakage & SFT Methodology

* **Official Data Present Locally:**
  * `by_domain/train/transport/train.csv`: only **`3`** labeled rows (`1` `Case_ID`), referencing **`13` train source files** (`11` `.ods`, `1` `.html`, `1` `.txt`).
  * `by_domain/test/transport/test.csv`: **`148`** unlabeled transport test rows across `41` cases (`69` source files spanning `.pdf`, `.csv`, `.txt`, `.zip` GTFS, `.sqlite`, `.json`, `.geojson`, `.xml`, `.tif`, `.laz`, `.jpg`).
  * `SampleSubmission.md`: **`600`** total `## <ID>` sections prefixed by `# Submission` (`148` IDs match `transport/test.csv`; the remaining **`452` IDs** belong to additional domains not yet present in `by_domain/test/`).
* **Zero-Leakage Construction ([data_prep.py](file:///c:/Users/khati/OneDrive/Desktop/Zindi/src/genie_solver/training/data_prep.py)):**
  * `assert_train_only_path` strictly forbids any access to `test/` or `test.csv` during training/validation data prep.
  * The `3` official `train.csv` rows are held out strictly unseen as `outputs/data/gold_train_benchmark.jsonl` (never trained on).
  * SFT data is deterministically generated from non-held-out `train/transport/sources/` sheets/cells/notes/HTML plus synthetic generic format-routing/error-recovery trajectories (`_VAL_SHEETS` held strictly unseen for `sft_val.jsonl`).
  * Final balanced split: **`107` train examples** (`multiturn_step1_python=25`, `multiturn_step2_answer=20`, `footnote_grounding=19`, `ratio_percentage=14`, `pct_change=14`, `doc_grounding=12`, `multiturn_z_step2=2`, `shorthand_z=1`) and **`43` validation examples**.

---

## 3. Fine-Tuning Setup, Hardware Optimization & Weights Updated

* **Method:** **4-bit NF4 QLoRA** (`BitsAndBytesConfig` double quantization, `bfloat16` compute, `use_kernels=False` for offline Blackwell compatibility).
* **Weights Updated vs Frozen:** Base weights (`1,543,714,304` on Qwen 2.5 1.5B) remain **frozen in 4-bit NF4**; **only LoRA A/B adapter matrices** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `r=16`, `lora_alpha=32`, `18,464,768` trainable params = **`1.182%`**) are updated via `paged_adamw_8bit` with gradient checkpointing (`max_sequence_length=1536`, `completion_only_loss=True`).
* **Inference Optimization:** `load_adapter_for_eval` restores `model.config.use_cache = True`, merges LoRA adapters into native `bfloat16` for models `<= 2.2B` (`~28 tok/s` vs `2.2 tok/s` 4-bit dequant, within `5.5 GB` VRAM), runs dense `BAAI/bge-small-en-v1.5` (`33M` params) reranking on CPU, and compacts multi-turn context safely within `4,608` tokens.

---

## 4. Observed Training & Evaluation Results

| Run | Model | Total Params | Train Loss | Val Eval Loss (Base -> FT) | Val Score (Base -> FT) | Gold Benchmark | Train VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `exp1_qwen25_1_5b_qlora_hp_lr2e4_r16` | `Qwen/Qwen2.5-1.5B-Instruct` | 1,543,714,304 | 0.1078 | `best_eval_loss=0.0234` (`ppl=1.024`) | — | — | 3,016.9 |
| `exp1_qwen25_1_5b_qlora_hp_lr1e4_r8` | `Qwen/Qwen2.5-1.5B-Instruct` | 1,543,714,304 | 0.1856 | `best_eval_loss=0.0464` (`ppl=1.047`) | — | — | 3,877.2 |
| `exp1_qwen25_1_5b_qlora_final` | `Qwen/Qwen2.5-1.5B-Instruct` | 1,543,714,304 | 0.1091 | `0.7131 -> 0.0322` | `0.435 -> 0.778` | `0.000 -> 0.167` | 2,984.0 |
| `exp2_smollm2_1_7b_qlora` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1,711,376,384 | 0.1633 | `0.6724 -> 0.0723` | `0.517 -> 0.739` | `0.000 -> 0.000` | 2,752.2 |
| `exp1_qwen25_1_5b_qlora_balanced` | `Qwen/Qwen2.5-1.5B-Instruct` | 1,543,714,304 | 0.1470 | `0.8230 -> 0.1763` | `0.490 -> 0.833` | `0.000 -> 0.000` | 3,017.8 |
| `exp1_qwen25_1_5b_qlora` *(Submission)* | `Qwen/Qwen2.5-1.5B-Instruct` | 1,543,714,304 | 0.2444 | `best_eval_loss=0.2110` (`ppl=1.235`, `95.56%` tok acc) | Multi-format test routed cleanly | — | 3,017.0 |

* **Submission Generated (`exp1_qwen25_1_5b_qlora`):**
  * [outputs/test/transport_submission.md](file:///c:/Users/khati/OneDrive/Desktop/Zindi/outputs/test/transport_submission.md): **`148 / 148`** transport test rows predicted (`125` substantive tool-grounded answers, `23` budget-capped fallbacks; max calls `6/15`, max generated tokens `2,471/12,000`, `peak_vram_mib=5,521.7`, validation `ok=true`, `0` errors).
  * [submission.md](file:///c:/Users/khati/OneDrive/Desktop/Zindi/submission.md): Exact [SampleSubmission.md](file:///c:/Users/khati/OneDrive/Desktop/Zindi/SampleSubmission.md) layout (`# Submission`, **`600 / 600`** IDs in exact order, `148` transport predictions filled + `452` template placeholders retained cleanly until remaining non-transport domain test packs are downloaded; `merged_validation_ok=true`, `0` errors).

---

## 5. Project Structure

* `configs/` — JSON configs (`qwen25_1_5b.json`, `smollm2_1_7b.json`, `gemma2_2b.json`).
* `src/genie_solver/training/` — Modular training stack (`config.py`, `model_registry.py`, `data_prep.py`, `trainer.py`, `hf_runner.py`, `evaluator.py`, `pipeline_cli.py`).
* `src/genie_solver/` — Preserved deterministic file parsers & sandbox (`sources.py`, `tabular_tools.py`, `doc_tools.py`, `spatial_tools.py`, `sandbox_exec.py`, `agent.py`, `submission.py`).
* `tests/` — Unit tests (`test_training_pipeline.py`, `test_pipeline.py`).

---

## 6. Reproducible Commands

```powershell
# 1. Install dependencies into .venv
uv pip install -r requirements.txt

# 2. Verify parameter limit compliance (rejects Qwen2.5-3B at 3.09B; accepts <=3.0B)
$env:HF_HUB_OFFLINE='1'
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli verify-model --model-id Qwen/Qwen2.5-1.5B-Instruct
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli verify-model --model-id HuggingFaceTB/SmolLM2-1.7B-Instruct

# 3. Prepare leak-free train/val SFT splits + held-out gold benchmark
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli prepare-data --train-csv by_domain/train/transport/train.csv --train-sources by_domain/train/transport/sources --output-dir outputs/data

# 4. Train dynamically from config or MODEL_ID override
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli train --config configs/qwen25_1_5b.json
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli train --config configs/smollm2_1_7b.json

# 5. Evaluate Baseline vs Fine-Tuned & compare experiments
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli evaluate --config configs/qwen25_1_5b.json --experiment-dir outputs/experiments/exp1_qwen25_1_5b_qlora_final --max-val-gen 24
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli compare --experiment-dirs outputs/experiments/exp1_qwen25_1_5b_qlora_final outputs/experiments/exp2_smollm2_1_7b_qlora --output-dir outputs/experiments

# 6. Generate & validate competition submission (supports incremental --resume for extra domains)
.venv\Scripts\python.exe -m genie_solver.training.pipeline_cli predict-submission --config configs/qwen25_1_5b.json --experiment-dir outputs/experiments/exp1_qwen25_1_5b_qlora --test-csv by_domain/test/transport/test.csv --sources-dir by_domain/test/transport/sources --sample-submission SampleSubmission.md --output outputs/test/transport_submission.md --merged-sample-output submission.md --local-files-only --resume

# 7. Run unit tests
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
