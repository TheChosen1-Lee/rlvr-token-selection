# RLVR Token Selection via Rolling Historical Checkpoints

[![CI](https://github.com/TheChosen1-Lee/rlvr-token-selection/actions/workflows/ci.yml/badge.svg)](https://github.com/TheChosen1-Lee/rlvr-token-selection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F5E56.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Model](https://img.shields.io/badge/Model-Qwen3--1.7B--Base%20LoRA-1e293b.svg)](configs/test-v100-fp16.json)

**English** | [**中文说明 (README_zh.md)**](README_zh.md) | [**Full Technical Report (PDF)**](report/RLVR_Token选择_四周单卡实验结题报告.pdf) | [**Full Report (Markdown)**](report/RLVR_Token选择_四周单卡实验结题报告.md)

A controlled, single-GPU (Tesla V100 16GB) synchronous GRPO empirical study testing whether selecting the top-20% tokens ranked by **rolling historical log-probability change** (`LAG`, anchor `P_{u-16}`) outperforms static uncertainty (`ENT`, `LOWP`), fixed-base divergence (`BASE`), random masking (`RAND`), and full-sequence GRPO (`ALL`) under matched compute budgets.

---

## Key Empirical Takeaways

> **Evaluation Metrics & Rigor**: `Avg@4` denotes the mean per-sample exact-match accuracy across 4 independent rollouts per problem (not Majority@4 voting). Paired 95% CIs are computed via 2,000 question-level paired bootstrap replicates (`seed=2718`), which quantify test-question sampling variance for the trained models and do not replace additional training seeds.

1. **Main Result (`LAG` vs `ALL` / `RAND` / `LOWP` holds under both Equal-Time & Equal-Update)**:
   - Under **equal GPU wall-clock time** (`stride-4` checkpoints, where `LAG` incurs only `+1.50s/round` = `+5.8%` anchor scoring cost and zero extra peak VRAM ≤ `5.07 GiB`), `LAG` reaches **`65.85% Avg@4` / `86.59% Pass@4`** on GSM8K (`384×4`, `P0` baseline `38.61%`), outperforming `ALL` (`+2.60%`, 95% CI `[+0.62%, +4.56%]`), `RAND` (`+6.28%`, `[+4.23%, +8.30%]`), and `LOWP` (`+6.48%`, `[+4.26%, +8.76%]`) consistently across both training seeds (`17, 43`).
   - **Honest Equal-Time Caveats**: On the strict 4-step checkpoint grid, `LAG` vs fixed `BASE` (`+1.17%`, 95% CI `[-0.75%, +3.19%]`) crosses zero and is inconclusive; `LAG` vs `ENT` has higher mean (`+2.21%`, `[+0.10%, +4.26%]`) but opposite seed signs (`s17: -1.82%` where `LAG` stopped at `P56` with `75.1s` unused budget; `s43: +6.25%`).
   - At the **equal-update endpoint `P64`** (`2.5 min` longer across 2 seeds than `ALL`), `LAG` rises to **`68.23% Avg@4` / `87.24% Pass@4`** (`s43 Pass@4: 91.93%`) and beats **all 5 baselines consistently across both seeds**: `ALL` (`+4.79%`), `BASE` (`+4.92%`), `ENT` (`+5.44%`), `LOWP` (`+7.49%`), and `RAND` (`+7.94%`), with all 95% CI lower bounds ≥ `+2.83%`.
2. **OOD Perturbation Generalization & Matched Formatting**:
   - On GSM-Symbolic P1 (`100×2`, `P0: 10.50%`), `LAG` leads at `P64` with **`40.75% Avg@2` / `55.50% Pass@2`**, significantly ahead of `ENT` (`+5.50%`), `LOWP` (`+6.75%`), and `RAND` (`+15.50%`, which degrades from `29.75%` to `25.25%`).
   - Format parse rates are tightly matched across all 6 arms (`97.20%–97.53%`), indicating gains are unlikely driven by formatting; `LAG` leads in conditional accuracy given parsed output (**`69.96%`** vs `61.82%–65.27%`).
3. **Mechanistic & Systems Findings Verified End-to-End**:
   - **PEFT Multi-Adapter FP32 Fix**: Explicitly casting the historical LoRA adapter to FP32 eliminated self-divergence noise (`self P95: 0.1321 → 0.000000`).
   - **Eliminating Post-Answer Hallucinated Continuations**: Adding line-start `Question:` streaming early stopping (`NextQuestionStop`) + `pad==eos` safe binary trimming removed **54.0%** noisy post-answer tokens (which absorbed **68.2%** of `LOWP` masks), yielding **`2.27×` speedup** (`50.60s → 22.31s/round`), reducing truncation (`9.57% → 0.49%`), and boosting dev accuracy (`+3.91%`).
   - **Why `ENT` (`62.79%`) vs `LOWP` (`60.74%`) Diverge Online Despite `97.6%–99.8%` Offline Overlap**: Audited `Policy.logprobs` against naive `log_softmax` (`<1e-14` error). In sharp math rollouts, the `3–4` differing low-entropy sampled outlier tokens carry `3.2%–3.9%` of batch gradient proxy mass—causing `LOWP` grad norms to spike (`0.730`, `16/80` clipped steps) and degrade online (`61.46%` late train reward), whereas `ENT` stays stable (`0.389`, `2/80` clips).
   - **Signed Direction Reranking (`ALIGN`) Failure**: Due to on-policy sharpening, `93.2%` of nonzero-advantage tokens satisfy `d > 0`, starving the negative-advantage stratum of overconfident errors (`gradient coverage 84.0% → 46.3%`) and crashing `ALIGN` by **`-19.14%`** (`dev P32`, `s17` parse rate `50.39%`).

---

## Main Results Summary

<p align="center">
  <img src="report/figures/fig01_main_test_comparison.png" width="92%" alt="Main GSM8K Equal-Time and P64 Comparison"/>
</p>

### GSM8K Held-Out Test (`384 × 4`, Pooled Seeds `17 & 43`, `P0 Avg@4 = 38.61%` / `Pass@4 = 71.61%`)

| Arm | Anchor | Equal-Time Points `(s17, s43)` | Equal-Time `Avg@4` | Equal-Time `Pass@4` | `P64 Avg@4` | `P64 Pass@4` | `P64` Parse / `Acc\|parsed` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LAG` (ours)** | Rolling `P_{u-16}` | `(P56, P52)` | **65.85%** | **86.59%** | **68.23%** | **87.24%** | 97.5% / **69.96%** |
| **`BASE`** | Initial `P_0` | `(P60, P52)` | 64.68% | 84.77% | 63.31% | 85.16% | 97.3% / 65.05% |
| **`ENT`** | Current `P_u` entropy | `(P60, P52)` | 63.64% | 86.46% | 62.79% | 84.77% | 97.5% / 64.41% |
| **`ALL`** | None (100% tokens) | `(P64, P52)` | 63.25% | 82.81% | 63.44% | 83.72% | 97.2% / 65.27% |
| **`RAND`** | Uniform 20% | `(P60, P56)` | 59.57% | 82.16% | 60.29% | 83.85% | 97.5% / 61.82% |
| **`LOWP`** | Sampled `-log p` | `(P60, P56)` | 59.38% | 80.60% | 60.74% | 83.07% | 97.3% / 62.45% |

<details>
<summary><b>Click to expand Paired Question-Level Bootstrap Comparisons (95% CI, 2,000 replicates) & Online Training / Cost Plots</b></summary>

| Comparison | Equal-Time `Avg@4` Diff `[95% CI]` | Seeds `(s17, s43)` | `P64 Avg@4` Diff `[95% CI]` | Seeds `(s17, s43)` |
| :--- | :---: | :---: | :---: | :---: |
| **`LAG − ALL`** | **+2.60%** `[+0.62%, +4.56%]` | `(+1.43, +3.78)` | **+4.79%** `[+2.83%, +6.84%]` | `(+3.19, +6.38)` |
| **`LAG − BASE`** | +1.17% `[-0.75%, +3.19%]` | `(+1.95, +0.39)` | **+4.92%** `[+2.99%, +7.03%]` | `(+2.41, +7.42)` |
| **`LAG − ENT`** | +2.21% † `[+0.10%, +4.26%]` | `(-1.82, +6.25)` | **+5.44%** `[+3.45%, +7.49%]` | `(+2.15, +8.72)` |
| **`LAG − LOWP`** | **+6.48%** `[+4.26%, +8.76%]` | `(+6.05, +6.90)` | **+7.49%** `[+5.37%, +9.70%]` | `(+6.77, +8.20)` |
| **`LAG − RAND`** | **+6.28%** `[+4.23%, +8.30%]` | `(+6.32, +6.25)` | **+7.94%** `[+5.96%, +9.96%]` | `(+5.92, +9.96)` |

*`†`: question-level 95% CI > 0, but training seeds have opposite signs.*

<p align="center">
  <img src="report/figures/fig03_learning_curves_dev_and_train.png" width="90%" alt="Dev Learning Curves, Online Training Reward, and Gradient Norms"/>
  <br/>
  <img src="report/figures/fig06_direction_ablation_align.png" width="90%" alt="Signed Direction Ablation ALIGN vs LAG"/>
</p>

</details>

---

## Repository Structure

```text
rlvr-token-selection/
├── .github/workflows/ci.yml        # Automated CI: bash syntax, unit/CPU integration tests, raw JSONL audit
├── configs/                        # Pinned HF/data revisions, V100/RTX3060 configs, 2-shot completion prompt
├── rlvr/                           # Core package (sync GRPO, dual-adapter policy, probes, eval, paired bootstrap)
├── rlvr-qwen3-model-setup/         # Pinned Qwen3-1.7B-Base metadata, SHA256SUMS & ModelScope/local installer
├── scripts/                        # End-to-end V100 pilot, formal P64 matrix, ALIGN ablation & Week 4 runners
├── tests/                          # Unit tests (reward verifier, manifest splits, logprobs) + tiny-Qwen3 integration
├── analysis/                       # One-command audit, metric extractor, chart & PDF report builders (relative paths)
├── results/                        # Complete archived raw JSON/JSONL metrics (all 756 files) & summary bundles
└── report/                         # Final Chinese empirical report (Markdown + 8-page PDF + 8 figures in PNG/PDF)
```

---

## Quick Verification & One-Command Audit (Zero GPU Required)

Verify every table, paired bootstrap CI, `ENT/LOWP` overlap contrast, and `logprobs` mathematical check directly from the archived raw per-question `.jsonl` files:

```bash
python -m pip install -r requirements.txt -r requirements-analysis.txt
python analysis/verify_report_audit.py
```

Run the core unit tests and tiny-Qwen3 CPU end-to-end integration tests (if PyTorch is installed):

```bash
python -m unittest discover -s tests -v
```

<details>
<summary><b>Running Full Single-GPU Training & Week 1–4 Pipeline</b></summary>

1. Install PyTorch (`>=2.4.0` CUDA build) and `pip install -e .` (or `pip install -r requirements.txt`).
2. Prepare frozen dataset splits (`sha256: a1c79c9cefac9c1dfcf6f7899967f54535fc937364f999964fe96e34c2f21384`):
   ```bash
   python -m rlvr prepare
   ```
3. Inspect hardware & BF16/FP16 support, then run the V100 FP16 pilot (`P0 -> P48`, dev eval, probes) and formal `P64` matrix + Week 4 evaluation:
   ```bash
   python -m rlvr env
   bash scripts/run-v100-pilot.sh
   bash scripts/run-week3-week4.sh
   ```
   *(Scripts auto-detect `/hy-tmp` if present, or safely default to `.hf_cache` and `runs/` inside the repository root; custom overrides via `BASE`, `HF_HOME`, `OUT`, `PILOT`, `BACKUP`, `CONFIG`.)*

</details>

---

## Scope, Limitations & Reproducibility Notes

- **Scope**: Results apply to `Qwen3-1.7B-Base` + LoRA (`r=16`), GSM8K / GSM-Symbolic P1, synchronous 1-step GRPO, and 2 paired training seeds (`17, 43`).
- **Loss Normalization Denominator**: `grpo_loss` divides by total valid response tokens (`N_valid`) across all arms. While 20% `LAG` retains nearly 1:1 gradient norm parity with `ALL` (`0.551` vs `0.559`), an explicit `÷ N_selected` normalization ablation and extra seeds for `LAG`/`BASE`/`ENT` remain natural follow-ups.
- **Total Clean Compute Budget**: **12.12 GPU·hours** on a single Tesla V100-PCIE-16GB (`0.49h` Week 1 + `0.02h` Week 2 replay + `3.60h` Week 3 training + `8.01h` 79 evaluations; `13.96h` including pre-fix exploratory runs, well within a 48h budget).
