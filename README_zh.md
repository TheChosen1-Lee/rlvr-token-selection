# 用历史检查点选择 RLVR 训练 Token（单卡同步 GRPO 实证研究）

[![CI](https://github.com/TheChosen1-Lee/rlvr-token-selection/actions/workflows/ci.yml/badge.svg)](https://github.com/TheChosen1-Lee/rlvr-token-selection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F5E56.svg)](LICENSE)

[**English (README.md)**](README.md) | **中文说明** | [**完整结题报告 PDF**](report/RLVR_Token选择_四周单卡实验结题报告.pdf) | [**完整结题报告 Markdown**](report/RLVR_Token选择_四周单卡实验结题报告.md)

本项目在**单张 NVIDIA Tesla V100-PCIE-16GB** 与统一同步 GRPO 口径下，以 `Qwen/Qwen3-1.7B-Base + LoRA (r=16)` 在 GSM8K 与 GSM-Symbolic P1 上完成四周完整实验：系统对照**滚动历史检查点概率变化（`LAG`，滞后 `K=16`、保留 20% 有效回答 token）**、固定基座（`BASE`）、全词表高熵（`ENT`）、采样低概率（`LOWP`）、随机抽样（`RAND`）与全量更新（`ALL`），并完成方向消融（`ALIGN`）、自适应保留率留出检验与全量逐题日志审计。

---

## 核心实证发现

1. **主实验结果（`LAG` 相对全量 `ALL`、随机 `RAND` 与低概率 `LOWP` 在双口径均双种子胜出）**：
   - **等 GPU 时间口径**（`stride-4` 存盘对齐，`LAG` 仅增耗 `+1.50s/轮` = `+5.8%` 锚点打分，零额外显存 ≤ `5.07 GiB`）：`LAG` 在 GSM8K（`384×4`，`P0` 基座 `38.61%`）达到 **`65.85% Avg@4 / 86.59% Pass@4`**，双种子一致显著击败 `ALL`（`+2.60%`）、`RAND`（`+6.28%`）与 `LOWP`（`+6.48%`）。
   - **等时间严谨边界**：相同 4 轮网格下，`LAG` 对固定基座 `BASE`（`+1.17%`，95% CI `[-0.75%, +3.19%]`）区间跨零暂不定论；对高熵 `ENT` 均值更高（`+2.21%`），但两颗训练种子异号（`s17: -1.82%`，被 4 轮网格截断闲置 `75.1s`；`s43: +6.25%`）。
   - **等训练轮数终点 `P64`**（双种子累计仅比 `ALL` 多耗 `2.5 分钟`）：`LAG` 跃升至 **`68.23% Avg@4 / 87.24% Pass@4`**（`s43 Pass@4 91.93%`），在两颗种子上**全线同向显著击败全部 5 个对照组**（胜 `ALL +4.79%`、`BASE +4.92%`、`ENT +5.44%`、`LOWP +7.49%`、`RAND +7.94%`，95% 下界均 ≥ `+2.83%`）；GSM-Symbolic P1 扰动集达 **`40.75% / Pass@2 55.50%`** 全场第一；六组格式解析率齐平 `97.20%–97.53%`。
2. **三项工程排雷与机制闭环**：
   - **PEFT 历史 Adapter 精度修复**：显式保持历史 LoRA 为 FP32，同权重自差值噪声 `self P95` 由 `0.1321` 降至精确 `0.000000`。
   - **清除答案后自编新题污染**：引入行首 `Question:` 流式早停与 `pad==eos` 安全裁剪，消除 **54.0%** 续写污染（曾吸走 **68.2%** `LOWP` 掩码），实现 **`2.27×` 提速**（`50.60s → 22.31s/轮`）、截断率压至 **`0.49%`**、开发集提升 `+3.91%`。
   - **`ENT/LOWP` 离线高重合却在线分化 & `ALIGN` 崩塌**：独立审计 `Policy.logprobs` 确认无 bug（误差 `<1e-14`）；纯推导中仅 **3–4 个**低熵离群词扛走 `3.2%–3.9%` 梯度代理，致使 `LOWP` 在线梯度飙至 `0.730`（16 次裁剪）后程滑坡；固定配额有符号重排 `ALIGN` 因 `93.2%` 非零优势词 `d>0` 漏罚高自信错词，仅 8 轮即较 `LAG` 下跌 **`-19.14%`**。

---

## 一键复现与审计（无需 GPU）

```bash
pip install -r requirements.txt -r requirements-analysis.txt

# 1. 从 results/ 原始逐题 .jsonl 独立重建主表、95% Bootstrap 区间并执行 logit 级核验
python analysis/verify_report_audit.py

# 2. 从 results/report_data.json 重新生成全部 8 张图表与 8 页中文结题 PDF
python analysis/generate_charts.py
python analysis/build_pdf_report.py

# 3. 运行单元测试与微型 Qwen3 CPU 端到端集成测试（需已安装 PyTorch）
python -m unittest discover -s tests -v
```

完整算力实耗：**12.12 GPU 小时**（含第 1 周修正前探索总计 `13.96 GPU 小时` << 48h 预算）。详见 [完整结题报告 Markdown](report/RLVR_Token选择_四周单卡实验结题报告.md) 与 [结题报告 PDF](report/RLVR_Token选择_四周单卡实验结题报告.pdf)。
