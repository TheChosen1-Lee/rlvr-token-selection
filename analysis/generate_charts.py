import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

ARMS = ["LAG", "BASE", "ENT", "ALL", "RAND", "LOWP"]
ARM_LABELS = {
    "LAG": "LAG\n(滚动K=16)",
    "BASE": "BASE\n(固定基座)",
    "ENT": "ENT\n(高熵20%)",
    "ALL": "ALL\n(全量100%)",
    "RAND": "RAND\n(随机20%)",
    "LOWP": "LOWP\n(低概率)",
}
ARM_SHORT = {
    "LAG": "LAG (滚动历史)",
    "BASE": "BASE (固定基座)",
    "ENT": "ENT (高熵)",
    "ALL": "ALL (全量)",
    "RAND": "RAND (随机)",
    "LOWP": "LOWP (低概率)",
}
COLORS = {
    "LAG": "#0F6B5B",
    "BASE": "#2B7BBA",
    "ENT": "#E07A2B",
    "ALL": "#475569",
    "RAND": "#94A3B8",
    "LOWP": "#C93B3B",
    "ALIGN": "#7E4EAC",
    "OPPOSE": "#A8749D",
    "P0": "#64748B",
}


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, fig_dir, stem):
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png / .pdf")


def fig01_main_test(data, fig_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    fig.subplots_adjust(hspace=0.34, wspace=0.25)

    td = data["test_details"]
    p0 = data["summary_week4"]["p0_baseline"]["test_384x4"]
    comps = data["summary_week4"]["paired_comparisons_95ci"]

    for col, (mode, title) in enumerate([
        ("eqtime", "(a) 等 GPU 时间口径 GSM8K 主测试（384 题 × 4 采样）"),
        ("P64", "(b) 等训练轮数终点 P64 GSM8K 主测试（384 题 × 4 采样）"),
    ]):
        ax = axes[0, col]
        style_ax(ax, "y")
        x = np.arange(len(ARMS))
        w = 0.36
        avg_vals = [td[mode][a]["avg4"] * 100 for a in ARMS]
        pass_vals = [td[mode][a]["pass4"] * 100 for a in ARMS]
        bar_colors = [COLORS[a] for a in ARMS]

        bars1 = ax.bar(x - w / 2, avg_vals, width=w, color=bar_colors, edgecolor="white", linewidth=0.8, zorder=3, label="Avg@4 (双种子均值)")
        bars2 = ax.bar(x + w / 2, pass_vals, width=w, color=bar_colors, alpha=0.36, edgecolor=bar_colors, linewidth=1.3, zorder=3, label="Pass@4 (双种子均值)")

        # Seed scatter overlay on Avg@4
        for i, a in enumerate(ARMS):
            s17 = td[mode][a]["s17"]["avg4"] * 100
            s43 = td[mode][a]["s43"]["avg4"] * 100
            ax.scatter([x[i] - w / 2], [s17], color="#1E293B", marker="o", s=24, zorder=5, label="seed=17" if i == 0 else "")
            ax.scatter([x[i] - w / 2], [s43], color="#1E293B", marker="^", s=28, facecolors="white", linewidths=1.2, zorder=5, label="seed=43" if i == 0 else "")

        ax.axhline(p0["avg@4"] * 100, color="#64748B", linestyle=":", linewidth=1.3, zorder=2)
        ax.text(-0.42, p0["avg@4"] * 100 + 1.2, f"P0 Avg@4: {p0['avg@4']*100:.1f}%", fontsize=8.0, color="#334155", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))
        ax.axhline(p0["pass@4"] * 100, color="#94A3B8", linestyle="-.", linewidth=1.1, zorder=2)
        ax.text(5.42, p0["pass@4"] * 100 + 1.2, f"P0 Pass@4: {p0['pass@4']*100:.1f}%", fontsize=8.0, color="#475569", ha="right",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))

        for b, v in zip(bars1, avg_vals):
            ax.text(b.get_x() + b.get_width() / 2, max(v, td[mode][ARMS[int(round(b.get_x() + w / 2))]]["s43"]["avg4"] * 100) + 1.3,
                    f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
        for b, v in zip(bars2, pass_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#334155")

        if mode == "eqtime":
            xlabels = [f"{a}\n(P{td[mode][a]['s17']['update']},P{td[mode][a]['s43']['update']})" for a in ARMS]
        else:
            xlabels = [ARM_LABELS[a] for a in ARMS]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.set_ylim(30, 100)
        ax.set_ylabel("准确率 (%)", fontsize=10)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
        if col == 0:
            handles = [
                Patch(facecolor="#0F6B5B", label="Avg@4（均值）"),
                Patch(facecolor="#0F6B5B", alpha=0.36, edgecolor="#0F6B5B", label="Pass@4（均值）"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#1E293B", markersize=6, label="seed=17 (Avg@4)"),
                Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#1E293B", markersize=6.5, label="seed=43 (Avg@4)"),
            ]
            ax.legend(handles=handles, loc="lower right", fontsize=8.2, frameon=True, framealpha=0.92, ncol=2)

    # Bottom row: Forest plots of LAG minus each baseline (95% Bootstrap CI)
    pair_order = [
        ("LAG_minus_ENT", "LAG − ENT\n(高熵)"),
        ("LAG_minus_LOWP", "LAG − LOWP\n(低概率)"),
        ("LAG_minus_BASE", "LAG − BASE\n(固定基座)"),
        ("LAG_minus_ALL", "LAG − ALL\n(全量 100%)"),
        ("LAG_minus_RAND", "LAG − RAND\n(随机 20%)"),
    ]
    for col, (bench_key, title) in enumerate([
        ("test_eqtime_384x4", "(c) 等时间口径：LAG 相对对照组 Avg@4 差值与 95% 区间"),
        ("test_P64_384x4", "(d) 等轮数 P64：LAG 相对对照组 Avg@4 差值与 95% 区间"),
    ]):
        ax = axes[1, col]
        style_ax(ax, "x")
        y = np.arange(len(pair_order))[::-1]
        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
        ax.axvline(2.0, color="#0F6B5B", linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
        ax.text(2.15, 4.46, "+2% 门槛", fontsize=8.2, color="#0F6B5B", va="center")

        for idx, (pkey, plabel) in enumerate(pair_order):
            row = comps[bench_key][pkey]
            mean_d = row["mean_difference"] * 100
            lo, hi = row["interval"][0] * 100, row["interval"][1] * 100
            s17_d = next(r["difference"] for r in row["per_seed"] if r["seed"] == 17) * 100
            s43_d = next(r["difference"] for r in row["per_seed"] if r["seed"] == 43) * 100
            sig = lo > 0
            both_pos = s17_d > 0 and s43_d > 0
            c = "#0F6B5B" if (sig and both_pos) else ("#B45309" if sig else "#64748B")
            yi = y[idx]
            ax.errorbar(mean_d, yi, xerr=[[mean_d - lo], [hi - mean_d]], fmt="D", color=c,
                        ecolor=c, elinewidth=2.4, capsize=5, markersize=7, zorder=4)
            ax.scatter([s17_d], [yi + 0.16], color="#1E293B", marker="o", s=26, zorder=5)
            ax.scatter([s43_d], [yi - 0.16], color="#1E293B", marker="^", s=30, facecolors="white", linewidths=1.2, zorder=5)
            star = " ★" if (sig and both_pos and mean_d >= 2.0) else (" †" if (sig and not both_pos) else "")
            ax.text(hi + 0.28, yi, f"{mean_d:+.2f}% [{lo:+.2f}, {hi:+.2f}]{star}",
                    va="center", ha="left", fontsize=8.4, fontweight="bold" if (sig and both_pos) else "normal", color=c)

        ax.set_yticks(y)
        ax.set_yticklabels([p[1] for p in pair_order], fontsize=9.2)
        ax.set_xlim(-3.2, 16.0)
        ax.set_ylim(-0.72, 4.68)
        ax.set_xlabel("Avg@4 按题配对差值（百分点，2,000 次 Bootstrap）", fontsize=9.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
        if col == 0:
            ax.text(15.7, -0.60, "† 按题 95% CI>0 但双种子异号（需区分训练种子方差）", ha="right", va="bottom", fontsize=7.9, color="#B45309")
        if col == 1:
            ax.text(15.7, -0.60, "★ 双种子同向且均值≥+2%、95%下界>0（○ s17  △ s43）", ha="right", va="bottom", fontsize=8.0, color="#0F6B5B")

    fig.suptitle("图 1  GSM8K 主测试集双口径性能总览与按题配对统计检验（Qwen3-1.7B-Base + LoRA）",
                 fontsize=13.5, fontweight="bold", y=0.98, color="#0F172A")
    save_fig(fig, fig_dir, "fig01_main_test_comparison")


def fig02_p1_and_reasoning(data, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))
    fig.subplots_adjust(wspace=0.25)

    # Panel (a): GSM-Symbolic P1 (100x2)
    ax = axes[0]
    style_ax(ax, "y")
    by_as = {(b["arm"], b["seed"]): b for b in data["summary_week4"]["branches"]}
    p0_p1 = data["summary_week4"]["p0_baseline"]["p1_100x2"]

    eq_avg = [(by_as[(a, 17)]["p1_eqtime"]["avg@2"] + by_as[(a, 43)]["p1_eqtime"]["avg@2"]) * 50 for a in ARMS]
    p64_avg = [(by_as[(a, 17)]["p1_P64"]["avg@2"] + by_as[(a, 43)]["p1_P64"]["avg@2"]) * 50 for a in ARMS]
    p64_pass = [(by_as[(a, 17)]["p1_P64"]["pass@2"] + by_as[(a, 43)]["p1_P64"]["pass@2"]) * 50 for a in ARMS]

    x = np.arange(len(ARMS))
    w = 0.34
    b1 = ax.bar(x - w / 2, eq_avg, width=w, color=[COLORS[a] for a in ARMS], alpha=0.45, edgecolor=[COLORS[a] for a in ARMS], linewidth=1.2, zorder=3, label="等时间 Avg@2")
    b2 = ax.bar(x + w / 2, p64_avg, width=w, color=[COLORS[a] for a in ARMS], edgecolor="white", linewidth=0.8, zorder=3, label="等轮数 P64 Avg@2")
    ax.plot(x + w / 2, p64_pass, color="#0F172A", marker="D", markersize=6, linewidth=1.5, linestyle="--", zorder=5, label="P64 Pass@2")

    ax.axhline(p0_p1["avg@2"] * 100, color="#64748B", linestyle=":", linewidth=1.4, zorder=2)
    ax.text(5.45, p0_p1["avg@2"] * 100 + 1.0, f"P0 基座 Avg@2: {p0_p1['avg@2']*100:.1f}%", fontsize=8.5, ha="right", color="#475569")

    for i, (v1, v2, vp) in enumerate(zip(eq_avg, p64_avg, p64_pass)):
        ax.text(x[i] - w / 2 - 0.03, v1 + 0.8, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax.text(x[i] + w / 2 + 0.03, v2 + 0.8, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
        ax.text(x[i] + w / 2, vp + 2.0, f"{vp:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#1E293B")

    ax.annotate("RAND 过拟合退化\n(29.8% → 25.3%)", xy=(4 + w / 2, p64_avg[4]), xytext=(3.45, 16.5),
                arrowprops=dict(arrowstyle="->", color="#C93B3B", lw=1.2), fontsize=8.2, color="#C93B3B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FCA5A5"))

    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in ARMS], fontsize=8.8)
    ax.set_ylim(0, 66)
    ax.set_ylabel("正确率 (%)", fontsize=10)
    ax.set_title("(a) GSM-Symbolic P1 题面扰动稳健性（100 题 × 2 采样）", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    # Panel (b): Parse Rate vs Conditional Accuracy (given parsed) on P64 GSM8K Test
    ax = axes[1]
    style_ax(ax, "y")
    td64 = data["test_details"]["P64"]
    parse_vals = [td64[a]["parse_rate"] * 100 for a in ARMS]
    cond_vals = [td64[a]["acc_given_parsed"] * 100 for a in ARMS]
    lens = [td64[a]["mean_len"] for a in ARMS]

    b_cond = ax.bar(x, cond_vals, width=0.52, color=[COLORS[a] for a in ARMS], edgecolor="white", zorder=3, label="条件推理正确率 (给定解析成功)")
    ax.plot(x, parse_vals, color="#0F172A", marker="s", markersize=6.5, linewidth=1.8, zorder=5, label="答案格式解析率 (Parse Rate)")

    for i, (vc, vp, ln) in enumerate(zip(cond_vals, parse_vals, lens)):
        ax.text(x[i], vc + 1.0, f"{vc:.2f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=COLORS[ARMS[i]])
        ax.text(x[i], vp - 3.6, f"{vp:.1f}%", ha="center", va="top", fontsize=8.0, color="#1E293B")
        ax.text(x[i], 53.0, f"均长\n{ln:.0f} tok", ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")

    ax.annotate("六组格式解析率接近（97.2%–97.5%）\n增益不太可能主要来自格式改善",
                xy=(0.25, 97.4), xytext=(0.45, 84.5),
                arrowprops=dict(arrowstyle="->", color="#0F6B5B", lw=1.2),
                fontsize=8.4, color="#0F6B5B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#6EE7B7"))

    ax.set_xticks(x)
    ax.set_xticklabels([ARM_LABELS[a] for a in ARMS], fontsize=8.8)
    ax.set_ylim(48, 105)
    ax.set_ylabel("百分比 (%)", fontsize=10)
    ax.set_title("(b) P64 主测试拆解：格式解析率 vs 条件正确率", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.61), fontsize=8.3, frameon=True, framealpha=0.94)

    fig.suptitle("图 2  扰动泛化能力与格式/条件正确率拆解验证", fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A")
    save_fig(fig, fig_dir, "fig02_p1_perturbation_and_reasoning")


def fig03_learning_curves(data, fig_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.subplots_adjust(wspace=0.26)

    by_as = {(b["arm"], b["seed"]): b for b in data["summary_week4"]["branches"]}
    p0_dev = data["summary_week4"]["p0_baseline"]["dev_128x2"]["avg@2"] * 100

    # (a) Dev learning curve P0 -> P24 -> P44 -> P64
    ax = axes[0]
    style_ax(ax, "y")
    xs = [0, 24, 44, 64]
    ax.axvline(24, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.text(24.8, 43.0, "P24 公共分叉", fontsize=8.2, color="#475569")
    for a in ARMS:
        b17, b43 = by_as[(a, 17)], by_as[(a, 43)]
        ys = [
            p0_dev,
            (b17["dev_P24"]["avg@2"] + b43["dev_P24"]["avg@2"]) * 50,
            (b17["dev_P44"]["avg@2"] + b43["dev_P44"]["avg@2"]) * 50,
            (b17["dev_P64"]["avg@2"] + b43["dev_P64"]["avg@2"]) * 50,
        ]
        lw = 2.8 if a == "LAG" else (2.1 if a in ("ENT", "BASE", "LOWP") else 1.7)
        mk = "D" if a == "LAG" else "o"
        ax.plot(xs, ys, marker=mk, markersize=6 if a == "LAG" else 4.8, linewidth=lw, color=COLORS[a], label=f"{a} ({ys[-1]:.1f}%)", zorder=5 if a == "LAG" else 3)

    ax.annotate("LAG 后程发力\n(+8.0% P44→P64)", xy=(64, 74.61), xytext=(36, 78.2),
                arrowprops=dict(arrowstyle="->", color="#0F6B5B", lw=1.3), fontsize=8.3, color="#0F6B5B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7"))
    ax.set_xticks(xs)
    ax.set_xticklabels(["P0", "P24", "P44", "P64"])
    ax.set_ylim(38, 84)
    ax.set_ylabel("Dev Avg@2 (%)", fontsize=10)
    ax.set_xlabel("训练更新轮次", fontsize=9.5)
    ax.set_title("(a) 开发集同轮数学习曲线 (128×2)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    # (b) Training reward 5-round moving average (P25..P64, 2-seed mean)
    ax = axes[1]
    style_ax(ax, "y")
    tc = data["train_curves"]
    rounds = np.arange(25, 65)
    win = 6
    kernel = np.ones(win) / win
    for a in ARMS:
        raw = np.array(tc[a]["mean_reward_2seed"]) * 100
        sm = np.convolve(raw, kernel, mode="valid")
        r_sm = rounds[win - 1:]
        lw = 2.8 if a == "LAG" else (2.2 if a in ("LOWP", "ENT") else 1.6)
        ls = "--" if a == "LOWP" else "-"
        ax.plot(r_sm, sm, linewidth=lw, linestyle=ls, color=COLORS[a], label=f"{a} (末12轮 {tc[a]['summary']['mean_reward_P53_64']*100:.1f}%)", zorder=5 if a in ("LAG", "LOWP") else 3)

    ax.annotate("LOWP 后期失稳下跌\n(末段 61.5%)", xy=(56.5, 55.2), xytext=(47.5, 51.8),
                arrowprops=dict(arrowstyle="->", color="#C93B3B", lw=1.3), fontsize=8.0, color="#C93B3B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FCA5A5"))
    ax.set_ylim(49.5, 80)
    ax.set_xlabel("训练更新轮次（6 轮滑动均值）", fontsize=9.5)
    ax.set_ylabel("训练池采样正确率 (%)", fontsize=10)
    ax.set_title("(b) 第 3 周在线训练奖励动态 (P25–P64)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.94)

    # (c) Gradient norm & clip counts (P25..P64 across 80 rounds)
    ax = axes[2]
    style_ax(ax, "y")
    x = np.arange(len(ARMS))
    gns = [tc[a]["summary"]["grad_norm_mean"] for a in ARMS]
    clips = [tc[a]["summary"]["grad_clips_of_80"] for a in ARMS]
    bars = ax.bar(x, gns, width=0.55, color=[COLORS[a] for a in ARMS], edgecolor="white", zorder=3)
    for b, g, c in zip(bars, gns, clips):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.018, f"{g:.3f}\n({c}/80剪)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold" if g > 0.7 else "normal", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(ARMS, fontsize=9)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("平均梯度范数 (Grad Norm)", fontsize=10)
    ax.set_xlabel("实验分组（括号内为触发裁剪上限 1.0 次数）", fontsize=9)
    ax.set_title("(c) 梯度稳定性与裁剪频次对比", fontsize=11, fontweight="bold", pad=8)

    fig.suptitle("图 3  开发集学习曲线、第 3 周在线训练奖励走势与梯度稳定性对比", fontsize=13.5, fontweight="bold", y=1.02, color="#0F172A")
    save_fig(fig, fig_dir, "fig03_learning_curves_dev_and_train")


def fig04_week1_pilot_fix(data, fig_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8))
    fig.subplots_adjust(wspace=0.28)

    w1 = data["week1_pilots"]
    # (a) Before vs After Fix metrics
    ax = axes[0]
    style_ax(ax, "y")
    cats = ["单轮耗时\n(秒)", "末32轮\n截断率 (%)", "Dev P48\nAvg@2 (%)"]
    pre_vals = [w1["v100_512_nostop"]["last32_wall_s"], w1["v100_512_nostop"]["last32_trunc"] * 100, w1["v100_512_nostop"]["dev_P48_avg2"] * 100]
    cln_vals = [w1["v100_256_clean_stop"]["last32_wall_s"], w1["v100_256_clean_stop"]["last32_trunc"] * 100, w1["v100_256_clean_stop"]["dev_P48_avg2"] * 100]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, pre_vals, width=w, color="#94A3B8", edgecolor="white", label="修正前 (512 无早停)", zorder=3)
    b2 = ax.bar(x + w / 2, cln_vals, width=w, color="#0F6B5B", edgecolor="white", label="修正后 (256+Question:早停)", zorder=3)
    for b, v in zip(b1, pre_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, color="#475569")
    for b, v in zip(b2, cln_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f}" if v < 5 else f"{v:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F6B5B")
    ax.annotate("提速 2.27×", xy=(0 + w / 2, 26.8), xytext=(0.05, 40), arrowprops=dict(arrowstyle="->", color="#0F6B5B", lw=1.2), fontsize=8.3, color="#0F6B5B", fontweight="bold")
    ax.annotate("+3.91%", xy=(2 + w / 2, 74.8), xytext=(1.75, 83.5), arrowprops=dict(arrowstyle="->", color="#0F6B5B", lw=1.2), fontsize=8.5, color="#0F6B5B", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 92)
    ax.set_title("(a) 第 1 周“一次修正”前后关键指标", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (b) Token pollution diagnosis before fix (from verified pilot-s17 rollout anatomy)
    ax = axes[1]
    style_ax(ax, "x")
    y = np.arange(3)[::-1]
    labels = ["修正前全部\n有效训练词", "修正前 LOWP\nTop-20% 掩码", "修正后全部\n有效训练词"]
    real_sol = [46.0, 31.8, 97.0]
    stop_tok = [0.0, 0.0, 3.0]
    halluc = [54.0, 68.2, 0.0]
    ax.barh(y, real_sol, height=0.52, color="#0F6B5B", label="真实解题推理 token", zorder=3)
    ax.barh(y, stop_tok, left=real_sol, height=0.52, color="#2B7BBA", label="停止边界符 (Question:)", zorder=3)
    ax.barh(y, halluc, left=np.array(real_sol) + np.array(stop_tok), height=0.52, color="#C93B3B", alpha=0.85, label="答案后自编新题 (噪声)", zorder=3)
    for yi, r, h in zip(y, real_sol, halluc):
        ax.text(r / 2, yi, f"{r:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        if h > 10:
            ax.text(r + h / 2, yi, f"{h:.1f}% 污染", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Token 占比 (%)", fontsize=9.5)
    ax.set_title("(b) 答案后幻觉续写污染诊断与清除", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=7.8, frameon=True)

    # (c) P0 -> P48 per-question transition matrix (256 dev questions)
    ax = axes[2]
    trans = np.array(w1["v100_256_clean_stop"]["p0_to_p48_transition_matrix"])
    im = ax.imshow(trans, cmap="YlGn", vmin=0, vmax=65)
    for i in range(3):
        for j in range(3):
            val = trans[i, j]
            tag = "↑" if j > i else ("↓" if j < i else "=")
            txt_c = "white" if val > 38 else "#0F172A"
            ax.text(j, i, f"{val} 题\n({tag})", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_c)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["0/2 对", "1/2 对", "2/2 全对"], fontsize=9)
    ax.set_yticklabels(["P0: 0/2", "P0: 1/2", "P0: 2/2"], fontsize=9)
    ax.set_xlabel("P48 答对次数（共 256 道开发题）", fontsize=9.5)
    ax.set_title("(c) P0 → P48 逐题迁移矩阵 (净进 89 题)", fontsize=11, fontweight="bold", pad=8)

    fig.suptitle("图 4  第 1 周 Pilot 根因诊断、早停修正收益与开发集逐题迁移分析", fontsize=13.5, fontweight="bold", y=1.02, color="#0F172A")
    save_fig(fig, fig_dir, "fig04_week1_pilot_fix_and_diagnostics")


def fig05_mask_overlaps(data, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.subplots_adjust(wspace=0.26)

    # (a) Overlap evolution across replay batches (P24-27, P34-37, P44-47) & probe points
    ax = axes[0]
    style_ax(ax, "y")
    pb = data["probe_by_update"]
    us = [24, 36, 48]
    def get_p(u, a, b):
        ov = pb[str(u)]["overlap"]
        return ov.get(f"{a}/{b}", ov.get(f"{b}/{a}")) * 100

    series = [
        ("ENT / LOWP", [get_p(u, "ENT", "LOWP") for u in us], "#E07A2B", "s", "-"),
        ("K16_LAG / K24_LAG", [get_p(u, "K16_LAG", "K24_LAG") for u in us], "#0F6B5B", "^", "--"),
        ("K8_LAG / K16_LAG", [get_p(u, "K8_LAG", "K16_LAG") for u in us], "#14B8A6", "v", ":"),
        ("BASE / K16_LAG", [get_p(u, "BASE", "K16_LAG") for u in us], "#2B7BBA", "D", "-"),
        ("LOWP / K16_LAG", [get_p(u, "LOWP", "K16_LAG") for u in us], "#C93B3B", "o", "-"),
        ("K16_LAG / ALIGN", [get_p(u, "K16_LAG", "ALIGN") for u in us], "#7E4EAC", "P", "-."),
    ]
    y_nudge = {"K8_LAG / K16_LAG": 1.6, "K16_LAG / K24_LAG": -1.6}
    for label, vals, col, mk, ls in series:
        ax.plot(us, vals, marker=mk, markersize=7, linewidth=2.3, color=col, linestyle=ls, label=label)
        ax.text(48.6, vals[-1] + y_nudge.get(label, 0.0), f"{vals[-1]:.1f}%", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold")

    ax.axhline(90.0, color="#DC2626", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(36.0, 91.0, "90% 等效预警线", fontsize=8.2, color="#DC2626", ha="center")
    ax.axhline(20.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax.text(24.3, 21.5, "独立随机参照 (20%)", fontsize=8.0, color="#64748B")

    ax.set_xticks(us)
    ax.set_xticklabels(["P24", "P36", "P48"], fontsize=9.5)
    ax.set_xlim(22.5, 52.8)
    ax.set_ylim(15, 105)
    ax.set_ylabel("Top-20% 掩码重合度 (%)", fontsize=10)
    ax.set_xlabel("检查点轮次（同批新鲜训练题探针）", fontsize=9.5)
    ax.set_title("(a) 关键掩码重合度随训练轮次演化", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), fontsize=8.0, frameon=True, framealpha=0.92)

    # (b) Full 9x9 overlap heatmap at P48
    ax = axes[1]
    order = ["RAND", "ENT", "LOWP", "BASE", "K8_LAG", "K16_LAG", "K24_LAG", "ALIGN", "OPPOSE"]
    short = ["RAND", "ENT", "LOWP", "BASE", "K8", "K16", "K24", "ALIGN", "OPP"]
    ov48 = pb["48"]["overlap"]
    mat = np.ones((len(order), len(order))) * 100.0
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i != j:
                mat[i, j] = ov48.get(f"{a}/{b}", ov48.get(f"{b}/{a}", 0.0)) * 100.0

    im = ax.imshow(mat, cmap="YlGnBu", vmin=15, vmax=100)
    for i in range(len(order)):
        for j in range(len(order)):
            v = mat[i, j]
            c = "white" if v > 65 else "#0F172A"
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.0, color=c, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(short)))
    ax.set_yticks(range(len(short)))
    ax.set_xticklabels(short, fontsize=8.5, rotation=30, ha="right")
    ax.set_yticklabels(short, fontsize=8.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("重合度 (%)", fontsize=9)
    ax.set_title("(b) P48 检查点 9 组掩码两两重合度矩阵 (%)", fontsize=11.5, fontweight="bold", pad=10)

    fig.suptitle("图 5  同轨迹掩码重合度演化与滞后窗口 K 敏感性分析", fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A")
    save_fig(fig, fig_dir, "fig05_mask_overlap_and_lag_sensitivity")


def fig06_direction_ablation(data, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))
    fig.subplots_adjust(wspace=0.25)

    # (a) 12-batch replay direction strata & gradient coverage
    ax = axes[0]
    style_ax(ax, "y")
    ds = data["replay_direction_strata"]
    keys = ["adv_pos_d_pos", "adv_pos_d_neg", "adv_neg_d_pos", "adv_neg_d_neg", "zero_difference_nonzero_adv"]
    xlabels = ["A>0, d>0\n(对且增)", "A>0, d<0\n(对但减)", "A<0, d>0\n(错且增!)", "A<0, d<0\n(错且减)", "A≠0, d=0\n(无变化)"]
    x = np.arange(len(keys))
    w = 0.26
    lag_c = [ds[k]["K16_LAG"] for k in keys]
    aln_c = [ds[k]["ALIGN"] for k in keys]
    opp_c = [ds[k]["OPPOSE"] for k in keys]
    elig = [ds[k]["eligible"] for k in keys]

    ax.bar(x - w, lag_c, width=w, color=COLORS["LAG"], label="K16_LAG (梯度覆盖 84.0%)", zorder=3)
    ax.bar(x, aln_c, width=w, color=COLORS["ALIGN"], label="ALIGN (梯度覆盖 46.3%)", zorder=3)
    ax.bar(x + w, opp_c, width=w, color=COLORS["OPPOSE"], alpha=0.75, label="OPPOSE (梯度覆盖 46.6%)", zorder=3)

    for i in range(len(keys)):
        top = max(lag_c[i], aln_c[i], opp_c[i])
        ax.text(x[i], top + 65, f"池:{elig[i]}", ha="center", va="bottom", fontsize=7.8, color="#475569")

    ax.annotate("负优势中 93% 满足 d>0\nALIGN 漏惩罚 613 个自信错词\n被迫用 d=0 凑数 (259 个)!",
                xy=(2, aln_c[2] + 30), xytext=(2.42, 2320),
                arrowprops=dict(arrowstyle="->", color="#7E4EAC", lw=1.2),
                fontsize=8.2, color="#5B21B6", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#C4B5FD"))

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.6)
    ax.set_ylim(0, 2900)
    ax.set_ylabel("12 批累计选中 Token 数", fontsize=10)
    ax.set_title("(a) 离线回放：优势 × 变化方向四象限选中分布", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    # (b) Online P32 Dev Paired Evaluation: ALIGN vs LAG
    ax = axes[1]
    style_ax(ax, "y")
    ad = data["align_details"]
    groups = ["seed=17\nAvg@2", "seed=43\nAvg@2", "双种子均值\nAvg@2", "seed=17\n解析率", "seed=43\n解析率"]
    lag_v = [
        ad["s17"]["LAG"]["avg2"] * 100,
        ad["s43"]["LAG"]["avg2"] * 100,
        (ad["s17"]["LAG"]["avg2"] + ad["s43"]["LAG"]["avg2"]) * 50,
        ad["s17"]["LAG"]["parse_rate"] * 100,
        ad["s43"]["LAG"]["parse_rate"] * 100,
    ]
    aln_v = [
        ad["s17"]["ALIGN"]["avg2"] * 100,
        ad["s43"]["ALIGN"]["avg2"] * 100,
        (ad["s17"]["ALIGN"]["avg2"] + ad["s43"]["ALIGN"]["avg2"]) * 50,
        ad["s17"]["ALIGN"]["parse_rate"] * 100,
        ad["s43"]["ALIGN"]["parse_rate"] * 100,
    ]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax.bar(x - w / 2, lag_v, width=w, color=COLORS["LAG"], edgecolor="white", label="LAG (P32)", zorder=3)
    b2 = ax.bar(x + w / 2, aln_v, width=w, color=COLORS["ALIGN"], edgecolor="white", label="ALIGN (P32)", zorder=3)
    for idx_b, (b, v) in enumerate(zip(b1, lag_v)):
        dx = -0.04 if idx_b == 4 else 0.0
        ax.text(b.get_x() + b.get_width() / 2 + dx, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F6B5B")
    for idx_b, (b, v) in enumerate(zip(b2, aln_v)):
        dx = 0.04 if idx_b == 4 else 0.0
        ax.text(b.get_x() + b.get_width() / 2 + dx, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#6B21A8")

    ax.annotate("ALIGN − LAG = −19.14%\n95% CI: [−23.83%, −14.45%]",
                xy=(2 + w / 2, aln_v[2] + 5.2), xytext=(0.15, 86.5),
                arrowprops=dict(arrowstyle="->", color="#C93B3B", lw=1.3),
                fontsize=8.6, color="#991B1B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5"))

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("百分比 (%)", fontsize=10)
    ax.set_title("(b) 在线短跑验证：P32 开发集 (128×2) ALIGN 显著崩塌", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.92)

    fig.suptitle("图 6  方向消融（ALIGN vs LAG）：离线机制诊断与在线训练结果高度一致", fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A")
    save_fig(fig, fig_dir, "fig06_direction_ablation_align")


def fig07_retention_and_adaptive(data, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))
    fig.subplots_adjust(wspace=0.25)

    # (a) Fixed retention sweep (10%, 20%, 40%) + P48 arm gradient coverage
    ax = axes[0]
    style_ax(ax, "y")
    rs = data["replay_retention_sweep"]
    xs = [10, 20, 40]
    ys = [rs["0.1"]["grad_coverage_mean"] * 100, rs["0.2"]["grad_coverage_mean"] * 100, rs["0.4"]["grad_coverage_mean"] * 100]
    ax.plot(xs, ys, marker="D", markersize=8, linewidth=2.8, color=COLORS["LAG"], label="K16_LAG 12批平均梯度覆盖", zorder=4)
    for xi, yi in zip(xs, ys):
        ax.text(xi, yi + 2.2, f"{yi:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F6B5B")

    # Overlay P48 gradient coverage of all arms at 20%
    gc48 = data["probe_by_update"]["48"]["gradient_coverage"]
    ax.scatter([20], [gc48["K16_LAG"] * 100], marker="*", s=150, color="#0F6B5B", zorder=6, label=f"P48 后期 K16_LAG ({gc48['K16_LAG']*100:.1f}%)")
    ax.scatter([20], [gc48["BASE"] * 100], marker="s", s=70, color=COLORS["BASE"], zorder=5, label=f"P48 后期 BASE ({gc48['BASE']*100:.1f}%)")
    ax.scatter([20], [gc48["RAND"] * 100], marker="x", s=85, linewidths=2.2, color=COLORS["LOWP"], zorder=5, label=f"P48 后期 RAND ({gc48['RAND']*100:.1f}%)")
    ax.plot([0, 45], [0, 45], linestyle=":", color="#94A3B8", linewidth=1.2, label="随机基线 y = x")

    ax.annotate("20% 为性价比拐点\n10%→20%: +27.2% 覆盖\n20%→40%: 仅 +14.3%",
                xy=(20, ys[1]), xytext=(23.5, 58),
                arrowprops=dict(arrowstyle="->", color="#0F6B5B", lw=1.2), fontsize=8.4, color="#0F6B5B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7"))

    ax.set_xticks([10, 20, 30, 40])
    ax.set_xticklabels(["10%", "20%", "30%", "40%"])
    ax.set_xlim(5, 44)
    ax.set_ylim(0, 108)
    ax.set_xlabel("保留比例 ρ", fontsize=10)
    ax.set_ylabel("局部梯度代理覆盖率 (%)", fontsize=10)
    ax.set_title("(a) 固定保留率扫描（10% / 20% / 40%）与各组参照", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    # (b) Adaptive retention per-batch (8 calibration + 4 held-out)
    ax = axes[1]
    style_ax(ax, "y")
    ar = data["replay_adaptive_retention"]
    cal_rows = ar["calibration"]["rows"]
    ho_rows = ar["held_out"]["rows"]
    all_rows = cal_rows + ho_rows
    updates = [b["update"] for b in data["replay_per_batch"]]
    idx = np.arange(len(all_rows))

    adp_ret = [r["adaptive"] / r["valid"] * 100 for r in all_rows]
    fix_cov = [(r["fixed_gradient"] / r["gradient_total"] * 100) if r["gradient_total"] > 0 else np.nan for r in all_rows]
    adp_cov = [(r["adaptive_gradient"] / r["gradient_total"] * 100) if r["gradient_total"] > 0 else np.nan for r in all_rows]

    ax.axvspan(7.5, 11.6, color="#FEF3C7", alpha=0.45, zorder=1)
    ax.axvline(7.5, color="#D97706", linestyle="--", linewidth=1.3, zorder=2)
    ax.text(3.5, 102, "前 8 批标定区 (冻结 q=0.80)", ha="center", fontsize=8.6, color="#475569", fontweight="bold")
    ax.text(9.5, 102, "后 4 批留出验证", ha="center", fontsize=8.6, color="#B45309", fontweight="bold")

    ax.bar(idx, adp_ret, width=0.55, color="#2B7BBA", alpha=0.45, edgecolor="#2B7BBA", label="动态保留率 ρ_t (%)", zorder=3)
    ax.axhline(20.0, color="#1E293B", linestyle=":", linewidth=1.3, label="固定保留率 20%", zorder=3)
    ax.plot(idx, fix_cov, marker="o", markersize=5.5, linewidth=2.0, color=COLORS["LAG"], label="固定 20% 梯度覆盖 (%)", zorder=5)
    ax.plot(idx, adp_cov, marker="^", markersize=5.5, linewidth=1.8, linestyle="--", color="#E07A2B", label="动态规则梯度覆盖 (%)", zorder=5)

    ax.text(10, 50, "P46 全零批\n(无梯度)", ha="center", va="center", fontsize=7.6, color="#64748B",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1"))
    ax.text(9.5, 25, f"留出均值:\n动态ρ={ar['held_out']['adaptive_retention']*100:.1f}%\n固定覆盖={ar['held_out']['fixed_gradient_coverage']*100:.1f}%",
            ha="center", va="bottom", fontsize=7.8, color="#92400E",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#F59E0B", alpha=0.94))

    ax.set_xticks(idx)
    ax.set_xticklabels([f"P{u}" for u in updates], fontsize=8.2, rotation=30)
    ax.set_ylim(0, 110)
    ax.set_ylabel("比例 / 覆盖率 (%)", fontsize=10)
    ax.set_xlabel("回放批次（来自种子 17 ALL 轨迹）", fontsize=9.5)
    ax.set_title("(b) 自适应保留率标定与后期留出检验（q = 0.80）", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle("图 7  离线保留率扫描与自适应 ρ 留出检验", fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A")
    save_fig(fig, fig_dir, "fig07_retention_sweep_and_adaptive_rho")


def fig08_compute_and_timing(data, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4))
    fig.subplots_adjust(wspace=0.26)

    # (a) Per-round wall-clock breakdown across 6 arms (2-seed mean, P25..P64)
    ax = axes[0]
    style_ax(ax, "y")
    tb = data["timing_breakdown"]
    x = np.arange(len(ARMS))
    parts = [
        ("rollout_and_reward", "Rollout 生成与判分", "#3B82F6"),
        ("actor_update", "Actor 反向与更新", "#0F6B5B"),
        ("rollout_scoring", "旧策略前向打分", "#94A3B8"),
        ("anchor_scoring", "历史/基座锚点前向", "#E07A2B"),
        ("save", "保存 Adapter/检查点", "#CBD5E1"),
    ]
    bottom = np.zeros(len(ARMS))
    for key, label, col in parts:
        vals = np.array([tb[a][key] for a in ARMS])
        ax.bar(x, vals, bottom=bottom, width=0.56, color=col, edgecolor="white", linewidth=0.5, label=label, zorder=3)
        bottom += vals

    for i, a in enumerate(ARMS):
        tot = bottom[i]
        anc = tb[a]["anchor_scoring"]
        note = f"{tot:.2f}s\n(锚点+{anc:.2f}s)" if anc > 0.1 else f"{tot:.2f}s"
        ax.text(x[i], tot + 0.55, note, ha="center", va="bottom", fontsize=8.2, fontweight="bold" if a == "LAG" else "normal", color="#0F172A")

    ax.set_xticks(x)
    ax.set_xticklabels(ARMS, fontsize=9.2)
    ax.set_ylim(0, 31.5)
    ax.set_ylabel("单轮墙钟耗时（秒，双种子 80 轮均值）", fontsize=10)
    ax.set_title("(a) 六组单轮墙钟耗时分解（V100 FP16, b=32）", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)

    # (b) Four-week GPU-hour accounting vs 48h budget
    ax = axes[1]
    style_ax(ax, "y")
    gh = data["gpu_hours"]
    cp = gh["clean_pipeline"]
    ex = gh["exploratory_pre_fix"]

    weeks = ["第 1 周\nPilot", "第 2 周\n回放/校准", "第 3 周\n正式矩阵", "第 4 周\n全套评估", "四周总计\n(含机动2h)"]
    budget_v = [6.0, 4.0, 27.0, 9.0, 48.0]
    clean_v = [
        cp["W1_clean_pilot_train"] + cp["W1_clean_pilot_eval_probe"],
        cp["W2_replay_only"],
        cp["W3_warmup_s43"] + cp["W3_12_branches_P64"] + cp["W3_align_P32"],
        cp["W4_total_eval"],
        cp["total_clean"],
    ]
    pre_v = [ex["RTX3090_pilot_48r"] + ex["V100_prefix_pilot_and_eval"], 0.0, 0.0, 0.0, ex["RTX3090_pilot_48r"] + ex["V100_prefix_pilot_and_eval"]]

    xw = np.arange(len(weeks))
    w = 0.36
    ax.bar(xw - w / 2, budget_v, width=w, color="#CBD5E1", edgecolor="#94A3B8", label="方案规划上限 (h)", zorder=3)
    ax.bar(xw + w / 2, clean_v, width=w, color="#0F6B5B", edgecolor="white", label="正式干净流程实耗 (h)", zorder=3)
    ax.bar(xw + w / 2, pre_v, bottom=clean_v, width=w, color="#F59E0B", alpha=0.85, edgecolor="white", label="第 1 周修正前探索试跑 (h)", zorder=3)

    for i, (bv, cv, pv) in enumerate(zip(budget_v, clean_v, pre_v)):
        ax.text(xw[i] - w / 2, bv + 0.8, f"{bv:.0f}h", ha="center", va="bottom", fontsize=8.3, color="#64748B")
        tot_u = cv + pv
        lbl = f"{cv:.2f}h\n(+{pv:.1f}h)" if pv > 0.1 else f"{cv:.2f}h"
        dx = 0.08 if i == 0 else 0.0
        ax.text(xw[i] + w / 2 + dx, tot_u + 0.8, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F6B5B")

    ax.annotate("干净全流程仅耗 12.12 GPU·h\n（含修正前探索仅 14.0 h，\n不足 48 h 预算的 30%！）",
                xy=(4 + w / 2, clean_v[4] + pre_v[4] + 5.8), xytext=(1.35, 35.5),
                arrowprops=dict(arrowstyle="->", color="#0F6B5B", lw=1.3),
                fontsize=8.6, color="#0F6B5B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#6EE7B7"))

    ax.set_xticks(xw)
    ax.set_xticklabels(weeks, fontsize=9)
    ax.set_ylim(0, 56)
    ax.set_ylabel("GPU 小时 (V100 16GB 单卡)", fontsize=10)
    ax.set_title("(b) 全四周实际 GPU 算力消耗 vs 预算总表", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.94)

    fig.suptitle("图 8  单轮耗时分解与全四周算力核算", fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A")
    save_fig(fig, fig_dir, "fig08_compute_cost_and_time_matching")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    fig_dir = repo_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((repo_root / "results" / "report_data.json").read_text("utf-8"))

    fig01_main_test(data, fig_dir)
    fig02_p1_and_reasoning(data, fig_dir)
    fig03_learning_curves(data, fig_dir)
    fig04_week1_pilot_fix(data, fig_dir)
    fig05_mask_overlaps(data, fig_dir)
    fig06_direction_ablation(data, fig_dir)
    fig07_retention_and_adaptive(data, fig_dir)
    fig08_compute_and_timing(data, fig_dir)
    print("All 8 figures generated successfully!")


if __name__ == "__main__":
    main()
