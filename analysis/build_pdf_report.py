import json
from pathlib import Path
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Colors matching the original RLVR plan PDF aesthetic
PRIMARY = colors.HexColor("#0F5C4D")      # Deep Forest Teal
PRIMARY_DARK = colors.HexColor("#0A3F35")
PRIMARY_LIGHT = colors.HexColor("#ECFDF5")
PRIMARY_BORDER = colors.HexColor("#6EE7B7")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")
ROW_ALT = colors.HexColor("#F8FAFC")
GRID_COLOR = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FFF7ED")
WARN_BORDER = colors.HexColor("#FDBA74")


def register_fonts():
    candidates = [
        (Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\msyhbd.ttc"), 0),
        (Path(r"C:\Windows\Fonts\Deng.ttf"), Path(r"C:\Windows\Fonts\Dengb.ttf"), None),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"), 2),
        (Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), 0),
    ]
    for reg, bold, idx in candidates:
        if reg.exists() and bold.exists():
            kw = {"subfontIndex": idx} if idx is not None else {}
            pdfmetrics.registerFont(TTFont("CJK", str(reg), **kw))
            pdfmetrics.registerFont(TTFont("CJK-Bold", str(bold), **kw))
            pdfmetrics.registerFontFamily("CJK", normal="CJK", bold="CJK-Bold", italic="CJK", boldItalic="CJK-Bold")
            return
    raise FileNotFoundError("No supported CJK font found for ReportLab PDF generation.")


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, total_pages):
        page_num = self._pageNumber
        width, height = A4
        self.saveState()
        if page_num > 1:
            self.setStrokeColor(GRID_COLOR)
            self.setLineWidth(0.6)
            self.line(18 * mm, height - 15 * mm, width - 18 * mm, height - 15 * mm)
            self.setFont("CJK", 8)
            self.setFillColor(TEXT_MUTED)
            self.drawString(18 * mm, height - 13 * mm, "RLVR Token 选择 · 四周单卡同步 GRPO 实证结题报告（修订版）")
            self.drawRightString(width - 18 * mm, height - 13 * mm, "Qwen3-1.7B-Base + LoRA (Tesla V100 16GB)")
        self.setStrokeColor(GRID_COLOR)
        self.setLineWidth(0.5)
        self.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
        self.setFont("CJK", 8)
        self.setFillColor(TEXT_MUTED)
        self.drawString(18 * mm, 9.5 * mm, "用历史检查点选择 RLVR 训练 Token  |  2026 年 12 月 5 日")
        self.drawRightString(width - 18 * mm, 9.5 * mm, f"{page_num:02d} / {total_pages:02d}")
        self.restoreState()


def make_styles():
    getSampleStyleSheet()
    S = {}
    S["kicker"] = ParagraphStyle("kicker", fontName="CJK-Bold", fontSize=9.3, leading=13, textColor=PRIMARY, spaceAfter=4)
    S["title"] = ParagraphStyle("title", fontName="CJK-Bold", fontSize=20.5, leading=27, textColor=TEXT_DARK, spaceAfter=5)
    S["subtitle"] = ParagraphStyle("subtitle", fontName="CJK", fontSize=10.6, leading=15.5, textColor=TEXT_MUTED, spaceAfter=10)
    S["h1"] = ParagraphStyle("h1", fontName="CJK-Bold", fontSize=13.6, leading=19.5, textColor=PRIMARY_DARK, spaceBefore=12, spaceAfter=5, keepWithNext=True)
    S["h2"] = ParagraphStyle("h2", fontName="CJK-Bold", fontSize=10.8, leading=15.5, textColor=TEXT_DARK, spaceBefore=8, spaceAfter=3.5, keepWithNext=True)
    S["body"] = ParagraphStyle("body", fontName="CJK", fontSize=9.2, leading=14.8, textColor=TEXT_DARK, alignment=TA_LEFT, wordWrap="CJK", spaceAfter=4.5)
    S["bullet"] = ParagraphStyle("bullet", fontName="CJK", fontSize=9.0, leading=14.4, textColor=TEXT_DARK, alignment=TA_LEFT, wordWrap="CJK", leftIndent=12, firstLineIndent=-8, spaceAfter=3)
    S["callout"] = ParagraphStyle("callout", fontName="CJK", fontSize=8.9, leading=14.2, textColor=TEXT_DARK, alignment=TA_LEFT, wordWrap="CJK")
    S["caption"] = ParagraphStyle("caption", fontName="CJK", fontSize=8.2, leading=12.0, textColor=TEXT_MUTED, alignment=TA_CENTER, wordWrap="CJK", spaceBefore=2.5, spaceAfter=7)
    S["note"] = ParagraphStyle("note", fontName="CJK", fontSize=7.8, leading=11.5, textColor=TEXT_MUTED, alignment=TA_LEFT, wordWrap="CJK", spaceAfter=5)
    S["th"] = ParagraphStyle("th", fontName="CJK-Bold", fontSize=8.1, leading=11.2, textColor=colors.white, alignment=TA_CENTER, wordWrap="CJK")
    S["td"] = ParagraphStyle("td", fontName="CJK", fontSize=7.9, leading=11.0, textColor=TEXT_DARK, alignment=TA_CENTER, wordWrap="CJK")
    S["td_l"] = ParagraphStyle("td_l", fontName="CJK", fontSize=7.9, leading=11.0, textColor=TEXT_DARK, alignment=TA_LEFT, wordWrap="CJK")
    S["td_b"] = ParagraphStyle("td_b", fontName="CJK-Bold", fontSize=7.9, leading=11.0, textColor=PRIMARY_DARK, alignment=TA_CENTER, wordWrap="CJK")
    return S


def callout_box(text_html, S, bg=PRIMARY_LIGHT, border=PRIMARY_BORDER, width=174 * mm):
    tbl = Table([[Paragraph(text_html, S["callout"])]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.7, border),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, PRIMARY if bg == PRIMARY_LIGHT else colors.HexColor("#EA580C")),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
    ]))
    return KeepTogether([tbl, Spacer(1, 5)])


def styled_table(headers, rows, col_widths, S, left_cols=(0,), highlight_rows=()):
    data = [[Paragraph(h, S["th"]) for h in headers]]
    for r_idx, row in enumerate(rows):
        styled_row = []
        for c_idx, cell in enumerate(row):
            if r_idx in highlight_rows and c_idx == 0:
                styled_row.append(Paragraph(f"<b>{cell}</b>", S["td_l"] if c_idx in left_cols else S["td_b"]))
            elif r_idx in highlight_rows:
                styled_row.append(Paragraph(str(cell), S["td_b"] if c_idx not in left_cols else S["td_l"]))
            else:
                styled_row.append(Paragraph(str(cell), S["td_l"] if c_idx in left_cols else S["td"]))
        data.append(styled_row)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.45, GRID_COLOR),
        ("LINEBELOW", (0, 0), (-1, 0), 1.1, PRIMARY_DARK),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
    ]
    for r_idx in range(1, len(data)):
        if (r_idx - 1) in highlight_rows:
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), PRIMARY_LIGHT))
        elif r_idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), ROW_ALT))
    tbl.setStyle(TableStyle(cmds))
    return KeepTogether([tbl, Spacer(1, 5)])


def figure_block(img_path, caption_text, S, max_w=174 * mm, max_h=120 * mm):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    img = Image(str(img_path), width=iw * ratio, height=ih * ratio)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 2.5), img, Paragraph(caption_text, S["caption"])])


def build_pdf():
    register_fonts()
    S = make_styles()

    report_dir = Path(__file__).resolve().parents[1] / "report"
    fig_dir = report_dir / "figures"
    out_pdf = report_dir / "RLVR_Token选择_四周单卡实验结题报告.pdf"

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=19 * mm,
        bottomMargin=18 * mm,
        title="用历史检查点选择 RLVR 训练 Token：四周单卡同步 GRPO 实证研究报告",
        author="RLVR Token Selection Project",
    )

    W = 174 * mm
    story = []

    # ===== COVER / HEADER BANNER =====
    story.append(Paragraph("实证研究结题报告（修订增强版）  /  单卡同步 GRPO 对照实证  /  2026 年 12 月 5 日", S["kicker"]))
    story.append(Paragraph("用历史检查点选择 RLVR 训练 Token", S["title"]))
    story.append(Paragraph(
        "Qwen3-1.7B-Base + LoRA · 单张 Tesla V100 16GB · 滚动历史、固定基座与静态信号的同预算在线实证与机制审计",
        S["subtitle"],
    ))

    story.append(callout_box(
        "<b>核心实证结论（收紧口径）：</b>承接稀疏分布偏移 [3]、历史差值 [1] 与高熵筛选 [4] 脉络，本研究在单卡同步 GRPO（保留 20% 有效回答 token，计入锚点 +5.8% 耗时而非宣称省算力）下完成双种子六组同预算实证。"
        "<b>最稳健主结果</b>：滚动历史检查点（<b>LAG, K=16</b>）相对 100% 全量 GRPO（<b>ALL</b>）、随机掩码（<b>RAND</b>）与低概率（<b>LOWP</b>）在双口径均双种子同向优于对照——等时间 Avg@4 达 <b>65.85%</b>（胜 ALL <b>+2.60%</b>、RAND <b>+6.28%</b>、LOWP <b>+6.48%</b>），等轮数 P64（双种子仅多 2.5 分钟）攀升至 <b>68.23% / Pass@4 87.24%</b>（胜 ALL <b>+4.79%</b>、BASE <b>+4.92%</b>、ENT <b>+5.44%</b>、LOWP <b>+7.49%</b>、RAND <b>+7.94%</b>），GSM-Symbolic P1 达 <b>40.75%</b>（全场第一）。"
        "<b>重要边界</b>：在严格等时间 4 轮网格下，LAG 对固定基座 BASE（<b>+1.17%</b>，95% 区间 [−0.75, +3.19] 跨零）暂不足以定论，对高熵 ENT 均值更高（<b>+2.21%</b>）但两颗种子异号（−1.82 / +6.25）。干净全流程共耗 <b>12.12 GPU 小时</b>（不足 48 小时预算的 30%）。",
        S, width=W,
    ))

    story.append(styled_table(
        ["项目模块", "冻结实验配置与交付规模"],
        [
            ["研究定位与指标", "同预算在线实证研究；Avg@4 = 每题 4 次采样平均正确率（非投票准确率），Pass@4 = 至少一次答对比例"],
            ["基座模型与微调", "Qwen/Qwen3-1.7B-Base（rev 658b6ee4...）FP16 基座 + FP32 LoRA（r=16, α=32, q/k/v/o_proj）"],
            ["硬件与训练栈", "单张 Tesla V100-PCIE-16GB，PyTorch 2.4.0+cu121 / Transformers 4.53.3 / PEFT 0.16.0"],
            ["冻结数据清单", "GSM8K train 6,961 / dev 512 / test 384 + GSM-Symbolic P1 100（SHA-256: a1c79c9c...）"],
            ["主实验与一键审计", "6 组 × 2 种子至 P64 + 双种子 ALIGN P32 + 79 场评估（12.12 GPU·h）；提供一键原始 JSONL 复核脚本"],
        ],
        [36 * mm, 138 * mm], S, left_cols=(0, 1),
    ))

    # ===== SECTION 1 =====
    story.append(Paragraph("1. 研究定位、方法口径与归一化边界", S["h1"]))
    story.append(Paragraph(
        "既有工作已揭示 RLVR 策略分布偏移高度稀疏（Meng et al. [3]），并探索了历史模型损失差值（Qin et al. [1]）、有符号更新方向（Huang et al. [2]）及高熵少数词元筛选（Wang et al. [4]）。本研究不主张首创“用分歧选 token”，而是聚焦<b>在统一单卡同步 GRPO 预算下，对滚动历史锚点（LAG）、固定基座（BASE）与静态不确定度（ENT/LOWP）开展严格同热身、同题序、同验证器的在线实证</b>，系统剖析离线诊断与在线分化的内在机制。",
        S["body"],
    ))
    story.append(Paragraph(
        "<b>统一同步 GRPO 口径与损失归一化说明</b>：每轮采样 4 题 × 8 条回答（batch 32，microbatch 2，τ=0.9，top_p=1，top_k=0，修正后冻结 max_new_tokens=256），同题按二值奖励计算组内相对优势 A<sub>i</sub> = (R<sub>i</sub> − mean) / (std<sub>pop</sub> + 10<super>−4</super>)；除 ALL 外，其余各组对整批 N<sub>valid</sub> 个有效回答 token 取全局 top-k（20%），最终<b>统一除以全部有效词数 N<sub>valid</sub> 归约</b>（无 KL 惩罚，ε=0.2，单步更新）。需明确：20% 稀疏各组间（LAG/BASE/ENT/LOWP/RAND）为完全干净的同稀疏度对照；LAG 对比全量 ALL 则同时改变了 token 构成与潜在损失尺度——实测显示 20% LAG 的 80 轮平均梯度范数（0.551）与 ALL（0.559）近乎 1:1 同尺度（RAND 仅 0.276），但本实验未额外补跑“按选中数 N<sub>selected</sub> 归一化”的消融分支，作为明确边界列于第 6 节。",
        S["body"],
    ))

    story.append(styled_table(
        ["组别", "历史锚点", "Token 排序打分规则 s<sub>t</sub>", "对照定位与检验问题"],
        [
            ["ALL", "无", "保留 100% 全部有效回答 token（m<sub>t</sub> ≡ 1）", "全量 GRPO 基线"],
            ["RAND", "无", "均匀随机不放回抽样 20% token", "同稀疏度下检验排序规则是否优于随机"],
            ["ENT", "当前 P<sub>u</sub>", "全词表香农熵 H<sub>t</sub> = −Σ p<sub>roll</sub>(v) log p<sub>roll</sub>(v)", "高熵 top-20% 强基线 [4]"],
            ["LOWP", "当前 P<sub>u</sub>", "被采样词负对数概率 −log p<sub>roll</sub>(y<sub>t</sub>)", "单策略廉价低概率打分基线"],
            ["BASE", "初始基座 P<sub>0</sub>", "|log p<sub>roll</sub>(y<sub>t</sub>) − log p<sub>base</sub>(y<sub>t</sub>)|", "固定基座差值对照（贴近 [1][3]）"],
            ["LAG", "滞后 K=16 轮 P<sub>u-16</sub>", "|log p<sub>roll</sub>(y<sub>t</sub>) − log p<sub>hist</sub>(y<sub>t</sub>)|", "检验主方法：滚动历史概率变化幅度"],
            ["ALIGN", "滞后 K=16 轮 P<sub>u-16</sub>", "锁死 LAG 三层配额，非零层内按 sign(A<sub>t</sub>)·d<sub>t</sub> 重排", "第 2–3 周有符号方向消融短跑"],
        ],
        [17 * mm, 30 * mm, 69 * mm, 58 * mm], S, left_cols=(2, 3), highlight_rows=(5,),
    ))

    # ===== SECTION 2 =====
    story.append(Paragraph("2. 第 1 周 Pilot 验收、根因诊断与“一次修正”", S["h1"]))
    story.append(Paragraph(
        "<b>排雷一：PEFT 历史 Adapter 精度修复。</b>冒烟测试（smoke-s17）发现同权重自差值 self P95 达 0.1321 nat，根因为 PEFT 的 add_adapter('history') 未像默认 adapter 那样自动转为 FP32。在 policy.py 显式调用 _cast_adapter_dtype(HISTORY, autocast_adapter_dtype=True) 并增加 FP32 断言后，3090 BF16 与 V100 FP16 全部 12 批探针自差值噪声降为精确的 <b>0.000000</b>。",
        S["body"],
    ))
    story.append(Paragraph(
        "<b>排雷二：假截断根因诊断与早停修正。</b>初版 48 轮试跑解析率 97.6%，表面截断率却高达 66.5%。逐词解码 1,536 条轨迹发现真正未答完触顶仅 <b>14 条（0.91%）</b>，真实解题均值 94.1 token；基座在 #### 答案后沿 2-shot 模板继续自编新题（Question: ...），导致 <b>54.0% 的训练 token 为答案后无关续写</b>并吸走 <b>68.2% 的 LOWP 掩码</b>。按方案“一次修正”规则引入行首正则 (?m)^[ \\t]*Question: 流式早停与防 pad_id==eos_id==151643 误留的二分裁剪，并将上限回正至 256，全部 7 项门槛通过。",
        S["body"],
    ))

    story.append(styled_table(
        ["指标项", "3090 初跑<br/>(256 无早停)", "V100 修正前<br/>(512 无早停)", "V100 修正后 (clean)<br/>(256 + Question:早停)", "第 1 周门槛", "状态"],
        [
            ["末 32 轮单轮耗时", "56.12 s", "50.60 s", "22.31 s (提速 2.27×)", "可完成双种子 P64", "通过"],
            ["末 32 轮平均有效词数", "224.3 tok", "217.6 tok", "82.1 tok (清除续写)", "—", "干净"],
            ["末 32 轮混合奖励组", "55.47%", "71.88%", "58.59%", "≥ 25%", "通过"],
            ["末 32 轮答案解析率", "97.56%", "96.19%", "96.29% (dev P48: 99.0%)", "≥ 85%", "通过"],
            ["末 32 轮截断率", "66.50%", "9.57%", "0.49% (dev P48: 0.39%)", "≤ 15%", "通过"],
            ["dev 256×2 (P0→P48)", "—", "45.3%→66.2% (+20.9%)", "45.1%→70.1% (+25.0%)", "≥ +2.0%, CI≥0", "通过"],
            ["K=16 信噪比过线块", "—", "3/3 (self=0.0)", "3/3 (self=0.0, |d|≈1.1)", "≥ 2/3", "通过"],
        ],
        [34 * mm, 24 * mm, 27 * mm, 41 * mm, 31 * mm, 17 * mm], S, left_cols=(0,), highlight_rows=(4, 5),
    ))

    story.append(figure_block(
        fig_dir / "fig04_week1_pilot_fix_and_diagnostics.png",
        "图 4：第 1 周 Pilot 早停修正前后指标对照（a）、答案后幻觉续写污染定量解剖（b）及 dev 256 题 P0→P48 迁移矩阵（c，净进步 89 题）。",
        S, max_h=65 * mm,
    ))

    # ===== SECTION 3 =====
    story.append(Paragraph("3. 第 2 周共轨迹诊断：重合度审计、方向四象限与自适应保留率", S["h1"]))
    story.append(Paragraph(
        "<b>掩码重合度演化与 ENT/LOWP 独立 logit 审计（图 5）</b>：在干净 ALL 轨迹的探针与 12 批回放中，BASE 与 K16_LAG 重合度从 <b>94.4%</b> 单调降至 <b>67.8%</b>（回放末批 60%）；K8/K16/K24 重合 <b>81.3%–94.3%</b>，对滞后窗口不敏感。清除续写后，静态探针与回放上 ENT/LOWP 重合率为 <b>96.6%–99.8%</b>（回放 <b>97.6%–99.8%</b>，均值 99.0%，从未达 100%）。经对 policy.py::logprobs 逐行审计与独立 log_softmax 检验（causal shift、prompt/padding 屏蔽与温度 τ=0.9 误差均 &lt;10<super>−14</super>），且同一未改动代码在修正前开放式续写上仅重合 <b>76.2%–89.9%</b>，彻底排除实现 bug：高重合源于纯数学推导中 &gt;80% token 高度确定（众数词上 −log p≈ε 与 H≈ε(1+log(1/ε)) 同调单增）；而仅差 <b>3–4 个</b>的低熵离群错词（如 P36 b1 仅 4 词、P48 b1 仅 3 词）便分别扛走整批 <b>3.93%</b> 与 <b>3.18%</b> 的梯度代理，成为二者在线彻底分化的根源。",
        S["body"],
    ))
    story.append(figure_block(
        fig_dir / "fig05_mask_overlap_and_lag_sensitivity.png",
        "图 5：P24/P36/P48 关键掩码重合度演化趋势（a）及 P48 检查点 9 组掩码两两重合度热力矩阵（b）。",
        S, max_h=68 * mm,
    ))

    story.append(Paragraph(
        "<b>固定保留率扫描与自适应 ρ 留出检验（图 7）</b>：12 批回放扫描显示 10% / 20% / 40% 对应局部梯度代理覆盖率分别为 <b>56.8% / 84.0% / 98.3%</b>（P48 后期 20% LAG 覆盖达 98.9%，远高于 RAND 的 22.8%）。前 8 批标定冻结覆盖目标 q=0.80 后，在后 4 批留出检验（P44–P47）中固定 20% 已覆盖 <b>95.23%</b> 梯度，动态规则滑落至 <b>13.62%</b> 即达标（覆盖 80.13%，保留率偏差 6.37% &gt; 2%），按方案照实报告离线诊断，正式矩阵沿用固定 20%。",
        S["body"],
    ))
    story.append(figure_block(
        fig_dir / "fig07_retention_sweep_and_adaptive_rho.png",
        "图 7：10%/20%/40% 保留率扫描拐点分析（a）及自适应保留率前 8 批标定与后 4 批留出轨迹（b）。",
        S, max_h=65 * mm,
    ))

    # ===== SECTION 4 =====
    story.append(Paragraph("4. 第 3 周正式矩阵训练动态与在线分化", S["h1"]))
    story.append(Paragraph(
        "六组短跑均速 22.10–24.88 s（双种子 P64 预算 4.13 h）。结合第 1 周末段训练集饱和特征（混合组降至 28.1%），正式矩阵冻结推进至 <b>P64</b>（12 正式分支 + warmup-s43 + 双种子 ALIGN P32，全部零崩溃，峰值显存 4.90–5.07 GiB）。在线训练呈现两项核心现象（图 3）：",
        S["body"],
    ))
    story.append(Paragraph(
        "• <b>ENT 与 LOWP 在线彻底分化</b>：尽管离线重合 ~99%，在线自采样下 LOWP 持续聚焦极低概率离群错词，平均梯度范数飙至全场最高 <b>0.730</b>（16/80 轮触顶裁剪），后半程训练奖励跌至 <b>61.46%</b>；ENT 衡量全词表预期不确定度，免疫单点离群噪声（平均梯度 0.389，仅 2 次裁剪），后半程稳居 73.05%。",
        S["bullet"],
    ))
    story.append(Paragraph(
        "• <b>LAG 后程发力与跨种子风格差异</b>：LAG 在后半程（P45–P64: <b>72.66%</b>）与末 12 轮（<b>73.96%</b>）跃居第一。此外，seed=17 回答简练（均长 84 tok，最快 s17-ALL 848.2 s 完赛），seed=43 更详尽（均长 110 tok，1026–1094 s）；全局等时间标尺 848.2 s 与 4 轮网格使 s43 普遍截断在 P52、s17-LAG 停在 P56（闲置 75.1 s），因此第 4 周同步汇报“等时间”与“终点 P64”双口径主测试。",
        S["bullet"],
    ))

    story.append(styled_table(
        ["组别 (双种子80轮)", "前半程奖励<br/>P25–P44", "后半程奖励<br/>P45–P64", "末12轮奖励<br/>P53–P64", "平均梯度<br/>(裁剪/80)", "均长<br/>(tok)", "单轮耗时<br/>(锚点开销)", "等时间选点<br/>stride4 (exact1)"],
        [
            ["LAG (主方法)", "68.36%", "72.66%", "73.96%", "0.551 (12)", "97.9", "25.97s (+1.50s)", "P56,P52 (P58,P54)"],
            ["ENT (高熵)", "69.45%", "71.56%", "73.05%", "0.389 (2)", "96.3", "24.36s (+0.00s)", "P60,P52 (P62,P55)"],
            ["BASE (固定基座)", "70.78%", "68.83%", "70.05%", "0.534 (5)", "96.2", "25.30s (+1.03s)", "P60,P52 (P60,P54)"],
            ["ALL (全量)", "71.56%", "68.52%", "69.53%", "0.559 (15)", "99.3", "24.05s (+0.00s)", "P64,P52 (P64,P55)"],
            ["RAND (随机)", "69.84%", "67.11%", "68.36%", "0.276 (0)", "93.0", "24.34s (+0.00s)", "P60,P56 (P62,P56)"],
            ["LOWP (低概率)", "68.83%", "62.03%", "61.46%", "0.730 (16)", "102.3", "24.47s (+0.00s)", "P60,P56 (P61,P56)"],
        ],
        [24 * mm, 19.5 * mm, 19.5 * mm, 19.5 * mm, 18.5 * mm, 12 * mm, 27 * mm, 34 * mm], S, left_cols=(0,), highlight_rows=(0,),
    ))

    story.append(figure_block(
        fig_dir / "fig03_learning_curves_dev_and_train.png",
        "图 3：开发集同轮数学习曲线 P0→P64（a）、第 3 周在线训练奖励滑动均值（b）与梯度范数及裁剪频次对比（c）。",
        S, max_h=65 * mm,
    ))

    # ===== SECTION 5 =====
    story.append(Paragraph("5. 第 4 周主测试集、扰动泛化与方向消融最终结果", S["h1"]))
    story.append(Paragraph("5.1 GSM8K 主测试集（384 题 × 4 采样）双口径主表与按题配对 Bootstrap 检验", S["h2"]))
    story.append(Paragraph(
        "主测试集未参与前两周任何决策。基座 P0 参照为 <b>Avg@4 = 38.61%、Pass@4 = 71.61%</b>（解析率 86.98%；Avg@4 为 4 次独立采样平均正确率，非投票准确率）。表 5.1 与表 5.2 汇总了等时间（stride-4）与终点 P64 双口径成绩及按题配对 2,000 次 Bootstrap 95% 置信区间（图 1）：",
        S["body"],
    ))

    story.append(styled_table(
        ["组别", "等时间点<br/>(s17, s43)", "等时间 Avg@4<br/>(s17 / s43)", "等时间 Pass@4<br/>(s17 / s43)", "P64 Avg@4<br/>(s17 / s43)", "P64 Pass@4<br/>(s17 / s43)", "P64 解析率 /<br/>条件正确率"],
        [
            ["LAG", "(56, 52)", "65.85% (61.4/70.3)", "86.59% (84.1/89.1)", "68.23% (63.2/73.3)", "87.24% (82.6/91.9)", "97.5% / 69.96%"],
            ["BASE", "(60, 52)", "64.68% (59.4/69.9)", "84.77% (82.3/87.2)", "63.31% (60.7/65.9)", "85.16% (84.1/86.2)", "97.3% / 65.05%"],
            ["ENT", "(60, 52)", "63.64% (63.2/64.1)", "86.46% (87.8/85.2)", "62.79% (61.0/64.6)", "84.77% (84.9/84.6)", "97.5% / 64.41%"],
            ["ALL", "(64, 52)", "63.25% (60.0/66.5)", "82.81% (79.2/86.5)", "63.44% (60.0/66.9)", "83.72% (79.2/88.3)", "97.2% / 65.27%"],
            ["RAND", "(60, 56)", "59.57% (55.1/64.1)", "82.16% (78.4/85.9)", "60.29% (57.2/63.4)", "83.85% (81.8/85.9)", "97.5% / 61.82%"],
            ["LOWP", "(60, 56)", "59.38% (55.3/63.4)", "80.60% (76.3/84.9)", "60.74% (56.4/65.1)", "83.07% (79.2/87.0)", "97.3% / 62.45%"],
        ],
        [13 * mm, 19 * mm, 29 * mm, 29 * mm, 29 * mm, 29 * mm, 26 * mm], S, left_cols=(0,), highlight_rows=(0,),
    ))

    story.append(styled_table(
        ["配对比较 (384×4)", "等时间 Avg@4 差值<br/>[95% Bootstrap CI]", "等时间双种子<br/>(s17, s43)", "P64 Avg@4 差值<br/>[95% Bootstrap CI]", "P64 双种子<br/>(s17, s43)", "P64 Pass@4 差值<br/>[95% CI]"],
        [
            ["LAG − ENT", "+2.21%† [+0.10, +4.26]", "(-1.82, +6.25)", "+5.44%★ [+3.45, +7.49]", "(+2.15, +8.72)", "+2.47% [+0.13, +4.95]"],
            ["LAG − LOWP", "+6.48%★ [+4.26, +8.76]", "(+6.05, +6.90)", "+7.49%★ [+5.37, +9.70]", "(+6.77, +8.20)", "+4.17% [+1.95, +6.51]"],
            ["LAG − BASE", "+1.17%  [-0.75, +3.19]", "(+1.95, +0.39)", "+4.92%★ [+2.99, +7.03]", "(+2.41, +7.42)", "+2.08% [-0.13, +4.43]"],
            ["LAG − ALL", "+2.60%★ [+0.62, +4.56]", "(+1.43, +3.78)", "+4.79%★ [+2.83, +6.84]", "(+3.19, +6.38)", "+3.52% [+1.30, +5.99]"],
            ["LAG − RAND", "+6.28%★ [+4.23, +8.30]", "(+6.32, +6.25)", "+7.94%★ [+5.96, +9.96]", "(+5.92, +9.96)", "+3.39% [+1.04, +5.73]"],
            ["ENT − LOWP", "+4.26%★ [+2.15, +6.54]", "(+7.88, +0.65)", "+2.05%  [-0.07, +4.23]", "(+4.62, -0.52)", "—"],
        ],
        [24 * mm, 35 * mm, 24 * mm, 35 * mm, 24 * mm, 32 * mm], S, left_cols=(0,), highlight_rows=(0, 1, 2, 3, 4),
    ))
    story.append(Paragraph(
        "注：★ 表示双种子同向改善、均值 ≥+2% 且按题配对 95% CI 下界 &gt;0；† 表示按题 95% CI 下界 &gt;0 但两颗种子方向相反（按题 Bootstrap 衡量的是固定这两批已训模型对测试题抽样的敏感度，不能替代更多独立训练种子）。",
        S["note"],
    ))

    story.append(figure_block(
        fig_dir / "fig01_main_test_comparison.png",
        "图 1：GSM8K 主测试集（384×4）等时间（a）与等轮数 P64（b）双口径性能对比及 LAG 相对各基线的 95% Bootstrap 森林图（c, d）。",
        S, max_h=108 * mm,
    ))

    story.append(Paragraph("5.2 格式解析拆解与 GSM-Symbolic P1 题面扰动泛化", S["h2"]))
    story.append(Paragraph(
        "<b>格式拆解（图 2b）</b>：在 P64 主测试中，六组格式解析率高度接近（97.20%–97.53%）、平均生成长度相近（99–103 tok），<b>说明 LAG 的性能增益不太可能主要来自输出格式（####）改善</b>；在未做逐条思维链人工判分的前提下，其领先主要体现为给定合规输出后的条件正确率优势（<b>69.96%</b> vs 基线 61.82%–65.27%）。<b>P1 题面扰动测试（图 2a）</b>中，面对换数值增条件的 100 道新题，基座 P0 仅得 10.50%（Pass@2 17.0%）；至 P64 时 <b>LAG 达全场最高的 40.75% / Pass@2 55.50%</b>，双种子同向优于 ENT（+5.50%，95% CI [+0.75%, +10.75%]）、LOWP（+6.75%，[+1.25%, +12.50%]）与 RAND（+15.50%，[+10.25%, +21.00%]），而 RAND 从 29.75% 退化至 25.25%。",
        S["body"],
    ))
    story.append(figure_block(
        fig_dir / "fig02_p1_perturbation_and_reasoning.png",
        "图 2：GSM-Symbolic P1 题面扰动测试双口径表现（a）与 P64 GSM8K 主测试格式解析率/条件正确率拆解（b）。",
        S, max_h=65 * mm,
    ))

    story.append(Paragraph("5.3 方向消融（ALIGN vs LAG）：离线机制预判与在线失败验证", S["h2"]))
    story.append(Paragraph(
        "第 2 周回放已预警：on-policy 采样锐化使 93.2% 的非零优势词满足 d&gt;0，导致 ALIGN 在负优势层漏选 613 个高自信错误词、梯度覆盖由 84.0% 降至 46.3%。第 3–4 周双种子在线 P32 开发集配对评估（128×2）证实了该预警（图 6）：<b>ALIGN 平均仅 47.46%，较同轮 LAG（66.60%）下跌 −19.14 个百分点（95% CI [−23.83%, −14.45%]）</b>，其中 seed=17 仅 8 轮格式解析率即由 96.48% 跌至 <b>50.39%</b>。这表明<b>当前固定配额、按 sign(A)·d 对正负两层做有符号重排的规则在 on-policy 设置下明确失败</b>；其他有符号变体（如仅正优势加权或软调制）留待后续检验，不作全称“绝对值是必要条件”的外推。",
        S["body"],
    ))
    story.append(figure_block(
        fig_dir / "fig06_direction_ablation_align.png",
        "图 6：第 2 周 12 批回放 (A, d) 四象限选中分布（a）与第 4 周 P32 开发集 ALIGN vs LAG 在线实测对照（b）。",
        S, max_h=65 * mm,
    ))

    # ===== SECTION 6 =====
    story.append(Paragraph("6. 算力耗时分解、全四周总账与客观边界界定", S["h1"]))
    story.append(Paragraph(
        "在 V100 FP16、batch=32 与早停配置下，六组双种子 80 轮平均单轮耗时 24.05–25.97 s（Rollout 占 62%、Actor 反向更新占 28%），<b>LAG 历史锚点前向增耗 1.50 s/轮（+5.8%）</b>、峰值显存全程 ≤ 5.07 GiB（仅选 20% token 并不节省 80% 算力，收益在于以相近开销换取更高准确率）。全四周干净流水线实耗 <b>12.12 GPU 小时</b>（W1 0.49 h + W2 0.02 h + W3 训练 3.60 h + W4 79 场评估 8.01 h），计入第 1 周修正前探索亦仅 <b>13.96 GPU 小时</b>，不足 48 小时预算的 30%。",
        S["body"],
    ))
    story.append(figure_block(
        fig_dir / "fig08_compute_cost_and_time_matching.png",
        "图 8：六组单轮墙钟耗时堆叠分解（a）与全四周实际 GPU 小时占用对照 48 小时预算总表（b）。",
        S, max_h=65 * mm,
    ))

    story.append(callout_box(
        "<b>客观结论界定、方法边界与一键复现审计：</b><br/>"
        "1. <b>分级结论</b>：① <b>双口径稳健成立</b>：LAG 相对全量 ALL（+2.60% / +4.79%）、随机 RAND（+6.28% / +7.94%）与低概率 LOWP（+6.48% / +7.49%）在双口径均双种子同向优于对照。② <b>仅 P64 显著、等时间暂不定论</b>：相同 4 轮网格等时间下，LAG 对固定基座 BASE（+1.17%，区间 [−0.75, +3.19] 跨零）暂不能定论，对高熵 ENT 均值更高（+2.21%）但种子异号（−1.82 / +6.25）；补足至 P64（仅多 2.5 分钟）后双种子才全线显著击败全部 5 个对照组（+4.79%～+7.94%），且 P1 达 40.75% 全场第一。<br/>"
        "2. <b>明确边界与后续优先级</b>：结论限定于 Qwen3-1.7B-Base + LoRA、GSM8K/P1 与单步同步 GRPO；若追加算力，最优先补齐的是 <b>LAG/BASE/ENT 新训练种子、逐轮（exact-1）等时间评估</b>及 <b>÷ N<sub>selected</sub> 损失归一化消融</b>。<br/>"
        "3. <b>一键独立审计</b>：运行 <b>python analysis/verify_report_audit.py</b> 可直接从原始逐题 .jsonl 重建表 5.1/5.2 与配对 Bootstrap（误差 &lt;10<super>−12</super>）并复核 logit 级 ENT/LOWP 计算；对应单测已写入 tests/test_core.py。",
        S, bg=WARN_BG, border=WARN_BORDER, width=W,
    ))

    # References (100% verified word-for-word against arXiv)
    story.append(Paragraph("7. 参考文献", S["h1"]))
    refs = [
        "[1] Xiaohan Qin, Xiaoxing Wang, Ning Liao, et al. ssToken: Self-modulated and Semantic-aware Token Selection for LLM Fine-tuning. arXiv:2510.18250.",
        "[2] Kexin Huang, Haoming Meng, Junkang Wu, et al. On the Direction of RLVR Updates for LLM Reasoning: Identification and Exploitation. arXiv:2603.22117.",
        "[3] Haoming Meng, Kexin Huang, Shaohang Wei, et al. Sparse but Critical: A Token-Level Analysis of Distributional Shifts in RLVR Fine-Tuning of LLMs. arXiv:2603.22446.",
        "[4] Shenzhi Wang, Le Yu, Chang Gao, et al. Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning. arXiv:2506.01939.",
        "[5] Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300.",
        "[6] Qwen Team. Qwen3-1.7B-Base (Hugging Face model revision 658b6ee46470b73f3e0e04e57fc9fb7031fd7daa).",
        "[7] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, et al. Training Verifiers to Solve Math Word Problems (GSM8K). arXiv:2110.14168 (dataset rev 740312ad).",
        "[8] Iman Mirzadeh, Keivan Alizadeh, Hooman Shahrokhi, et al. GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models. arXiv:2410.05229 (dataset rev 6805f86b).",
        "[9] Mark Chen, Jerry Tworek, Heewoo Jun, et al. Evaluating Large Language Models Trained on Code. arXiv:2107.03374.",
        "[10] Outongyi Lv, Yanzhao Zheng, Yuanwei Zhang, et al. Which Tokens Matter? Adaptive Token Selection for RLVR with the Relative Surprisal Index. arXiv:2606.31575.",
    ]
    ref_style = ParagraphStyle("ref", fontName="CJK", fontSize=7.8, leading=11.4, textColor=TEXT_MUTED, alignment=TA_LEFT, wordWrap="CJK", leftIndent=14, firstLineIndent=-14, spaceAfter=1.8)
    for r in refs:
        story.append(Paragraph(r, ref_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Built PDF: {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    build_pdf()
