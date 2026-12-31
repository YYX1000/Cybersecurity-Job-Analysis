"""
将课程实验报告整理为 Word DOCX。

输入：
- report/analysis_report.md
- results/*.csv
- figures/*.png

输出：
- report/网络工程网络安全就业分析实验报告.docx
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Inches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "report"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
MD_FILE = REPORT_DIR / "analysis_report.md"
OUT_FILE = REPORT_DIR / "网络工程网络安全就业分析实验报告.docx"

FIGURE_MAP = {
    "category_jd_distribution.png": "图 1　招聘 JD 岗位类别分布",
    "skill_category_clusters.png": "图 2　规范技能类别分布（按 JD 覆盖去重）",
    "top_skills.png": "图 3　高频规范技能 Top 15（覆盖 JD 数）",
    "target_category_skills.png": "图 4　渗透测试岗位技能类别构成",
    "jd_length_distribution.png": "图 5　JD 正文长度分布",
    "eval_metrics_comparison.png": "图 4　本地大模型与正则基线抽取效果对比",
}


def set_run_font(run, size=12, bold=False, font_cn="宋体", font_en="Times New Roman", color="252525"):
    run.font.name = font_en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_cn)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = __import__("docx").shared.RGBColor.from_string(color)


def set_paragraph_format(paragraph, first_line_indent=True, line_spacing=1.5, space_before=0, space_after=0):
    pf = paragraph.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if first_line_indent:
        pf.first_line_indent = Pt(24)
    else:
        pf.first_line_indent = Pt(0)


def add_title(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_format(p, first_line_indent=False, space_after=18)
    r = p.add_run(text)
    set_run_font(r, size=18, bold=True, font_cn="黑体")


def add_heading(doc: Document, text: str, level: int):
    p = doc.add_paragraph(style=f"Heading {level}")
    set_paragraph_format(p, first_line_indent=False, space_before=12 if level == 1 else 9, space_after=6)
    r = p.add_run(text)
    size = 16 if level == 1 else 14 if level == 2 else 12
    set_run_font(r, size=size, bold=True, font_cn="黑体")
    return p


def add_body(doc: Document, text: str):
    p = doc.add_paragraph()
    set_paragraph_format(p)
    # 去掉 Markdown 加粗与行内代码标记，保留文本
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    r = p.add_run(text)
    set_run_font(r, size=12)
    return p


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="List Bullet")
    set_paragraph_format(p, first_line_indent=False, line_spacing=1.5)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    r = p.add_run(text)
    set_run_font(r, size=12)
    return p


def add_code_block(doc: Document, lines: list[str]):
    for line in lines:
        p = doc.add_paragraph()
        set_paragraph_format(p, first_line_indent=False, line_spacing=1.15, space_after=0)
        r = p.add_run(line)
        set_run_font(r, size=10.5, font_cn="Consolas", font_en="Consolas", color="1A2B4A")


def shade_cell(cell, fill="D9D9D9"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table_from_csv(doc: Document, csv_path: Path, max_rows: int | None = None,
                       header_fill="D9D9D9", header_names: dict[str, str] | None = None):
    if not csv_path.exists():
        add_body(doc, f"缺失表格：{csv_path.name}")
        return
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.reader(f))
    if not reader:
        return
    header, rows = reader[0], reader[1:]
    if header_names:
        header = [header_names.get(h, h) for h in header]
    if max_rows:
        rows = rows[:max_rows]
    table = doc.add_table(rows=1 + len(rows), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True

    for j, col in enumerate(header):
        cell = table.rows[0].cells[j]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        shade_cell(cell, header_fill)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(col)
        set_run_font(r, size=10.5, bold=True, font_cn="黑体")

    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(value)
            set_run_font(r, size=10.5)

    doc.add_paragraph()


def add_figure(doc: Document, filename: str, caption: str):
    path = FIGURES_DIR / filename
    if not path.exists():
        add_body(doc, f"缺失图表：{filename}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(5.6))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_format(cap, first_line_indent=False, space_before=4, space_after=8)
    r = cap.add_run(caption)
    set_run_font(r, size=10.5, font_cn="宋体")
    source = doc.add_paragraph()
    source.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_format(source, first_line_indent=False, space_after=10)
    r = source.add_run("数据来源：项目本地招聘 JD 数据集、人工标注集与统计脚本结果。")
    set_run_font(r, size=9, color="767676")


def add_reference_table(doc: Document):
    add_heading(doc, "参考文献与规范来源", 1)
    refs = [
        "[1] OWASP Gen AI Security Project: 2025 Top 10 Risk & Mitigations for LLMs and Gen AI Apps, https://genai.owasp.org/llm-top-10/?cat=93.",
        "[2] NIST: Cybersecurity Framework 2.0 FAQ, Govern / Identify / Protect / Detect / Respond / Recover, https://www.nist.gov/cyberframework/faqs.",
        "[3] 项目本地数据集：dataset/jd_clean.csv；人工标注集：results/manual_annotation_template.csv；抽取结果：results/skill_details_final.csv；技能归一映射：results/skill_normalization_map.csv。",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        set_paragraph_format(p, first_line_indent=False, line_spacing=1.35)
        r = p.add_run(ref)
        set_run_font(r, size=10.5)


def parse_markdown(doc: Document, md_text: str):
    lines = md_text.splitlines()
    i = 0
    last_was_image = False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if last_was_image and re.match(r"^图\s*\d+", line):
            # 图片题注已由 add_figure 使用 FIGURE_MAP 输出，跳过 Markdown 中的重复题注行
            last_was_image = False
            i += 1
            continue
        last_was_image = False
        if line.startswith("# "):
            add_title(doc, line[2:].strip())
        elif line.startswith("## "):
            add_heading(doc, line[3:].strip(), 1)
        elif line.startswith("### "):
            add_heading(doc, line[4:].strip(), 2)
        elif line.startswith("#### "):
            add_heading(doc, line[5:].strip(), 3)
        elif line.startswith("- "):
            add_bullet(doc, line[2:].strip())
        elif line.startswith("> "):
            add_body(doc, line[2:].strip())
        elif re.match(r"^\d+\. ", line):
            p = doc.add_paragraph()
            set_paragraph_format(p, first_line_indent=False, line_spacing=1.5)
            number_text = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            number_text = re.sub(r"`([^`]+)`", r"\1", number_text)
            r = p.add_run(number_text)
            set_run_font(r, size=12)
        elif line.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            add_code_block(doc, code_lines)
        elif line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            # 复用内存表格解析，避免临时 CSV
            rows = []
            for table_line in table_lines:
                cells = [c.strip() for c in table_line.strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.style = "Table Grid"
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                for r_idx, row in enumerate(rows):
                    for c_idx, value in enumerate(row):
                        cell = table.rows[r_idx].cells[c_idx]
                        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                        p = cell.paragraphs[0]
                        r = p.add_run(value)
                        set_run_font(r, size=10.5, bold=(r_idx == 0), font_cn="黑体" if r_idx == 0 else "宋体")
                        if r_idx == 0:
                            shade_cell(cell)
                doc.add_paragraph()
            continue
        elif line.startswith("!["):
            match = re.search(r"\(([^)]+)\)", line)
            if match:
                filename = Path(match.group(1)).name
                if filename in FIGURE_MAP:
                    add_figure(doc, filename, FIGURE_MAP[filename])
                    last_was_image = True
        else:
            add_body(doc, line)
        i += 1


def setup_document(doc: Document):
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(12)

    for heading, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)]:
        styles[heading].font.name = "Times New Roman"
        styles[heading]._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        styles[heading].font.size = Pt(size)
        styles[heading].font.bold = True
        styles[heading].font.color.rgb = __import__("docx").shared.RGBColor.from_string("252525")


def main():
    doc = Document()
    setup_document(doc)
    md_text = MD_FILE.read_text(encoding="utf-8")
    parse_markdown(doc, md_text)

    # 补充关键统计表格，便于直接复核
    add_heading(doc, "附录 A　关键评估与岗位统计表", 1)
    add_body(doc, "表 A.1　模型与正则 baseline 抽取效果对比")
    add_table_from_csv(doc, RESULTS_DIR / "evaluation_metrics.csv", header_names={
        "method": "方法", "mode": "口径", "tp": "TP", "fp": "FP", "fn": "FN",
        "precision": "精确率", "recall": "召回率", "f1": "F1",
        "truth_count": "标注节点数", "pred_count": "预测节点数",
    })
    add_body(doc, "表 A.2　目标岗位画像统计（学历、经验、技能）")
    add_table_from_csv(doc, RESULTS_DIR / "target_job_profile.csv", max_rows=30, header_names={
        "requirement": "要求", "count": "数量", "profile_dimension": "维度",
        "skill_category": "技能大类", "skill_name": "规范技能",
    })
    add_body(doc, "表 A.3　高频规范技能统计（count 为覆盖 JD 数，raw_variants 为合并的原始标签数）")
    add_table_from_csv(doc, RESULTS_DIR / "top_skills.csv", max_rows=20, header_names={
        "skill_name": "规范技能", "skill_category": "技能大类",
        "count": "覆盖 JD 数", "raw_variants": "合并原始标签数",
    })

    # 报告正文仅内嵌部分主图；补充附录中未在 Markdown 正文展开的两张统计图
    appendix_figures = [
        ("target_category_skills.png", "图 A.1　渗透测试岗位技能类别构成"),
        ("jd_length_distribution.png", "图 A.2　JD 正文长度分布"),
    ]
    for filename, caption in appendix_figures:
        add_figure(doc, filename, caption)

    doc.save(OUT_FILE)
    print(f"DOCX 已生成：{OUT_FILE}")


if __name__ == "__main__":
    main()
