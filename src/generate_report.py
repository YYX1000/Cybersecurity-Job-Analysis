"""
生成课程实验报告（Markdown，正式版）。

报告结论基于本地数据集、人工标注集和统计脚本；本地开源模型仅用于 JD 信息抽取辅助，
不用于自动代写全部报告。报告仅用于课程研究，不可商用。

数据来源（均由前置脚本生成，报告只做汇总与解读）：
- results/evaluation_metrics.csv / evaluation_by_category.csv / evaluation_coverage.csv（evaluate_extraction.py）
- results/skill_category_stats.csv / top_skills.csv / category_jd_stats.csv / target_job_profile.csv（cluster_and_visualize.py）
- results/skill_normalization_map.csv / skill_details_normalized.csv（cluster_and_visualize.py）
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

JD_FILE = DATASET_DIR / "jd_clean.csv"
MODEL_FILE = RESULTS_DIR / "jd_skill_extraction_final.csv"
DETAIL_FILE = RESULTS_DIR / "skill_details_final.csv"
METRICS_FILE = RESULTS_DIR / "evaluation_metrics.csv"
CATEGORY_JD_FILE = RESULTS_DIR / "category_jd_stats.csv"
CATEGORY_STATS_FILE = RESULTS_DIR / "skill_category_stats.csv"
TOP_SKILL_FILE = RESULTS_DIR / "top_skills.csv"
PROFILE_FILE = RESULTS_DIR / "target_job_profile.csv"
COVERAGE_FILE = RESULTS_DIR / "evaluation_coverage.csv"
CATEGORY_EVAL_FILE = RESULTS_DIR / "evaluation_by_category.csv"
MAPPING_FILE = RESULTS_DIR / "skill_normalization_map.csv"
NORMALIZED_FILE = RESULTS_DIR / "skill_details_normalized.csv"

REPORT_FILE = REPORT_DIR / "analysis_report.md"
REPO_URL = "https://github.com/YYX1000/Cybersecurity-Job-Analysis"


def md_table(df: pd.DataFrame, columns: list[str] | None = None, max_rows: int | None = None,
             rename: dict[str, str] | None = None) -> str:
    if columns:
        df = df[columns]
    if rename:
        df = df.rename(columns=rename)
    if max_rows:
        df = df.head(max_rows)
    return df.to_markdown(index=False)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    jd = pd.read_csv(JD_FILE, encoding="utf-8-sig")
    model_df = pd.read_csv(MODEL_FILE, encoding="utf-8-sig")
    detail = pd.read_csv(DETAIL_FILE, encoding="utf-8-sig")
    metrics = pd.read_csv(METRICS_FILE, encoding="utf-8-sig")
    category_jd = pd.read_csv(CATEGORY_JD_FILE, encoding="utf-8-sig")
    category_stats = pd.read_csv(CATEGORY_STATS_FILE, encoding="utf-8-sig")
    top_skills = pd.read_csv(TOP_SKILL_FILE, encoding="utf-8-sig")
    profile = pd.read_csv(PROFILE_FILE, encoding="utf-8-sig")
    coverage = pd.read_csv(COVERAGE_FILE, encoding="utf-8-sig")
    category_eval = pd.read_csv(CATEGORY_EVAL_FILE, encoding="utf-8-sig")
    mapping = pd.read_csv(MAPPING_FILE, encoding="utf-8-sig")
    norm_details = pd.read_csv(NORMALIZED_FILE, encoding="utf-8-sig")

    # ---------------- 抽取与规范化统计 ----------------
    total_jobs = len(jd)
    success_jobs = int((model_df["extraction_status"] == "success").sum())
    failed_jobs = int((model_df["extraction_status"] == "failed").sum())
    failed_rate = failed_jobs / total_jobs if total_jobs else 0.0
    zero_skill_success = int(((model_df["extraction_status"] == "success") & (model_df["skill_count"] == 0)).sum())
    jobs_with_skills = int(detail["job_id"].nunique())
    skill_job_rate = jobs_with_skills / total_jobs if total_jobs else 0.0

    raw_records = int(mapping["record_count"].sum())
    distinct_labels = len(mapping)
    mapped_ratio = float(mapping["mapped"].mean()) if distinct_labels else 0.0
    norm_pairs = len(norm_details)
    canonical_total = int(norm_details["canonical_skill"].nunique())
    other_category_pairs = int((norm_details["canonical_category"] == "其他").sum())
    other_ratio = other_category_pairs / norm_pairs if norm_pairs else 0.0

    norm_summary = pd.DataFrame([
        {"统计项": "原始技能记录数", "数值": raw_records},
        {"统计项": "不同原始标签数", "数值": distinct_labels},
        {"统计项": "原始标签可映射到规范技能的比例", "数值": round(mapped_ratio, 4)},
        {"统计项": "去重后 (JD, 规范技能) 记录数", "数值": norm_pairs},
        {"统计项": "规范技能数（含无法映射的原标签）", "数值": canonical_total},
        {"统计项": "归入“其他”的 (JD, 规范技能) 记录数", "数值": other_category_pairs},
    ])

    # ---------------- 评估指标 ----------------
    model_strict = metrics[(metrics["method"] == "Qwen本地大模型") & (metrics["mode"] == "strict")].iloc[0]
    regex_strict = metrics[(metrics["method"] == "正则baseline") & (metrics["mode"] == "strict")].iloc[0]
    model_tax = metrics[(metrics["method"] == "Qwen本地大模型") & (metrics["mode"] == "taxonomy")].iloc[0]
    regex_tax = metrics[(metrics["method"] == "正则baseline") & (metrics["mode"] == "taxonomy")].iloc[0]

    model_cat = category_eval[(category_eval["method"] == "Qwen本地大模型") & (category_eval["mode"] == "taxonomy")]
    regex_cat = category_eval[(category_eval["method"] == "正则baseline") & (category_eval["mode"] == "taxonomy")]
    category_compare = (
        model_cat[["category", "tp", "fp", "fn", "precision", "recall", "f1"]]
        .rename(columns={"tp": "模型TP", "fp": "模型FP", "fn": "模型FN",
                         "precision": "模型精确率", "recall": "模型召回率", "f1": "模型F1"})
        .merge(
            regex_cat[["category", "precision", "recall", "f1"]]
            .rename(columns={"precision": "正则精确率", "recall": "正则召回率", "f1": "正则F1"}),
            on="category", how="outer",
        )
        .sort_values("模型TP", ascending=False)
    )

    coverage_map = dict(zip(coverage["item"], coverage["value"]))
    ann_jobs = int(coverage_map.get("标注集 JD 数", 0))
    ann_skills = int(coverage_map.get("标注技能条目数", 0))
    ann_mapped = float(coverage_map.get("标注技能可映射本体比例", 0.0))
    pred_mapped = float(coverage_map.get("模型预测可映射本体比例", 0.0))
    model_pred_entries = int(coverage_map.get("模型预测技能条目数（标注集内）", 0))
    ann_failed = int(coverage_map.get("标注集内抽取失败 JD 数", 0))
    ann_zero = int(coverage_map.get("标注集内零技能 JD 数", 0))
    per_job = ann_skills / ann_jobs if ann_jobs else 0.0

    # ---------------- 目标岗位画像 ----------------
    education = profile[profile["profile_dimension"] == "学历"][["requirement", "count"]]
    experience = profile[profile["profile_dimension"] == "经验"][["requirement", "count"]]
    target_skills = profile[profile["profile_dimension"] == "技能"].copy()
    target_skill_cat = (
        target_skills.groupby("skill_category")
        .agg(count=("count", "sum"), unique_skills=("skill_name", "nunique"))
        .reset_index()
        .sort_values(["count", "skill_category"], ascending=[False, True])
    )
    target_top = (
        target_skills.sort_values(["count", "skill_name"], ascending=[False, True])
        .head(12)[["skill_category", "skill_name", "count"]]
    )

    top_skill_names = top_skills["skill_name"].tolist()
    top1 = top_skills.iloc[0] if len(top_skills) else None
    top3_text = "、".join(
        f"{r.skill_name}（{int(r.count)} 条 JD，合并 {int(r.raw_variants)} 种原始写法）"
        for r in top_skills.head(3).itertuples()
    )
    top_share = top1["count"] / jobs_with_skills if (top1 is not None and jobs_with_skills) else 0.0

    def cat_count(name: str) -> int:
        rows = category_stats.loc[category_stats["skill_category"] == name, "skill_count"]
        return int(rows.sum()) if len(rows) else 0

    report = f"""# 大模型时代网络工程与网络安全岗位需求分析、岗位画像及学习路径设计

## 摘要

为刻画大模型时代网络工程与网络安全相关岗位的能力需求结构，本文构建了涵盖招聘信息清洗与脱敏、本地开源大模型信息抽取、人工标注评估、规范技能统计与岗位画像、学习路径设计的完整分析流程。实验以 {total_jobs} 条公开发布的网络安全类招聘岗位说明书（Job Description，JD）为数据基础，采用本地部署的 qwen3:4b 模型完成技能与任职要求的结构化抽取，并在 {ann_jobs} 条分层抽样 JD、{ann_skills} 条人工标注技能条目上，分别以严格匹配与技能本体匹配两种口径评估模型抽取效果，并以正则词典方法作为对照基线。

实验结果表明：在严格匹配口径下，模型与正则基线的 F1 分别为 {model_strict['f1']:.4f} 与 {regex_strict['f1']:.4f}；在本体匹配口径下，模型精确率为 {model_tax['precision']:.2%}、召回率为 {model_tax['recall']:.2%}、F1 为 {model_tax['f1']:.4f}，正则基线精确率为 {regex_tax['precision']:.2%}、召回率为 {regex_tax['recall']:.2%}、F1 为 {regex_tax['f1']:.4f}。模型抽取结果具有较高的精确率，但受抽取失败率（{failed_rate:.1%}）与召回不足制约，综合 F1 低于正则基线；二者的能力具有互补性。经本体归一后，高频需求技能依次为 {top3_text}。在此基础上，本文构建了渗透测试方向的岗位画像，对照 OWASP LLM Top 10（2025）与 NIST CSF 2.0 给出能力映射，并提出包含五个阶段、附可验证产出的学习路径。

**关键词**：招聘信息分析；网络安全岗位；大模型信息抽取；技能本体；岗位画像；学习路径

## 1 引言

### 1.1 研究背景与目的

大模型技术的快速普及正在重塑网络安全岗位的技能结构：一方面，渗透测试、安全运营、安全运维、云安全等传统方向仍是招聘主体；另一方面，提示词注入、模型输出处理、智能体权限边界等新型安全能力开始进入岗位要求。为把握上述变化，本实验以公开招聘 JD 为研究对象，回答三个问题：（1）网络安全类岗位对技能与学历、经验的要求呈现何种结构；（2）本地开源大模型在 JD 技能抽取任务上的实际效果如何、主要误差来源是什么；（3）面向渗透测试方向，应如何设计分阶段的学习路径与可验证产出。

### 1.2 研究内容与技术路线

本文的技术路线包括五个环节：数据清洗与脱敏、本地大模型信息抽取、人工标注集构建与评估、技能本体归一与统计、岗位画像与学习路径设计。各环节均由 `src/` 目录下的脚本实现，统计表格、图表与报告均可由源码复现。

### 1.3 合规约束

- **数据用途**：本项目采集、清洗和分析的公开招聘 JD 仅用于课程研究、教学复盘与个人能力规划，不作商业用途，不对外发布原始招聘正文。
- **模型使用边界**：本地部署的开源大模型仅用于字段抽取、技能归类与候选标签生成，不直接撰写报告；统计口径、误差判断、岗位画像与学习路径由人工结合标注集、规范资料及可复现结果确认。
- **脱敏处理**：清洗后的数据集 `dataset/jd_clean.csv` 已将公司名称替换为 `COMPANY_xxx` 形式并对邮箱、电话号码脱敏；采集原始数据 `dataset/jd_raw.csv` 含真实公司名称与来源链接，仅用于本地复现，不得对外发布。

### 1.4 开源地址

本项目代码、数据集、统计结果与报告已整理为开源仓库，地址为：{REPO_URL}。仓库包含 `src/` 全部可复现代码、`dataset/` 数据集、`results/` 统计结果、`figures/` 可视化图表、`report/` 分析报告与 `references/` 参考文献；本地打包的 `submission/` 提交目录已加入 `.gitignore`，不在仓库中。

## 2 数据与方法

### 2.1 数据来源与规模

清洗后共获得 **{total_jobs} 条**网络安全类招聘 JD，覆盖网络安全、安全运维、SOC 安全运营、渗透测试、云安全五类岗位方向。岗位字段包括岗位编号、岗位名称、类别、城市、薪资、学历、经验、职责、任职要求、JD 正文、来源及采集日期。

表 1　各类岗位 JD 数量、平均长度与本科及以上学历占比

{md_table(category_jd, rename={"category": "岗位类别", "job_count": "JD 数量", "avg_jd_length": "平均 JD 长度（字符）", "bachelor_or_above": "本科及以上占比"})}

注：`bachelor_or_above` 为学历字段中包含“本科”“硕士”或“博士”的 JD 占比，不将“学历不限”计入本科及以上。

### 2.2 数据清洗与脱敏

数据清洗依次执行以下步骤：去除 HTML 标签、多余空白、连续空行与过短无效文本；对邮箱与电话号码进行脱敏；以公司名占位符替换真实企业名称；按 JD 正文哈希去重；统一岗位类别并保留原文证据字段，以支持后续人工复核。清洗保留采集来源与日期字段，但报告不披露原始链接清单。

### 2.3 本地大模型信息抽取

抽取采用本地 Ollama 服务部署的 `qwen3:4b` 模型（配置见 `src/batch_extract_skills.py`），以岗位名称与 JD 正文为输入，要求模型按固定 JSON 结构输出技能名称、技能类别、要求级别（硬性要求 / 优先要求 / 未明确）、原文证据，以及学历、经验、证书、职责摘要与技术方向等字段。抽取质量控制包括：首次抽取与失败重试结果（`prompt_v2`）合并；记录 JSON 解析失败、技能为空、证据缺失与证据未匹配等问题；人工标注集独立抽样，避免标注阶段受模型输出影响。

实际完成情况如下：{total_jobs} 条 JD 中抽取成功 **{success_jobs} 条**、失败 **{failed_jobs} 条**（失败率 {failed_rate:.1%}）；成功结果中另有 {zero_skill_success} 条技能数为 0，最终有技能输出的 JD 为 **{jobs_with_skills} 条**，占全部 JD 的 {skill_job_rate:.1%}。

### 2.4 技能本体归一化与统计口径

模型输出的原始技能标签碎片化严重：{raw_records} 条技能记录对应 **{distinct_labels} 个不同原始标签**，其中绝大多数仅出现一次，难以直接用于频次统计。为此，本文对技能统计作如下口径处理：

1. **本体归一**：依据 `src/skill_taxonomy.py` 定义的规范技能节点，将每个原始标签映射为唯一的规范技能名与规范大类（`canonical_skill()` 取命中最长模式的节点；无法映射者保留原标签并归入“其他”）。
2. **JD 级去重**：统计粒度为 `(JD, 规范技能)`，同一 JD 内多个同义标签只计一次，因此文中所有技能 `count` 均表示**覆盖 JD 数**。

表 2　技能标签归一化统计

{md_table(norm_summary)}

经上述处理，原始标签可映射比例为 {mapped_ratio:.1%}；其余 {other_category_pairs} 条 `(JD, 规范技能)` 记录（{other_ratio:.1%}）为口语化长描述或复合短语，保留于“其他”类，不作强行归类。完整映射见 `results/skill_normalization_map.csv`。

### 2.5 人工标注集与评估方法

人工标注集从 {total_jobs} 条 JD 中按五类岗位分层抽样，每类 8 条，共 **{ann_jobs} 条 JD**、**{ann_skills} 条技能条目**，平均每岗 {per_job:.2f} 条。每条标注包含技能名称、技能类别、要求级别与原文证据。标注规则要求：仅依据 JD 原文判断技能，不复制模型抽取结果作为标准答案，不推测原文未明确提及的技能。

人工标注多采用简短标签，而模型输出偏长描述，直接进行字符串精确匹配会系统性低估模型效果。为此，本文并列采用两种评估口径：

- **严格匹配（strict）**：技能名称归一化后完全一致方为命中，反映模型输出标签可直接复用的程度；
- **本体匹配（taxonomy）**：借助 `src/skill_taxonomy.py` 将人工标签、模型输出与正则输出统一映射到规范技能节点，在每条 JD 的节点集合上计算指标，以消除表述差异的影响。

对给定 JD，设人工标注节点集合为 T、预测节点集合为 P，则 TP = |T ∩ P|，FP = |P − T|，FN = |T − P|；精确率 P = TP / (TP + FP)，召回率 R = TP / (TP + FN)，F1 = 2PR / (P + R)。汇总指标在全部 {ann_jobs} 条标注 JD 的节点级 TP、FP、FN 累加后计算。

为降低本体规则本身带来的偏差，本版本对匹配规则作了四项修正：（1）关键词按词边界匹配，避免 `ai` 命中 `Airflow`、`sql` 命中 `MySQL`、`ids` 命中 `HIDS` 等子串误判；（2）对过宽关键词配置排除短语，如“认证”出现在“身份认证”“认证授权”中时不归入“安全认证与资质”，“SQL注入”不同时归入“数据库安全”；（3）补齐本体缺口（如 `SQL`、`DDoS 攻击检测与防御`、`社工技巧`、`CSV 验证` 等），使 {ann_skills} 条人工标注标签的本体可映射比例由 98.6% 提升至 **{ann_mapped:.1%}**；（4）正则基线同步修正词边界、长词优先与重叠让位、别名归并等规则。

### 2.6 对照基线：正则词典抽取

对照组采用正则词典基线（`src/regex_baseline.py`）。其技能词典来源于既有 JD 统计结果与公开常见的网络工程 / 网络安全技能术语；英文与数字词条按词边界匹配，长词优先且与已接受片段重叠的短词不再单独计数（如命中 `Burp Suite` 后不再单列 `Burp`），并作别名归并（Burp / Burp Suite、Go / Golang、C++ / C/C++ 等）；同时排除“SOC 2”合规标准被误判为安全运营中心“SOC”。该基线仅依据 JD 原文中明确出现的技能短语进行抽取，不作语义推断。

## 3 结果与分析

### 3.1 岗位类别分布

各类岗位的 JD 数量、平均长度与学历要求见表 1。五类岗位数量分布较为均衡（每类 42–47 条），其中网络安全类 JD 平均长度最长（580.6 字符）；云安全岗位对本科及以上学历的要求占比最高（95.35%），渗透测试与安全运维岗位该比例相对较低（分别为 74.42% 与 75.56%）。

![岗位类别分布](../figures/category_jd_distribution.png)

图 1　招聘 JD 岗位类别分布

### 3.2 规范技能类别分布

表 3　规范技能大类分布（按 JD 覆盖去重）

{md_table(category_stats, rename={"skill_category": "规范技能大类", "skill_count": "覆盖 (JD,技能) 次数", "unique_skills": "规范技能数"})}

![规范技能类别分布](../figures/skill_category_clusters.png)

图 2　规范技能类别分布（按 JD 覆盖去重）

由表 3 可见，**漏洞与渗透测试**（{cat_count('漏洞与渗透测试')} 次）与**安全运营与防护**（{cat_count('安全运营与防护')} 次）是覆盖最高的两类能力；安全工具与平台（{cat_count('安全工具与平台')} 次）、操作系统与脚本（{cat_count('操作系统与脚本')} 次）、安全标准与合规（{cat_count('安全标准与合规')} 次）与编程与开发（{cat_count('编程与开发')} 次）构成第二梯队；网络基础与协议、云与容器安全、通用安全能力、数据库与数据安全条目数相对较少，分别覆盖 {cat_count('网络基础与协议')}、{cat_count('云与容器安全')}、{cat_count('通用安全能力')}、{cat_count('数据库与数据安全')} 次。归入“其他”的 {other_category_pairs} 条记录多为职责式长描述，是后续扩充本体与约束提示词的重点方向。

### 3.3 高频规范技能

表 4　高频规范技能 Top 15（按覆盖 JD 数排序）

{md_table(top_skills, columns=["skill_name", "skill_category", "count", "raw_variants"],
          max_rows=15,
          rename={"skill_name": "规范技能", "skill_category": "技能大类", "count": "覆盖 JD 数", "raw_variants": "合并原始标签数"})}

![高频规范技能](../figures/top_skills.png)

图 3　高频规范技能 Top 15（覆盖 JD 数）

表 4 显示，排名前三的规范技能为 {top3_text}。最高频规范技能“{top_skill_names[0] if top_skill_names else ''}”覆盖 {int(top1['count']) if top1 is not None else 0} 条有技能输出的 JD（占 {jobs_with_skills} 条的 {top_share:.1%}），由 {int(top1['raw_variants']) if top1 is not None else 0} 种原始写法归并而成。这一结果说明，原始标签分散程度极高，先归一、再统计是获得可解释技能频次的前提。综合表 3 与表 4，网络安全类岗位的技能需求以渗透测试、应急响应、安全设备运维、编程语言、网络基础与漏洞扫描为核心，以等级保护、云平台安全、安全监管合规等为支撑。

### 3.4 模型与正则基线抽取效果对比

表 5　本地大模型与正则基线抽取指标（严格匹配 / 本体匹配）

{md_table(metrics[["method", "mode", "tp", "fp", "fn", "precision", "recall", "f1", "truth_count", "pred_count"]],
          rename={"method": "方法", "mode": "口径", "precision": "精确率", "recall": "召回率", "f1": "F1", "truth_count": "标注节点数", "pred_count": "预测节点数"})}

![评估指标对比](../figures/eval_metrics_comparison.png)

图 4　本地大模型与正则基线抽取效果对比

**（1）严格匹配口径。** 模型精确率为 {model_strict['precision']:.2%}、召回率为 {model_strict['recall']:.2%}、F1 为 {model_strict['f1']:.4f}，正则基线分别为 {regex_strict['precision']:.2%}、{regex_strict['recall']:.2%} 与 {regex_strict['f1']:.4f}。该口径要求技能名称逐字一致，而模型输出多为“防火墙配置与管理”“信息安全风险评估与整改”一类长描述型短语，与人工短标签难以对齐。因此，严格匹配结果仅反映输出标签可直接复用的程度，不能单独作为模型能力的判断依据。

**（2）本体匹配口径。** 统一映射到规范技能节点后，模型精确率提升至 {model_tax['precision']:.2%}、召回率为 {model_tax['recall']:.2%}、F1 为 {model_tax['f1']:.4f}；正则基线精确率为 {regex_tax['precision']:.2%}、召回率为 {regex_tax['recall']:.2%}、F1 为 {regex_tax['f1']:.4f}。

**（3）精确率与召回率的分化。** 模型精确率高于正则基线（误检 {int(model_tax['fp'])} 个节点对 {int(regex_tax['fp'])} 个节点），表明模型抽取的结果多数确有原文依据；正则基线召回率更高（命中 {int(regex_tax['tp'])} 个节点，模型为 {int(model_tax['tp'])} 个），对 Python、Linux、Nmap、等保、TCP/IP 等固定术语的覆盖稳定。综合 F1 上正则基线（{regex_tax['f1']:.4f}）高于本地大模型（{model_tax['f1']:.4f}），差距主要来源于模型的漏检。

**（4）模型召回率的上限。** 模型在标注集内共输出 {model_pred_entries} 条技能（映射后 {int(model_tax['pred_count'])} 个节点），而人工标注对应 {int(model_tax['truth_count'])} 个去重节点；标注集内另有 {ann_failed} 条 JD 抽取失败、{ann_zero} 条技能为空。全量 {total_jobs} 条 JD 中，{failed_jobs} 条抽取失败、{zero_skill_success} 条成功但技能为空。可见，当前模型的主要瓶颈在于输出稳定性与召回能力，而非对技能语义的识别。

综上，在当前模型与提示词条件下，本地大模型适合承担高置信度的候选技能与原文证据抽取，正则词典适合作为固定技术术语的召回兜底；二者结合，并辅以失败重试、严格 JSON schema 约束与规范技能映射，方可支撑可用水平的技能统计。

### 3.5 分技能大类的对比分析

表 6　本体匹配口径下分规范技能大类的模型与正则对比

{md_table(category_compare, max_rows=12, rename={"category": "规范技能大类"})}

分技能大类看，模型在编程与开发、云与容器安全、安全运营与防护、安全工具与平台等类别上的精确率均在 88% 以上，但召回率普遍低于 41%；正则基线在编程与开发（F1 0.8421）、安全工具与平台（F1 0.6970）与漏洞与渗透测试（F1 0.6879）上表现更好，在操作系统与脚本、通用安全能力与数据库与数据安全上召回不足。两者在不同技能大类上各有优势，进一步说明融合二者的互补性具有实际价值。

### 3.6 误差分析

表 7　主要误差类型、成因与改进措施

| 误差类型 | 典型表现 | 主要成因 | 改进措施 |
| --- | --- | --- | --- |
| JSON 解析失败或输出截断 | 抽取状态为失败，或技能列表为空 | 上下文过长、模型输出不稳定 | 缩短输入、分块抽取、严格 JSON schema、失败重试并保留错误日志 |
| 标签过长 | 输出“防火墙配置与管理”“信息安全风险评估与整改”等描述句 | 模型将职责描述误作技能名称 | 提示词约束短标签，配合本体与别名表进行后处理归并 |
| 漏检 | 人工标注技能缺失，集中于抽取失败 JD | 抽取失败、单条 JD 仅输出少量技能 | 正则兜底召回、按类别二次抽取、人工抽检补标 |
| 误检 | 预测了人工未收录的宽泛能力 | 模型由岗位职责推断技能要求 | 仅保留带原文证据的技能，区分硬性、优先与未明确要求 |
| 证据不足 | 技能缺少原文支撑或证据不匹配 | 模型生成概括性表述 | 要求证据可在原文检索，不匹配条目进入人工复核队列 |
| 本体映射偏差 | 同一技能归入多个节点或落入“其他” | 标签表述多样、本体规则覆盖有限 | 扩充本体与别名表，定期复核“其他”类 |

### 3.7 覆盖率与评估局限性

表 8　标注与预测的本体覆盖率及抽取失败统计

{md_table(coverage, rename={"item": "统计项", "value": "数值"})}

本实验存在以下局限，解读结论时需一并考虑：

- **标注规模有限**：评估仅基于 {ann_jobs} 条 JD（约占全部 JD 的 {ann_jobs / total_jobs:.0%}）与 {ann_skills} 条标注，且为单标注者标注，未计算标注一致性（如 Cohen's Kappa），指标存在抽样误差与主观偏差。
- **评估依赖规则本体**：本体匹配以关键词规则近似语义等价，规则本身同时作用于标注、模型与正则三方；本文已通过词边界、排除短语与覆盖率统计降低偏差，但仍不能替代人工复核。
- **抽取失败计入漏检**：评估中失败 JD 按“无预测”处理，模型召回率同时包含“抽取失败率”与“抽取准确率”两部分影响，二者已在 2.3 与 3.4 节分开讨论。
- **“其他”类不参与指标**：无法映射的节点不计入精确率与召回率；模型预测标签的本体可映射比例为 {pred_mapped:.1%}，解读指标时需结合覆盖率表。

## 4 目标岗位画像与能力映射

### 4.1 岗位定位

结合渗透测试类 JD 的要求，该岗位处于“应用安全 + 攻防验证 + 风险闭环”链条：通过黑盒测试、白盒测试、代码审计、漏洞复现与攻防演练发现安全弱点，输出可复现的问题、风险等级、修复建议与复测结果。在 AI 应用普及的背景下，岗位还要求关注 LLM 应用自身安全、Agent 工具调用风险与自动化安全测试能力。

### 4.2 学历与经验要求

表 9　渗透测试岗位学历要求分布

{md_table(education, rename={"requirement": "学历要求", "count": "JD 数"})}

表 10　渗透测试岗位经验要求分布

{md_table(experience, rename={"requirement": "经验要求", "count": "JD 数"})}

渗透测试岗位以本科学历（25 条）与大专学历（9 条）要求为主，经验要求集中在 3–5 年（12 条）、1–3 年（7 条）与 5–10 年（4 条）区间，另有 8 条不限经验。

### 4.3 技能结构

表 11　渗透测试岗位规范技能大类分布

{md_table(target_skill_cat, rename={"skill_category": "规范技能大类", "count": "覆盖 (JD,技能) 次数", "unique_skills": "规范技能数"})}

表 12　渗透测试岗位高频规范技能候选

{md_table(target_top, rename={"skill_category": "技能大类", "skill_name": "规范技能", "count": "覆盖 JD 数"})}

渗透测试岗位的技能需求以漏洞与渗透测试类能力为主（覆盖 {int(target_skill_cat.loc[target_skill_cat['skill_category'] == '漏洞与渗透测试', 'count'].sum())} 次），其中渗透测试、漏洞挖掘、红蓝对抗与攻防、Web 安全、代码审计、内网渗透等是核心技能；编程语言（{int(target_top.loc[target_top['skill_name'] == '编程语言', 'count'].sum()) if (target_top['skill_name'] == '编程语言').any() else 0} 条 JD）与渗透与安全测试工具是重要支撑；文档与报告能力、安全课题研究等通用能力同样被明确要求。

### 4.4 对照 OWASP LLM Top 10（2025）的能力映射

表 13　OWASP LLM Top 10（2025）与岗位能力映射

| OWASP LLM Top 10 风险 | 岗位需掌握的要点 | 可验证产出 |
| --- | --- | --- |
| Prompt Injection | 识别用户输入、系统提示与工具指令的边界；评估间接提示注入与越权工具调用 | 设计带输入隔离与工具白名单的 LLM 安全测试记录 |
| Sensitive Information Disclosure | 检查模型输出是否泄露密钥、个人信息、内部文档与训练样例 | 敏感信息泄露测试清单与案例分析报告 |
| Supply Chain | 审查模型来源、插件、依赖包、数据集与第三方组件 | LLM 应用供应链组件清单与风险说明 |
| Data and Model Poisoning | 评估 RAG 文档、微调样本、嵌入数据被污染的风险 | 投毒样本对模型行为影响的实验记录 |
| Improper Output Handling | 校验模型输出进入 HTML、SQL、命令、API 或工具链前的转义与隔离 | 输出安全处理中间件或测试用例 |
| Excessive Agency | 限制 Agent 工具权限、执行范围与人工确认节点 | Agent 权限矩阵与危险操作确认流程 |
| System Prompt Leakage | 测试系统提示、内部规则与业务上下文是否被泄露 | 提示泄露测试用例与整改建议 |
| Vector and Embedding Weaknesses | 检查向量库权限、检索隔离与嵌入污染 | RAG 检索越权测试报告 |
| Misinformation | 核验模型结论、漏洞描述与修复建议是否可追溯 | 证据链核验模板，标注引用来源 |
| Unbounded Consumption | 评估调用频率、Token 预算、工具执行时长与熔断机制 | 限流、预算与熔断配置示例 |

### 4.5 对照 NIST CSF 2.0 的能力映射

表 14　NIST CSF 2.0 职能与岗位任务映射

| NIST CSF 职能 | 岗位对应任务 |
| --- | --- |
| Governance | 理解安全制度、测试授权范围、保密要求与漏洞披露边界 |
| Identify | 梳理目标资产、应用入口、接口、数据类型、组件与供应商依赖 |
| Protect | 掌握安全开发、权限控制、基线加固、加密与配置规范 |
| Detect | 通过扫描、日志分析、接口测试与异常发现定位漏洞风险 |
| Respond | 对漏洞进行分级、复现、修复建议、复测与事件闭环 |
| Recover | 总结攻击路径、修复优先级、备份与恢复验证措施 |

## 5 学习路径设计

基于上述岗位画像与技能需求，本文提出五阶段学习路径，每个阶段均设置可验证产出，便于自我检验。

### 5.1 阶段一：基础补牢（4–6 周）

- 网络基础：TCP/IP、HTTP/HTTPS、DNS、路由交换、VLAN、VPN 与抓包分析；
- 系统基础：Linux 常用命令、权限、进程、日志与 Shell 脚本，Windows 基础配置；
- 安全基础：CIA 三要素、漏洞生命周期、常见 Web 漏洞原理、等级保护与风险评估基础。
- **可验证产出**：网络协议抓包笔记 1 份；Linux 基础操作实验记录 1 份；Web 漏洞原理笔记 1 份。

### 5.2 阶段二：攻防工具与靶场实践（6–8 周）

- 工具掌握：Nmap、Burp Suite、Wireshark、sqlmap、Metasploit、Nessus / AWVS 等；
- 漏洞方向：OWASP Top 10 Web 漏洞，包括 SQL 注入、XSS、CSRF、文件上传、逻辑漏洞与权限绕过；
- 靶场实践：DVWA、PortSwigger Web Security Academy 及靶场平台题目复现。
- **可验证产出**：10 个靶场题目 write-up；1 份漏洞复现报告，含复现步骤、风险等级、证据截图与修复建议。

### 5.3 阶段三：代码审计与自动化能力（6–8 周）

- 编程能力：Python、Shell 及至少一门后端语言，能够阅读源码、接口参数与鉴权逻辑；
- 安全开发：SDL、DevSecOps 与 CI/CD 中的静态扫描和依赖检查；
- 自动化能力：编写目录扫描、参数爆破、日志解析或漏洞验证等小工具。
- **可验证产出**：1 个安全工具或脚本项目；代码审计报告 1 份；包含 README、使用说明与测试记录的 GitHub 仓库。

### 5.4 阶段四：LLM 安全与综合项目（8–10 周）

- 理论学习：OWASP LLM Top 10、RAG 安全、Agent 权限边界、模型输出处理与供应链风险；
- 案例复现：提示注入、敏感信息泄露、向量检索越权、过度代理等典型案例；
- 综合实践：结合本地开源大模型，构建带安全检查清单的 AI 辅助安全分析小项目。
- **可验证产出**：LLM 安全测试报告 1 份；安全 Agent / RAG 系统风险评估 1 份；项目演示视频或 README 演示。

### 5.5 阶段五：求职作品集与岗位冲刺（持续 4–6 周）

- 作品集结构：项目背景、目标、架构、技术栈、安全设计、复现步骤、问题复盘与改进计划；
- 简历材料：靶场战绩、CTF 或竞赛经历、证书、开源工具、漏洞报告与实习经历；
- 面试准备：协议与系统基础、常见漏洞原理、工具使用、应急响应、合规规范与项目深挖。
- **可验证产出**：个人作品集主页或仓库；简历 1 份；模拟面试问答清单；3 个可演示项目。

## 6 作品集规划与求职准备

1. **Web 漏洞复现项目**：覆盖至少 5 类常见漏洞，包含复现环境、请求报文、截图、风险分析与修复建议。
2. **安全工具项目**：使用 Python 实现扫描、批量验证、日志分析或报告生成工具，避免简单复刻教程。
3. **LLM 安全评估项目**：围绕 RAG、Agent 或聊天助手，完成提示注入、越权访问、敏感信息泄露、输出处理与权限边界测试。
4. **合规与运营材料**：结合 NIST CSF、等级保护与 OWASP 规范，输出风险评估表、整改优先级与复测记录。
5. **复盘文档**：每个项目写清“做了什么、遇到什么问题、如何验证、还能如何改进”，便于面试讲解。

## 7 结论

本文围绕大模型时代网络工程与网络安全岗位的技能需求，完成了从数据清洗、本地大模型抽取、人工标注评估到岗位画像与学习路径设计的完整实验，主要结论如下：

1. 网络安全类岗位的技能需求以漏洞与渗透测试、安全运营与防护为核心，安全工具与平台、操作系统与脚本、安全标准与合规、编程与开发为重要支撑；高频技能为渗透测试、应急响应、安全设备与产品运维、编程语言、网络基础与协议等。
2. 模型原始输出的技能标签碎片化严重（{raw_records} 条记录对应 {distinct_labels} 个不同标签），需经本体归一与 JD 级去重后方可用于统计。
3. 在本体匹配口径下，本地 qwen3:4b 模型精确率为 {model_tax['precision']:.2%}、召回率为 {model_tax['recall']:.2%}、F1 为 {model_tax['f1']:.4f}；正则基线召回率与 F1 更高（F1 {regex_tax['f1']:.4f}）。模型当前主要瓶颈为抽取失败（{failed_rate:.1%}）与召回不足，适合作为高置信候选抽取组件，与正则词典互补使用。
4. 渗透测试岗位的能力要求集中于应用安全、攻防验证与风险闭环，并逐步纳入 LLM 安全能力；据此设计的五阶段学习路径与可验证产出可为求职准备提供参考。

后续工作可从三方面展开：扩充人工标注规模并引入多人标注一致性检验；改进提示词与分块抽取策略以降低失败率；持续扩充技能本体与别名表，降低“其他”类占比。

## 8 复现说明

本项目开源仓库地址：{REPO_URL}。

项目目录结构如下（提交包 `submission/` 内为同一结构的自包含副本）：

```text
dataset/     招聘 JD 数据集（原始数据与清洗脱敏数据）
src/         清洗、抽取、合并、标注生成、评估、统计与报告生成代码
results/     抽取结果、标注集、评估指标、归一映射与统计表格
figures/     可视化图表（PNG）
report/      分析报告（Markdown 与 Word）
references/  参考文献（提交包内提供）
```

复现命令如下（依赖见 `requirements.txt`；完整流水线需本地启动 Ollama 服务并加载 `qwen3:4b` 模型）：

```powershell
python src/clean_data.py
python src/batch_extract_skills.py
python src/retry_failed_jobs.py
python src/merge_extraction_results.py
python src/create_annotation_dataset.py    # 仅在标注阶段执行；模板已有标注时默认拒绝覆盖
python src/evaluate_extraction.py
python src/cluster_and_visualize.py
python src/generate_report.py
python src/build_report_docx.py
```

已有抽取结果时，可直接运行后四个脚本复现评估、统计、图表与报告。

## 参考文献

[1] OWASP GenAI Security Project. OWASP Top 10 for LLM Applications 2025[EB/OL]. https://genai.owasp.org/llm-top-10/.
[2] NIST. The NIST Cybersecurity Framework (CSF) 2.0: NIST CSWP 29[R/OL]. 2024. https://doi.org/10.6028/NIST.CSWP.29.
[3] NIST. Cybersecurity Framework 2.0 FAQ[EB/OL]. https://www.nist.gov/cyberframework/faqs.
[4] OWASP Foundation. OWASP Top 10:2021[EB/OL]. https://owasp.org/Top10/.
[5] 国家市场监督管理总局, 国家标准化管理委员会. 信息安全技术 网络安全等级保护基本要求: GB/T 22239-2019[S]. 北京: 中国标准出版社, 2019.
[6] 国家市场监督管理总局, 国家标准化管理委员会. 信息安全技术 信息安全风险评估方法: GB/T 20984-2022[S]. 北京: 中国标准出版社, 2022.
[7] Qwen Team. Qwen3[EB/OL]. https://github.com/QwenLM/Qwen3.
[8] Ollama. Ollama: Get up and running with large language models[EB/OL]. https://ollama.com.
"""

    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"报告已生成：{REPORT_FILE}")


if __name__ == "__main__":
    main()
