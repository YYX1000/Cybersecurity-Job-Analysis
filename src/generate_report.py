"""
生成课程作业分析报告（Markdown）。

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
    zero_skill_success = int(((model_df["extraction_status"] == "success") & (model_df["skill_count"] == 0)).sum())
    jobs_with_skills = int(detail["job_id"].nunique())

    raw_records = int(mapping["record_count"].sum())
    distinct_labels = len(mapping)
    mapped_ratio = float(mapping["mapped"].mean()) if distinct_labels else 0.0
    norm_pairs = len(norm_details)
    canonical_total = int(norm_details["canonical_skill"].nunique())
    other_category_pairs = int((norm_details["canonical_category"] == "其他").sum())
    other_ratio = other_category_pairs / norm_pairs if norm_pairs else 0.0

    norm_summary = pd.DataFrame([
        {"指标": "原始技能记录数", "数值": raw_records},
        {"指标": "不同原始标签数", "数值": distinct_labels},
        {"指标": "原始标签可映射到规范技能比例", "数值": round(mapped_ratio, 4)},
        {"指标": "去重后 (JD, 规范技能) 记录数", "数值": norm_pairs},
        {"指标": "规范技能数（含无法映射的原标签）", "数值": canonical_total},
        {"指标": "归入“其他”的 (JD, 规范技能) 记录数", "数值": other_category_pairs},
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
    top3_text = "、".join(
        f"{r.skill_name}（{int(r.count)} 条 JD，合并 {int(r.raw_variants)} 种原始写法）"
        for r in top_skills.head(3).itertuples()
    )
    top_share = top_skills.iloc[0]["count"] / jobs_with_skills if jobs_with_skills else 0.0

    report = f"""# 大模型时代网络工程 / 网络安全就业分析、岗位画像与学习路径设计

## 1. 作业说明与合规约束

- **数据用途**：本项目采集、清洗和分析的公开招聘 JD 仅用于课程研究、教学复盘和个人能力规划，不可商用，不对外发布原始招聘正文。
- **模型使用边界**：使用本地部署的开源大模型（Ollama `qwen3:4b`）完成 JD 信息抽取辅助；模型只做字段抽取、技能归类和候选标签生成，不直接代写报告。最终统计口径、误差判断、岗位画像和学习路径由人工结合标注集、规范资料和代码复现结果确认。
- **复现口径**：项目内数据集、脚本、统计表格和图表均可从源码复跑；本地大模型服务未启动时，评估、统计、可视化与报告生成脚本仍可基于已有抽取结果运行。

## 2. 数据集与处理流程

### 2.1 数据规模

本次清洗后共有 **{total_jobs} 条**网工 / 网安招聘 JD，覆盖网络安全、安全运维、SOC 安全运营、渗透测试、云安全五类方向。原始字段包括岗位编号、岗位名称、类别、城市、薪资、学历、经验、职责、任职要求、JD 正文、来源和采集日期。

{md_table(category_jd)}

> 说明：`bachelor_or_above` 统计学历字段中包含“本科 / 硕士 / 博士”的 JD 占比，不把“学历不限”计入本科及以上。

### 2.2 清洗、脱敏与规范

1. 去除 HTML 标签、多余空白、连续空行和过短无效文本。
2. 脱敏邮箱、电话号码；公司名以 `COMPANY_xxx` 形式替换，不保留可识别企业联系方式。
3. 按 JD 正文哈希去除重复招聘信息。
4. 统一岗位类别，保留原文证据字段，便于后续人工复核。
5. 保留采集来源和日期字段，但报告中不披露原始链接清单。

### 2.3 本地大模型抽取流程

- 模型：本地 Ollama 服务中的 `qwen3:4b`（配置见 `src/batch_extract_skills.py`），`temperature=0.2`，`format=json`。
- 输入：岗位名称与 JD 正文。
- 输出：技能名称、技能类别、硬性 / 优先要求、原文证据、学历、经验、证书、职责摘要和技术方向。
- 质量控制：首次抽取结果与失败重试结果（`prompt_v2`）合并，记录 JSON 解析失败、技能为空、证据缺失、证据未匹配等问题；人工标注集独立抽样，避免先看模型答案影响标注。
- 实际完成情况：{total_jobs} 条 JD 中抽取成功 **{success_jobs} 条**、失败 **{failed_jobs} 条**（失败率 {failed_jobs / total_jobs:.1%}）；成功结果中仍有 {zero_skill_success} 条技能数为 0，最终有技能输出的 JD 为 **{jobs_with_skills} 条**（占全部 JD 的 {jobs_with_skills / total_jobs:.1%}）。

### 2.4 技能口径归一化

模型输出的原始技能标签高度碎片化：{raw_records} 条技能记录对应 **{distinct_labels} 个不同原始标签**，绝大多数只出现一次，直接按原始名称做“高频技能”统计没有意义。本版本先做两道口径处理再统计：

1. **本体归一**：依据 `src/skill_taxonomy.py` 的规范技能节点，把每个原始标签映射到唯一的规范技能名与规范大类（`canonical_skill()` 取命中最长模式的节点；无法映射的保留原标签并归入“其他”）；
2. **JD 级去重**：统计粒度为 `(JD, 规范技能)`，同一 JD 内多个同义标签只计一次，因此所有 `count` 均为**覆盖 JD 数**。

{md_table(norm_summary)}

> 口径说明：原始标签可映射比例为 {mapped_ratio:.1%}，其余 {other_category_pairs} 条 `(JD, 规范技能)` 记录（{other_ratio:.1%}）为口语化长描述或复合短语，保留在“其他”类中，不做强行归类；完整映射见 `results/skill_normalization_map.csv`。

## 3. 技能分布与岗位特征

### 3.1 岗位类别分布

![岗位类别分布](../figures/category_jd_distribution.png)

### 3.2 规范技能类别分布

{md_table(category_stats, rename={"skill_category": "规范技能大类", "skill_count": "覆盖 (JD,技能) 次数", "unique_skills": "规范技能数"})}

![规范技能类别分布](../figures/skill_category_clusters.png)

### 3.3 高频规范技能

{md_table(top_skills, columns=["skill_name", "skill_category", "count", "raw_variants"],
          max_rows=15,
          rename={"skill_name": "规范技能", "skill_category": "技能大类", "count": "覆盖 JD 数", "raw_variants": "合并原始标签数"})}

![高频规范技能](../figures/top_skills.png)

从归一后的结果看，排名前三是 {top3_text}。最高频规范技能“{top_skill_names[0] if top_skill_names else ''}”出现在 {int(top_skills.iloc[0]['count']) if len(top_skills) else 0} 条有技能输出的 JD 中，占比约 {top_share:.1%}；它由 {int(top_skills.iloc[0]['raw_variants']) if len(top_skills) else 0} 种不同原始写法归并而来，说明“先归一、再统计”是让高频技能结论成立的前提。整体上：

- **漏洞与渗透测试**（{int(category_stats.loc[category_stats['skill_category'] == '漏洞与渗透测试', 'skill_count'].sum())} 次）与**安全运营与防护**（{int(category_stats.loc[category_stats['skill_category'] == '安全运营与防护', 'skill_count'].sum())} 次）是出现最多的两类能力；
- 安全工具与平台、操作系统与脚本、安全标准与合规、编程与开发位于第二梯队；
- 云与容器安全（{int(category_stats.loc[category_stats['skill_category'] == '云与容器安全', 'skill_count'].sum())} 次）、数据库与数据安全（{int(category_stats.loc[category_stats['skill_category'] == '数据库与数据安全', 'skill_count'].sum())} 次）、通用安全能力（{int(category_stats.loc[category_stats['skill_category'] == '通用安全能力', 'skill_count'].sum())} 次）条目数相对较少，是大模型时代与综合能力方面的重要补充；
- “其他”类仍有 {other_category_pairs} 条记录（{other_ratio:.1%}），主要是“常见安全漏洞原理及利用方法掌握”这类职责式长描述，是后续扩展本体与提示词约束的重点。

## 4. 标注集、模型评估与误差分析

### 4.1 标注集构造

人工标注集从 {total_jobs} 条 JD 中按五类岗位分层抽样，每类 8 条、共 **{ann_jobs} 条 JD**，标注 **{ann_skills} 条技能条目**（平均每岗 {per_job:.2f} 条），逐条填写技能名称、技能类别、要求级别（硬性 / 优先 / 未明确）和原文证据。标注规则要求：只能依据 JD 原文判断，不直接复制模型答案，不推测未明确提及的技能。

由于人工标注采用“短标签”、模型输出偏“长描述”，直接做字符串精确匹配会显著低估模型效果。因此本项目采用**两种评估口径**：

- **严格匹配（strict）**：技能名归一化后完全一致才算命中，反映“原样输出”的可直接复用程度；
- **本体匹配（taxonomy）**：依据 `src/skill_taxonomy.py` 的规范技能本体，把人工标签、模型输出、正则输出统一映射到同一批技能节点，在每条 JD 的节点集合上计算指标，消除表述差异。

为避免本体规则本身带来偏差，本版本对评估口径做了以下修正：

1. 关键词匹配按**词边界**处理，避免 `ai` 命中 `Airflow`、`sql` 命中 `MySQL`、`ids` 命中 `HIDS` 等子串误判；
2. 对过宽关键词配置**排除短语**（如“认证”出现在“身份认证 / 认证授权”中时不归入“安全认证与资质”；“SQL注入”不同时归入“数据库安全”）；
3. 补齐本体缺口（如 `SQL`、`DDoS 攻击检测与防御`、`社工技巧`、`CSV 验证` 等），人工标注 430 条标签的本体可映射比例由 98.6% 提升到 **{ann_mapped:.1%}**；
4. 正则 baseline 同步修正：英文/数字词条加词边界、长词优先且重叠片段让位、别名归并（Burp / Burp Suite、Go / Golang、C++ / C/C++ 等）、排除“SOC 2”标准误判为“SOC”。

### 4.2 覆盖率与抽取失败统计

{md_table(coverage)}

### 4.3 评估指标

分别以严格匹配和本体匹配两种口径计算本地大模型与正则 baseline 的精确率、召回率和 F1：

{md_table(metrics[["method", "mode", "tp", "fp", "fn", "precision", "recall", "f1", "truth_count", "pred_count"]],
          rename={"method": "方法", "mode": "口径", "precision": "精确率", "recall": "召回率", "f1": "F1", "truth_count": "标注节点数", "pred_count": "预测节点数"})}

![评估指标对比](../figures/eval_metrics_comparison.png)

### 4.4 结果解释

- **严格匹配**：模型精确率 {model_strict['precision']:.2%}、召回率 {model_strict['recall']:.2%}、F1 {model_strict['f1']:.4f}，低于正则 baseline（P={regex_strict['precision']:.2%}，R={regex_strict['recall']:.2%}，F1={regex_strict['f1']:.4f}）。这并非模型完全不可用，而是模型习惯输出“防火墙配置与管理”“信息安全风险评估与整改”这类长描述，与人工短标签无法逐字对齐；该口径只说明“原样输出可直接复用”的比例很低。
- **本体匹配**：统一到规范技能节点后，模型精确率 {model_tax['precision']:.2%}、召回率 {model_tax['recall']:.2%}、F1 {model_tax['f1']:.4f}；正则 baseline 为 P={regex_tax['precision']:.2%}、R={regex_tax['recall']:.2%}、F1={regex_tax['f1']:.4f}。
- **精度与召回的分化**：模型精确率更高（误检 {int(model_tax['fp'])} 个节点，正则 {int(regex_tax['fp'])} 个），说明模型抽出的技能绝大多数确有其事；正则 baseline 召回率更高（命中 {int(regex_tax['tp'])} 个节点，模型 {int(model_tax['tp'])} 个），能稳定命中 Python、Linux、Nmap、等保、TCP/IP 等固定术语。综合 F1 上正则 baseline（{regex_tax['f1']:.4f}）仍高于本地大模型（{model_tax['f1']:.4f}），主要差距来自模型的漏检。
- **模型召回天花板**：模型在标注集内仅输出 {model_pred_entries} 条技能（映射后 {int(model_tax['pred_count'])} 个节点），而人工标注对应 {int(model_tax['truth_count'])} 个去重节点；标注集内 {ann_failed} 条 JD 抽取失败、{ann_zero} 条技能为空，直接压低召回。全量 {total_jobs} 条中 {failed_jobs} 条抽取失败、{zero_skill_success} 条成功但技能为空，说明**输出稳定性而非语义理解**才是当前主要瓶颈。
- **结论**：在当前模型和提示词条件下，大模型适合做高置信度的候选标签与原文证据抽取，正则词典适合做固定技术名的召回兜底；二者结合，并配合失败重试、严格 JSON schema 与规范技能映射，才可能达到可用水平。单独依靠本地 4B 模型做全自动技能抽取尚不足以支撑生产级统计。

按规范技能大类的模型与正则对比（本体匹配口径）：

{md_table(category_compare, max_rows=12, rename={"category": "规范技能大类"})}

### 4.5 误差类型与改进方向

| 误差类型 | 表现 | 原因 | 改进措施 |
| --- | --- | --- | --- |
| JSON 解析失败 / 截断 | 抽取返回 failed，或技能为空 | 上下文过长、输出不稳定 | 缩短 JD、分块抽取、严格 JSON schema、失败重试并保留错误日志 |
| 标签过长 | 输出“防火墙配置与管理”“信息安全风险评估与整改”等描述句 | 模型把职责描述当成技能名 | 提示词约束短标签，配合本体/别名表后处理归并 |
| 漏检 | 人工标注技能缺失，尤其集中在抽取失败 JD | 抽取失败、单条 JD 只输出少量技能 | 正则兜底召回、按类别二次抽取、人工抽检补标 |
| 误检 | 预测了人工未收录的宽泛能力（如把职责写成技能） | 模型从职责推断要求 | 仅保留带原文证据的技能，区分“硬性 / 优先 / 未明确” |
| 证据不足 | 技能缺少原文支撑或证据不匹配 | 模型生成概括性语句 | 证据必须可在原文检索，不匹配条目进入复核队列 |
| 本体映射偏差 | 同一技能被归入多个节点或落入“其他” | 标签表述多样、本体规则有限 | 扩充本体与别名表，定期复核“其他”桶 |

### 4.6 评估局限性

- **标注规模有限**：仅 {ann_jobs} 条 JD（约占 {ann_jobs / total_jobs:.0%}）、{ann_skills} 条标注，且为单标注者标注，未计算标注一致性（Cohen's Kappa 等），指标存在抽样与主观偏差。
- **评估依赖规则本体**：本体匹配通过关键词规则近似语义等价，规则本身会同时影响标注、模型与正则三方；已通过词边界、排除短语和覆盖率统计降低偏差，但不能替代人工复核。
- **抽取失败被计入漏检**：失败 JD 在评估中按“无预测”处理，模型召回率同时反映“抽取失败率”和“抽取准确率”，两者在报告 2.3 与 4.4 中分开讨论。
- **“其他”桶不参与指标**：无法映射的节点不进入精确率 / 召回率计算；模型预测标签的本体可映射比例为 {pred_mapped:.1%}，阅读指标时需结合覆盖率表。

## 5. 目标岗位画像：渗透测试 / 安全攻防方向

### 5.1 岗位定位

结合数据中渗透测试类 JD 的要求，该岗位位于“应用安全 + 攻防验证 + 风险闭环”链条：通过黑盒、白盒、代码审计、漏洞复现和攻防演练发现安全弱点，输出可复现的问题、风险等级、修复建议和复测结果；在 AI 场景下，还需要关注 LLM 应用自身安全、Agent 工具调用风险和自动化安全测试能力。

### 5.2 学历与经验

{md_table(education)}

{md_table(experience)}

### 5.3 技能类别分布

{md_table(target_skill_cat, rename={"skill_category": "规范技能大类", "count": "覆盖 (JD,技能) 次数", "unique_skills": "规范技能数"})}

### 5.4 高频规范技能候选

{md_table(target_top, rename={"skill_category": "技能大类", "skill_name": "规范技能", "count": "覆盖 JD 数"})}

### 5.5 对照 OWASP LLM Top 10 的能力映射

| OWASP LLM Top 10 风险 | 岗位需要掌握的要点 | 可验证产出 |
| --- | --- | --- |
| Prompt Injection | 识别用户输入、系统提示和工具指令边界；评估间接提示注入、越权工具调用。 | 设计一个带输入隔离和工具白名单的 LLM 安全测试记录。 |
| Sensitive Information Disclosure | 检查模型输出是否泄露密钥、个人信息、内部文档和训练样例。 | 敏感信息泄露测试清单与案例报告。 |
| Supply Chain | 审查模型来源、插件、依赖包、数据集和第三方组件。 | LLM 应用供应链组件清单和风险说明。 |
| Data and Model Poisoning | 评估 RAG 文档、微调样本、嵌入数据被污染的风险。 | 投毒样本对模型行为影响的实验记录。 |
| Improper Output Handling | 校验模型输出进入 HTML、SQL、命令、API 或工具链前的转义和隔离。 | 输出安全处理中间件或测试用例。 |
| Excessive Agency | 限制 Agent 工具权限、执行范围和人工确认节点。 | Agent 权限矩阵和危险操作确认流程。 |
| System Prompt Leakage | 测试系统提示、内部规则和业务上下文是否被泄露。 | 提示泄露测试用例与整改建议。 |
| Vector and Embedding Weaknesses | 检查向量库权限、检索隔离和嵌入污染。 | RAG 检索越权测试报告。 |
| Misinformation | 核验模型结论、漏洞描述和修复建议是否可追溯。 | 证据链核验模板，标注引用来源。 |
| Unbounded Consumption | 评估调用频率、Token 预算、工具执行时长和熔断机制。 | 限流、预算和熔断配置示例。 |

### 5.6 对照 NIST CSF 2.0 的能力映射

| NIST 职能 | 岗位对应任务 |
| --- | --- |
| Governance | 理解安全制度、测试授权范围、保密要求和漏洞披露边界。 |
| Identify | 梳理目标资产、应用入口、接口、数据类型、组件和供应商依赖。 |
| Protect | 掌握安全开发、权限控制、基线加固、加密和配置规范。 |
| Detect | 通过扫描、日志分析、接口测试和异常发现定位漏洞风险。 |
| Respond | 对漏洞进行分级、复现、修复建议、复测和事件闭环。 |
| Recover | 总结攻击路径、修复优先级、备份与恢复验证措施。 |

## 6. 分阶段学习路径与可验证产出

### 阶段一：基础补牢（4–6 周）

- 网络：TCP/IP、HTTP/HTTPS、DNS、路由交换、VLAN、VPN、抓包分析。
- 系统：Linux 常用命令、权限、进程、日志、Shell 脚本；Windows 基础配置。
- 安全基础：CIA 三要素、漏洞生命周期、常见 Web 漏洞、等保和风险评估基础。
- **可验证产出**：网络协议抓包笔记 1 份；Linux 基础操作实验记录 1 份；Web 漏洞原理笔记 1 份。

### 阶段二：攻防工具与靶场实践（6–8 周）

- 工具：Nmap、Burp Suite、Wireshark、sqlmap、Metasploit、Nessus / AWVS 等。
- 方向：OWASP Top Web 漏洞、SQL 注入、XSS、CSRF、文件上传、逻辑漏洞、权限绕过。
- 靶场：DVWA、PortSwigger Web Security Academy、靶场平台题目复现。
- **可验证产出**：10 个靶场题目 write-up；1 份漏洞复现报告，含复现步骤、风险等级、证据截图和修复建议。

### 阶段三：代码审计与自动化能力（6–8 周）

- 编程：Python、Shell、至少一门后端语言；阅读源码、接口参数和鉴权逻辑。
- 安全开发：SDL、DevSecOps、CI/CD 中的静态扫描和依赖检查。
- 自动化：编写目录扫描、参数爆破、日志解析或漏洞验证小工具。
- **可验证产出**：1 个安全工具 / 脚本项目；代码审计报告 1 份；GitHub 仓库含 README、使用说明和测试记录。

### 阶段四：LLM 安全与综合项目（8–10 周）

- 学习 OWASP LLM Top 10、RAG 安全、Agent 权限边界、模型输出处理和供应链风险。
- 复现提示注入、敏感信息泄露、向量检索越权、过度代理等典型案例。
- 结合本地开源大模型，构建一个带安全检查清单的 AI 辅助安全分析小项目。
- **可验证产出**：LLM 安全测试报告 1 份；安全 Agent / RAG 系统风险评估 1 份；项目演示视频或 README 演示。

### 阶段五：求职作品集与岗位冲刺（持续 4–6 周）

- 作品集结构：项目背景、目标、架构、技术栈、安全设计、复现步骤、问题复盘、改进计划。
- 简历材料：靶场战绩、CTF / 竞赛、证书、开源工具、漏洞报告和实习经历。
- 面试准备：协议与系统基础、常见漏洞原理、工具使用、应急响应、合规规范、项目深挖。
- **可验证产出**：个人作品集主页或仓库；简历 1 份；模拟面试问答清单；3 个可演示项目。

## 7. 求职作品集建议

1. **Web 漏洞复现项目**：覆盖至少 5 类常见漏洞，包含复现环境、请求报文、截图、风险分析和修复建议。
2. **安全工具项目**：用 Python 实现扫描、批量验证、日志分析或报告生成，避免只做教程复刻。
3. **LLM 安全评估项目**：围绕 RAG / Agent / 聊天助手，完成提示注入、越权访问、敏感信息泄露、输出处理和权限边界测试。
4. **合规与运营材料**：结合 NIST CSF、等保、OWASP 规范，输出风险评估表、整改优先级和复测记录。
5. **复盘文档**：每个项目写清“做了什么、遇到什么问题、如何验证、还能如何改进”，便于面试讲解。

## 8. 复现命令

在项目根目录执行（依赖见 `requirements.txt`）：

```powershell
python src/clean_data.py
python src/batch_extract_skills.py        # 需本地 Ollama 服务与 qwen3:4b 模型已就绪
python src/retry_failed_jobs.py
python src/merge_extraction_results.py
# 以下脚本会重新生成人工标注模板；若模板已填写标注，请先备份或加 --force 参数
python src/create_annotation_dataset.py
python src/evaluate_extraction.py
python src/cluster_and_visualize.py
python src/generate_report.py
python src/build_report_docx.py
```

## 9. 参考来源

- OWASP Gen AI Security Project, *2025 Top 10 Risk & Mitigations for LLMs and Gen AI Apps*: https://genai.owasp.org/llm-top-10/?cat=93
- NIST, *Cybersecurity Framework 2.0 FAQ: Govern, Identify, Protect, Detect, Respond, Recover*: https://www.nist.gov/cyberframework/faqs
- 项目本地数据集：`dataset/jd_clean.csv`、`results/skill_details_final.csv`、`results/manual_annotation_template.csv`
"""

    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"报告已生成：{REPORT_FILE}")


if __name__ == "__main__":
    main()
