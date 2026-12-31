# Cybersecurity-Job-Analysis

大模型时代网络工程 / 网络安全就业分析、岗位画像与学习路径设计课程作业。

开源地址：https://github.com/YYX1000/Cybersecurity-Job-Analysis

## 1. 项目内容

- `dataset/`：清洗脱敏后的招聘 JD 数据集与原始模板数据。
- `src/`：数据清洗、本地大模型抽取、结果合并、标注集生成、正则 baseline、模型评估（含技能本体归一化）、规范技能统计与可视化、报告生成代码。
- `results/`：抽取结果、标注集、技能归一化映射、评估指标、误差明细、覆盖率统计和统计表格。
- `figures/`：岗位分布、规范技能类别分布、高频规范技能、模型与正则效果对比等可视化图表。
- `report/analysis_report.md`：分析报告，包含岗位画像、OWASP LLM Top 10 / NIST CSF 映射、学习路径、评估局限性和作品集规划。
- `references/`：参考文献（GB/T 7714 格式说明与 BibTeX）。
- `submission/`：自包含打包提交目录（数据集、代码、图表、报告、参考文献），由本地生成并已加入 `.gitignore`，不入库。

## 2. 合规与使用边界

- 数据仅用于课程研究和个人学习，不可商用。
- 本地开源大模型仅用于信息抽取辅助，报告结论由人工基于标注集、统计脚本和规范资料复核。
- 招聘正文、联系方式和企业信息已在清洗阶段脱敏（`dataset/jd_clean.csv`）；`dataset/jd_raw.csv` 为采集原始数据，含真实公司名与来源链接，不得对外发布。

## 3. 复现环境

建议 Python 3.10+，依赖见 `requirements.txt`（含报告生成所需的 `python-docx`）。

```powershell
python -m pip install -r requirements.txt
```

> 仓库中的 `.venv/` 未纳入版本控制；如本机 `.venv` 路径已失效，请直接用系统 Python 安装依赖或重建虚拟环境。

## 4. 复现步骤

### 4.1 已有抽取结果可直接复跑评估、统计、图表与报告

```powershell
python src/evaluate_extraction.py
python src/cluster_and_visualize.py
python src/generate_report.py
python src/build_report_docx.py
```

### 4.2 重新执行本地大模型抽取（完整流水线）

需要先启动本地 Ollama 服务，并确认 `src/batch_extract_skills.py` 中的模型名称与本机一致（当前为 `qwen3:4b`）。

```powershell
python src/clean_data.py
python src/batch_extract_skills.py
python src/retry_failed_jobs.py
python src/merge_extraction_results.py
# 仅在标注阶段执行以下脚本：若 manual_annotation_template.csv 已填写标注，
# 脚本会拒绝覆盖；确认要重新生成空模板时请先备份并追加 --force
python src/create_annotation_dataset.py
python src/evaluate_extraction.py
python src/cluster_and_visualize.py
python src/generate_report.py
python src/build_report_docx.py
```

## 5. 主要输出文件

| 文件 | 说明 |
| --- | --- |
| `dataset/jd_clean.csv` | 清洗脱敏后的 220 条 JD |
| `results/jd_skill_extraction_final.csv` | 本地大模型抽取合并结果 |
| `results/skill_details_final.csv` | 模型抽取的原始技能明细记录 |
| `results/manual_annotation_template.csv` | 人工标注集（40 条 JD，430 条技能标注） |
| `results/evaluation_metrics.csv` | 严格匹配与本体匹配两种口径下，模型与正则 baseline 的精确率、召回率、F1 |
| `results/evaluation_by_category.csv` | 按规范技能大类的分组指标 |
| `results/evaluation_error_cases.csv` | 误检 / 漏检明细 |
| `results/evaluation_coverage.csv` | 标注/预测的本体覆盖率与抽取失败统计 |
| `results/skill_normalization_map.csv` | 原始技能标签 → 规范技能 / 规范大类映射表 |
| `results/skill_details_normalized.csv` | 按 `(JD, 规范技能)` 去重后的技能明细 |
| `results/skill_category_stats.csv` | 规范技能大类统计（覆盖 JD 次数、规范技能数） |
| `results/top_skills.csv` | 高频规范技能排行（按覆盖 JD 数，含合并的原始标签数） |
| `results/target_job_profile.csv` | 目标岗位画像统计 |
| `figures/` | 可视化图表 PNG（含 `eval_metrics_comparison.png`） |
| `report/analysis_report.md` | 完整分析报告（正式版 Markdown） |
| `report/网络工程网络安全就业分析实验报告.docx` | Word 版实验报告 |
| `references/参考文献.md`、`references/references.bib` | 参考文献（GB/T 7714 格式与 BibTeX） |
| `submission/` | 打包提交目录（本地生成，已 gitignore，不入库） |

> 统计口径：模型输出的原始技能标签碎片化严重，技能统计先通过 `src/skill_taxonomy.py` 的 `canonical_skill()` 归一到规范技能节点，再按 `(JD, 规范技能)` 去重；表格与图表使用同一份规范数据，`count` 均表示覆盖 JD 数，无法映射的标签保留在“其他”类。
>
> 评估采用两种口径：**严格匹配（strict）** 要求技能名完全一致；**本体匹配（taxonomy）** 把短标签与长描述统一映射到规范技能节点后再比对。本体匹配按词边界匹配并配置了排除短语（如“认证授权”不计入“安全认证与资质”、“SQL注入”不归入“数据库安全”），正则 baseline 同步使用词边界与别名归并。两者并列报告，避免因“短标签 vs 长描述”的表述差异误判模型效果。

## 6. 说明

本项目中的模型指标受本地模型版本、提示词、JSON 输出稳定性和标注口径影响；评估误差与局限性已在报告中分类说明。若更换模型或扩充标注集，应重新运行评估脚本并对比指标变化。
