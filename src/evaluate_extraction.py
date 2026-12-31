"""
在人工标注集上评估本地大模型抽取结果与正则 baseline。

评估口径：
1. 严格匹配（strict）：要求技能名归一化后完全一致，用于反映"原样输出"的可比性；
2. 本体匹配（taxonomy）：把人工标签、模型输出、正则输出统一映射到
   src/skill_taxonomy.py 定义的规范技能节点，在节点集合上计算指标，
   用于消除"短标签 vs 长描述"的表述差异。

输入：
- results/manual_annotation_template.csv：人工标注标准答案；
- results/jd_skill_extraction_final.csv：本地大模型抽取结果；
- dataset/jd_clean.csv：JD 原文（供正则 baseline 与失败统计）。

输出：
- results/evaluation_metrics.csv：两种口径下的整体指标（模型 + 正则）；
- results/evaluation_by_category.csv：按技能大类分组指标；
- results/evaluation_error_cases.csv：误检 / 漏检明细；
- results/evaluation_error_summary.csv：误差类型统计；
- results/evaluation_coverage.csv：标注/预测的本体覆盖率与抽取失败统计；
- figures/eval_metrics_comparison.png：指标对比图。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from regex_baseline import extract_skills_from_text, normalize_skill_name
from skill_taxonomy import is_other, map_to_nodes, node_category

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

JD_FILE = DATASET_DIR / "jd_clean.csv"
ANNOTATION_FILE = RESULTS_DIR / "manual_annotation_template.csv"
MODEL_FILE = RESULTS_DIR / "jd_skill_extraction_final.csv"

OUT_METRICS = RESULTS_DIR / "evaluation_metrics.csv"
OUT_CATEGORY = RESULTS_DIR / "evaluation_by_category.csv"
OUT_ERRORS = RESULTS_DIR / "evaluation_error_cases.csv"
OUT_ERROR_SUMMARY = RESULTS_DIR / "evaluation_error_summary.csv"
OUT_COVERAGE = RESULTS_DIR / "evaluation_coverage.csv"
OUT_FIGURE = FIGURES_DIR / "eval_metrics_comparison.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_ground_truth() -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    df = pd.read_csv(ANNOTATION_FILE, encoding="utf-8-sig")
    df = df[df["manual_skill_name"].notna() & (df["manual_skill_name"].astype(str).str.strip() != "")].copy()
    truth_by_job: Dict[str, List[str]] = defaultdict(list)
    for _, row in df.iterrows():
        truth_by_job[str(row["job_id"])].append(str(row["manual_skill_name"]))
    return df, truth_by_job


def load_model_predictions() -> Dict[str, List[str]]:
    df = pd.read_csv(MODEL_FILE, encoding="utf-8-sig")
    preds: Dict[str, List[str]] = defaultdict(list)
    for _, row in df.iterrows():
        job_id = str(row["job_id"])
        raw = row.get("skills_json", "[]")
        try:
            skills = json.loads(raw) if isinstance(raw, str) else []
        except json.JSONDecodeError:
            skills = []
        if isinstance(skills, list):
            for skill in skills:
                if isinstance(skill, dict):
                    name = str(skill.get("name", "")).strip()
                    if name:
                        preds[job_id].append(name)
    return preds


def regex_predictions(jd_df: pd.DataFrame) -> Dict[str, List[str]]:
    preds: Dict[str, List[str]] = defaultdict(list)
    for _, row in jd_df.iterrows():
        job_id = str(row["job_id"])
        for skill in extract_skills_from_text(str(row.get("jd_text", ""))):
            preds[job_id].append(skill.name)
    return preds


def to_strict_set(names: List[str]) -> Set[str]:
    return {normalize_skill_name(n) for n in names if normalize_skill_name(n)}


def to_node_set(names: List[str]) -> Set[str]:
    nodes: Set[str] = set()
    for n in names:
        for node in map_to_nodes(n):
            if not is_other(node):
                nodes.add(node)
    return nodes


def evaluate(
    preds: Dict[str, List[str]],
    truth: Dict[str, List[str]],
    label: str,
    mode: str,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, str]]]:
    """mode: 'strict' 或 'taxonomy'。"""
    conv = to_strict_set if mode == "strict" else to_node_set
    tp = fp = fn = 0
    cat_tp: Counter = Counter()
    cat_fp: Counter = Counter()
    cat_fn: Counter = Counter()
    errors: List[Dict[str, str]] = []

    for job_id, truth_names in truth.items():
        truth_set = conv(truth_names)
        pred_set = conv(preds.get(job_id, []))
        tp_set = truth_set & pred_set
        fp_set = pred_set - truth_set
        fn_set = truth_set - pred_set
        tp += len(tp_set)
        fp += len(fp_set)
        fn += len(fn_set)

        for node in tp_set:
            cat_tp[node_category(node) if mode == "taxonomy" else "全部"] += 1
        for node in fp_set:
            cat_fp[node_category(node) if mode == "taxonomy" else "全部"] += 1
            errors.append({"job_id": job_id, "method": label, "mode": mode,
                           "error_type": "误检(node)", "skill": node,
                           "note": "预测出现、人工标注未收录"})
        for node in fn_set:
            cat_fn[node_category(node) if mode == "taxonomy" else "全部"] += 1
            errors.append({"job_id": job_id, "method": label, "mode": mode,
                           "error_type": "漏检(node)", "skill": node,
                           "note": "人工标注收录、预测缺失"})

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics = {
        "method": label,
        "mode": mode,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "truth_count": tp + fn,
        "pred_count": tp + fp,
    }

    category_rows: List[Dict[str, object]] = []
    for cat in sorted(set(cat_tp) | set(cat_fp) | set(cat_fn)):
        c_tp, c_fp, c_fn = cat_tp[cat], cat_fp[cat], cat_fn[cat]
        p = c_tp / (c_tp + c_fp) if c_tp + c_fp else 0.0
        r = c_tp / (c_tp + c_fn) if c_tp + c_fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        category_rows.append({
            "method": label, "mode": mode, "category": cat,
            "tp": c_tp, "fp": c_fp, "fn": c_fn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
        })
    return metrics, category_rows, errors


def coverage_stats(truth: pd.DataFrame, ann_jobs: Set[str], model_df: pd.DataFrame,
                   model_preds: Dict[str, List[str]]) -> pd.DataFrame:
    gt_names = [str(x) for x in truth["manual_skill_name"]]
    model_names = [n for job in ann_jobs for n in model_preds.get(job, [])]

    def ratio(names: List[str]) -> float:
        if not names:
            return 0.0
        mapped = sum(1 for n in names if not (map_to_nodes(n) == {"其他"}))
        return round(mapped / len(names), 4)

    sub = model_df[model_df["job_id"].astype(str).isin(ann_jobs)]
    rows = [
        {"item": "标注集 JD 数", "value": len(ann_jobs)},
        {"item": "标注技能条目数", "value": len(gt_names)},
        {"item": "标注技能可映射本体比例", "value": ratio(gt_names)},
        {"item": "模型预测技能条目数（标注集内）", "value": len(model_names)},
        {"item": "模型预测可映射本体比例", "value": ratio(model_names)},
        {"item": "标注集内抽取失败 JD 数", "value": int((sub["extraction_status"] == "failed").sum())},
        {"item": "标注集内零技能 JD 数", "value": int((sub["skill_count"] == 0).sum())},
        {"item": "全量抽取成功 JD 数", "value": int((model_df["extraction_status"] == "success").sum())},
        {"item": "全量抽取失败 JD 数", "value": int((model_df["extraction_status"] == "failed").sum())},
    ]
    return pd.DataFrame(rows)


def plot_metrics(metrics_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = metrics_df.copy()
    df["系列"] = df["method"] + "\n(" + df["mode"] + ")"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = range(len(df))
    width = 0.26
    for i, col in enumerate(["precision", "recall", "f1"]):
        ax.bar([xi + (i - 1) * width for xi in x], df[col], width, label=col)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["系列"], fontsize=9)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1)
    ax.set_title("本地大模型与正则 baseline 抽取效果对比（严格匹配 / 本体匹配）")
    ax.legend()
    for i, (_, row) in enumerate(df.iterrows()):
        for j, col in enumerate(["precision", "recall", "f1"]):
            ax.text(i + (j - 1) * width, row[col] + 0.01, f"{row[col]:.2f}",
                    ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_FIGURE, dpi=180)
    plt.close(fig)


def main() -> None:
    jd_df = pd.read_csv(JD_FILE, encoding="utf-8-sig")
    truth_df, truth = load_ground_truth()
    ann_jobs = set(truth.keys())
    model_df = pd.read_csv(MODEL_FILE, encoding="utf-8-sig")
    model_preds = load_model_predictions()
    regex_preds = regex_predictions(jd_df)

    rows, cat_rows, errs = [], [], []
    for label, preds in [("Qwen本地大模型", model_preds), ("正则baseline", regex_preds)]:
        for mode in ["strict", "taxonomy"]:
            m, c, e = evaluate(preds, truth, label, mode)
            rows.append(m)
            cat_rows.extend(c)
            errs.extend(e)

    metrics_df = pd.DataFrame(rows)
    category_df = pd.DataFrame(cat_rows)
    errors_df = pd.DataFrame(errs)
    coverage_df = coverage_stats(truth_df, ann_jobs, model_df, model_preds)

    metrics_df.to_csv(OUT_METRICS, index=False, encoding="utf-8-sig")
    category_df.to_csv(OUT_CATEGORY, index=False, encoding="utf-8-sig")
    errors_df.to_csv(OUT_ERRORS, index=False, encoding="utf-8-sig")
    coverage_df.to_csv(OUT_COVERAGE, index=False, encoding="utf-8-sig")

    tax_errors = errors_df[errors_df["mode"] == "taxonomy"]
    summary = (tax_errors.groupby(["method", "error_type"]).size()
               .reset_index(name="count"))
    summary.to_csv(OUT_ERROR_SUMMARY, index=False, encoding="utf-8-sig")

    plot_metrics(metrics_df)

    print(metrics_df.to_string(index=False))
    print("\n覆盖率与失败统计：")
    print(coverage_df.to_string(index=False))
    print(f"\n指标：{OUT_METRICS}")
    print(f"图表：{OUT_FIGURE}")


if __name__ == "__main__":
    main()
