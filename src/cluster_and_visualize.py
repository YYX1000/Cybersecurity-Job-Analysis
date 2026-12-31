"""
技能规范化、统计与图表生成。

口径说明：
- 模型输出的原始技能标签高度碎片化（长描述、同义改写），直接按原始名称计数没有统计意义；
- 本脚本通过 src/skill_taxonomy.py 的 canonical_skill() 把每个原始标签映射到唯一的
  规范技能节点与规范大类（无法映射的保留原标签并归入"其他"）；
- 统计粒度为 (JD, 规范技能) 去重：同一 JD 内多个同义标签只计一次，
  count 的含义是"提及该技能 / 技能大类的 JD 数"；
- 图表与表格使用同一份规范化数据，口径一致。

输出：
- results/skill_details_normalized.csv：(JD, 规范技能) 去重后的技能明细；
- results/skill_normalization_map.csv：原始技能标签 → 规范技能映射表；
- results/skill_category_stats.csv：按规范技能大类统计；
- results/top_skills.csv：高频规范技能排行（按覆盖 JD 数）；
- results/category_jd_stats.csv：岗位类别 JD 与学历分布；
- results/target_job_profile.csv：目标岗位能力要求统计；
- figures/ 下保存 PNG 图表。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from skill_taxonomy import canonical_skill

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

JD_FILE = DATASET_DIR / "jd_clean.csv"
DETAIL_FILE = RESULTS_DIR / "skill_details_final.csv"
FINAL_FILE = RESULTS_DIR / "jd_skill_extraction_final.csv"

OUT_NORMALIZED = RESULTS_DIR / "skill_details_normalized.csv"
OUT_MAPPING = RESULTS_DIR / "skill_normalization_map.csv"
OUT_CATEGORY_STATS = RESULTS_DIR / "skill_category_stats.csv"
OUT_TOP_SKILLS = RESULTS_DIR / "top_skills.csv"
OUT_CATEGORY_JD = RESULTS_DIR / "category_jd_stats.csv"
OUT_PROFILE = RESULTS_DIR / "target_job_profile.csv"

TARGET_CATEGORY = "渗透测试"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    jd = pd.read_csv(JD_FILE, encoding="utf-8-sig")
    detail = pd.read_csv(DETAIL_FILE, encoding="utf-8-sig")
    final = pd.read_csv(FINAL_FILE, encoding="utf-8-sig")
    return jd, detail, final


def normalize_details(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (记录级规范化表, 原始标签映射表, JD×规范技能去重表)。"""
    rows = []
    for _, r in detail.iterrows():
        canon, canon_cat, mapped = canonical_skill(r["skill_name"])
        rows.append({
            "job_id": r["job_id"],
            "job_title": r["job_title"],
            "category": r["category"],
            "skill_index": r["skill_index"],
            "raw_skill_name": r["skill_name"],
            "raw_skill_category": r["skill_category"],
            "canonical_skill": canon,
            "canonical_category": canon_cat,
            "mapped": mapped,
            "requirement_level": r["requirement_level"],
            "evidence": r["evidence"],
        })
    records = pd.DataFrame(rows)

    mapping = (
        records.groupby("raw_skill_name")
        .agg(
            raw_skill_category=("raw_skill_category", "first"),
            canonical_skill=("canonical_skill", "first"),
            canonical_category=("canonical_category", "first"),
            mapped=("mapped", "first"),
            record_count=("raw_skill_name", "size"),
        )
        .reset_index()
        .sort_values(["mapped", "record_count", "raw_skill_name"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    # (JD, 规范技能) 去重：同一 JD 内多个同义标签只计一次，保留原始标签便于溯源
    norm_details = (
        records.sort_values(["job_id", "skill_index"])
        .groupby(["job_id", "canonical_skill", "canonical_category"], as_index=False)
        .agg(
            job_title=("job_title", "first"),
            category=("category", "first"),
            raw_skill_names=("raw_skill_name", lambda s: "、".join(dict.fromkeys(s))),
            raw_skill_count=("raw_skill_name", "size"),
        )
    )
    return records, mapping, norm_details


def build_stats(
    jd: pd.DataFrame,
    norm_details: pd.DataFrame,
    records: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    category_stats = (
        norm_details.groupby("canonical_category")
        .agg(skill_count=("canonical_skill", "size"), unique_skills=("canonical_skill", "nunique"))
        .reset_index()
        .rename(columns={"canonical_category": "skill_category"})
        .sort_values(["skill_count", "skill_category"], ascending=[False, True])
        .reset_index(drop=True)
    )

    variants = records.groupby("canonical_skill")["raw_skill_name"].nunique()
    top_skills = (
        norm_details.groupby(["canonical_skill", "canonical_category"])
        .size()
        .reset_index(name="count")
        .rename(columns={"canonical_skill": "skill_name", "canonical_category": "skill_category"})
        .sort_values(["count", "skill_name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    top_skills["raw_variants"] = top_skills["skill_name"].map(variants).fillna(1).astype(int)
    top_skills = top_skills.head(30)

    category_jd = (
        jd.groupby("category")
        .agg(
            job_count=("job_id", "nunique"),
            avg_jd_length=("jd_text", lambda s: round(s.str.len().mean(), 1)),
            bachelor_or_above=("education", lambda s: s.astype(str).str.contains("本科|硕士|博士", regex=True).mean().round(4)),
        )
        .reset_index()
        .sort_values("job_count", ascending=False)
    )
    return category_stats, top_skills, category_jd


def target_profile(jd: pd.DataFrame, norm_details: pd.DataFrame) -> pd.DataFrame:
    target_jd = jd[jd["category"] == TARGET_CATEGORY].copy()
    target_detail = norm_details[norm_details["category"] == TARGET_CATEGORY].copy()

    education = target_jd["education"].value_counts().rename_axis("requirement").reset_index(name="count")
    education["profile_dimension"] = "学历"
    education["skill_category"] = ""
    education["skill_name"] = ""
    education["requirement"] = education["requirement"].astype(str)
    experience = target_jd["experience"].value_counts().rename_axis("requirement").reset_index(name="count")
    experience["profile_dimension"] = "经验"
    experience["skill_category"] = ""
    experience["skill_name"] = ""
    experience["requirement"] = experience["requirement"].astype(str)
    skills = (
        target_detail.groupby(["canonical_category", "canonical_skill"])
        .size()
        .reset_index(name="count")
        .rename(columns={"canonical_category": "skill_category", "canonical_skill": "skill_name"})
        .sort_values(["skill_category", "count", "skill_name"], ascending=[True, False, True])
    )
    skills["profile_dimension"] = "技能"
    skills["requirement"] = ""
    return pd.concat([education, experience, skills], ignore_index=True, sort=False)


def make_charts(
    jd: pd.DataFrame,
    category_stats: pd.DataFrame,
    top_skills: pd.DataFrame,
    category_jd: pd.DataFrame,
    profile: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 岗位类别 JD 数量
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(category_jd["category"], category_jd["job_count"])
    ax.set_title("招聘 JD 岗位类别分布")
    ax.set_ylabel("JD 数量")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "category_jd_distribution.png", dpi=180)
    plt.close(fig)

    # 2. 规范技能类别分布（与表格同口径）
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(category_stats["skill_category"], category_stats["skill_count"])
    ax.set_title("规范技能类别分布（按 JD 覆盖去重）")
    ax.set_xlabel("覆盖 JD 次数")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "skill_category_clusters.png", dpi=180)
    plt.close(fig)

    # 3. 高频规范技能 Top15（按覆盖 JD 数）
    top15 = top_skills.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top15["skill_name"], top15["count"])
    ax.set_title("高频规范技能 Top 15（覆盖 JD 数）")
    ax.set_xlabel("覆盖 JD 数")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_skills.png", dpi=180)
    plt.close(fig)

    # 4. 目标岗位技能类别构成（来源于与表格一致的规范化画像数据）
    target_skills = profile[profile["profile_dimension"] == "技能"]
    target_cat = (
        target_skills.groupby("skill_category")["count"].sum()
        .reset_index().sort_values("count", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.pie(target_cat["count"], labels=target_cat["skill_category"], autopct="%1.1f%%", startangle=90)
    ax.set_title(f"{TARGET_CATEGORY}岗位技能类别构成（按 JD 覆盖去重）")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_category_skills.png", dpi=180)
    plt.close(fig)

    # 5. JD 文本长度分布
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(jd["jd_text"].astype(str).str.len(), bins=20)
    ax.set_title("JD 正文长度分布")
    ax.set_xlabel("字符数")
    ax.set_ylabel("JD 数量")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "jd_length_distribution.png", dpi=180)
    plt.close(fig)


def main() -> None:
    jd, detail, _final = load_data()
    records, mapping, norm_details = normalize_details(detail)
    category_stats, top_skills, category_jd = build_stats(jd, norm_details, records)
    profile = target_profile(jd, norm_details)

    norm_details.to_csv(OUT_NORMALIZED, index=False, encoding="utf-8-sig")
    mapping.to_csv(OUT_MAPPING, index=False, encoding="utf-8-sig")
    category_stats.to_csv(OUT_CATEGORY_STATS, index=False, encoding="utf-8-sig")
    top_skills.to_csv(OUT_TOP_SKILLS, index=False, encoding="utf-8-sig")
    category_jd.to_csv(OUT_CATEGORY_JD, index=False, encoding="utf-8-sig")
    profile.to_csv(OUT_PROFILE, index=False, encoding="utf-8-sig")

    make_charts(jd, category_stats, top_skills, category_jd, profile)

    mapped_ratio = records["mapped"].mean() if len(records) else 0.0
    print(f"JD 总量：{len(jd)}")
    print(f"原始技能记录：{len(detail)}，不同原始标签：{records['raw_skill_name'].nunique()}")
    print(f"可映射到规范技能的记录占比：{mapped_ratio:.4f}")
    print(f"去重后 (JD, 规范技能) 记录：{len(norm_details)}，规范技能数：{norm_details['canonical_skill'].nunique()}")
    print(f"图表目录：{FIGURES_DIR}")
    print(category_jd.to_string(index=False))


if __name__ == "__main__":
    main()
