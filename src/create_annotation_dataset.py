
import sys

import pandas as pd
from pathlib import Path

# =====================================================
# 1. 项目路径
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"

JD_FILE = DATASET_DIR / "jd_clean.csv"
SUMMARY_FILE = RESULTS_DIR / "skill_extraction_summary.csv"

OUTPUT_JOBS = RESULTS_DIR / "manual_annotation_jobs.csv"
OUTPUT_TEMPLATE = RESULTS_DIR / "manual_annotation_template.csv"
OUTPUT_STATUS = RESULTS_DIR / "annotation_model_status.csv"
OUTPUT_README = RESULTS_DIR / "人工标注说明.txt"

# 每类岗位抽样数量
SAMPLES_PER_CATEGORY = 8

# 固定随机种子，保证抽样结果可复现
RANDOM_SEED = 42

# 五类岗位
TARGET_CATEGORIES = [
    "网络安全",
    "安全运维",
    "渗透测试",
    "SOC安全运营",
    "云安全"
]

# 技能类别
SKILL_CATEGORIES = [
    "网络基础与协议",
    "操作系统与脚本",
    "编程与开发",
    "数据库与数据安全",
    "漏洞与渗透测试",
    "安全工具与平台",
    "安全运营与防护",
    "安全标准与合规",
    "云与容器安全",
    "通用安全能力"
]

REQUIREMENT_LEVELS = [
    "硬性要求",
    "优先要求",
    "未明确"
]


def main():

    # =================================================
    # 2. 检查文件
    # =================================================

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not JD_FILE.exists():
        raise FileNotFoundError(
            f"找不到原始JD文件：{JD_FILE}"
        )

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"找不到模型提取汇总文件：{SUMMARY_FILE}"
        )

    # 保护已人工填写完成的标注模板，避免复跑流水线时被空模板覆盖
    if OUTPUT_TEMPLATE.exists() and "--force" not in sys.argv:
        existing = pd.read_csv(
            OUTPUT_TEMPLATE,
            encoding="utf-8-sig",
            dtype=str,
        )
        if (
            "manual_skill_name" in existing.columns
            and existing["manual_skill_name"].fillna("").str.strip().ne("").any()
        ):
            raise SystemExit(
                "检测到 results/manual_annotation_template.csv 已填写人工标注，"
                "为避免覆盖已中止。若确认要重新生成空模板，请先备份并追加 --force 参数。"
            )

    print("正在读取JD数据……")

    jd_df = pd.read_csv(
        JD_FILE,
        encoding="utf-8-sig"
    )

    summary_df = pd.read_csv(
        SUMMARY_FILE,
        encoding="utf-8-sig"
    )

    # =================================================
    # 3. 检查必要字段
    # =================================================

    required_jd_columns = [
        "job_id",
        "job_title",
        "category",
        "city",
        "salary",
        "education",
        "experience",
        "jd_text"
    ]

    for col in required_jd_columns:
        if col not in jd_df.columns:
            raise ValueError(
                f"原始JD文件缺少字段：{col}"
            )

    required_summary_columns = [
        "job_id",
        "extraction_status",
        "extraction_source",
        "prompt_version",
        "skill_count"
    ]

    for col in required_summary_columns:
        if col not in summary_df.columns:
            raise ValueError(
                f"模型汇总文件缺少字段：{col}"
            )

    # =================================================
    # 4. 检查重复ID
    # =================================================

    if jd_df["job_id"].duplicated().any():
        raise ValueError(
            "原始JD数据存在重复job_id，请先检查数据。"
        )

    if summary_df["job_id"].duplicated().any():
        raise ValueError(
            "模型汇总数据存在重复job_id，请先检查数据。"
        )

    # =================================================
    # 5. 分层随机抽样
    # =================================================

    print("\n开始按岗位类别抽样……")

    sampled_parts = []

    for category in TARGET_CATEGORIES:

        category_df = jd_df[
            jd_df["category"] == category
        ].copy()

        available_count = len(category_df)

        print(
            f"{category}：共有{available_count}条JD"
        )

        if available_count < SAMPLES_PER_CATEGORY:
            raise ValueError(
                f"{category}只有{available_count}条，"
                f"不足以抽取{SAMPLES_PER_CATEGORY}条。"
            )

        sampled = category_df.sample(
            n=SAMPLES_PER_CATEGORY,
            random_state=RANDOM_SEED
        )

        sampled_parts.append(sampled)

    sample_df = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    # 再次打乱顺序，避免按类别连续排列
    sample_df = sample_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    sample_df.insert(
        0,
        "sample_no",
        range(1, len(sample_df) + 1)
    )

    # =================================================
    # 6. 生成供人工阅读的JD文件
    # =================================================

    sample_df.to_csv(
        OUTPUT_JOBS,
        index=False,
        encoding="utf-8-sig"
    )

    # =================================================
    # 7. 生成模型状态对照文件
    #    不放入人工标注模板，减少模型答案对人工判断的影响
    # =================================================

    model_status = sample_df[
        ["sample_no", "job_id", "job_title", "category"]
    ].merge(
        summary_df[
            [
                "job_id",
                "extraction_status",
                "extraction_source",
                "prompt_version",
                "skill_count"
            ]
        ],
        on="job_id",
        how="left"
    )

    model_status.to_csv(
        OUTPUT_STATUS,
        index=False,
        encoding="utf-8-sig"
    )

    # =================================================
    # 8. 生成人工标注模板
    # =================================================

    annotation_df = sample_df[
        [
            "sample_no",
            "job_id",
            "job_title",
            "category",
            "jd_text"
        ]
    ].copy()

    # 每条JD先预留一行技能填写位置。
    # 如果一条JD有多个技能，请在Excel中复制该JD对应的行，
    # 每行填写一个技能。
    annotation_df["manual_skill_name"] = ""
    annotation_df["manual_skill_category"] = ""
    annotation_df["requirement_level"] = ""
    annotation_df["evidence"] = ""
    annotation_df["annotation_notes"] = ""

    annotation_df.to_csv(
        OUTPUT_TEMPLATE,
        index=False,
        encoding="utf-8-sig"
    )

    # =================================================
    # 9. 生成标注说明
    # =================================================

    readme = f"""
网络安全招聘JD人工标注说明
=====================================

一、抽样信息

原始JD数量：{len(jd_df)}
人工标注样本数量：{len(sample_df)}
每类岗位抽样数量：{SAMPLES_PER_CATEGORY}
随机种子：{RANDOM_SEED}

岗位类别分布：

{sample_df['category'].value_counts().to_string()}


二、需要填写的文件

manual_annotation_template.csv

每一行代表一项技能。

如果一条JD包含多项技能：
请复制该JD对应的整行，
每一行只填写一个技能。

不要删除原有的sample_no、job_id和jd_text。


三、需要填写的字段

manual_skill_name：
人工判断的技能名称。

manual_skill_category：
从以下类别中选择：

{chr(10).join(SKILL_CATEGORIES)}

requirement_level：
从以下选项中选择：

{chr(10).join(REQUIREMENT_LEVELS)}

evidence：
从JD原文中复制能够证明该技能存在的句子或短语。

annotation_notes：
记录有争议或需要解释的情况。


四、人工标注规则

1. 必须根据JD原文判断技能。
2. 不允许直接复制Qwen提取结果作为人工标准答案。
3. 同一JD中相同技能只标注一次。
4. 不要推测JD没有明确提及的技能。
5. 如果JD没有明确技能要求，可以保留一行空白。
6. 技能类别应尽量保持统一。
7. 原文证据必须能够支持所标注的技能。
8. 不确定的内容写入annotation_notes，不要凭空补充。


五、重要提醒

annotation_model_status.csv保存了Qwen模型处理状态，
供后续计算模型效果时使用。

人工标注阶段请先不要查看模型预测结果，
尽量减少人工判断受到模型答案的影响。

=====================================
"""

    OUTPUT_README.write_text(
        readme,
        encoding="utf-8"
    )

    # =================================================
    # 10. 输出抽样结果
    # =================================================

    print("\n" + "=" * 55)
    print("人工标注集生成成功！")
    print("=" * 55)

    print(f"原始JD数量：{len(jd_df)}")
    print(f"抽样JD数量：{len(sample_df)}")

    print("\n各类别抽样情况：")

    print(
        sample_df["category"].value_counts().to_string()
    )

    print("\n生成文件：")

    print(f"1. {OUTPUT_JOBS}")
    print(f"2. {OUTPUT_TEMPLATE}")
    print(f"3. {OUTPUT_STATUS}")
    print(f"4. {OUTPUT_README}")

    print("\n接下来请打开manual_annotation_template.csv，")
    print("开始逐条阅读JD并填写人工技能标注。")


if __name__ == "__main__":
    main()
