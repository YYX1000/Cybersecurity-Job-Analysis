
import csv
import json
from pathlib import Path
from datetime import datetime
from collections import Counter


# ============================================================
# 1. 路径配置
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_DIR / "dataset"
RESULTS_DIR = PROJECT_DIR / "results"

RAW_FILE = DATASET_DIR / "jd_clean.csv"

FIRST_RESULT_FILE = RESULTS_DIR / "jd_skill_extraction.csv"
RETRY_RESULT_FILE = RESULTS_DIR / "jd_skill_extraction_retry.csv"

FIRST_ERROR_FILE = RESULTS_DIR / "extraction_errors.csv"
RETRY_ERROR_FILE = RESULTS_DIR / "retry_errors_detailed.csv"


# 输出文件
FINAL_FILE = RESULTS_DIR / "jd_skill_extraction_final.csv"
SKILL_DETAIL_FILE = RESULTS_DIR / "skill_details_final.csv"
SUMMARY_FILE = RESULTS_DIR / "skill_extraction_summary.csv"
UNPROCESSED_FILE = RESULTS_DIR / "unprocessed_jobs.csv"
REPORT_FILE = RESULTS_DIR / "merge_quality_report.txt"


# ============================================================
# 2. 通用读取函数
# ============================================================

def read_csv(file_path):

    if not file_path.exists():
        print(f"文件不存在：{file_path}")
        return []

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def write_csv(file_path, rows, fieldnames):

    with open(
        file_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def safe_json_load(value, default=None):

    if default is None:
        default = []

    if value is None:
        return default, False

    value = str(value).strip()

    if not value:
        return default, False

    try:
        return json.loads(value), True

    except Exception:
        return default, False


def normalize_text(value):

    return "".join(
        str(value or "").lower().split()
    )


def is_evidence_supported(evidence, jd_text):

    evidence = normalize_text(evidence)
    jd_text = normalize_text(jd_text)

    if not evidence:
        return False

    return evidence in jd_text


# ============================================================
# 3. 加载所有输入数据
# ============================================================

def load_all_data():

    print("正在读取原始数据和模型结果……")

    raw_jobs = read_csv(RAW_FILE)

    first_results = read_csv(FIRST_RESULT_FILE)

    retry_results = read_csv(RETRY_RESULT_FILE)

    first_errors = read_csv(FIRST_ERROR_FILE)

    retry_errors = read_csv(RETRY_ERROR_FILE)

    if not raw_jobs:
        raise ValueError("原始JD数据为空，无法合并。")

    print("原始JD：", len(raw_jobs))
    print("第一次成功结果：", len(first_results))
    print("第二次成功结果：", len(retry_results))
    print("第一次错误记录：", len(first_errors))
    print("第二次错误记录：", len(retry_errors))

    return (
        raw_jobs,
        first_results,
        retry_results,
        first_errors,
        retry_errors
    )


# ============================================================
# 4. 建立索引并检查重复
# ============================================================

def build_index(rows, label):

    index = {}
    duplicates = []

    for row in rows:

        job_id = str(row.get("job_id", "")).strip()

        if not job_id:
            continue

        if job_id in index:
            duplicates.append(job_id)
            continue

        index[job_id] = row

    if duplicates:
        print(
            f"警告：{label}发现重复job_id：",
            duplicates
        )

    return index, duplicates


# ============================================================
# 5. 处理单条技能JSON
# ============================================================

def parse_skills(row):

    skills, valid_json = safe_json_load(
        row.get("skills_json", ""),
        []
    )

    if not isinstance(skills, list):
        return [], False

    valid_skills = []

    for skill in skills:

        if not isinstance(skill, dict):
            continue

        name = str(
            skill.get("name", "")
        ).strip()

        if not name:
            continue

        valid_skills.append({

            "name": name,

            "category": str(
                skill.get("category", "")
            ).strip(),

            "requirement_level": str(
                skill.get("requirement_level", "")
            ).strip(),

            "evidence": str(
                skill.get("evidence", "")
            ).strip()
        })

    return valid_skills, valid_json


# ============================================================
# 6. 判断结果质量
# ============================================================

def evaluate_quality(skills, jd_text, json_valid):

    issues = []

    if not json_valid:
        issues.append("技能JSON无法解析")

    if not skills:
        issues.append("技能列表为空")

    empty_evidence_count = 0
    unsupported_evidence_count = 0

    for skill in skills:

        evidence = skill["evidence"]

        if not evidence:

            empty_evidence_count += 1

        elif not is_evidence_supported(
            evidence,
            jd_text
        ):

            unsupported_evidence_count += 1

    if empty_evidence_count > 0:
        issues.append(
            f"{empty_evidence_count}项技能缺少原文证据"
        )

    if unsupported_evidence_count > 0:
        issues.append(
            f"{unsupported_evidence_count}项证据未能在原文中匹配"
        )

    if not issues:
        quality_status = "通过基础检查"
    else:
        quality_status = "需要人工复核"

    return {

        "quality_status": quality_status,

        "quality_issues": "；".join(issues),

        "empty_evidence_count": empty_evidence_count,

        "unsupported_evidence_count": (
            unsupported_evidence_count
        )
    }


# ============================================================
# 7. 主合并逻辑
# ============================================================

def merge_data(
    raw_jobs,
    first_results,
    retry_results,
    first_errors,
    retry_errors
):

    raw_index, raw_duplicates = build_index(
        raw_jobs,
        "原始数据"
    )

    first_index, first_duplicates = build_index(
        first_results,
        "第一次成功结果"
    )

    retry_index, retry_duplicates = build_index(
        retry_results,
        "第二次成功结果"
    )

    first_error_index, _ = build_index(
        first_errors,
        "第一次错误记录"
    )

    retry_error_index, _ = build_index(
        retry_errors,
        "第二次错误记录"
    )

    final_rows = []
    summary_rows = []
    skill_detail_rows = []
    unprocessed_rows = []

    status_counter = Counter()
    quality_counter = Counter()

    total_skill_count = 0

    first_success_count = 0
    retry_success_count = 0

    empty_skill_job_count = 0
    jobs_with_skills_count = 0

    empty_evidence_total = 0
    unsupported_evidence_total = 0

    for job_id, original in raw_index.items():

        # ----------------------------------------------------
        # 优先使用第一次成功结果
        # ----------------------------------------------------

        if job_id in first_index:

            result = first_index[job_id]

            extraction_source = "第一次提取"

            prompt_version = "prompt_v1"

            extraction_status = "success"

            first_success_count += 1

        # ----------------------------------------------------
        # 第一次失败，使用第二次重试成功结果
        # ----------------------------------------------------

        elif job_id in retry_index:

            result = retry_index[job_id]

            extraction_source = "第二次重试"

            prompt_version = result.get(
                "retry_prompt_version",
                "prompt_v2"
            )

            extraction_status = "success"

            retry_success_count += 1

        # ----------------------------------------------------
        # 两次均失败
        # ----------------------------------------------------

        else:

            result = {}

            extraction_source = ""

            prompt_version = ""

            extraction_status = "failed"

        # ----------------------------------------------------
        # 取得技能结果
        # ----------------------------------------------------

        if extraction_status == "success":

            skills, json_valid = parse_skills(result)

            quality = evaluate_quality(
                skills,
                original.get("jd_text", ""),
                json_valid
            )

            skill_count = len(skills)

            total_skill_count += skill_count

            if skill_count == 0:
                empty_skill_job_count += 1
            else:
                jobs_with_skills_count += 1

            empty_evidence_total += (
                quality["empty_evidence_count"]
            )

            unsupported_evidence_total += (
                quality["unsupported_evidence_count"]
            )

            quality_counter[
                quality["quality_status"]
            ] += 1

            status_counter["success"] += 1

            # 技能明细表：一项技能一行
            for skill_index, skill in enumerate(
                skills,
                start=1
            ):

                evidence_supported = (
                    is_evidence_supported(
                        skill["evidence"],
                        original.get("jd_text", "")
                    )
                    if skill["evidence"]
                    else False
                )

                skill_detail_rows.append({

                    "job_id": job_id,

                    "job_title": original.get(
                        "job_title", ""
                    ),

                    "category": original.get(
                        "category", ""
                    ),

                    "extraction_source": extraction_source,

                    "prompt_version": prompt_version,

                    "skill_index": skill_index,

                    "skill_name": skill["name"],

                    "skill_category": skill["category"],

                    "requirement_level": (
                        skill["requirement_level"]
                    ),

                    "evidence": skill["evidence"],

                    "evidence_supported": (
                        "是" if evidence_supported else "否"
                    )
                })

            summary_row = {

                "job_id": job_id,

                "job_title": original.get(
                    "job_title", ""
                ),

                "category": original.get(
                    "category", ""
                ),

                "extraction_status": "success",

                "extraction_source": extraction_source,

                "prompt_version": prompt_version,

                "skill_count": skill_count,

                "quality_status": quality[
                    "quality_status"
                ],

                "quality_issues": quality[
                    "quality_issues"
                ],

                "empty_evidence_count": quality[
                    "empty_evidence_count"
                ],

                "unsupported_evidence_count": quality[
                    "unsupported_evidence_count"
                ]
            }

            # 生成最终主表
            final_row = dict(original)

            final_row.update({

                "model": result.get(
                    "model", "qwen3:4b"
                ),

                "skills_json": json.dumps(
                    skills,
                    ensure_ascii=False
                ),

                "education_extracted": result.get(
                    "education_extracted", ""
                ),

                "experience_extracted": result.get(
                    "experience_extracted", ""
                ),

                "certificates_json": result.get(
                    "certificates_json", "[]"
                ),

                "responsibilities_summary": result.get(
                    "responsibilities_summary", ""
                ),

                "main_technical_directions_json": (
                    result.get(
                        "main_technical_directions_json",
                        "[]"
                    )
                ),

                "extraction_status": "success",

                "extraction_source": extraction_source,

                "prompt_version": prompt_version,

                "skill_count": skill_count,

                "quality_status": quality[
                    "quality_status"
                ],

                "quality_issues": quality[
                    "quality_issues"
                ],

                "empty_evidence_count": quality[
                    "empty_evidence_count"
                ],

                "unsupported_evidence_count": quality[
                    "unsupported_evidence_count"
                ],

                "extracted_at": result.get(
                    "extracted_at", ""
                )
            })

        else:

            status_counter["failed"] += 1

            old_error = first_error_index.get(
                job_id, {}
            )

            new_error = retry_error_index.get(
                job_id, {}
            )

            if new_error:

                error_message = new_error.get(
                    "error_message", ""
                )

            elif old_error:

                error_message = old_error.get(
                    "error_message", ""
                )

            else:

                error_message = "没有找到成功结果或错误记录"

            summary_row = {

                "job_id": job_id,

                "job_title": original.get(
                    "job_title", ""
                ),

                "category": original.get(
                    "category", ""
                ),

                "extraction_status": "failed",

                "extraction_source": "",

                "prompt_version": "",

                "skill_count": 0,

                "quality_status": "无法检查",

                "quality_issues": error_message,

                "empty_evidence_count": 0,

                "unsupported_evidence_count": 0
            }

            final_row = dict(original)

            final_row.update({

                "model": "qwen3:4b",

                "skills_json": "[]",

                "education_extracted": "",

                "experience_extracted": "",

                "certificates_json": "[]",

                "responsibilities_summary": "",

                "main_technical_directions_json": "[]",

                "extraction_status": "failed",

                "extraction_source": "",

                "prompt_version": "",

                "skill_count": 0,

                "quality_status": "无法检查",

                "quality_issues": error_message,

                "empty_evidence_count": 0,

                "unsupported_evidence_count": 0,

                "extracted_at": ""
            })

            failed_row = dict(original)

            failed_row.update({

                "error_message": error_message

            })

            unprocessed_rows.append(failed_row)

        final_rows.append(final_row)

        summary_rows.append(summary_row)

    statistics = {

        "raw_count": len(raw_index),

        "first_success_count": first_success_count,

        "retry_success_count": retry_success_count,

        "success_count": status_counter["success"],

        "failed_count": status_counter["failed"],

        "skill_count": total_skill_count,

        "jobs_with_skills_count": jobs_with_skills_count,

        "empty_skill_job_count": empty_skill_job_count,

        "empty_evidence_count": empty_evidence_total,

        "unsupported_evidence_count": (
            unsupported_evidence_total
        ),

        "quality_pass_count": (
            quality_counter["通过基础检查"]
        ),

        "quality_review_count": (
            quality_counter["需要人工复核"]
        ),

        "raw_duplicates": raw_duplicates,

        "first_duplicates": first_duplicates,

        "retry_duplicates": retry_duplicates
    }

    return (
        final_rows,
        summary_rows,
        skill_detail_rows,
        unprocessed_rows,
        statistics
    )


# ============================================================
# 8. 生成质量检查报告
# ============================================================

def generate_report(stats):

    total = stats["raw_count"]

    success = stats["success_count"]

    failed = stats["failed_count"]

    if total:
        success_rate = success / total * 100
    else:
        success_rate = 0

    if success:
        nonempty_rate = (
            stats["jobs_with_skills_count"]
            / success * 100
        )
    else:
        nonempty_rate = 0

    if stats["skill_count"]:
        evidence_empty_rate = (
            stats["empty_evidence_count"]
            / stats["skill_count"] * 100
        )
    else:
        evidence_empty_rate = 0

    lines = [

        "=" * 65,

        "网络安全招聘JD大模型技能提取——合并质量检查报告",

        "=" * 65,

        "",

        "一、数据规模",

        f"原始JD总数：{total}",

        f"第一次成功：{stats['first_success_count']}",

        f"第二次重试成功：{stats['retry_success_count']}",

        f"最终成功：{success}",

        f"最终失败：{failed}",

        f"最终处理成功率：{success_rate:.2f}%",

        "",

        "二、技能提取情况",

        f"提取技能总数：{stats['skill_count']}",

        f"至少提取出一项技能的JD："
        f"{stats['jobs_with_skills_count']}",

        f"成功但技能列表为空的JD："
        f"{stats['empty_skill_job_count']}",

        f"有技能记录的JD占成功记录比例："
        f"{nonempty_rate:.2f}%",

        "",

        "三、技能证据质量",

        f"缺少原文证据的技能数："
        f"{stats['empty_evidence_count']}",

        f"缺少证据占全部技能比例："
        f"{evidence_empty_rate:.2f}%",

        f"证据未能在原文中匹配的技能数："
        f"{stats['unsupported_evidence_count']}",

        f"通过基础检查的JD："
        f"{stats['quality_pass_count']}",

        f"需要人工复核的JD："
        f"{stats['quality_review_count']}",

        "",

        "四、数据完整性检查",

        f"原始数据重复job_id："
        f"{len(stats['raw_duplicates'])}",

        f"第一次结果重复job_id："
        f"{len(stats['first_duplicates'])}",

        f"第二次结果重复job_id："
        f"{len(stats['retry_duplicates'])}",

        "",

        "五、重要说明",

        "1. 程序处理成功不代表技能提取完全正确。",

        "2. 技能列表为空不代表原始JD没有技能要求。",

        "3. 原文证据匹配仅为字符串基础检查，"
        "不能替代人工语义核验。",

        "4. 第一次和第二次结果使用了不同提示词，"
        "分析时应保留prompt_version。",

        "5. 失败记录保留原始JD，不能当作模型识别为空。",

        "",

        "报告生成时间："
        + datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "=" * 65
    ]

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("\n".join(lines))

    print("\n".join(lines))


# ============================================================
# 9. 主程序
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    required_files = [

        RAW_FILE,

        FIRST_RESULT_FILE,

        RETRY_RESULT_FILE,

        FIRST_ERROR_FILE,

        RETRY_ERROR_FILE
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:

        print("以下文件缺失，无法合并：")

        for item in missing_files:
            print(item)

        return

    (
        raw_jobs,
        first_results,
        retry_results,
        first_errors,
        retry_errors
    ) = load_all_data()

    (
        final_rows,
        summary_rows,
        skill_detail_rows,
        unprocessed_rows,
        stats
    ) = merge_data(

        raw_jobs,

        first_results,

        retry_results,

        first_errors,

        retry_errors
    )

    # --------------------------------------------------------
    # 保存最终主表
    # --------------------------------------------------------

    if final_rows:

        write_csv(
            FINAL_FILE,
            final_rows,
            list(final_rows[0].keys())
        )

    # --------------------------------------------------------
    # 保存技能明细表
    # --------------------------------------------------------

    skill_fields = [

        "job_id",
        "job_title",
        "category",
        "extraction_source",
        "prompt_version",
        "skill_index",
        "skill_name",
        "skill_category",
        "requirement_level",
        "evidence",
        "evidence_supported"
    ]

    write_csv(
        SKILL_DETAIL_FILE,
        skill_detail_rows,
        skill_fields
    )

    # --------------------------------------------------------
    # 保存每条JD的质量检查结果
    # --------------------------------------------------------

    summary_fields = [

        "job_id",
        "job_title",
        "category",
        "extraction_status",
        "extraction_source",
        "prompt_version",
        "skill_count",
        "quality_status",
        "quality_issues",
        "empty_evidence_count",
        "unsupported_evidence_count"
    ]

    write_csv(
        SUMMARY_FILE,
        summary_rows,
        summary_fields
    )

    # --------------------------------------------------------
    # 保存仍未处理成功的JD
    # --------------------------------------------------------

    if unprocessed_rows:

        write_csv(
            UNPROCESSED_FILE,
            unprocessed_rows,
            list(unprocessed_rows[0].keys())
        )

    else:

        write_csv(
            UNPROCESSED_FILE,
            [],
            ["job_id", "job_title", "error_message"]
        )

    # --------------------------------------------------------
    # 生成报告
    # --------------------------------------------------------

    generate_report(stats)

    # --------------------------------------------------------
    # 检查最终数量
    # --------------------------------------------------------

    print("\n文件生成完成：")

    print(FINAL_FILE)

    print(SKILL_DETAIL_FILE)

    print(SUMMARY_FILE)

    print(UNPROCESSED_FILE)

    print(REPORT_FILE)

    print("\n最终记录数：", len(final_rows))

    print(
        "成功 + 失败：",
        stats["success_count"] + stats["failed_count"]
    )

    print("原始记录数：", stats["raw_count"])

    if len(final_rows) != stats["raw_count"]:

        print("警告：最终数据行数与原始数据不一致！")

    else:

        print("检查通过：最终主表保留了全部原始JD。")


if __name__ == "__main__":
    main()
