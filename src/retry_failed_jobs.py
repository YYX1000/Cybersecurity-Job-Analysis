
import csv
import json
import time
import requests

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. 文件路径和参数
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "dataset" / "jd_clean.csv"
ERROR_FILE = PROJECT_DIR / "results" / "extraction_errors.csv"
EXISTING_FILE = PROJECT_DIR / "results" / "jd_skill_extraction.csv"

OUTPUT_DIR = PROJECT_DIR / "results"

RETRY_OUTPUT = OUTPUT_DIR / "jd_skill_extraction_retry.csv"
RETRY_ERROR = OUTPUT_DIR / "retry_errors_detailed.csv"

MODEL = "qwen3:4b"
API_URL = "http://localhost:11434/api/generate"

MAX_RETRIES = 2
REQUEST_TIMEOUT = 300


# ============================================================
# 2. 构造精简提示词
# ============================================================

def build_prompt(job_title, jd_text):

    return f"""
你是网络安全招聘数据分析研究员。

请从以下招聘JD中提取明确出现的专业技能。

岗位名称：
{job_title}

招聘JD：
{jd_text}

要求：

1. 只能提取原文明确提及的技能，不得推测。
2. 技能名称简洁、规范，避免整句复制。
3. 每项技能必须提供原文证据。
4. 同一技能只保留一次。
5. 学历、年龄、工作年限、沟通能力不属于专业技术技能。
6. requirement_level只能是：
   硬性要求、优先要求、未明确。
7. 不要因为技能比较宽泛就直接遗漏，例如网络安全基础知识、
   安全管理、风险评估等明确出现的专业能力也可以提取。
8. 没有技能时才返回空数组。

技能类别从以下范围选择：

网络基础与协议
操作系统与脚本
编程与开发
安全标准与合规
安全工具与平台
漏洞与渗透测试
安全运营与防护
云与容器安全
数据库与数据安全
通用安全能力
其他

严格返回JSON，不要输出其他文字。

格式：

{{
  "skills": [
    {{
      "name": "技能名称",
      "category": "技能类别",
      "requirement_level": "硬性要求",
      "evidence": "原文证据"
    }}
  ],
  "education": "",
  "experience": "",
  "certificates": [],
  "responsibilities_summary": "",
  "main_technical_directions": []
}}
"""


# ============================================================
# 3. 调用模型并保留真实错误
# ============================================================

def call_ollama(job_title, jd_text):

    prompt = build_prompt(job_title, jd_text)

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {
            "temperature": 0.2,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
            "num_ctx": 4096,
            "num_predict": 700
        }
    }

    last_error = ""

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(f"模型请求，第 {attempt} 次")

            response = requests.post(
                API_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code != 200:

                last_error = (
                    f"HTTP {response.status_code}: "
                    f"{response.text[:1500]}"
                )

                print(last_error)

                if attempt < MAX_RETRIES:
                    time.sleep(5)

                continue

            try:
                result = response.json()

            except Exception as e:

                last_error = (
                    f"API响应无法解析为JSON：{str(e)}；"
                    f"响应内容：{response.text[:1000]}"
                )

                continue

            model_text = result.get("response", "").strip()

            if not model_text:

                last_error = "模型返回内容为空"
                continue

            try:

                analysis = json.loads(model_text)

            except Exception as e:

                last_error = (
                    f"模型输出JSON解析失败：{str(e)}；"
                    f"模型原始输出：{model_text[:1500]}"
                )

                continue

            if not isinstance(analysis, dict):

                last_error = "模型输出不是JSON对象"
                continue

            if not isinstance(analysis.get("skills"), list):

                last_error = "skills字段缺失或不是列表"
                continue

            valid_skills = []

            for skill in analysis["skills"]:

                if not isinstance(skill, dict):
                    continue

                name = str(skill.get("name", "")).strip()

                if not name:
                    continue

                valid_skills.append({

                    "name": name,

                    "category": str(
                        skill.get("category", "其他")
                    ).strip(),

                    "requirement_level": str(
                        skill.get("requirement_level", "未明确")
                    ).strip(),

                    "evidence": str(
                        skill.get("evidence", "")
                    ).strip()
                })

            analysis["skills"] = valid_skills

            analysis.setdefault("education", "")
            analysis.setdefault("experience", "")
            analysis.setdefault("certificates", [])
            analysis.setdefault("responsibilities_summary", "")
            analysis.setdefault("main_technical_directions", [])

            metadata = {

                "prompt_eval_count": result.get(
                    "prompt_eval_count", 0
                ),

                "eval_count": result.get(
                    "eval_count", 0
                ),

                "total_duration": result.get(
                    "total_duration", 0
                ),

                "done_reason": result.get(
                    "done_reason", ""
                )
            }

            return {
                "analysis": analysis,
                "metadata": metadata,
                "raw_response": model_text
            }, None

        except requests.exceptions.Timeout:

            last_error = (
                f"请求超时：超过 {REQUEST_TIMEOUT} 秒"
            )

            print(last_error)

        except requests.exceptions.ConnectionError as e:

            last_error = f"Ollama连接失败：{str(e)}"

            print(last_error)

        except Exception as e:

            last_error = (
                f"{type(e).__name__}: {str(e)}"
            )

            print(last_error)

        if attempt < MAX_RETRIES:
            time.sleep(5)

    return None, last_error


# ============================================================
# 4. 读取已有成功记录
# ============================================================

def load_success_ids():

    ids = set()

    if not EXISTING_FILE.exists():
        return ids

    with open(
        EXISTING_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row.get("extraction_status") == "success":
                ids.add(row.get("job_id", ""))

    return ids


# ============================================================
# 5. 保存重试成功结果
# ============================================================

def save_success(original_row, result):

    analysis = result["analysis"]
    metadata = result["metadata"]

    output_row = dict(original_row)

    output_row.update({

        "model": MODEL,

        "skills_json": json.dumps(
            analysis["skills"],
            ensure_ascii=False
        ),

        "education_extracted": analysis["education"],

        "experience_extracted": analysis["experience"],

        "certificates_json": json.dumps(
            analysis["certificates"],
            ensure_ascii=False
        ),

        "responsibilities_summary": (
            analysis["responsibilities_summary"]
        ),

        "main_technical_directions_json": json.dumps(
            analysis["main_technical_directions"],
            ensure_ascii=False
        ),

        "extraction_status": "success",

        "extracted_at": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "prompt_eval_count": metadata["prompt_eval_count"],

        "eval_count": metadata["eval_count"],

        "total_duration_ns": metadata["total_duration"],

        "retry_prompt_version": "prompt_v2"
    })

    file_exists = RETRY_OUTPUT.exists()

    with open(
        RETRY_OUTPUT,
        "a",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(output_row.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(output_row)


# ============================================================
# 6. 保存详细错误
# ============================================================

def save_error(job_id, job_title, error_message):

    file_exists = RETRY_ERROR.exists()

    with open(
        RETRY_ERROR,
        "a",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "job_id",
                "job_title",
                "error_message",
                "failed_at"
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({

            "job_id": job_id,

            "job_title": job_title,

            "error_message": error_message,

            "failed_at": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        })


# ============================================================
# 7. 主程序
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for file_path in [INPUT_FILE, ERROR_FILE]:

        if not file_path.exists():
            print("找不到文件：", file_path)
            return

    # 读取原始JD
    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        jobs = list(csv.DictReader(f))

    # 读取原始失败记录
    with open(
        ERROR_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        failed_jobs = list(csv.DictReader(f))

    # 建立原始JD索引
    job_index = {
        row["job_id"]: row
        for row in jobs
    }

    # 跳过原来已经成功的记录
    success_ids = load_success_ids()

    # 跳过已经在重试文件中成功的记录
    if RETRY_OUTPUT.exists():

        with open(
            RETRY_OUTPUT,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            for row in csv.DictReader(f):

                if row.get("extraction_status") == "success":
                    success_ids.add(row.get("job_id", ""))

    targets = []

    for item in failed_jobs:

        job_id = item["job_id"]

        if job_id in success_ids:
            continue

        if job_id in job_index:
            targets.append(job_index[job_id])

    print("=" * 60)
    print("Qwen失败记录重试程序")
    print("模型：", MODEL)
    print("原始失败记录：", len(failed_jobs))
    print("本次待重试：", len(targets))
    print("=" * 60)

    success_count = 0
    failed_count = 0

    for index, job in enumerate(targets, start=1):

        job_id = job["job_id"]
        job_title = job["job_title"]
        jd_text = str(job.get("jd_text", "")).strip()

        print()
        print(f"[{index}/{len(targets)}] {job_id}")
        print("岗位：", job_title)
        print("正文长度：", len(jd_text))

        if not jd_text:

            save_error(
                job_id,
                job_title,
                "原始JD正文为空"
            )

            failed_count += 1
            continue

        result, error = call_ollama(
            job_title,
            jd_text
        )

        if result is not None:

            save_success(job, result)

            success_count += 1

            print(
                "重试成功，技能数量：",
                len(result["analysis"]["skills"])
            )

        else:

            save_error(
                job_id,
                job_title,
                error
            )

            failed_count += 1

            print("最终失败：", error)

        print(
            f"本次重试成功：{success_count}，"
            f"失败：{failed_count}"
        )

    print()
    print("=" * 60)
    print("重试完成")
    print("成功：", success_count)
    print("失败：", failed_count)
    print("成功文件：", RETRY_OUTPUT)
    print("详细错误：", RETRY_ERROR)
    print("=" * 60)


if __name__ == "__main__":
    main()
