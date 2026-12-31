
import csv
import json
import time
import requests

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. 基础配置
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "dataset" / "jd_clean.csv"
OUTPUT_DIR = PROJECT_DIR / "results"

OUTPUT_FILE = OUTPUT_DIR / "jd_skill_extraction.csv"
ERROR_FILE = OUTPUT_DIR / "extraction_errors.csv"
PROGRESS_FILE = OUTPUT_DIR / "extraction_progress.jsonl"

MODEL = "qwen3:4b"
API_URL = "http://localhost:11434/api/generate"

MAX_RETRIES = 3
REQUEST_TIMEOUT = 240


# ============================================================
# 2. 技能提取提示词
# ============================================================

def build_prompt(job_title, jd_text):

    prompt = f"""
你是一名网络安全招聘数据分析研究员。

请阅读下面的招聘岗位信息，提取招聘要求中明确出现的专业技能。

岗位名称：
{job_title}

招聘信息：
{jd_text}

请遵守以下规则：

1. 只能提取招聘文本明确提及的技能，不得自行推测。
2. 每项技能尽量使用简洁、统一、可统计的名称。
3. 不要把整句话直接作为技能名称。
4. 保留原文中的具体技术、工具、协议、平台、标准和专业能力。
5. 对于"网络安全基础知识"这类较宽泛的要求，可以保留，但不要擅自拆成原文没有提到的具体技术。
6. 同一技能重复出现时只保留一次。
7. evidence必须是招聘文本中支持该技能的原文片段。
8. requirement_level只能填写：
   - 硬性要求
   - 优先要求
   - 未明确
9. 如果原文明确写有"必须、要求、熟练掌握、具备"等，通常归为硬性要求。
10. 如果原文写有"优先、加分项、优先考虑"等，归为优先要求。
11. 无法判断时填写未明确。
12. 不要把学历、工作年限等信息当作专业技能。

技能类别只能从以下范围选择：
- 网络基础与协议
- 操作系统与脚本
- 编程与开发
- 安全标准与合规
- 安全工具与平台
- 漏洞与渗透测试
- 安全运营与防护
- 云与容器安全
- 数据库与数据安全
- 通用安全能力
- 其他

请严格输出JSON，不要输出Markdown代码块或额外解释。

JSON结构如下：

{{
  "skills": [
    {{
      "name": "技能标准名称",
      "category": "技能类别",
      "requirement_level": "硬性要求",
      "evidence": "招聘原文证据"
    }}
  ],
  "education": "学历要求，没有则为空字符串",
  "experience": "工作经验要求，没有则为空字符串",
  "certificates": [
    "证书名称"
  ],
  "responsibilities_summary": "岗位职责概述",
  "main_technical_directions": [
    "主要技术方向"
  ]
}}
"""
    return prompt


# ============================================================
# 3. 调用 Ollama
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
            "num_predict": 900
        }
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = requests.post(
                API_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code != 200:
                print(
                    f"HTTP错误，第{attempt}次尝试："
                    f"{response.status_code} {response.text[:500]}"
                )

                if attempt < MAX_RETRIES:
                    time.sleep(3 * attempt)
                    continue

                return None, "Ollama HTTP请求失败"

            result = response.json()

            model_text = result.get("response", "").strip()

            if not model_text:
                raise ValueError("模型返回内容为空")

            # 解析模型输出的JSON
            analysis = json.loads(model_text)

            if not isinstance(analysis, dict):
                raise ValueError("模型输出不是JSON对象")

            if not isinstance(analysis.get("skills", []), list):
                raise ValueError("skills字段不是列表")

            # 补齐可能缺失的字段
            analysis.setdefault("skills", [])
            analysis.setdefault("education", "")
            analysis.setdefault("experience", "")
            analysis.setdefault("certificates", [])
            analysis.setdefault("responsibilities_summary", "")
            analysis.setdefault("main_technical_directions", [])

            # 校验技能对象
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

            metadata = {
                "done_reason": result.get("done_reason", ""),
                "prompt_eval_count": result.get("prompt_eval_count", 0),
                "eval_count": result.get("eval_count", 0),
                "total_duration": result.get("total_duration", 0)
            }

            return {
                "analysis": analysis,
                "metadata": metadata
            }, None

        except Exception as e:

            print(f"第{attempt}次调用失败：{e}")

            if attempt < MAX_RETRIES:
                time.sleep(3 * attempt)

    return None, "连续重试后仍然失败"


# ============================================================
# 4. 读取已经处理成功的记录
# ============================================================

def load_processed_ids():

    processed_ids = set()

    if not OUTPUT_FILE.exists():
        return processed_ids

    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row.get("extraction_status") == "success":
                processed_ids.add(row.get("job_id", ""))

    return processed_ids


# ============================================================
# 5. 保存单条成功结果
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

        "total_duration_ns": metadata["total_duration"]

    })

    file_exists = OUTPUT_FILE.exists()

    with open(
        OUTPUT_FILE,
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
# 6. 保存失败记录
# ============================================================

def save_error(job_id, job_title, error_message):

    file_exists = ERROR_FILE.exists()

    with open(
        ERROR_FILE,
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
# 7. 保存推理过程信息
# ============================================================

def save_progress(job_id, result):

    record = {
        "job_id": job_id,
        "model": MODEL,
        "extracted_at": datetime.now().isoformat(),
        "result": result
    }

    with open(
        PROGRESS_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# ============================================================
# 8. 主程序
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not INPUT_FILE.exists():

        print("找不到输入文件：")
        print(INPUT_FILE)
        return

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            print("CSV文件没有表头。")
            return

        required_fields = [
            "job_id",
            "job_title",
            "jd_text"
        ]

        missing_fields = [
            field for field in required_fields
            if field not in reader.fieldnames
        ]

        if missing_fields:

            print("CSV缺少必要字段：", missing_fields)
            print("当前字段：", reader.fieldnames)
            return

        jobs = list(reader)

    processed_ids = load_processed_ids()

    total = len(jobs)

    print("=" * 60)
    print("Qwen招聘JD批量技能提取")
    print("模型：", MODEL)
    print("总记录数：", total)
    print("已经成功处理：", len(processed_ids))
    print("待处理：", total - len(processed_ids))
    print("=" * 60)

    success_count = 0
    failed_count = 0

    for index, job in enumerate(jobs, start=1):

        job_id = str(job.get("job_id", "")).strip()
        job_title = str(job.get("job_title", "")).strip()
        jd_text = str(job.get("jd_text", "")).strip()

        if not job_id:
            print(f"第{index}条记录缺少job_id，跳过。")
            continue

        if job_id in processed_ids:
            continue

        if not jd_text:
            save_error(
                job_id,
                job_title,
                "JD正文为空"
            )
            failed_count += 1
            continue

        print()
        print(f"[{index}/{total}] 正在处理：{job_id}")
        print("岗位名称：", job_title)
        print("JD长度：", len(jd_text))

        result, error = call_ollama(
            job_title,
            jd_text
        )

        if result is not None:

            save_success(job, result)
            save_progress(job_id, result)

            success_count += 1

            skill_count = len(
                result["analysis"]["skills"]
            )

            print(
                f"成功！提取到 {skill_count} 项技能。"
            )

        else:

            save_error(
                job_id,
                job_title,
                error
            )

            failed_count += 1

            print("处理失败：", error)

        print(
            f"本次运行成功：{success_count}，"
            f"失败：{failed_count}"
        )

    print()
    print("=" * 60)
    print("批量提取任务结束")
    print("本次成功：", success_count)
    print("本次失败：", failed_count)
    print("结果文件：", OUTPUT_FILE)
    print("错误文件：", ERROR_FILE)
    print("=" * 60)


if __name__ == "__main__":
    main()
