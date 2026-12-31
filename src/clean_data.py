
import pandas as pd
import re
import hashlib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

INPUT_FILE = DATA_DIR / "jd_raw.csv"
OUTPUT_FILE = DATA_DIR / "jd_clean.csv"


# 1. 文本清洗
def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # 删除HTML标签
    text = re.sub(r"<[^>]+>", " ", text)

    # 删除邮箱
    text = re.sub(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "[邮箱已脱敏]",
        text
    )

    # 删除电话号码
    text = re.sub(
        r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)",
        "[电话已脱敏]",
        text
    )

    # 统一换行符
    text = text.replace("\r", "\n")

    # 删除多余空格
    text = re.sub(r"[ \t]+", " ", text)

    # 删除连续空行
    text = re.sub(r"\n{2,}", "\n", text)

    return text.strip()


# 2. 统一岗位类别
def normalize_category(value):

    if pd.isna(value):
        return "其他"

    value = str(value).strip()

    mapping = {
        "网络安全工程师": "网络安全",
        "安全运维工程师": "安全运维",
        "安全运营工程师": "SOC安全运营",
        "SOC分析师": "SOC安全运营",
        "安全分析师": "SOC安全运营",
        "渗透测试工程师": "渗透测试",
        "Web安全工程师": "渗透测试",
        "云安全工程师": "云安全"
    }

    return mapping.get(value, value)


# 3. 文本指纹，用于重复数据识别
def make_hash(text):

    normalized = re.sub(
        r"\s+",
        "",
        str(text).lower()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def main():

    if not INPUT_FILE.exists():
        print("找不到原始数据文件：", INPUT_FILE)
        return

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )

    original_count = len(df)

    print("原始数据量：", original_count)

    # 检查必要字段
    required_columns = [
        "job_id",
        "job_title",
        "category",
        "jd_text",
        "source"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"缺少必要字段：{col}")

    # 清洗文本
    text_columns = [
        "job_title",
        "responsibilities",
        "requirements",
        "jd_text"
    ]

    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)

    # 统一类别
    df["category"] = df["category"].apply(
        normalize_category
    )

    # 删除岗位名称或招聘正文为空的数据
    df = df[
        (df["job_title"] != "") &
        (df["jd_text"] != "")
    ].copy()

    # 删除明显无效的短文本
    df = df[df["jd_text"].str.len() >= 30].copy()

    # 生成文本指纹
    df["_hash"] = df["jd_text"].apply(make_hash)

    # 删除完全重复的招聘正文
    df = df.drop_duplicates(
        subset=["_hash"],
        keep="first"
    )

    # 删除内部辅助字段
    df = df.drop(columns=["_hash"])

    # 公司名称脱敏
    # 不需要公司信息时，也可以直接删除该字段
    if "company" in df.columns:
        df["company"] = [
            f"COMPANY_{i:03d}"
            for i in range(1, len(df) + 1)
        ]

    # 输出清洗结果
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n清洗完成！")
    print("原始数据：", original_count)
    print("清洗后数据：", len(df))
    print("删除数量：", original_count - len(df))
    print("输出文件：", OUTPUT_FILE)


if __name__ == "__main__":
    main()
