"""
正则基线技能抽取器。

用途：
1. 作为 Qwen/本地大模型抽取结果的对照 baseline；
2. 在人工标注集上计算精确率、召回率、F1；
3. 输出正则误检/漏检明细，便于和模型误差一起分析。

说明：
- 技能词典来自现有 JD 统计结果与公开常见网工/网安技能；
- 匹配优先使用长短语，避免短词把长词拆开；
- 英文/数字词条按词边界匹配，避免 "Go" 命中 "Django/Google"、"Shell" 命中 "webshell" 等子串误检；
- 同一文本中让位于更长的词典匹配（如 "Burp Suite" 命中后不再单独计 "Burp"）；
- 抽取口径是“JD 原文明确出现该技能短语”，不做语义推断。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

SKILL_LEXICON: Dict[str, Tuple[str, str]] = {
    # 网络基础与协议
    "TCP/IP": ("网络基础与协议", "硬性要求"),
    "TCP/IP协议": ("网络基础与协议", "硬性要求"),
    "OSI": ("网络基础与协议", "未明确"),
    "HTTP": ("网络基础与协议", "硬性要求"),
    "HTTPS": ("网络基础与协议", "硬性要求"),
    "DNS": ("网络基础与协议", "硬性要求"),
    "DHCP": ("网络基础与协议", "硬性要求"),
    "VPN": ("网络基础与协议", "硬性要求"),
    "VLAN": ("网络基础与协议", "硬性要求"),
    "路由交换": ("网络基础与协议", "硬性要求"),
    "路由器": ("网络基础与协议", "未明确"),
    "交换机": ("网络基础与协议", "未明确"),
    "Wireshark": ("网络基础与协议", "硬性要求"),
    "抓包分析": ("网络基础与协议", "硬性要求"),
    "网络拓扑": ("网络基础与协议", "未明确"),

    # 操作系统与脚本
    "Linux": ("操作系统与脚本", "硬性要求"),
    "Windows": ("操作系统与脚本", "硬性要求"),
    "Shell": ("操作系统与脚本", "硬性要求"),
    "Python": ("编程与开发", "硬性要求"),
    "Bash": ("操作系统与脚本", "未明确"),
    "PowerShell": ("操作系统与脚本", "未明确"),

    # 编程与开发
    "Java": ("编程与开发", "硬性要求"),
    "C/C++": ("编程与开发", "硬性要求"),
    "C++": ("编程与开发", "硬性要求"),
    "Go": ("编程与开发", "未明确"),
    "Golang": ("编程与开发", "未明确"),
    "Go语言": ("编程与开发", "未明确"),
    "SQL": ("数据库与数据安全", "硬性要求"),
    "MySQL": ("数据库与数据安全", "硬性要求"),
    "Redis": ("数据库与数据安全", "未明确"),
    "Docker": ("云与容器安全", "硬性要求"),
    "K8S": ("云与容器安全", "硬性要求"),
    "Kubernetes": ("云与容器安全", "硬性要求"),
    "阿里云": ("云与容器安全", "未明确"),
    "AWS": ("云与容器安全", "未明确"),
    "云原生": ("云与容器安全", "未明确"),

    # 漏洞与渗透测试
    "渗透测试": ("漏洞与渗透测试", "硬性要求"),
    "漏洞挖掘": ("漏洞与渗透测试", "硬性要求"),
    "漏洞扫描": ("漏洞与渗透测试", "硬性要求"),
    "Web漏洞": ("漏洞与渗透测试", "硬性要求"),
    "SQL注入": ("漏洞与渗透测试", "硬性要求"),
    "XSS": ("漏洞与渗透测试", "硬性要求"),
    "CSRF": ("漏洞与渗透测试", "硬性要求"),
    "Fuzzing": ("漏洞与渗透测试", "优先要求"),
    "代码审计": ("漏洞与渗透测试", "硬性要求"),
    "二进制安全": ("漏洞与渗透测试", "优先要求"),
    "红队": ("漏洞与渗透测试", "优先要求"),
    "蓝队": ("漏洞与渗透测试", "未明确"),
    "红蓝对抗": ("漏洞与渗透测试", "优先要求"),
    "攻防演练": ("漏洞与渗透测试", "优先要求"),
    "PoC": ("安全工具与平台", "未明确"),

    # 安全工具与平台
    "Nmap": ("安全工具与平台", "硬性要求"),
    "Burp Suite": ("安全工具与平台", "硬性要求"),
    "Burp": ("安全工具与平台", "硬性要求"),
    "Metasploit": ("安全工具与平台", "未明确"),
    "Nessus": ("安全工具与平台", "未明确"),
    "AWVS": ("安全工具与平台", "未明确"),
    "Ansible": ("安全工具与平台", "未明确"),
    "SIEM": ("安全工具与平台", "硬性要求"),
    "SOC": ("安全运营与防护", "硬性要求"),
    "防火墙": ("安全工具与平台", "硬性要求"),
    "WAF": ("安全工具与平台", "硬性要求"),
    "IDS": ("安全工具与平台", "未明确"),
    "IPS": ("安全工具与平台", "未明确"),
    "态势感知": ("安全工具与平台", "未明确"),

    # 安全运营与防护
    "应急响应": ("安全运营与防护", "硬性要求"),
    "事件处置": ("安全运营与防护", "硬性要求"),
    "安全监控": ("安全运营与防护", "硬性要求"),
    "安全巡检": ("安全运营与防护", "未明确"),
    "日志分析": ("安全运营与防护", "硬性要求"),
    "风险评估": ("安全标准与合规", "硬性要求"),
    "等级保护": ("安全标准与合规", "硬性要求"),
    "等保": ("安全标准与合规", "硬性要求"),
    "ISO 27001": ("安全标准与合规", "未明确"),
    "NIST": ("安全标准与合规", "未明确"),
    "OWASP": ("安全标准与合规", "未明确"),
    "合规": ("安全标准与合规", "未明确"),

    # 通用安全能力
    "网络安全基础": ("通用安全能力", "硬性要求"),
    "信息安全基础": ("通用安全能力", "硬性要求"),
    "文档写作": ("通用安全能力", "未明确"),
    "沟通协调": ("通用安全能力", "未明确"),
    "AI/大模型应用": ("编程与开发", "优先要求"),
    "大模型": ("编程与开发", "优先要求"),
    "机器学习": ("编程与开发", "优先要求"),
}

_CATEGORY = {name: meta[0] for name, meta in SKILL_LEXICON.items()}
_LEVEL = {name: meta[1] for name, meta in SKILL_LEXICON.items()}


def _compile_term(term: str) -> re.Pattern:
    """空白宽松匹配；英文/数字首尾要求词边界。"""
    key = re.sub(r"\s+", "", str(term).lower())
    body = r"\s*".join(re.escape(ch) for ch in key)
    if key[0].isascii() and key[0].isalnum():
        body = r"(?<![a-z0-9])" + body
    if key[-1].isascii() and key[-1].isalnum():
        body = body + r"(?![a-z0-9])"
    return re.compile(body)


_LEXICON_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (name, _compile_term(name)) for name in SKILL_LEXICON
]

# 别名归并：同一技能的多种写法只计一次，长词优先保留（如 Burp Suite 优先于 Burp）
_ALIAS_CANONICAL = {
    "Burp": "Burp Suite",
    "TCP/IP协议": "TCP/IP",
    "C++": "C/C++",
    "Golang": "Go",
    "Go语言": "Go",
}

# 匹配后续上下文排除：避免把合规标准 "SOC 2" 误当成安全运营中心 "SOC"
_MATCH_EXCLUSIONS = {
    "SOC": re.compile(r"^\s*2"),
}


def _canonical_key(name: str) -> str:
    return _normalize_name(_ALIAS_CANONICAL.get(name, name))


@dataclass(frozen=True)
class RegexSkill:
    name: str
    category: str
    requirement_level: str
    evidence: str
    source: str = "regex_baseline"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", "", str(name or "")).lower()


def extract_skills_from_text(jd_text: str) -> List[RegexSkill]:
    """从 JD 文本中按词典抽取明确出现的技能。"""
    text = str(jd_text or "")
    normalized = _normalize(text)

    occurrences: List[Tuple[int, int, str]] = []
    for skill, pattern in _LEXICON_PATTERNS:
        exclusion = _MATCH_EXCLUSIONS.get(skill)
        for m in pattern.finditer(normalized):
            if exclusion is not None and exclusion.match(normalized[m.end():]):
                continue
            occurrences.append((m.start(), m.end(), skill))

    # 长词优先接受；与已接受片段重叠的短词让位（Burp Suite / Burp、C/C++ / C++ 等）
    occurrences.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    taken: List[Tuple[int, int]] = []
    seen: Set[str] = set()
    selected: List[Tuple[int, str]] = []
    for start, end, skill in occurrences:
        key = _canonical_key(skill)
        if key in seen:
            continue
        if any(not (end <= a or start >= b) for a, b in taken):
            continue
        seen.add(key)
        taken.append((start, end))
        selected.append((start, skill))

    selected.sort(key=lambda x: x[0])
    found: List[RegexSkill] = []
    for _start, skill in selected:
        evidence_match = re.search(re.escape(skill), text, flags=re.IGNORECASE)
        evidence = evidence_match.group(0) if evidence_match else skill
        found.append(
            RegexSkill(
                name=skill,
                category=_CATEGORY[skill],
                requirement_level=_LEVEL[skill],
                evidence=evidence,
            )
        )
    return found


def normalize_skill_name(name: str) -> str:
    """用于模型/人工/基线三方结果的名称归并。"""
    text = str(name or "").strip()
    lower = text.lower()
    mapping = {
        "python": "Python",
        "java": "Java",
        "c/c++": "C/C++",
        "c++": "C++",
        "shell": "Shell",
        "linux": "Linux",
        "windows": "Windows",
        "k8s": "K8S",
        "kubernetes": "Kubernetes",
        "docker": "Docker",
        "wireshark": "Wireshark",
        "nmap": "Nmap",
        "burp suite": "Burp Suite",
        "burp": "Burp",
        "metasploit": "Metasploit",
        "nessus": "Nessus",
        "siem": "SIEM",
        "soc": "SOC",
        "waf": "WAF",
        "ids": "IDS",
        "ips": "IPS",
        "poc": "PoC",
        "sql注入": "SQL注入",
        "xss": "XSS",
        "csrf": "CSRF",
        "fuzzing": "Fuzzing",
        "owasp": "OWASP",
        "nist": "NIST",
        "tcp/ip协议": "TCP/IP",
        "tcp/ip": "TCP/IP",
    }
    return mapping.get(lower, text)
