"""
技能本体（canonical taxonomy）与归一化映射。

目的：
- 人工标注使用"短标签"（如"应急响应与事件处置"、"安全认证资质"），
  本地大模型输出偏"长描述"（如"信息安全风险评估与整改"、"防火墙配置与管理"）。
- 若直接做字符串精确匹配，会因表述差异严重低估模型效果。
- 本模块把三方（人工标注 / 模型输出 / 正则 baseline）统一映射到同一批
  规范技能节点，再在节点集合上计算精确率、召回率与 F1，评估过程可复现、可解释。

映射规则：
- 输入文本先归一化（转小写、压缩空白），模式内部允许任意空白（如 "Burp Suite" 可匹配 "BurpSuite"）。
- 每个规范技能节点配置若干关键词模式，命中即归入该节点。
- 英文/数字模式按词边界匹配：模式首/尾若为 ASCII 字母或数字，则要求前后不是 ASCII 字母或数字，
  避免 "ai" 命中 "Airflow"、"sql" 命中 "MySQL"、"ids" 命中 "HIDS" 这类子串误判。
- 少数过宽的模式配置排除短语（PATTERN_EXCLUSIONS），命中落在排除短语内时不计，
  例如 "认证" 出现在 "身份认证 / 认证授权" 中时不归入"安全认证与资质"。
- 一个标签可同时映射到多个节点（如"漏洞管理与漏洞扫描"），保持原意。
- 无法命中任何节点的标签记为"其他"，不参与指标计算，单独统计覆盖率。
- canonical_skill() 为统计口径提供唯一规范技能名（取命中最长模式的节点，长度相同按本体顺序）。
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

# 规范技能节点：(节点名, 技能大类, 关键词模式列表)
# 顺序不影响结果，映射按"全部命中"计算；但模式需避免过宽的泛词。
SKILL_NODES: List[Tuple[str, str, List[str]]] = [
    # ---------------- 网络基础与协议 ----------------
    ("网络基础与协议", "网络基础与协议", [
        "tcp/ip", "tcp", "ip协议", "网络协议", "http", "dns", "dhcp", "https",
        "网络架构", "路由交换", "路由", "交换机", "vlan", "sdn", "nfv", "sd-wan", "sdwan",
        "网络技术", "网络基础", "计算机网络", "网络原理", "网络规划", "网络部署",
        "网络故障", "网络运维", "网络监控", "无线网络", "广域网", "局域网",
        "vpn", "端口聚合", "网络体系结构", "网络结构", "网络协议栈", "osi", "网络设备", "网络配置",
    ]),
    ("抓包与流量分析", "网络基础与协议", [
        "抓包", "wireshark", "流量分析", "流量检测", "旁路", "全流量",
    ]),
    # ---------------- 操作系统与脚本 ----------------
    ("Linux", "操作系统与脚本", ["linux", "unix", "centos", "ubuntu", "redhat", "kylin", "麒麟", "统信"]),
    ("Windows与域环境", "操作系统与脚本", ["windows", "ad域", "域控", "域环境", "active directory", "ad域控"]),
    ("操作系统安全加固", "操作系统与脚本", [
        "操作系统", "系统安全", "系统加固", "主机安全", "主机加固", "系统漏洞",
        "基线加固", "安全基线", "基线检查", "安全加固", "基线配置", "加固", "信息系统", "命令执行",
    ]),
    ("脚本与运维自动化", "操作系统与脚本", [
        "shell", "bash", "powershell", "脚本", "自动化运维", "运维自动化",
        "ansible", "jenkins", "puppet", "saltstack", "salt stack", "zabbix", "prometheus", "nagios", "prtg",
        "调度系统", "airflow", "ci/cd", "cicd", "运维工具",
    ]),
    # ---------------- 编程与开发 ----------------
    ("编程语言", "编程与开发", [
        "编程", "python", "java", "golang", "go语言", "c++", "c/c++", "c语言", "php", "nodejs",
        "springboot", "springmvc", "开发能力", "开发经验", "代码能力", "语言（至少一门）",
        "至少一门", "主流语言", "开发框架", "spring", "go开发", "多语言",
    ]),
    ("安全开发与DevSecOps", "编程与开发", [
        "devsecops", "devops", "sdl", "sdlc", "安全开发", "代码安全", "代码评审",
        "sast", "dast", "安全左移", "安全需求",
    ]),
    ("AI与大模型安全", "编程与开发", [
        "ai", "人工智能", "大模型", "llm", "机器学习", "深度学习", "模型安全", "提示注入",
        "prompt", "智能体", "agent", "rag", "算法", "aigc", "genai",
    ]),
    ("数据清洗与分析", "编程与开发", ["数据清洗", "数据分析", "大规模数据", "数据统计", "数据挖掘"]),
    # ---------------- 数据库与数据安全 ----------------
    ("数据库安全", "数据库与数据安全", [
        "数据库", "mysql", "oracle", "sqlserver", "sql server", "redis", "mongodb",
        "es数据库", "elasticsearch", "数据库审计", "数据库安全加固",
        "sql语言", "sql数据库", "sql",
    ]),
    ("数据安全与防护", "数据库与数据安全", [
        "数据安全", "分类分级", "脱敏", "数据防泄漏", "dlp", "数据完整性", "隐私", "个人信息",
        "数据加密", "数据资产",
    ]),
    ("密码学与国密", "数据库与数据安全", ["国密", "加密算法", "密钥管理", "密码学", "sm2", "sm3", "sm4", "加密技术"]),
    # ---------------- 云与容器安全 ----------------
    ("云平台安全", "云与容器安全", [
        "阿里云", "腾讯云", "aws", "华为云", "azure", "gcp", "云平台", "云安全", "云上",
        "公有云", "私有云", "混合云", "cspm", "云资源池", "云审计", "云原生安全",
        "安全组", "对象存储", "政务云", "云存储",
    ]),
    ("云原生与容器安全", "云与容器安全", [
        "docker", "kubernetes", "k8s", "容器", "云原生", "service mesh", "servicemesh", "istio", "微服务",
    ]),
    ("安全架构与解决方案", "云与容器安全", [
        "安全架构", "架构设计", "解决方案", "体系规划", "策略规划", "安全规划", "架构评估",
        "openstack", "vmware", "虚拟化", "体系结构", "建设运营",
    ]),
    # ---------------- 漏洞与渗透测试 ----------------
    ("渗透测试", "漏洞与渗透测试", [
        "渗透测试", "渗透", "pentest", "ptes", "安全测试", "黑盒测试", "白盒测试", "攻击测试",
    ]),
    ("内网渗透", "漏洞与渗透测试", ["内网渗透", "内网漫游", "横向移动", "域渗透", "权限维持", "后渗透"]),
    ("Web安全", "漏洞与渗透测试", [
        "web漏洞", "web安全", "web应用安全", "owasp", "sql注入", "xss", "csrf", "ssrf",
        "文件上传", "反序列化", "逻辑漏洞", "越权", "web攻击", "应用安全", "webshell",
    ]),
    ("漏洞挖掘", "漏洞与渗透测试", [
        "漏洞挖掘", "漏洞发现", "挖洞", "0day", "cve", "src", "漏洞研究", "漏洞复现", "漏洞验证", "漏洞分析",
    ]),
    ("漏洞扫描", "漏洞与渗透测试", [
        "漏洞扫描", "漏扫", "扫描器", "nessus", "awvs", "appscan", "xray", "openvas", "批量验证",
    ]),
    ("漏洞管理与修复", "漏洞与渗透测试", [
        "漏洞管理", "漏洞修复", "漏洞闭环", "补丁管理", "漏洞跟踪", "漏洞处置", "漏洞优先级",
        "漏洞生命周期", "漏洞运营",
    ]),
    ("代码审计", "漏洞与渗透测试", [
        "代码审计", "源码审计", "源代码审计", "代码安全审计", "checkmarx", "fortify", "rips",
        "代码逻辑分析", "代码逻辑",
    ]),
    ("红蓝对抗与攻防", "漏洞与渗透测试", [
        "红蓝", "攻防演练", "红队", "蓝队", "攻防对抗", "攻击队", "网络攻防", "攻防技术", "对抗演练",
    ]),
    ("逆向与二进制安全", "漏洞与渗透测试", [
        "逆向", "反编译", "二进制", "ida", "ghidra", "病毒样本", "样本分析", "rootkit",
        "恶意代码", "查杀", "恶意样本",
    ]),
    ("Fuzzing与漏洞研究", "漏洞与渗透测试", ["fuzzing", "fuzz", "模糊测试"]),
    # ---------------- 安全工具与平台 ----------------
    ("渗透与安全测试工具", "安全工具与平台", [
        "burp", "nmap", "sqlmap", "metasploit", "msf", "poc", "exp", "安全工具", "工具开发",
        "渗透工具", "测试工具", "自研工具", "工具使用", "mimikatz", "cobalt strike", "cs工具",
    ]),
    ("安全设备与产品运维", "安全工具与平台", [
        "安全设备", "防火墙", "waf", "ips", "ids", "堡垒机", "hids", "ndr",
        "安全产品", "设备运维", "设备巡检", "设备配置", "策略调优", "策略优化", "入侵检测", "入侵防御",
        "负载均衡", "安全网关", "安全设备开发", "邮件网关", "防护产品", "安全组件",
    ]),
    ("终端安全", "安全工具与平台", ["终端安全", "edr", "mdm", "mam", "终端"]),
    ("蜜罐与诱捕", "安全工具与平台", ["蜜罐", "诱捕", "欺骗防御"]),
    ("安全自动化与SOAR", "安全工具与平台", [
        "soar", "安全编排", "编排响应", "playbook", "自动化响应", "自动化处置", "安全自动化",
    ]),
    ("身份与权限治理", "安全工具与平台", [
        "iam", "权限治理", "认证授权", "认证鉴权", "零信任", "zerotrust", "身份", "权限管控",
    ]),
    # ---------------- 安全运营与防护 ----------------
    ("安全运营", "安全运营与防护", ["安全运营", "soc运营", "运营中心", "安全值守", "值守", "7x24", "7×24", "7*24"]),
    ("安全监控与告警", "安全运营与防护", [
        "安全监控", "监控", "告警", "态势感知", "日志分析", "日志审计", "siem", "日志",
        "流量监控", "监测", "威胁监测", "安全监测", "监控工具", "告警规则", "安全审计",
    ]),
    ("应急响应", "安全运营与防护", [
        "应急响应", "事件处置", "事件响应", "应急", "事件分析", "事件处理", "应急预案", "应急演练",
        "事件排查", "响应处理", "工单", "入侵事件", "事件调查", "事件研判", "告警处置",
    ]),
    ("攻击溯源与取证", "安全运营与防护", ["溯源", "取证", "电子数据", "反制", "入侵追踪"]),
    ("DDoS攻击防护", "安全运营与防护", ["ddos", "拒绝服务", "抗d", "antiddos"]),
    ("社工与钓鱼勒索防护", "安全运营与防护", ["社工", "社会工程", "钓鱼", "勒索"]),
    ("威胁情报", "安全运营与防护", [
        "威胁情报", "mitre", "att&ck", "osint", "暗网", "黑灰产", "情报平台", "情报",
        "maltego", "theharvester", "tor", "开源情报",
    ]),
    ("安全巡检与运维", "安全运营与防护", [
        "安全运维", "巡检", "日常运维", "系统运维", "信息系统运维", "故障处理", "故障排查", "运维服务",
        "组件运维", "运维能力", "运维经验",
    ]),
    ("安全风险评估", "安全运营与防护", [
        "风险评估", "风险识别", "风险分析", "风险管理", "安全评估", "风险研判", "漏洞评估",
    ]),
    ("安全测试与测评", "安全运营与防护", ["测评", "等保测评", "国密测评", "安全检测", "安全测试能力"]),
    ("灾备与业务连续性", "安全运营与防护", ["灾备", "备份", "业务连续性", "容灾", "恢复"]),
    ("反欺诈与风控", "安全运营与防护", ["反欺诈", "风控", "反作弊"]),
    # ---------------- 安全标准与合规 ----------------
    ("等级保护", "安全标准与合规", ["等保", "等级保护", "分级保护"]),
    ("ISO27001与信息安全管理体系", "安全标准与合规", ["iso27001", "iso 27001", "信息安全管理体系", "isms", "iso27000"]),
    ("安全合规与法律法规", "安全标准与合规", [
        "合规", "法律法规", "网络安全法", "数据安全法", "个人信息保护法", "gdpr", "监管",
        "稽核", "内审", "外审", "soc2", "soc 2", "iso 21434", "iso21434", "csv验证",
    ]),
    ("安全管理制度与流程", "安全标准与合规", [
        "安全管理制度", "管理制度", "制度", "流程", "安全策略", "安全治理", "治理", "体系建立",
    ]),
    ("安全认证与资质", "安全标准与合规", [
        "cissp", "cisa", "cisp", "cism", "nisp", "pmp", "itil", "ccie", "hcie", "认证",
        "证书", "持证", "资质",
    ]),
    ("供应链安全", "安全标准与合规", ["供应链", "第三方", "供应商", "外包"]),
    # ---------------- 通用安全能力 ----------------
    ("安全基础与意识", "通用安全能力", [
        "网络安全基础", "信息安全基础", "安全基础", "安全知识", "安全意识", "安全培训", "培训",
        "宣贯", "安全理论", "安全原理", "技术基础", "网络安全技术",
    ]),
    ("文档与报告能力", "通用安全能力", [
        "文档", "报告", "方案编写", "编写", "撰写", "写作", "总结", "材料", "ppt",
    ]),
    ("沟通与团队协作", "通用安全能力", ["沟通", "协作", "团队", "协调", "表达能力"]),
    ("项目管理", "通用安全能力", ["项目管理", "项目推进", "项目经验", "项目交付", "统筹"]),
    ("安全课题研究", "通用安全能力", ["研究", "课题", "论文", "专利", "博客", "开源", "技术分享"]),
    ("竞赛与CTF", "通用安全能力", ["ctf", "竞赛", "比赛", "攻防赛", "众测", "src"]),
    ("英语能力", "通用安全能力", ["英语", "英文"]),
    ("保密与合规意识", "通用安全能力", ["保密", "涉密", "职业道德"]),
    # ---------------- 专项技术（较少见但需要区分） ----------------
    ("硬件与物联网安全", "专项技术", [
        "硬件", "固件", "物联网", "iot", "车联网", "汽车网络", "智能硬件", "无线通讯", "ble", "nfc",
        "zigbee", "工控", "ot安全", "嵌入式",
    ]),
    ("移动端安全", "专项技术", ["移动端", "android", "ios", "app安全", "小程序", "移动应用"]),
]

_NODE_NAMES = [n[0] for n in SKILL_NODES]
_NODE_CATEGORY = {n[0]: n[1] for n in SKILL_NODES}

_OTHER = "其他"

# 关键词排除短语：(节点名, 关键词) -> 排除短语列表。
# 命中落在排除短语内部时不计入该节点，用于修正过宽关键词的语义歧义。
PATTERN_EXCLUSIONS: Dict[Tuple[str, str], List[str]] = {
    # "SQL注入"属于 Web 安全，不应同时归入"数据库安全"
    ("数据库安全", "sql"): ["sql注入"],
    # "身份认证 / 认证授权"属于身份与权限治理，不是"安全认证与资质"（证书类）
    ("安全认证与资质", "认证"): [
        "认证授权", "认证鉴权", "身份认证", "统一认证", "认证系统", "认证中心",
        "认证服务", "认证机制", "认证协议", "登录认证", "双因素认证", "多因素认证",
    ],
}


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def _compile_term(term: str, boundary: bool = True) -> re.Pattern:
    """把关键词编译为空白宽松的正则；英文/数字首尾加词边界。"""
    t = re.sub(r"\s+", "", str(term).lower())
    body = r"\s*".join(re.escape(ch) for ch in t)
    if boundary and t[0].isascii() and t[0].isalnum():
        body = r"(?<![a-z0-9])" + body
    if boundary and t[-1].isascii() and t[-1].isalnum():
        body = body + r"(?![a-z0-9])"
    return re.compile(body)


def _normalize(text: str) -> str:
    return _collapse_ws(text)


def _build_compiled():
    compiled = []
    for node, category, patterns in SKILL_NODES:
        entries = []
        for p in patterns:
            exclusions = PATTERN_EXCLUSIONS.get((node, p), [])
            entries.append((
                p,
                _compile_term(p),
                [_compile_term(ex, boundary=False) for ex in exclusions],
            ))
        compiled.append((node, category, entries))
    return compiled


_COMPILED = _build_compiled()


def _pattern_hit(text: str, regex: re.Pattern, ex_regexes: List[re.Pattern]) -> bool:
    if not ex_regexes:
        return regex.search(text) is not None
    excluded_spans = []
    for ex_re in ex_regexes:
        for m in ex_re.finditer(text):
            excluded_spans.append((m.start(), m.end()))
    for m in regex.finditer(text):
        s, e = m.start(), m.end()
        if not any(a <= s and e <= b for a, b in excluded_spans):
            return True
    return False


def _node_match_lengths(text: str) -> Dict[str, int]:
    """返回 {节点名: 命中模式的最大长度}。"""
    lengths: Dict[str, int] = {}
    if not text:
        return lengths
    for node, _category, entries in _COMPILED:
        best = 0
        for p, regex, ex_regexes in entries:
            if _pattern_hit(text, regex, ex_regexes) and len(p) > best:
                best = len(p)
        if best:
            lengths[node] = best
    return lengths


def map_to_nodes(name: str) -> Set[str]:
    """把一个技能标签映射到规范技能节点集合。"""
    text = _normalize(name)
    if not text:
        return set()
    hits: Set[str] = set(_node_match_lengths(text))
    if not hits:
        hits.add(_OTHER)
    return hits


def canonical_skill(name: str) -> Tuple[str, str, bool]:
    """把技能标签归一为唯一的规范技能名与大类。

    返回 (规范技能名, 规范技能大类, 是否映射成功)。
    多个节点命中时取命中模式最长的节点（长度相同按本体定义顺序）；
    无法命中任何节点时保留清洗后的原标签，大类记为"其他"。
    """
    raw = re.sub(r"\s+", " ", str(name or "")).strip()
    lengths = _node_match_lengths(_normalize(raw))
    if not lengths:
        return raw, _OTHER, False
    best_node, best_len = None, -1
    for node, _category, _entries in _COMPILED:
        if node in lengths and lengths[node] > best_len:
            best_node, best_len = node, lengths[node]
    return best_node, _NODE_CATEGORY[best_node], True


def node_category(node: str) -> str:
    return _NODE_CATEGORY.get(node, "其他")


def is_other(node: str) -> bool:
    return node == _OTHER


def coverage_ratio(names: List[str]) -> float:
    """可映射到明确技能节点的标签占比（用于数据质量说明）。"""
    total = 0
    mapped = 0
    for n in names:
        total += 1
        nodes = map_to_nodes(n)
        if not (len(nodes) == 1 and _OTHER in nodes):
            mapped += 1
    return mapped / total if total else 0.0
