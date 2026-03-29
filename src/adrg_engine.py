"""
DRG 分组辅助决策系统 - ADRG 分组规则引擎

实现 ADRG（核心 DRG）分组逻辑。根据主要诊断、手术操作组合，
匹配对应的 ADRG 分组。是 DRG 分组的第二步（在 MDC 分类之后）。
"""

import json
import yaml
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Set
from dataclasses import dataclass, field

from src.models import PatientCase, Diagnosis, Procedure


@dataclass
class ADRGRule:
    """ADRG 分组规则"""
    adrg_code: str                          # ADRG 代码，如 "FJ19"
    adrg_name: str                           # ADRG 名称，如 "消化系统其他手术"
    mdc_code: str                            # 所属 MDC 代码，如 "FJ"
    priority: int = 0                        # 规则优先级，数字越大优先级越高
    is_exclusive: bool = False               # 是否为互斥规则（匹配后排除其他规则）

    # 诊断条件
    diagnosis_codes: List[str] = field(default_factory=list)      # 必须包含的诊断编码列表
    diagnosis_prefixes: List[str] = field(default_factory=list)   # 诊断编码前缀列表（支持模糊匹配）
    diagnosis_exclude: List[str] = field(default_factory=list)    # 排除的诊断编码

    # 手术条件
    procedure_codes: List[str] = field(default_factory=list)     # 必须包含的手术编码列表
    procedure_prefixes: List[str] = field(default_factory=list)  # 手术编码前缀列表
    procedure_exclude: List[str] = field(default_factory=list)   # 排除的手术编码

    # 组合条件
    require_procedure: bool = False          # 是否必须包含手术
    require_diagnosis: bool = True           # 是否必须包含诊断

    # 附加属性条件
    age_min: Optional[int] = None            # 最小年龄
    age_max: Optional[int] = None            # 最大年龄
    gender: Optional[str] = None             # 性别要求

    grouping_basis: str = ""                 # 分组依据说明

    def __repr__(self) -> str:
        return f"ADRGRule({self.adrg_code}, {self.adrg_name}, priority={self.priority})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adrg_code": self.adrg_code,
            "adrg_name": self.adrg_name,
            "mdc_code": self.mdc_code,
            "priority": self.priority,
            "is_exclusive": self.is_exclusive,
            "diagnosis_codes": self.diagnosis_codes,
            "diagnosis_prefixes": self.diagnosis_prefixes,
            "diagnosis_exclude": self.diagnosis_exclude,
            "procedure_codes": self.procedure_codes,
            "procedure_prefixes": self.procedure_prefixes,
            "procedure_exclude": self.procedure_exclude,
            "require_procedure": self.require_procedure,
            "require_diagnosis": self.require_diagnosis,
            "age_min": self.age_min,
            "age_max": self.age_max,
            "gender": self.gender,
            "grouping_basis": self.grouping_basis
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ADRGRule":
        return cls(
            adrg_code=data.get("adrg_code", ""),
            adrg_name=data.get("adrg_name", ""),
            mdc_code=data.get("mdc_code", ""),
            priority=data.get("priority", 0),
            is_exclusive=data.get("is_exclusive", False),
            diagnosis_codes=data.get("diagnosis_codes", []),
            diagnosis_prefixes=data.get("diagnosis_prefixes", []),
            diagnosis_exclude=data.get("diagnosis_exclude", []),
            procedure_codes=data.get("procedure_codes", []),
            procedure_prefixes=data.get("procedure_prefixes", []),
            procedure_exclude=data.get("procedure_exclude", []),
            require_procedure=data.get("require_procedure", False),
            require_diagnosis=data.get("require_diagnosis", True),
            age_min=data.get("age_min"),
            age_max=data.get("age_max"),
            gender=data.get("gender"),
            grouping_basis=data.get("grouping_basis", "")
        )


class ADRGRuleLoader:
    """从 YAML/JSON 文件加载 ADRG 规则"""

    def __init__(self, rules_dir: Optional[Path] = None):
        self.rules_dir = rules_dir or Path("rules")
        self._rules: List[ADRGRule] = []
        self._rules_by_mdc: Dict[str, List[ADRGRule]] = {}

    def load_from_file(self, file_path: Path) -> List[ADRGRule]:
        """从文件加载规则"""
        if not file_path.exists():
            raise FileNotFoundError(f"规则文件不存在: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            with open(file_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        elif suffix == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}，仅支持 .yaml/.yml/.json")

        return self._parse_rules_data(data)

    def load_from_directory(self, rules_dir: Optional[Path] = None) -> List[ADRGRule]:
        """从目录加载所有规则文件"""
        rules_dir = rules_dir or self.rules_dir
        if not rules_dir.exists():
            return []

        all_rules = []
        for file_path in rules_dir.glob("*.yaml"):
            all_rules.extend(self.load_from_file(file_path))
        for file_path in rules_dir.glob("*.yml"):
            all_rules.extend(self.load_from_file(file_path))
        for file_path in rules_dir.glob("*.json"):
            if "drg_rules" in file_path.name:  # 只加载 DRG 规则文件
                all_rules.extend(self.load_from_file(file_path))

        self._rules = all_rules
        self._index_by_mdc()
        return all_rules

    def _parse_rules_data(self, data: Any) -> List[ADRGRule]:
        """解析规则数据"""
        rules = []
        if isinstance(data, dict) and "rules" in data:
            # 标准格式：{"rules": [...]}
            for rule_data in data["rules"]:
                rules.append(ADRGRule.from_dict(rule_data))
        elif isinstance(data, list):
            # 直接是规则列表
            for rule_data in data:
                rules.append(ADRGRule.from_dict(rule_data))
        return rules

    def _index_by_mdc(self):
        """按 MDC 代码索引规则"""
        self._rules_by_mdc.clear()
        for rule in self._rules:
            if rule.mdc_code not in self._rules_by_mdc:
                self._rules_by_mdc[rule.mdc_code] = []
            self._rules_by_mdc[rule.mdc_code].append(rule)

    def get_rules_for_mdc(self, mdc_code: str) -> List[ADRGRule]:
        """获取指定 MDC 的所有规则"""
        return self._rules_by_mdc.get(mdc_code, [])

    @property
    def all_rules(self) -> List[ADRGRule]:
        """获取所有已加载的规则"""
        return self._rules

    def add_rule(self, rule: ADRGRule):
        """动态添加规则"""
        self._rules.append(rule)
        self._index_by_mdc()

    def remove_rule(self, adrg_code: str):
        """移除指定 ADRG 代码的规则"""
        self._rules = [r for r in self._rules if r.adrg_code != adrg_code]
        self._index_by_mdc()


class ADRGRuleMatcher:
    """ADRG 规则匹配器"""

    def __init__(self, rules: Optional[List[ADRGRule]] = None):
        self._rules = rules or []

    def match_rule(self, case: PatientCase, rule: ADRGRule) -> Tuple[bool, str]:
        """
        判断患者案例是否满足指定规则

        返回: (是否匹配, 不匹配原因)
        """
        # 获取主要诊断和手术
        main_diag = case.main_diagnosis
        main_proc = case.main_procedure

        # 检查诊断条件
        if rule.require_diagnosis and not main_diag:
            return False, "缺少主要诊断"

        if main_diag:
            # 检查排除诊断
            for excl_code in rule.diagnosis_exclude:
                if self._code_matches(main_diag.code, excl_code):
                    return False, f"存在排除诊断: {excl_code}"

            # 检查必须诊断
            if rule.diagnosis_codes:
                matched = False
                for req_code in rule.diagnosis_codes:
                    for diag in case.diagnoses:
                        if self._code_matches(diag.code, req_code):
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    return False, f"缺少必须诊断: {rule.diagnosis_codes}"

            # 检查诊断前缀
            if rule.diagnosis_prefixes:
                matched = False
                for prefix in rule.diagnosis_prefixes:
                    for diag in case.diagnoses:
                        if diag.code.startswith(prefix):
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    return False, f"诊断不符合前缀要求: {rule.diagnosis_prefixes}"

        # 检查手术条件
        if rule.require_procedure and not main_proc:
            return False, "缺少主要手术"

        if main_proc:
            # 检查排除手术
            for excl_code in rule.procedure_exclude:
                if self._code_matches(main_proc.code, excl_code):
                    return False, f"存在排除手术: {excl_code}"

            # 检查必须手术
            if rule.procedure_codes:
                matched = False
                for req_code in rule.procedure_codes:
                    for proc in case.procedures:
                        if self._code_matches(proc.code, req_code):
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    return False, f"缺少必须手术: {rule.procedure_codes}"

            # 检查手术前缀
            if rule.procedure_prefixes:
                matched = False
                for prefix in rule.procedure_prefixes:
                    for proc in case.procedures:
                        if proc.code.startswith(prefix):
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    return False, f"手术不符合前缀要求: {rule.procedure_prefixes}"

        # 检查年龄条件
        if case.demographics:
            if rule.age_min is not None and case.demographics.age < rule.age_min:
                return False, f"年龄低于最低要求: {rule.age_min}"
            if rule.age_max is not None and case.demographics.age > rule.age_max:
                return False, f"年龄超过最高要求: {rule.age_max}"
            if rule.gender and case.demographics.gender != rule.gender:
                return False, f"性别不符合要求: {rule.gender}"

        return True, ""

    def _code_matches(self, code: str, pattern: str) -> bool:
        """
        判断编码是否匹配模式

        支持:
        - 精确匹配: "J18.900"
        - 前缀匹配: "J18" (匹配所有 J18 开头的编码)
        - 通配符匹配: "J18.*" 或 "J18.9*"
        - 正则匹配: "J18\\.9\\d+" (以 /r: 开头)
        """
        if not code or not pattern:
            return False

        # 前缀匹配（无通配符）
        if not ("*" in pattern or "/" in pattern):
            return code == pattern or code.startswith(pattern)

        # 通配符匹配
        if "*" in pattern:
            # 将通配符转为正则
            regex_pattern = pattern.replace(".", "\\.").replace("*", ".*")
            return bool(re.match(f"^{regex_pattern}$", code))

        # 正则匹配（以 /r: 开头）
        if pattern.startswith("/r:"):
            regex_pattern = pattern[3:]
            return bool(re.match(regex_pattern, code))

        return code == pattern

    def find_adrg(self, case: PatientCase, rules: Optional[List[ADRGRule]] = None) -> List[Tuple[ADRGRule, str]]:
        """
        查找患者案例匹配的所有 ADRG 规则

        返回: [(匹配的规则, 不匹配原因), ...] 按优先级降序排列
        """
        rules = rules or self._rules
        if not rules:
            return []

        # 按优先级降序排列
        sorted_rules = sorted(rules, key=lambda r: r.priority, reverse=True)

        matched_rules = []
        exclusive_matched = None

        for rule in sorted_rules:
            is_match, reason = self.match_rule(case, rule)

            if is_match:
                matched_rules.append((rule, ""))
                if rule.is_exclusive:
                    exclusive_matched = rule
                    break

        # 如果有互斥规则匹配，只返回该规则
        if exclusive_matched:
            matched_rules = [(exclusive_matched, "")]

        return matched_rules


class ADRGEngine:
    """ADRG 分组引擎（整合规则加载和匹配）"""

    def __init__(self, rules_dir: Optional[Path] = None):
        self.rule_loader = ADRGRuleLoader(rules_dir)
        self.matcher = ADRGRuleMatcher()

    def load_rules(self, rules_dir: Optional[Path] = None) -> int:
        """加载规则文件，返回加载的规则数量"""
        rules = self.rule_loader.load_from_directory(rules_dir)
        self.matcher._rules = rules
        return len(rules)

    def load_rules_from_file(self, file_path: Path) -> int:
        """从单个文件加载规则"""
        rules = self.rule_loader.load_from_file(file_path)
        self.matcher._rules = rules
        self.rule_loader._rules = rules
        self.rule_loader._index_by_mdc()
        return len(rules)

    def find_adrg(self, case: PatientCase, mdc_code: Optional[str] = None) -> List[ADRGRule]:
        """
        查找匹配的 ADRG 列表

        Args:
            case: 患者案例
            mdc_code: 可选，限定在特定 MDC 下搜索

        Returns:
            匹配的 ADRG 规则列表
        """
        if mdc_code:
            rules = self.rule_loader.get_rules_for_mdc(mdc_code)
        else:
            rules = self.rule_loader.all_rules

        matched = self.matcher.find_adrg(case, rules)
        return [rule for rule, _ in matched]

    def get_primary_adrg(self, case: PatientCase, mdc_code: Optional[str] = None) -> Optional[ADRGRule]:
        """获取最主要的 ADRG（优先级最高的匹配）"""
        matched = self.find_adrg(case, mdc_code)
        return matched[0] if matched else None

    def add_custom_rule(self, rule: ADRGRule):
        """添加自定义规则"""
        self.rule_loader.add_rule(rule)
        self.matcher._rules = self.rule_loader.all_rules

    def get_all_adrg_codes(self) -> Set[str]:
        """获取所有已加载的 ADRG 代码"""
        return {rule.adrg_code for rule in self.rule_loader.all_rules}

    def get_rules_by_code(self, adrg_code: str) -> List[ADRGRule]:
        """获取指定 ADRG 代码的规则"""
        return [r for r in self.rule_loader.all_rules if r.adrg_code == adrg_code]


# 便捷函数
def create_adrg_engine(rules_dir: Optional[str] = None) -> ADRGEngine:
    """创建 ADRG 引擎并加载规则"""
    engine = ADRGEngine(Path(rules_dir) if rules_dir else None)
    engine.load_rules()
    return engine


if __name__ == "__main__":
    # 简单测试
    from src.models import Diagnosis, Procedure, Demographics

    # 创建测试案例
    case = PatientCase(
        id="TEST001",
        diagnoses=[
            Diagnosis(code="J18.900", name="肺炎", is_main=True),
            Diagnosis(code="E11.900", name="2型糖尿病")
        ],
        procedures=[
            Procedure(code="31.7400", name="气管插管", timing="primary")
        ],
        demographics=Demographics(age=65, gender="男")
    )

    # 加载示例规则（如果存在）
    engine = ADRGEngine(Path("rules"))
    count = engine.load_rules()
    print(f"已加载 {count} 条 ADRG 规则")

    if count > 0:
        # 查找匹配的 ADRG
        matched = engine.find_adrg(case)
        print(f"案例 {case.id} 匹配的 ADRG: {matched}")
    else:
        print("未找到规则文件，请先创建规则文件")