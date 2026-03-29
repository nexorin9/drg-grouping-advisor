"""
DRG 分组辅助决策系统 - ICD 编码验证和纠错模块

验证 ICD-10 诊断编码和 ICD-9-CM-3 手术编码的格式合法性
检查诊断与手术编码的一致性，提供纠错建议
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from .models import Diagnosis, Procedure, PatientCase


@dataclass
class ValidationResult:
    """验证结果"""
    is_valid: bool                    # 是否有效
    code: str                         # 被验证的编码
    code_type: str                    # 编码类型：ICD10 / ICD9CM3
    error_type: Optional[str] = None  # 错误类型
    error_message: Optional[str] = None  # 错误信息
    suggestion: Optional[str] = None  # 纠错建议

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "code": self.code,
            "code_type": self.code_type,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "suggestion": self.suggestion
        }


@dataclass
class ConsistencyCheckResult:
    """一致性检查结果"""
    case_id: str = ""                        # 案例ID
    is_consistent: bool = True               # 是否一致
    issues: List[Dict[str, Any]] = field(default_factory=list)  # 问题列表
    warnings: List[str] = field(default_factory=list)  # 警告列表

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_consistent": self.is_consistent,
            "case_id": self.case_id,
            "issues": self.issues,
            "warnings": self.warnings
        }


class ICD10Validator:
    """ICD-10 诊断编码验证器

    ICD-10 编码格式：
    - 3位分类（如 A00, B99, J18）
    - 4位亚目（如 J18.9, I21.0）
    - 6位详细（如 J18.900, I21.900）
    - 可选尾缀（如 J18.900x）

    参考：《疾病分类与代码》（GB/T 14396-2016）
    """

    # ICD-10 章节范围（用于验证编码前缀的有效性）
    CHAPTER_RANGES = [
        ("A00-B99", "某些传染病和寄生虫病"),
        ("C00-D48", "肿瘤"),
        ("D50-D89", "血液及造血器官疾病和某些涉及免疫机制的疾患"),
        ("E00-E90", "内分泌、营养和代谢疾病"),
        ("F00-F99", "精神和行为障碍"),
        ("G00-G99", "神经系统疾病"),
        ("H00-H59", "眼和附器疾病"),
        ("H60-H95", "耳和乳突疾病"),
        ("I00-I99", "循环系统疾病"),
        ("J00-J99", "呼吸系统疾病"),
        ("K00-K93", "消化系统疾病"),
        ("L00-L99", "皮肤和皮下组织疾病"),
        ("M00-M99", "肌肉骨骼系统和结缔组织疾病"),
        ("N00-N99", "泌尿生殖系统疾病"),
        ("O00-O99", "妊娠、分娩和产褥期"),
        ("P00-P96", "起源于围生期的某些疾病"),
        ("Q00-Q99", "先天性畸形、变性和染色体异常"),
        ("R00-R99", "症状、体征和临床与实验室异常所见"),
        ("S00-T98", "损伤、中毒和外因的某些其他后果"),
        ("V01-Y98", "疾病和死亡的外因"),
        ("Z00-Z99", "影响健康状态和卫生保健接触因素"),
    ]

    # MDC 分类前缀（用于快速验证主要分类）
    MDC_PREFIXES = {
        "A": "MDCA", "B": "MDCA",
        "C": "MDCB", "D": "MDCC",
        "E": "MDCD", "F": "MDCE",
        "G": "MDCF", "H": "MDCF",
        "I": "MDCE", "J": "MDCJ",
        "K": "MDCF", "L": "MDCK",
        "M": "MDCL", "N": "MDCM",
        "O": "MDCN", "P": "MDCO",
        "Q": "MDCO", "R": "MDCR",
        "S": "MDCS", "T": "MDCS",
        "V": "MDCV", "W": "MDCV",
        "X": "MDCV", "Y": "MDCV",
        "Z": "MDCZ"
    }

    # ICD-10 格式正则表达式
    # 允许格式：
    # - A00 到 Z99（字母 + 2位数字）
    # - 可选小数点后 1-4 位（但如果后面有 x 扩展，只能是 1-3 位）
    # - 可选扩展码尾缀（x 后可跟 0-9）
    # 注意：标准 ICD-10 扩展码 x 只应出现在小数位为 3 位的情况下
    # 如 J18.900（3位小数）可以加 x 扩展 → J18.900x
    # 如 J18.9000（4位小数）不需要 x 扩展
    PATTERN_BASIC = re.compile(r"^[A-Z][0-9]{2}(\.[0-9]{1,4})?$")
    # 扩展码格式：3位小数 + x + 可选数字（如 J18.900x, J18.900x0）
    PATTERN_WITH_SUFFIX = re.compile(r"^[A-Z][0-9]{2}\.[0-9]{3}x[0-9]?$")

    def __init__(self):
        self._chapter_prefixes = self._build_chapter_prefixes()

    def _build_chapter_prefixes(self) -> Dict[str, str]:
        """构建章节前缀到章节名称的映射"""
        prefixes = {}
        for range_str, name in self.CHAPTER_RANGES:
            if "-" in range_str:
                start, end = range_str.split("-")
                prefixes[start[:1]] = (start, end, name)
        return prefixes

    def validate(self, code: str) -> ValidationResult:
        """验证 ICD-10 编码格式

        Args:
            code: ICD-10 编码字符串

        Returns:
            ValidationResult: 验证结果
        """
        code = code.strip() if code else ""

        if not code:
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD10",
                error_type="EMPTY",
                error_message="编码不能为空",
                suggestion="请输入有效的 ICD-10 诊断编码，如 J18.900"
            )

        # 检查基本格式（无后缀）
        # 使用 fullmatch 确保整个字符串都匹配模式
        if self.PATTERN_BASIC.fullmatch(code):
            pass  # 格式正确，继续验证
        elif self.PATTERN_WITH_SUFFIX.fullmatch(code):
            pass  # 带扩展码的格式正确，继续验证
        else:
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD10",
                error_type="INVALID_FORMAT",
                error_message=f"编码格式不正确: {code}",
                suggestion=self._suggest_correction(code)
            )

        # 验证第一位字母
        first_char = code[0].upper()
        if first_char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD10",
                error_type="INVALID_LETTER",
                error_message=f"编码必须以字母开头: {code}",
                suggestion="ICD-10 编码应以字母开头，如 A00、J18、I21"
            )

        # 验证章节范围
        chapter_valid = False
        for range_str, name in self.CHAPTER_RANGES:
            if "-" in range_str:
                start, end = range_str.split("-")
                if first_char >= start[0] and first_char <= end[0]:
                    chapter_valid = True
                    break

        if not chapter_valid:
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD10",
                error_type="INVALID_CHAPTER",
                error_message=f"编码不在有效章节范围内: {code}",
                suggestion="请检查编码是否在 A00-Z99 范围内"
            )

        return ValidationResult(
            is_valid=True,
            code=code,
            code_type="ICD10"
        )

    def _suggest_correction(self, code: str) -> str:
        """根据错误模式提供纠错建议

        Args:
            code: 原始编码

        Returns:
            str: 纠错建议
        """
        code = code.strip().upper()

        # 如果是 4 位连续数字，可能是忘记加小数点
        if re.match(r"^[A-Z][0-9]{3,}$", code):
            # 可能是忘记加小数点，如 J1890 -> J18.90 或 J189
            if len(code) == 4:
                prefix = code[:2]
                suffix = code[2:]
                return f"编码 {code} 可能应为 {prefix}.{suffix}（如 J18.90）或 {code[:3]}（如 J189）"
            elif len(code) > 4:
                prefix = code[:3]
                suffix = code[3:]
                return f"编码 {code} 可能应为 {prefix}.{suffix}"

        # 如果小数点后位数过多（如 J18.90000）
        if re.match(r"^[A-Z][0-9]{2}\.[0-9]{5,}$", code):
            parts = code.split(".")
            if len(parts) == 2 and len(parts[1]) > 4:
                return f"编码 {code} 可能应为 {parts[0]}.{parts[1][:4]}"

        # 如果是 4 位小数 + x 后缀（如 J18.9000x）
        if re.match(r"^[A-Z][0-9]{2}\.[0-9]{4}x[0-9]*$", code):
            parts = code.split(".")
            return f"编码 {code} 可能应为 {parts[0]}.{parts[1][:-1]}（如 J18.900）或 {parts[0]}.{parts[1][:-2]}x（如果需要扩展码）"

        # 如果包含无效字符
        if not re.match(r"^[A-Z][0-9]{2}(\.[0-9]{1,4})?(x[0-9])?$", code):
            # 去除无效字符后重试
            cleaned = re.sub(r"[^A-Z0-9\.]", "", code.upper())
            if cleaned and cleaned != code:
                return f"编码 {code} 可能应为 {cleaned}（已去除无效字符）"

        return f"请检查编码 {code} 的格式，参考格式如 J18.900、I21.900、E11.900"

    def get_chapter_info(self, code: str) -> Optional[Tuple[str, str]]:
        """获取编码所属章节信息

        Args:
            code: ICD-10 编码

        Returns:
            Tuple[str, str] or None: (章节范围, 章节名称)
        """
        code = code.strip().upper()
        if not code:
            return None

        first_char = code[0]
        return self._chapter_prefixes.get(first_char)

    def get_mdc_code(self, code: str) -> Optional[str]:
        """获取编码对应的 MDC 代码

        Args:
            code: ICD-10 编码

        Returns:
            str or None: MDC 代码
        """
        code = code.strip().upper()
        if not code:
            return None

        first_char = code[0]
        return self.MDC_PREFIXES.get(first_char)


class ICD9CM3Validator:
    """ICD-9-CM-3 手术操作编码验证器

    ICD-9-CM-3 编码格式：
    - 2-4位数字 + 2位小数（部分情况）
    - 范围 01-99（手术操作大类）

    参考：《手术操作分类与代码》（CPT / ICD-9-CM-3）
    """

    # 手术操作大类范围
    PROCEDURE_CHAPTERS = [
        ("01", "19", "神经系统手术"),
        ("20", "29", "内分泌系统手术"),
        ("30", "39", "眼部手术"),
        ("40", "49", "耳部手术"),
        ("50", "59", "鼻、口腔和咽部手术"),
        ("60", "64", "泌尿系统手术"),
        ("65", "75", "消化系统手术"),
        ("76", "84", "肌肉骨骼系统手术"),
        ("85", "86", "体被系统手术"),
        ("87", "99", "其他诊断性和治疗性手术"),
    ]

    # ICD-9-CM-3 格式正则表达式
    # 允许格式：
    # - 2位数字（如 01, 45, 86）
    # - 2位数字 + 小数点 + 2-4位数字（如 31.74, 45.4200, 81.54）
    PATTERN_BASIC = re.compile(r"^[0-9]{2}(\.[0-9]{1,4})?$")

    def __init__(self):
        self._chapter_map = self._build_chapter_map()

    def _build_chapter_map(self) -> Dict[str, Tuple[str, str]]:
        """构建手术编码前缀到章节信息的映射"""
        chapter_map = {}
        for start, end, name in self.PROCEDURE_CHAPTERS:
            chapter_map[start[:1]] = (start, end, name)
        return chapter_map

    def validate(self, code: str) -> ValidationResult:
        """验证 ICD-9-CM-3 编码格式

        Args:
            code: ICD-9-CM-3 编码字符串

        Returns:
            ValidationResult: 验证结果
        """
        code = code.strip() if code else ""

        if not code:
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD9CM3",
                error_type="EMPTY",
                error_message="编码不能为空",
                suggestion="请输入有效的 ICD-9-CM-3 手术编码，如 31.7400、45.4200"
            )

        # 检查基本格式
        # 使用 fullmatch 确保整个字符串都匹配模式
        if not self.PATTERN_BASIC.fullmatch(code):
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD9CM3",
                error_type="INVALID_FORMAT",
                error_message=f"编码格式不正确: {code}",
                suggestion=self._suggest_correction(code)
            )

        # 提取前两位数字
        try:
            if "." in code:
                prefix = code.split(".")[0]
            else:
                prefix = code[:2]

            prefix_int = int(prefix)

            # 验证前两位在有效范围内（01-99）
            if prefix_int < 1 or prefix_int > 99:
                return ValidationResult(
                    is_valid=False,
                    code=code,
                    code_type="ICD9CM3",
                    error_type="INVALID_RANGE",
                    error_message=f"编码不在有效范围内 (01-99): {code}",
                    suggestion="ICD-9-CM-3 编码应在 01-99 范围内"
                )

        except ValueError:
            return ValidationResult(
                is_valid=False,
                code=code,
                code_type="ICD9CM3",
                error_type="INVALID_FORMAT",
                error_message=f"无法解析编码: {code}",
                suggestion="ICD-9-CM-3 编码应为数字格式，如 31.7400"
            )

        return ValidationResult(
            is_valid=True,
            code=code,
            code_type="ICD9CM3"
        )

    def _suggest_correction(self, code: str) -> str:
        """根据错误模式提供纠错建议

        Args:
            code: 原始编码

        Returns:
            str: 纠错建议
        """
        code = code.strip()

        # 如果格式大致正确但小数点后位数过多
        if re.match(r"^[0-9]{2}\.[0-9]{5,}$", code):
            parts = code.split(".")
            if len(parts) == 2 and len(parts[1]) > 4:
                return f"编码 {code} 可能应为 {parts[0]}.{parts[1][:4]}"

        # 如果包含无效字符
        if not re.match(r"^[0-9]{2}(\.[0-9]{1,4})?$", code):
            cleaned = re.sub(r"[^0-9\.]", "", code)
            if cleaned and cleaned != code:
                return f"编码 {code} 可能应为 {cleaned}（已去除无效字符）"

        # 如果是 4 位连续数字，可能是忘记加小数点
        if re.match(r"^[0-9]{4}$", code):
            return f"编码 {code} 可能应为 {code[:2]}.{code[2:]}（如 31.74）"

        return f"请检查编码 {code} 的格式，参考格式如 31.7400、45.4200、81.5400"

    def get_chapter_info(self, code: str) -> Optional[Tuple[str, str]]:
        """获取编码所属章节信息

        Args:
            code: ICD-9-CM-3 编码

        Returns:
            Tuple[str, str] or None: (章节范围, 章节名称)
        """
        code = code.strip()
        if not code:
            return None

        try:
            if "." in code:
                prefix = code.split(".")[0]
            else:
                prefix = code[:2]

            prefix_int = int(prefix)

            for start, end, name in self.PROCEDURE_CHAPTERS:
                start_int = int(start)
                end_int = int(end)
                if start_int <= prefix_int <= end_int:
                    return (f"{start}-{end}", name)

            return None
        except ValueError:
            return None


class ICDValidator:
    """ICD 编码综合验证器

    同时验证 ICD-10 和 ICD-9-CM-3 编码
    提供诊断与手术的一致性检查
    """

    def __init__(self):
        self.icd10_validator = ICD10Validator()
        self.icd9cm3_validator = ICD9CM3Validator()

    def validate_diagnosis(self, diagnosis: Diagnosis) -> ValidationResult:
        """验证诊断编码

        Args:
            diagnosis: Diagnosis 对象

        Returns:
            ValidationResult: 验证结果
        """
        return self.icd10_validator.validate(diagnosis.code)

    def validate_procedure(self, procedure: Procedure) -> ValidationResult:
        """验证手术操作编码

        Args:
            procedure: Procedure 对象

        Returns:
            ValidationResult: 验证结果
        """
        return self.icd9cm3_validator.validate(procedure.code)

    def validate_patient_case(self, case: PatientCase) -> ConsistencyCheckResult:
        """验证患者案例中的所有编码，并检查一致性

        Args:
            case: PatientCase 对象

        Returns:
            ConsistencyCheckResult: 一致性检查结果
        """
        result = ConsistencyCheckResult(case_id=case.id)

        # 验证所有诊断编码
        for diag in case.diagnoses:
            validation = self.validate_diagnosis(diag)
            if not validation.is_valid:
                result.issues.append({
                    "type": "INVALID_DIAGNOSIS",
                    "code": diag.code,
                    "error_type": validation.error_type,
                    "error_message": validation.error_message,
                    "suggestion": validation.suggestion
                })
                result.is_consistent = False

        # 验证所有手术编码
        for proc in case.procedures:
            validation = self.validate_procedure(proc)
            if not validation.is_valid:
                result.issues.append({
                    "type": "INVALID_PROCEDURE",
                    "code": proc.code,
                    "error_type": validation.error_type,
                    "error_message": validation.error_message,
                    "suggestion": validation.suggestion
                })
                result.is_consistent = False

        # 检查诊断与手术的一致性
        self._check_diagnosis_procedure_consistency(case, result)

        # 如果没有发现问题，标记为一致
        if result.is_consistent and not result.issues:
            result.is_consistent = True

        return result

    def _check_diagnosis_procedure_consistency(self, case: PatientCase, result: ConsistencyCheckResult):
        """检查诊断与手术的一致性

        Args:
            case: PatientCase 对象
            result: 一致性检查结果（会被修改）
        """
        if not case.diagnoses or not case.procedures:
            return

        main_diag = case.main_diagnosis
        if not main_diag:
            return

        diag_code = main_diag.code.upper()
        mdc_code = self.icd10_validator.get_mdc_code(diag_code)

        # 系统性检查：某些 MDC 类别通常不会有手术
        # 这只是一个警告，不是错误
        mdc_without_surgery = ["MDCZ"]  # 影响健康状态和卫生保健接触因素

        if mdc_code in mdc_without_surgery and case.procedures:
            result.warnings.append(
                f"主诊断 {diag_code} 属于 {mdc_code}，通常不需要手术操作"
            )

        # 检查主诊断与主手术的一致性
        main_proc = case.main_procedure
        if main_proc:
            # 这里可以添加更复杂的一致性检查逻辑
            # 例如某些手术只能在特定 MDC 下进行
            pass

    def check_consistency(self, case: PatientCase) -> ConsistencyCheckResult:
        """检查患者案例的一致性

        Args:
            case: PatientCase 对象

        Returns:
            ConsistencyCheckResult: 一致性检查结果
        """
        return self.validate_patient_case(case)

    def suggest_correction(self, code: str, code_type: str = "AUTO") -> str:
        """为无效编码提供纠错建议

        Args:
            code: 原始编码
            code_type: 编码类型 ("ICD10", "ICD9CM3", "AUTO")

        Returns:
            str: 纠错建议
        """
        if code_type == "ICD10" or (code_type == "AUTO" and not code.isdigit()):
            validation = self.icd10_validator.validate(code)
            if not validation.is_valid:
                return validation.suggestion or "无法提供纠错建议"

        if code_type == "ICD9CM3" or (code_type == "AUTO" and code.isdigit()):
            validation = self.icd9cm3_validator.validate(code)
            if not validation.is_valid:
                return validation.suggestion or "无法提供纠错建议"

        return "编码格式正确，无需纠错"


def validate_icd10(code: str) -> ValidationResult:
    """便捷函数：验证 ICD-10 编码"""
    validator = ICD10Validator()
    return validator.validate(code)


def validate_icd9cm3(code: str) -> ValidationResult:
    """便捷函数：验证 ICD-9-CM-3 编码"""
    validator = ICD9CM3Validator()
    return validator.validate(code)


def validate_patient(case: PatientCase) -> ConsistencyCheckResult:
    """便捷函数：验证患者案例"""
    validator = ICDValidator()
    return validator.validate_patient_case(case)
