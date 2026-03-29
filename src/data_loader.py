"""
DRG 分组辅助决策系统 - HIS 数据读取模块

支持从 CSV/Excel 文件读取患者诊断和手术数据
自动识别标准 HIS 导出格式的列名
"""

import csv
import io
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict

from .models import PatientCase, Diagnosis, Procedure, Demographics
from .icd_validator import ICDValidator, ValidationResult, ConsistencyCheckResult


class DataLoadError(Exception):
    """数据加载异常"""
    pass


@dataclass
class DataLoadResult:
    """数据加载结果（包含案例和验证信息）"""
    cases: List[PatientCase]
    total_rows: int
    loaded_count: int
    validation_results: Dict[str, ConsistencyCheckResult] = field(default_factory=dict)

    @property
    def has_validation_issues(self) -> bool:
        """是否有验证问题"""
        return any(not r.is_consistent for r in self.validation_results.values())

    @property
    def total_issues(self) -> int:
        """总问题数"""
        return sum(len(r.issues) for r in self.validation_results.values())


class ColumnMapping:
    """HIS 导出格式列名映射"""

    # 标准列名映射（支持多种常见命名）
    PATIENT_ID_PATTERNS = [
        "patient_id", "patientid", "patient_no", "patientno",
        "patient_id_", "病案号", "患者ID", "患者编号", "住院号"
    ]

    MAIN_DIAGNOSIS_CODE_PATTERNS = [
        "main_diag_code", "maindiagnosiscode", "main_diag", "maindiagnosis",
        "z_diag_code", "zdcode", "primary_diag_code", "主要诊断编码",
        "主要诊断代码", "诊断编码1", "diag_code_1"
    ]

    MAIN_DIAGNOSIS_NAME_PATTERNS = [
        "main_diag_name", "maindiagnosisname", "main_diag_", "maindiagnosis_",
        "z_diag_name", "zdname", "primary_diag_name", "主要诊断名称",
        "diag_name_1"
    ]

    OTHER_DIAGNOSIS_CODE_PATTERNS = [
        "other_diag_code", "otherdiagnosiscode", "other_diag_codes",
        "diagnosis_codes", "diag_codes", "次要诊断编码", "其他诊断编码"
    ]

    OTHER_DIAGNOSIS_NAME_PATTERNS = [
        "other_diag_name", "otherdiagnosisname", "diagnosis_names",
        "diag_names", "次要诊断名称", "其他诊断名称"
    ]

    PROCEDURE_CODE_PATTERNS = [
        "procedure_code", "procedurecode", "procedure_codes", "procedurecodes",
        "op_code", "opcode", "手术编码", "手术操作编码", "procedure_"
    ]

    PROCEDURE_NAME_PATTERNS = [
        "procedure_name", "procedurename", "procedure_names", "procedurenames",
        "op_name", "opname", "手术名称", "手术操作名称"
    ]

    AGE_PATTERNS = [
        "age", "年龄"
    ]

    GENDER_PATTERNS = [
        "gender", "sex", "性", "性别"
    ]

    ADMISSION_DATE_PATTERNS = [
        "admission_date", "admissiondate", "入院日期", "in_date"
    ]

    DISCHARGE_DATE_PATTERNS = [
        "discharge_date", "dischargedate", "出院日期", "out_date"
    ]

    TOTAL_COST_PATTERNS = [
        "total_cost", "totalcost", "cost", "费用", "总费用", "住院费用"
    ]

    WEIGHT_PATTERNS = [
        "weight", "体重"
    ]

    HEIGHT_PATTERNS = [
        "height", "身高"
    ]

    ADMISSION_TYPE_PATTERNS = [
        "admission_type", "admissiontype", "入院类型", "in_type"
    ]

    DISCHARGE_TYPE_PATTERNS = [
        "discharge_type", "dischargetype", "出院类型", "out_type"
    ]

    HOSPITAL_NAME_PATTERNS = [
        "hospital_name", "hospitalname", "hospital", "医院名称", "医院"
    ]

    @classmethod
    def find_column(cls, headers: List[str], patterns: List[str]) -> Optional[str]:
        """在 headers 中查找匹配 patterns 中任一模式的列名"""
        headers_lower = [h.lower().strip() for h in headers]
        for pattern in patterns:
            pattern_lower = pattern.lower().strip()
            for i, header in enumerate(headers_lower):
                if header == pattern_lower or header.startswith(pattern_lower + "_"):
                    return headers[i]
        return None

    @classmethod
    def find_multi_column(cls, headers: List[str], patterns: List[str]) -> List[str]:
        """查找所有匹配的列名"""
        headers_lower = [h.lower().strip() for h in headers]
        matched = []
        for pattern in patterns:
            pattern_lower = pattern.lower().strip()
            for i, header in enumerate(headers_lower):
                if pattern_lower in header:
                    matched.append(headers[i])
        return matched


class BaseReader:
    """数据读取基类"""

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self._column_mapping: Optional[Dict[str, str]] = None

    def _auto_detect_columns(self, headers: List[str]) -> Dict[str, str]:
        """自动识别列名映射"""
        mapping = {}

        # 必填字段
        mapping["patient_id"] = ColumnMapping.find_column(headers, ColumnMapping.PATIENT_ID_PATTERNS)
        mapping["main_diag_code"] = ColumnMapping.find_column(headers, ColumnMapping.MAIN_DIAGNOSIS_CODE_PATTERNS)
        mapping["main_diag_name"] = ColumnMapping.find_column(headers, ColumnMapping.MAIN_DIAGNOSIS_NAME_PATTERNS)

        # 可选字段
        mapping["other_diag_codes"] = ColumnMapping.find_multi_column(headers, ColumnMapping.OTHER_DIAGNOSIS_CODE_PATTERNS)
        mapping["other_diag_names"] = ColumnMapping.find_multi_column(headers, ColumnMapping.OTHER_DIAGNOSIS_NAME_PATTERNS)
        mapping["procedure_codes"] = ColumnMapping.find_multi_column(headers, ColumnMapping.PROCEDURE_CODE_PATTERNS)
        mapping["procedure_names"] = ColumnMapping.find_multi_column(headers, ColumnMapping.PROCEDURE_NAME_PATTERNS)

        # 人口统计学字段
        mapping["age"] = ColumnMapping.find_column(headers, ColumnMapping.AGE_PATTERNS)
        mapping["gender"] = ColumnMapping.find_column(headers, ColumnMapping.GENDER_PATTERNS)
        mapping["weight"] = ColumnMapping.find_column(headers, ColumnMapping.WEIGHT_PATTERNS)
        mapping["height"] = ColumnMapping.find_column(headers, ColumnMapping.HEIGHT_PATTERNS)
        mapping["admission_type"] = ColumnMapping.find_column(headers, ColumnMapping.ADMISSION_TYPE_PATTERNS)
        mapping["discharge_type"] = ColumnMapping.find_column(headers, ColumnMapping.DISCHARGE_TYPE_PATTERNS)

        # 日期和费用
        mapping["admission_date"] = ColumnMapping.find_column(headers, ColumnMapping.ADMISSION_DATE_PATTERNS)
        mapping["discharge_date"] = ColumnMapping.find_column(headers, ColumnMapping.DISCHARGE_DATE_PATTERNS)
        mapping["total_cost"] = ColumnMapping.find_column(headers, ColumnMapping.TOTAL_COST_PATTERNS)
        mapping["hospital_name"] = ColumnMapping.find_column(headers, ColumnMapping.HOSPITAL_NAME_PATTERNS)

        self._column_mapping = mapping
        return mapping

    def _parse_value(self, value: Any, expected_type: type, default: Any = None) -> Any:
        """解析值并转换类型"""
        if value is None or str(value).strip() == "":
            return default

        try:
            if expected_type == int:
                return int(float(str(value).strip()))
            elif expected_type == float:
                return float(str(value).strip())
            elif expected_type == bool:
                return str(value).strip().lower() in ("true", "1", "是", "yes", "y")
            else:
                return str(value).strip()
        except (ValueError, TypeError):
            return default

    def _normalize_gender(self, value: str) -> str:
        """标准化性别"""
        if not value:
            return "未知"
        value = str(value).strip().upper()
        if value in ("M", "男", "男性", "1"):
            return "男"
        elif value in ("F", "女", "女性", "2"):
            return "女"
        return "未知"

    def _normalize_diag_code(self, code: str) -> str:
        """标准化诊断编码（去除多余字符）"""
        if not code:
            return ""
        return str(code).strip().replace(" ", "").replace(".", ".")

    def _normalize_proc_code(self, code: str) -> str:
        """标准化手术编码"""
        if not code:
            return ""
        return str(code).strip().replace(" ", "").replace(".", ".")

    def _create_diagnosis(self, code: str, name: str = "", is_main: bool = False) -> Optional[Diagnosis]:
        """创建诊断对象"""
        code = self._normalize_diag_code(code)
        if not code:
            return None
        return Diagnosis(
            code=code,
            name=str(name).strip() if name else "",
            is_main=is_main
        )

    def _create_procedure(self, code: str, name: str = "", timing: str = "primary") -> Optional[Procedure]:
        """创建手术对象"""
        code = self._normalize_proc_code(code)
        if not code:
            return None
        return Procedure(
            code=code,
            name=str(name).strip() if name else "",
            timing=timing
        )

    def load_patient_cases(self) -> List[PatientCase]:
        """加载患者案例（子类实现）"""
        raise NotImplementedError


class CSVReader(BaseReader):
    """CSV 文件读取器"""

    def __init__(self, file_path: str, encoding: str = "utf-8"):
        super().__init__(file_path)
        self.encoding = encoding

    def _read_csv(self) -> Tuple[List[str], List[Dict[str, Any]]]:
        """读取 CSV 文件"""
        try:
            with open(self.file_path, "r", encoding=self.encoding) as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                rows = list(reader)
                return headers, rows
        except UnicodeDecodeError:
            # 尝试其他常见编码
            for enc in ["gbk", "gb2312", "utf-8-sig", "latin1"]:
                try:
                    with open(self.file_path, "r", encoding=enc) as f:
                        reader = csv.DictReader(f)
                        headers = reader.fieldnames or []
                        rows = list(reader)
                        return headers, rows
                except UnicodeDecodeError:
                    continue
            raise DataLoadError(f"无法识别文件编码: {self.file_path}")
        except FileNotFoundError:
            raise DataLoadError(f"文件不存在: {self.file_path}")
        except Exception as e:
            raise DataLoadError(f"读取 CSV 文件失败: {str(e)}")

    def load_patient_cases(self) -> List[PatientCase]:
        """从 CSV 加载患者案例"""
        headers, rows = self._read_csv()

        if not headers:
            raise DataLoadError("CSV 文件无有效列头")

        mapping = self._auto_detect_columns(headers)

        if not mapping["patient_id"]:
            raise DataLoadError("未找到患者ID列")

        cases = []
        for row_idx, row in enumerate(rows):
            try:
                case = self._row_to_patient_case(row, mapping, row_idx)
                if case:
                    cases.append(case)
            except Exception as e:
                # 跳过解析失败的行，记录警告
                print(f"警告: 第 {row_idx + 2} 行解析失败: {str(e)}")
                continue

        return cases

    def _row_to_patient_case(self, row: Dict[str, Any], mapping: Dict[str, Any], row_idx: int) -> Optional[PatientCase]:
        """将一行数据转换为 PatientCase"""
        patient_id = row.get(mapping["patient_id"], "").strip()
        if not patient_id:
            patient_id = f"AUTO_{row_idx + 1}"

        # 解析主要诊断
        diagnoses = []
        main_diag_code = row.get(mapping["main_diag_code"], "").strip()
        main_diag_name = row.get(mapping["main_diag_name"], "").strip() if mapping["main_diag_name"] else ""

        if main_diag_code:
            diag = self._create_diagnosis(main_diag_code, main_diag_name, is_main=True)
            if diag:
                diagnoses.append(diag)

        # 解析其他诊断
        other_diag_codes = mapping.get("other_diag_codes", [])
        other_diag_names = mapping.get("other_diag_names", [])

        for i, code_col in enumerate(other_diag_codes):
            code = row.get(code_col, "").strip()
            name = ""
            if i < len(other_diag_names):
                name = row.get(other_diag_names[i], "").strip()
            diag = self._create_diagnosis(code, name, is_main=False)
            if diag:
                diagnoses.append(diag)

        # 解析手术操作
        procedures = []
        procedure_codes = mapping.get("procedure_codes", [])
        procedure_names = mapping.get("procedure_names", [])

        for i, code_col in enumerate(procedure_codes):
            code = row.get(code_col, "").strip()
            name = ""
            if i < len(procedure_names):
                name = row.get(procedure_names[i], "").strip()
            # 第一个手术为主要手术
            timing = "primary" if i == 0 else "secondary"
            proc = self._create_procedure(code, name, timing)
            if proc:
                procedures.append(proc)

        # 解析人口统计学信息
        demographics = None
        age = self._parse_value(row.get(mapping["age"]), int, 0)
        gender = self._normalize_gender(row.get(mapping["gender"], ""))

        if age > 0 or gender:
            demographics = Demographics(age=age, gender=gender)

            if mapping["weight"]:
                demographics.weight = self._parse_value(row.get(mapping["weight"]), float)
            if mapping["height"]:
                demographics.height = self._parse_value(row.get(mapping["height"]), float)
            if mapping["admission_type"]:
                demographics.admission_type = str(row.get(mapping["admission_type"], "普通")).strip()
            if mapping["discharge_type"]:
                demographics.discharge_type = str(row.get(mapping["discharge_type"], "治愈")).strip()

        # 解析日期
        admission_date = row.get(mapping["admission_date"], "").strip() if mapping["admission_date"] else None
        discharge_date = row.get(mapping["discharge_date"], "").strip() if mapping["discharge_date"] else None

        # 解析费用
        total_cost = None
        if mapping["total_cost"]:
            total_cost = self._parse_value(row.get(mapping["total_cost"]), float)

        # 解析医院名称
        hospital_name = row.get(mapping["hospital_name"], "").strip() if mapping["hospital_name"] else ""

        return PatientCase(
            id=patient_id,
            diagnoses=diagnoses,
            procedures=procedures,
            demographics=demographics,
            admission_date=admission_date,
            discharge_date=discharge_date,
            total_cost=total_cost,
            hospital_name=hospital_name
        )


class ExcelReader(BaseReader):
    """Excel 文件读取器"""

    def __init__(self, file_path: str, sheet_name: Optional[str] = None):
        super().__init__(file_path)
        self.sheet_name = sheet_name

    def load_patient_cases(self) -> List[PatientCase]:
        """从 Excel 加载患者案例"""
        try:
            import openpyxl
        except ImportError:
            try:
                import pandas as pd
            except ImportError:
                raise DataLoadError("请安装 openpyxl 或 pandas 以支持 Excel 文件读取")

        # 尝试使用 pandas（更简单）
        try:
            import pandas as pd
            return self._load_with_pandas(pd)
        except ImportError:
            pass

        # 回退到 openpyxl
        try:
            import openpyxl
            return self._load_with_openpyxl(openpyxl)
        except ImportError:
            raise DataLoadError("请安装 openpyxl 以支持 Excel 文件读取")

    def _load_with_pandas(self, pd: Any) -> List[PatientCase]:
        """使用 pandas 读取 Excel"""
        try:
            if self.sheet_name:
                df = pd.read_excel(self.file_path, sheet_name=self.sheet_name)
            else:
                df = pd.read_excel(self.file_path)
        except Exception as e:
            raise DataLoadError(f"读取 Excel 文件失败: {str(e)}")

        headers = df.columns.tolist()
        if not headers:
            raise DataLoadError("Excel 文件无有效列头")

        mapping = self._auto_detect_columns(headers)

        if not mapping["patient_id"]:
            raise DataLoadError("未找到患者ID列")

        cases = []
        for row_idx, row in df.iterrows():
            try:
                row_dict = row.to_dict()
                case = self._row_to_patient_case(row_dict, mapping, row_idx)
                if case:
                    cases.append(case)
            except Exception as e:
                print(f"警告: 第 {row_idx + 2} 行解析失败: {str(e)}")
                continue

        return cases

    def _load_with_openpyxl(self, openpyxl: Any) -> List[PatientCase]:
        """使用 openpyxl 读取 Excel"""
        try:
            wb = openpyxl.load_workbook(self.file_path)
            if self.sheet_name:
                ws = wb[self.sheet_name]
            else:
                ws = wb.active
        except Exception as e:
            raise DataLoadError(f"打开 Excel 工作表失败: {str(e)}")

        # 读取表头
        headers = [cell.value for cell in ws[1]]
        if not headers:
            raise DataLoadError("Excel 文件无有效列头")

        mapping = self._auto_detect_columns(headers)

        if not mapping["patient_id"]:
            raise DataLoadError("未找到患者ID列")

        cases = []
        for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=1):
            try:
                row_dict = dict(zip(headers, row))
                case = self._row_to_patient_case(row_dict, mapping, row_idx)
                if case:
                    cases.append(case)
            except Exception as e:
                print(f"警告: 第 {row_idx + 1} 行解析失败: {str(e)}")
                continue

        return cases

    def _row_to_patient_case(self, row: Dict[str, Any], mapping: Dict[str, Any], row_idx: int) -> Optional[PatientCase]:
        """将一行数据转换为 PatientCase"""
        patient_id = str(row.get(mapping["patient_id"], "")).strip()
        if not patient_id:
            patient_id = f"AUTO_{row_idx + 1}"

        diagnoses = []
        main_diag_code = str(row.get(mapping["main_diag_code"], "")).strip()
        main_diag_name = str(row.get(mapping["main_diag_name"], "")).strip() if mapping["main_diag_name"] else ""

        if main_diag_code:
            diag = self._create_diagnosis(main_diag_code, main_diag_name, is_main=True)
            if diag:
                diagnoses.append(diag)

        other_diag_codes = mapping.get("other_diag_codes", [])
        other_diag_names = mapping.get("other_diag_names", [])

        for i, code_col in enumerate(other_diag_codes):
            code = str(row.get(code_col, "")).strip()
            name = ""
            if i < len(other_diag_names):
                name = str(row.get(other_diag_names[i], "")).strip()
            diag = self._create_diagnosis(code, name, is_main=False)
            if diag:
                diagnoses.append(diag)

        procedures = []
        procedure_codes = mapping.get("procedure_codes", [])
        procedure_names = mapping.get("procedure_names", [])

        for i, code_col in enumerate(procedure_codes):
            code = str(row.get(code_col, "")).strip()
            name = ""
            if i < len(procedure_names):
                name = str(row.get(procedure_names[i], "")).strip()
            timing = "primary" if i == 0 else "secondary"
            proc = self._create_procedure(code, name, timing)
            if proc:
                procedures.append(proc)

        demographics = None
        age = self._parse_value(row.get(mapping["age"]), int, 0)
        gender = self._normalize_gender(row.get(mapping["gender"], ""))

        if age > 0 or gender:
            demographics = Demographics(age=age, gender=gender)

            if mapping["weight"]:
                demographics.weight = self._parse_value(row.get(mapping["weight"]), float)
            if mapping["height"]:
                demographics.height = self._parse_value(row.get(mapping["height"]), float)
            if mapping["admission_type"]:
                demographics.admission_type = str(row.get(mapping["admission_type"], "普通")).strip()
            if mapping["discharge_type"]:
                demographics.discharge_type = str(row.get(mapping["discharge_type"], "治愈")).strip()

        admission_date = str(row.get(mapping["admission_date"], "")).strip() if mapping["admission_date"] else None
        discharge_date = str(row.get(mapping["discharge_date"], "")).strip() if mapping["discharge_date"] else None

        total_cost = None
        if mapping["total_cost"]:
            total_cost = self._parse_value(row.get(mapping["total_cost"]), float)

        hospital_name = str(row.get(mapping["hospital_name"], "")).strip() if mapping["hospital_name"] else ""

        return PatientCase(
            id=patient_id,
            diagnoses=diagnoses,
            procedures=procedures,
            demographics=demographics,
            admission_date=admission_date,
            discharge_date=discharge_date,
            total_cost=total_cost,
            hospital_name=hospital_name
        )


def load_patient_cases(file_path: str, **kwargs) -> List[PatientCase]:
    """
    便捷函数：根据文件扩展名自动选择读取器

    Args:
        file_path: 文件路径
        **kwargs: 传递给读取器的额外参数
            - encoding: CSV 文件编码（默认 utf-8）
            - sheet_name: Excel 工作表名称

    Returns:
        List[PatientCase]: 患者案例列表
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        reader = CSVReader(file_path, **kwargs)
    elif suffix in (".xlsx", ".xls"):
        reader = ExcelReader(file_path, **kwargs)
    else:
        raise DataLoadError(f"不支持的文件格式: {suffix}，仅支持 CSV 和 Excel 文件")

    return reader.load_patient_cases()


def load_and_validate_patient_cases(file_path: str, **kwargs) -> DataLoadResult:
    """
    加载患者案例并验证 ICD 编码

    Args:
        file_path: 文件路径
        **kwargs: 传递给读取器的额外参数
            - encoding: CSV 文件编码（默认 utf-8）
            - sheet_name: Excel 工作表名称

    Returns:
        DataLoadResult: 包含案例列表和验证结果
    """
    # 先加载案例
    cases = load_patient_cases(file_path, **kwargs)

    # 验证编码
    validator = ICDValidator()
    validation_results = {}

    for case in cases:
        validation_results[case.id] = validator.validate_patient_case(case)

    return DataLoadResult(
        cases=cases,
        total_rows=len(cases),
        loaded_count=len(cases),
        validation_results=validation_results
    )
