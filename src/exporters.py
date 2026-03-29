"""
DRG 分组结果导出器

支持将分组结果导出为多种格式：
- CSV: 逗号分隔值格式
- JSON: JavaScript Object Notation 格式
- Excel: Microsoft Excel 格式 (.xlsx)
- HTML: 通过 report_generator 导出
"""

import json
import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

from src.models import (
    PatientCase,
    DRGResult,
    ErrorResult,
    GroupConfidence,
)


class Exporter(ABC):
    """导出器基类"""

    def __init__(self, output_dir: str = "exports"):
        """
        初始化导出器

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def export(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        output_filename: Optional[str] = None
    ) -> str:
        """
        导出分组结果

        Args:
            cases: 患者案例列表
            results: 分组结果列表（字典格式）
            output_filename: 输出文件名（可选）

        Returns:
            导出文件的绝对路径
        """
        pass

    def _get_default_filename(self, extension: str) -> str:
        """生成默认文件名"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"drg_export_{timestamp}.{extension}"

    def _convert_result_to_dict(self, result: Union[DRGResult, ErrorResult, Dict[str, Any]]) -> Dict[str, Any]:
        """将各种结果类型转换为字典格式"""
        if isinstance(result, dict):
            return result
        elif hasattr(result, 'to_dict') and callable(result.to_dict):
            # HybridResult or other objects with to_dict
            dict_result = result.to_dict()
            if isinstance(dict_result, dict):
                return dict_result
            return {"status": "success", **dict_result}
        elif isinstance(result, DRGResult):
            return {"status": "success", **result.to_dict()}
        elif isinstance(result, ErrorResult):
            return {"status": "error", **result.to_dict()}
        else:
            return {"status": "unknown", "result": str(result)}


class CSVExporter(Exporter):
    """CSV 格式导出器"""

    def export(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        output_filename: Optional[str] = None
    ) -> str:
        """
        导出为 CSV 格式

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            output_filename: 输出文件名

        Returns:
            导出文件的绝对路径
        """
        if output_filename is None:
            output_filename = self._get_default_filename("csv")

        output_path = self.output_dir / output_filename

        # 构建病例ID到案例的映射
        case_map: Dict[str, PatientCase] = {case.id: case for case in cases}

        # CSV 表头
        headers = [
            "患者ID",
            "主要诊断编码",
            "主要诊断名称",
            "其他诊断",
            "手术操作编码",
            "手术操作名称",
            "年龄",
            "性别",
            "入院类型",
            "DRG编码",
            "DRG名称",
            "MDC编码",
            "MDC名称",
            "ADRG编码",
            "ADRG名称",
            "分组依据",
            "备选分组",
            "置信度",
            "置信度等级",
            "状态",
            "错误代码",
            "错误信息",
            "建议"
        ]

        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

            for result in results:
                result_dict = self._convert_result_to_dict(result)

                # 获取患者ID
                case_id = result_dict.get("case_id", result_dict.get("patient_id", "-"))

                # 获取患者案例信息
                case = case_map.get(case_id)
                if case:
                    main_diag = case.main_diagnosis
                    main_diag_code = main_diag.code if main_diag else ""
                    main_diag_name = main_diag.name if main_diag else ""

                    other_diags = "; ".join([
                        f"{d.code} {d.name}" for d in case.diagnoses if not d.is_main
                    ]) if case.diagnoses else ""

                    main_proc = case.main_procedure
                    main_proc_code = main_proc.code if main_proc else ""
                    main_proc_name = main_proc.name if main_proc else ""

                    other_procs = "; ".join([
                        f"{p.code} {p.name}" for p in case.procedures if p.timing != "primary"
                    ]) if case.procedures else ""

                    age = case.demographics.age if case.demographics else ""
                    gender = case.demographics.gender if case.demographics else ""
                    admission_type = case.demographics.admission_type if case.demographics else ""
                else:
                    main_diag_code = result_dict.get("main_diagnosis_code", "")
                    main_diag_name = result_dict.get("main_diagnosis_name", "")
                    other_diags = result_dict.get("other_diagnoses", "")
                    main_proc_code = ""
                    main_proc_name = ""
                    other_procs = ""
                    age = ""
                    gender = ""
                    admission_type = ""

                # 根据状态提取不同字段
                if result_dict.get("status") == "success":
                    drg_result = result_dict
                    drg_code = drg_result.get("drg_code", "")
                    drg_name = drg_result.get("drg_name", "")
                    mdc_code = drg_result.get("mdc_code", "")
                    mdc_name = drg_result.get("mdc_name", "")
                    adrg_code = drg_result.get("adrg_code", "")
                    adrg_name = drg_result.get("adrg_name", "")
                    grouping_basis = drg_result.get("grouping_basis", "")
                    alternative_groups = "; ".join([
                        f"{alt.get('drg_code', '')} {alt.get('drg_name', '')}"
                        for alt in drg_result.get("alternative_groups", [])
                    ]) if drg_result.get("alternative_groups") else ""
                    confidence = f"{drg_result.get('confidence', 0):.4f}"
                    confidence_level = drg_result.get("confidence_level", "")
                    error_code = ""
                    error_message = ""
                    suggestion = ""
                    status = "成功"
                else:
                    drg_code = drg_name = mdc_code = mdc_name = ""
                    adrg_code = adrg_name = grouping_basis = ""
                    alternative_groups = confidence = confidence_level = ""
                    error_code = result_dict.get("error_code", "")
                    error_message = result_dict.get("error_message", "")
                    suggestion = result_dict.get("suggestion", "")
                    status = f"失败({error_code})"

                writer.writerow([
                    case_id,
                    main_diag_code,
                    main_diag_name,
                    other_diags,
                    main_proc_code + ("; " + other_procs if other_procs else ""),
                    main_proc_name,
                    age,
                    gender,
                    admission_type,
                    drg_code,
                    drg_name,
                    mdc_code,
                    mdc_name,
                    adrg_code,
                    adrg_name,
                    grouping_basis,
                    alternative_groups,
                    confidence,
                    confidence_level,
                    status,
                    error_code,
                    error_message,
                    suggestion
                ])

        return str(output_path.absolute())

    def export_summary(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        output_filename: Optional[str] = None
    ) -> str:
        """
        导出为精简版 CSV 格式（仅包含关键字段）

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            output_filename: 输出文件名

        Returns:
            导出文件的绝对路径
        """
        if output_filename is None:
            output_filename = self._get_default_filename("csv")

        output_path = self.output_dir / output_filename

        # CSV 表头（精简版）
        headers = [
            "患者ID",
            "主要诊断",
            "DRG编码",
            "DRG名称",
            "MDC",
            "置信度",
            "状态"
        ]

        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

            for result in results:
                result_dict = self._convert_result_to_dict(result)
                case_id = result_dict.get("case_id", result_dict.get("patient_id", "-"))

                # 获取主要诊断
                main_diag = ""
                for case in cases:
                    if case.id == case_id:
                        md = case.main_diagnosis
                        main_diag = f"{md.code} {md.name}" if md else ""
                        break

                if result_dict.get("status") == "success":
                    writer.writerow([
                        case_id,
                        main_diag,
                        result_dict.get("drg_code", ""),
                        result_dict.get("drg_name", ""),
                        result_dict.get("mdc_code", ""),
                        f"{result_dict.get('confidence', 0):.2%}",
                        "成功"
                    ])
                else:
                    writer.writerow([
                        case_id,
                        main_diag,
                        "",
                        "",
                        "",
                        "",
                        f"失败({result_dict.get('error_code', '')})"
                    ])

        return str(output_path.absolute())


class JSONExporter(Exporter):
    """JSON 格式导出器"""

    def export(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        output_filename: Optional[str] = None
    ) -> str:
        """
        导出为 JSON 格式

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            output_filename: 输出文件名

        Returns:
            导出文件的绝对路径
        """
        if output_filename is None:
            output_filename = self._get_default_filename("json")

        output_path = self.output_dir / output_filename

        # 构建病例ID到案例的映射
        case_map: Dict[str, PatientCase] = {case.id: case for case in cases}

        # 构建完整的导出数据
        export_data = {
            "export_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_cases": len(cases),
            "results": []
        }

        for result in results:
            result_dict = self._convert_result_to_dict(result)
            case_id = result_dict.get("case_id", result_dict.get("patient_id", ""))

            # 获取患者案例信息
            case = case_map.get(case_id)

            if case:
                case_data = case.to_dict()
            else:
                case_data = {"id": case_id}

            export_item = {
                "case": case_data,
                "result": result_dict
            }

            # 如果是 HybridResult，添加额外信息
            if hasattr(result, 'ml_prediction'):
                # HybridResult has ml_prediction attribute
                if hasattr(result, 'rule_result') and result.rule_result is not None:
                    if isinstance(result.rule_result, DRGResult):
                        export_item["rule_result"] = result.rule_result.to_dict()
                    else:
                        export_item["rule_result"] = None
                export_item["ml_prediction"] = result.ml_prediction
                export_item["ml_confidence"] = result.ml_confidence.to_dict() if hasattr(result, 'ml_confidence') and result.ml_confidence else None
                export_item["is_consistent"] = result.is_consistent if hasattr(result, 'is_consistent') else False
                export_item["confidence"] = result.confidence if hasattr(result, 'confidence') else 0.0
                export_item["confidence_level"] = result.confidence_level if hasattr(result, 'confidence_level') else ""
                export_item["alert_message"] = result.alert_message if hasattr(result, 'alert_message') else ""
                export_item["grouping_basis"] = result.grouping_basis if hasattr(result, 'grouping_basis') else ""
                export_item["model_used"] = result.model_used if hasattr(result, 'model_used') else ""

            export_data["results"].append(export_item)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        return str(output_path.absolute())

    def export_compact(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        output_filename: Optional[str] = None
    ) -> str:
        """
        导出为精简版 JSON 格式（仅包含关键字段）

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            output_filename: 输出文件名

        Returns:
            导出文件的绝对路径
        """
        if output_filename is None:
            output_filename = self._get_default_filename("json")

        output_path = self.output_dir / output_filename

        export_data = []

        for result in results:
            result_dict = self._convert_result_to_dict(result)
            case_id = result_dict.get("case_id", result_dict.get("patient_id", ""))

            if result_dict.get("status") == "success":
                export_item = {
                    "case_id": case_id,
                    "main_diagnosis": result_dict.get("main_diagnosis", ""),
                    "drg_code": result_dict.get("drg_code", ""),
                    "drg_name": result_dict.get("drg_name", ""),
                    "mdc_code": result_dict.get("mdc_code", ""),
                    "confidence": result_dict.get("confidence", 0),
                    "confidence_level": result_dict.get("confidence_level", ""),
                    "status": "success"
                }
            else:
                export_item = {
                    "case_id": case_id,
                    "status": "error",
                    "error_code": result_dict.get("error_code", ""),
                    "error_message": result_dict.get("error_message", "")
                }

            export_data.append(export_item)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        return str(output_path.absolute())


class ExcelExporter(Exporter):
    """Excel 格式导出器"""

    def export(
        self,
        cases: List[PatientCase],
        results: List[Dict[str, Any]],
        output_filename: Optional[str] = None
    ) -> str:
        """
        导出为 Excel 格式

        Args:
            cases: 患者案例列表
            results: 分组结果列表
            output_filename: 输出文件名

        Returns:
            导出文件的绝对路径
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("导出 Excel 格式需要安装 pandas 和 openpyxl，请运行: pip install pandas openpyxl")

        if output_filename is None:
            output_filename = self._get_default_filename("xlsx")

        output_path = self.output_dir / output_filename

        # 构建病例ID到案例的映射
        case_map: Dict[str, PatientCase] = {case.id: case for case in cases}

        # 准备数据
        rows = []

        for result in results:
            result_dict = self._convert_result_to_dict(result)

            # 获取患者ID
            case_id = result_dict.get("case_id", result_dict.get("patient_id", "-"))

            # 获取患者案例信息
            case = case_map.get(case_id)
            if case:
                main_diag = case.main_diagnosis
                main_diag_code = main_diag.code if main_diag else ""
                main_diag_name = main_diag.name if main_diag else ""

                other_diags = "; ".join([
                    f"{d.code} {d.name}" for d in case.diagnoses if not d.is_main
                ]) if case.diagnoses else ""

                proc_info = "; ".join([
                    f"{p.code} {p.name}({p.timing})" for p in case.procedures
                ]) if case.procedures else ""

                age = case.demographics.age if case.demographics else ""
                gender = case.demographics.gender if case.demographics else ""
                admission_type = case.demographics.admission_type if case.demographics else ""
                hospital = case.hospital_name
            else:
                main_diag_code = result_dict.get("main_diagnosis_code", "")
                main_diag_name = result_dict.get("main_diagnosis_name", "")
                other_diags = result_dict.get("other_diagnoses", "")
                proc_info = ""
                age = gender = admission_type = hospital = ""

            # 根据状态提取不同字段
            if result_dict.get("status") == "success":
                row = {
                    "患者ID": case_id,
                    "主要诊断编码": main_diag_code,
                    "主要诊断名称": main_diag_name,
                    "其他诊断": other_diags,
                    "手术操作": proc_info,
                    "年龄": age,
                    "性别": gender,
                    "入院类型": admission_type,
                    "医院": hospital,
                    "DRG编码": result_dict.get("drg_code", ""),
                    "DRG名称": result_dict.get("drg_name", ""),
                    "MDC编码": result_dict.get("mdc_code", ""),
                    "MDC名称": result_dict.get("mdc_name", ""),
                    "ADRG编码": result_dict.get("adrg_code", ""),
                    "ADRG名称": result_dict.get("adrg_name", ""),
                    "分组依据": result_dict.get("grouping_basis", ""),
                    "备选分组": "; ".join([
                        f"{alt.get('drg_code', '')} {alt.get('drg_name', '')}"
                        for alt in result_dict.get("alternative_groups", [])
                    ]) if result_dict.get("alternative_groups") else "",
                    "置信度": result_dict.get("confidence", 0),
                    "置信度等级": result_dict.get("confidence_level", ""),
                    "状态": "成功",
                    "错误代码": "",
                    "错误信息": "",
                    "建议": ""
                }
            else:
                row = {
                    "患者ID": case_id,
                    "主要诊断编码": main_diag_code,
                    "主要诊断名称": main_diag_name,
                    "其他诊断": other_diags,
                    "手术操作": proc_info,
                    "年龄": age,
                    "性别": gender,
                    "入院类型": admission_type,
                    "医院": hospital,
                    "DRG编码": "",
                    "DRG名称": "",
                    "MDC编码": "",
                    "MDC名称": "",
                    "ADRG编码": "",
                    "ADRG名称": "",
                    "分组依据": "",
                    "备选分组": "",
                    "置信度": "",
                    "置信度等级": "",
                    "状态": f"失败({result_dict.get('error_code', '')})",
                    "错误代码": result_dict.get("error_code", ""),
                    "错误信息": result_dict.get("error_message", ""),
                    "建议": result_dict.get("suggestion", "")
                }

            rows.append(row)

        # 创建 DataFrame
        df = pd.DataFrame(rows)

        # 导出到 Excel（多个工作表）
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            # 主要结果表
            df.to_excel(writer, sheet_name="分组结果", index=False)

            # 统计表
            success_count = sum(1 for r in results if self._convert_result_to_dict(r).get("status") == "success")
            error_count = len(results) - success_count

            stats_data = {
                "统计项": ["总记录数", "成功分组", "分组失败", "成功率"],
                "数值": [len(results), success_count, error_count, f"{success_count/len(results)*100:.1f}%"] if results else [0, 0, 0, "0%"]
            }
            stats_df = pd.DataFrame(stats_data)
            stats_df.to_excel(writer, sheet_name="统计信息", index=False)

            # DRG 分布表（仅成功的）
            if success_count > 0:
                drg_dist = {}
                for r in results:
                    r_dict = self._convert_result_to_dict(r)
                    if r_dict.get("status") == "success":
                        drg = r_dict.get("drg_code", "")
                        drg_dist[drg] = drg_dist.get(drg, 0) + 1

                if drg_dist:
                    drg_data = {
                        "DRG编码": list(drg_dist.keys()),
                        "数量": list(drg_dist.values()),
                        "占比": [f"{v/success_count*100:.1f}%" for v in drg_dist.values()]
                    }
                    drg_df = pd.DataFrame(drg_data)
                    drg_df = drg_df.sort_values("数量", ascending=False)
                    drg_df.to_excel(writer, sheet_name="DRG分布", index=False)

        return str(output_path.absolute())


def export_results(
    cases: List[PatientCase],
    results: List[Dict[str, Any]],
    format: str = "csv",
    output_filename: Optional[str] = None,
    output_dir: str = "exports"
) -> str:
    """
    便捷的导出函数

    Args:
        cases: 患者案例列表
        results: 分组结果列表
        format: 导出格式 ("csv", "json", "excel")
        output_filename: 输出文件名（可选）
        output_dir: 输出目录

    Returns:
        导出文件的绝对路径

    Raises:
        ValueError: 不支持的导出格式
    """
    format = format.lower()

    if format == "csv":
        exporter = CSVExporter(output_dir=output_dir)
        return exporter.export(cases, results, output_filename)
    elif format == "json":
        exporter = JSONExporter(output_dir=output_dir)
        return exporter.export(cases, results, output_filename)
    elif format in ("excel", "xlsx"):
        exporter = ExcelExporter(output_dir=output_dir)
        return exporter.export(cases, results, output_filename)
    else:
        raise ValueError(f"不支持的导出格式: {format}，支持的格式: csv, json, excel")


def create_exporter(format: str, output_dir: str = "exports") -> Exporter:
    """
    创建导出器实例

    Args:
        format: 导出格式
        output_dir: 输出目录

    Returns:
        导出器实例

    Raises:
        ValueError: 不支持的导出格式
    """
    format = format.lower()

    if format == "csv":
        return CSVExporter(output_dir=output_dir)
    elif format == "json":
        return JSONExporter(output_dir=output_dir)
    elif format in ("excel", "xlsx"):
        return ExcelExporter(output_dir=output_dir)
    else:
        raise ValueError(f"不支持的导出格式: {format}，支持的格式: csv, json, excel")


if __name__ == "__main__":
    # 简单测试
    from src.models import Diagnosis, Procedure, Demographics

    # 创建测试案例
    case1 = PatientCase(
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

    case2 = PatientCase(
        id="TEST002",
        diagnoses=[
            Diagnosis(code="O80.900", name="足月单胎分娩", is_main=True)
        ],
        procedures=[],
        demographics=Demographics(age=28, gender="女")
    )

    cases = [case1, case2]

    # 模拟结果
    results = [
        {
            "case_id": "TEST001",
            "status": "success",
            "drg_code": "ES19",
            "drg_name": "呼吸系统其他手术",
            "mdc_code": "MDCF",
            "mdc_name": "呼吸系统疾病",
            "adrg_code": "ES19",
            "adrg_name": "呼吸系统其他手术",
            "grouping_basis": "根据主要诊断 J18.900 和手术 31.7400 匹配 ADRG 规则",
            "alternative_groups": [],
            "confidence": 0.85,
            "confidence_level": "高"
        },
        {
            "case_id": "TEST002",
            "status": "success",
            "drg_code": "OB19",
            "drg_name": "阴道分娩",
            "mdc_code": "MDCN",
            "mdc_name": "妊娠、分娩及产褥期",
            "adrg_code": "OB19",
            "adrg_name": "阴道分娩",
            "grouping_basis": "根据主要诊断 O80.900 匹配 ADRG 规则",
            "alternative_groups": [],
            "confidence": 0.92,
            "confidence_level": "高"
        }
    ]

    # 测试导出
    print("测试 CSV 导出...")
    csv_path = export_results(cases, results, "csv")
    print(f"CSV 导出完成: {csv_path}")

    print("\n测试 JSON 导出...")
    json_path = export_results(cases, results, "json")
    print(f"JSON 导出完成: {json_path}")

    print("\n测试 Excel 导出...")
    try:
        excel_path = export_results(cases, results, "excel")
        print(f"Excel 导出完成: {excel_path}")
    except ImportError as e:
        print(f"Excel 导出跳过: {e}")

    print("\n所有导出测试完成!")