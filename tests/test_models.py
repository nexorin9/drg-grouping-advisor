"""
DRG 分组辅助决策系统 - 数据模型单元测试
"""

import pytest
import sys
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    Diagnosis,
    Procedure,
    Demographics,
    PatientCase,
    DRGResult,
    GroupConfidence,
    ErrorResult,
)


class TestDiagnosis:
    """Diagnosis 类测试"""

    def test_create_diagnosis(self):
        diag = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        assert diag.code == "J18.900"
        assert diag.name == "肺炎"
        assert diag.is_main is True

    def test_diagnosis_repr(self):
        diag = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        assert "J18.900" in repr(diag)
        assert "肺炎" in repr(diag)
        assert "主诊断" in repr(diag)

        diag_non_main = Diagnosis(code="E11.900", name="糖尿病", is_main=False)
        assert "主诊断" not in repr(diag_non_main)

    def test_diagnosis_to_dict(self):
        diag = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        result = diag.to_dict()
        assert result["code"] == "J18.900"
        assert result["name"] == "肺炎"
        assert result["is_main"] is True

    def test_diagnosis_from_dict(self):
        data = {"code": "J18.900", "name": "肺炎", "is_main": True}
        diag = Diagnosis.from_dict(data)
        assert diag.code == "J18.900"
        assert diag.name == "肺炎"
        assert diag.is_main is True

    def test_diagnosis_from_dict_defaults(self):
        data = {}
        diag = Diagnosis.from_dict(data)
        assert diag.code == ""
        assert diag.name == ""
        assert diag.is_main is False


class TestProcedure:
    """Procedure 类测试"""

    def test_create_procedure(self):
        proc = Procedure(code="31.7400", name="气管插管", timing="primary")
        assert proc.code == "31.7400"
        assert proc.name == "气管插管"
        assert proc.timing == "primary"

    def test_procedure_repr(self):
        proc = Procedure(code="31.7400", name="气管插管", timing="primary")
        assert "31.7400" in repr(proc)
        assert "气管插管" in repr(proc)

    def test_procedure_to_dict(self):
        proc = Procedure(code="31.7400", name="气管插管", timing="primary")
        result = proc.to_dict()
        assert result["code"] == "31.7400"
        assert result["name"] == "气管插管"
        assert result["timing"] == "primary"

    def test_procedure_from_dict(self):
        data = {"code": "31.7400", "name": "气管插管", "timing": "secondary"}
        proc = Procedure.from_dict(data)
        assert proc.code == "31.7400"
        assert proc.name == "气管插管"
        assert proc.timing == "secondary"


class TestDemographics:
    """Demographics 类测试"""

    def test_create_demographics(self):
        demo = Demographics(age=65, gender="男")
        assert demo.age == 65
        assert demo.gender == "男"
        assert demo.weight is None
        assert demo.height is None

    def test_create_demographics_full(self):
        demo = Demographics(
            age=65,
            gender="男",
            birth_date="1959-05-15",
            weight=70.5,
            height=175.0,
            admission_type="急诊",
            discharge_type="治愈"
        )
        assert demo.age == 65
        assert demo.gender == "男"
        assert demo.birth_date == "1959-05-15"
        assert demo.weight == 70.5
        assert demo.height == 175.0
        assert demo.admission_type == "急诊"
        assert demo.discharge_type == "治愈"

    def test_demographics_repr(self):
        demo = Demographics(age=65, gender="男")
        assert "65" in repr(demo)
        assert "男" in repr(demo)

    def test_demographics_to_dict(self):
        demo = Demographics(age=65, gender="男", weight=70.5)
        result = demo.to_dict()
        assert result["age"] == 65
        assert result["gender"] == "男"
        assert result["weight"] == 70.5

    def test_demographics_from_dict(self):
        data = {"age": 65, "gender": "男", "weight": 70.5}
        demo = Demographics.from_dict(data)
        assert demo.age == 65
        assert demo.gender == "男"
        assert demo.weight == 70.5


class TestPatientCase:
    """PatientCase 类测试"""

    def test_create_patient_case(self):
        case = PatientCase(id="P001")
        assert case.id == "P001"
        assert case.diagnoses == []
        assert case.procedures == []
        assert case.demographics is None

    def test_create_patient_case_full(self):
        diag = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        proc = Procedure(code="31.7400", name="气管插管", timing="primary")
        demo = Demographics(age=65, gender="男")

        case = PatientCase(
            id="P001",
            diagnoses=[diag],
            procedures=[proc],
            demographics=demo,
            admission_date="2024-01-01",
            discharge_date="2024-01-10",
            total_cost=15000.0,
            hospital_name="测试医院"
        )

        assert case.id == "P001"
        assert len(case.diagnoses) == 1
        assert len(case.procedures) == 1
        assert case.demographics.age == 65
        assert case.admission_date == "2024-01-01"
        assert case.discharge_date == "2024-01-10"
        assert case.total_cost == 15000.0
        assert case.hospital_name == "测试医院"

    def test_main_diagnosis_property(self):
        diag1 = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        diag2 = Diagnosis(code="E11.900", name="糖尿病", is_main=False)

        case = PatientCase(id="P001", diagnoses=[diag2, diag1])
        assert case.main_diagnosis == diag1

    def test_main_diagnosis_no_main_flag(self):
        """如果没有主要诊断标记，返回第一个诊断"""
        diag1 = Diagnosis(code="J18.900", name="肺炎", is_main=False)
        diag2 = Diagnosis(code="E11.900", name="糖尿病", is_main=False)

        case = PatientCase(id="P001", diagnoses=[diag1, diag2])
        assert case.main_diagnosis == diag1

    def test_main_diagnosis_empty(self):
        case = PatientCase(id="P001")
        assert case.main_diagnosis is None

    def test_main_procedure_property(self):
        proc1 = Procedure(code="31.7400", name="气管插管", timing="primary")
        proc2 = Procedure(code="45.4200", name="胃镜检查", timing="secondary")

        case = PatientCase(id="P001", procedures=[proc2, proc1])
        assert case.main_procedure == proc1

    def test_main_procedure_no_primary_timing(self):
        """如果没有 primary 时机的手术，返回第一个"""
        proc1 = Procedure(code="45.4200", name="胃镜检查", timing="secondary")
        proc2 = Procedure(code="31.7400", name="气管插管", timing="secondary")

        case = PatientCase(id="P001", procedures=[proc1, proc2])
        assert case.main_procedure == proc1

    def test_main_procedure_empty(self):
        case = PatientCase(id="P001")
        assert case.main_procedure is None

    def test_patient_case_repr(self):
        diag = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        case = PatientCase(id="P001", diagnoses=[diag])
        repr_str = repr(case)
        assert "P001" in repr_str
        assert "J18.900" in repr_str

    def test_patient_case_to_dict(self):
        diag = Diagnosis(code="J18.900", name="肺炎", is_main=True)
        demo = Demographics(age=65, gender="男")
        case = PatientCase(
            id="P001",
            diagnoses=[diag],
            demographics=demo
        )
        result = case.to_dict()
        assert result["id"] == "P001"
        assert len(result["diagnoses"]) == 1
        assert result["diagnoses"][0]["code"] == "J18.900"
        assert result["demographics"]["age"] == 65

    def test_patient_case_from_dict(self):
        data = {
            "id": "P001",
            "diagnoses": [{"code": "J18.900", "name": "肺炎", "is_main": True}],
            "procedures": [],
            "demographics": {"age": 65, "gender": "男"},
            "admission_date": "2024-01-01",
            "hospital_name": "测试医院"
        }
        case = PatientCase.from_dict(data)
        assert case.id == "P001"
        assert len(case.diagnoses) == 1
        assert case.demographics.age == 65
        assert case.hospital_name == "测试医院"


class TestDRGResult:
    """DRGResult 类测试"""

    def test_create_drg_result(self):
        result = DRGResult(
            drg_code="OB19-F",
            drg_name="阴道分娩（女性）",
            mdc_code="MDCN",
            mdc_name="妊娠、分娩及产褥期",
            adrg_code="OB19",
            adrg_name="阴道分娩",
            grouping_basis="主要诊断 O80.000，年龄 28 岁，女性患者"
        )
        assert result.drg_code == "OB19-F"
        assert result.drg_name == "阴道分娩（女性）"
        assert result.mdc_code == "MDCN"
        assert result.alternative_groups == []

    def test_drg_result_with_alternatives(self):
        result = DRGResult(
            drg_code="ES19",
            drg_name="呼吸系统其他手术",
            mdc_code="MDCE",
            mdc_name="呼吸系统疾病",
            adrg_code="ES19",
            adrg_name="呼吸系统其他手术",
            grouping_basis="主要诊断 J18.900",
            alternative_groups=[
                {"drg_code": "EJ19", "drg_name": "呼吸系统其他手术伴合并症", "reason": "ADRG EJ19 匹配"}
            ]
        )
        assert len(result.alternative_groups) == 1
        assert result.alternative_groups[0]["drg_code"] == "EJ19"

    def test_drg_result_repr(self):
        result = DRGResult(
            drg_code="OB19-F",
            drg_name="阴道分娩（女性）",
            mdc_code="MDCN",
            mdc_name="妊娠",
            adrg_code="OB19",
        )
        repr_str = repr(result)
        assert "OB19-F" in repr_str
        assert "MDCN" in repr_str

    def test_drg_result_to_dict(self):
        result = DRGResult(
            drg_code="OB19-F",
            drg_name="阴道分娩",
            mdc_code="MDCN",
            mdc_name="妊娠",
            adrg_code="OB19",
            grouping_basis="主要诊断 O80"
        )
        result_dict = result.to_dict()
        assert result_dict["drg_code"] == "OB19-F"
        assert result_dict["grouping_basis"] == "主要诊断 O80"


class TestGroupConfidence:
    """GroupConfidence 类测试"""

    def test_create_group_confidence(self):
        confidence = GroupConfidence(
            confidence=0.85,
            model_used="rule_engine",
            features={"has_alternatives": False},
            explanation="分组规则匹配度高"
        )
        assert confidence.confidence == 0.85
        assert confidence.model_used == "rule_engine"
        assert confidence.features["has_alternatives"] is False

    def test_group_confidence_repr(self):
        confidence = GroupConfidence(confidence=0.85, model_used="rule_engine")
        repr_str = repr(confidence)
        assert "85.0%" in repr_str
        assert "rule_engine" in repr_str

    def test_group_confidence_to_dict(self):
        confidence = GroupConfidence(
            confidence=0.85,
            model_used="rule_engine",
            explanation="测试说明"
        )
        result = confidence.to_dict()
        assert result["confidence"] == 0.85
        assert result["model_used"] == "rule_engine"
        assert result["explanation"] == "测试说明"


class TestErrorResult:
    """ErrorResult 类测试"""

    def test_create_error_result(self):
        error = ErrorResult(
            error_code="E001",
            error_message="缺少主要诊断",
            case_id="P001",
            suggestion="请添加主要诊断"
        )
        assert error.error_code == "E001"
        assert error.error_message == "缺少主要诊断"
        assert error.case_id == "P001"
        assert error.suggestion == "请添加主要诊断"

    def test_error_result_repr(self):
        error = ErrorResult(error_code="E001", error_message="缺少主要诊断")
        repr_str = repr(error)
        assert "E001" in repr_str
        assert "缺少主要诊断" in repr_str

    def test_error_result_to_dict(self):
        error = ErrorResult(
            error_code="E001",
            error_message="缺少主要诊断",
            case_id="P001",
            suggestion="请添加主要诊断"
        )
        result = error.to_dict()
        assert result["error_code"] == "E001"
        assert result["error_message"] == "缺少主要诊断"
        assert result["case_id"] == "P001"
        assert result["suggestion"] == "请添加主要诊断"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
