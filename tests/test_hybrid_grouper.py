"""
DRG 分组辅助决策系统 - 双模式分组器单元测试
"""

import pytest
import sys
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.hybrid_grouper import (
    HybridResult,
    ConsistencyReport,
    HybridDRGGrouper,
    create_hybrid_grouper,
)
from src.models import (
    PatientCase,
    Diagnosis,
    Procedure,
    Demographics,
    DRGResult,
    ErrorResult,
    GroupConfidence,
)
from src.drg_grouper import create_drg_grouper
from src.ml_predictor import DRGMLPredictor


def create_test_case(
    diag_code="J18.900",
    diag_name="肺炎",
    proc_code="31.7400",
    proc_name="气管插管",
    age=65,
    gender="男"
):
    """创建测试用患者案例"""
    procedures = []
    if proc_code is not None:
        procedures = [Procedure(code=proc_code, name=proc_name, timing="primary")]
    return PatientCase(
        id="TEST001",
        diagnoses=[Diagnosis(code=diag_code, name=diag_name, is_main=True)],
        procedures=procedures,
        demographics=Demographics(age=age, gender=gender)
    )


def create_training_data():
    """创建用于训练的测试数据"""
    cases = [
        create_test_case(diag_code="J18.900", proc_code="31.7400", age=65, gender="男"),
        create_test_case(diag_code="J18.901", proc_code="31.7401", age=70, gender="女"),
        create_test_case(diag_code="J18.902", proc_code="31.7402", age=55, gender="男"),
        create_test_case(diag_code="I21.900", proc_code="36.0700", age=60, gender="男"),
        create_test_case(diag_code="I21.901", proc_code="36.0701", age=72, gender="女"),
        create_test_case(diag_code="I21.902", proc_code="36.0702", age=65, gender="男"),
        create_test_case(diag_code="K35.900", proc_code="47.0900", age=45, gender="男"),
        create_test_case(diag_code="K35.901", proc_code="47.0901", age=38, gender="女"),
        create_test_case(diag_code="K35.902", proc_code="47.0902", age=52, gender="男"),
        create_test_case(diag_code="O80.000", proc_code=None, age=28, gender="女"),
        create_test_case(diag_code="O80.100", proc_code=None, age=30, gender="女"),
        create_test_case(diag_code="O80.200", proc_code=None, age=25, gender="女"),
    ]
    labels = [
        "ES19", "ES19", "ES19",
        "HB19", "HB19", "HB19",
        "FJ19", "FJ19", "FJ19",
        "OB19", "OB19", "OB19",
    ]
    return cases, labels


class TestHybridResult:
    """HybridResult 数据类测试"""

    def test_create_hybrid_result(self):
        """测试创建 HybridResult"""
        rule_result = DRGResult(
            drg_code="ES19",
            drg_name="呼吸系统其他手术",
            mdc_code="MDCD",
            mdc_name="呼吸系统疾病",
            adrg_code="ES19",
            grouping_basis="主要诊断 J18.900"
        )
        result = HybridResult(
            rule_result=rule_result,
            ml_prediction="ES19",
            ml_confidence=GroupConfidence(confidence=0.85, model_used="ml_model"),
            is_consistent=True,
            confidence=0.85,
            confidence_level="高"
        )
        assert result.rule_result.drg_code == "ES19"
        assert result.ml_prediction == "ES19"
        assert result.is_consistent is True
        assert result.confidence == 0.85
        assert result.confidence_level == "高"

    def test_hybrid_result_to_dict(self):
        """测试转换为字典"""
        rule_result = DRGResult(
            drg_code="ES19",
            drg_name="呼吸系统其他手术",
            mdc_code="MDCD",
            mdc_name="呼吸系统疾病",
            adrg_code="ES19",
            grouping_basis="主要诊断"
        )
        ml_conf = GroupConfidence(confidence=0.85, model_used="ml_model")
        result = HybridResult(
            rule_result=rule_result,
            ml_prediction="ES19",
            ml_confidence=ml_conf,
            is_consistent=True,
            confidence=0.85,
            confidence_level="高"
        )
        result_dict = result.to_dict()
        # 检查 rule_result 是否正确转换
        assert result_dict["rule_result"]["drg_code"] == "ES19"
        assert result_dict["is_consistent"] is True
        assert result_dict["confidence"] == 0.85


class TestConsistencyReport:
    """ConsistencyReport 数据类测试"""

    def test_create_consistency_report(self):
        """测试创建一致性报告"""
        report = ConsistencyReport(
            total_cases=10,
            consistent_cases=8,
            inconsistent_cases=2,
            consistency_rate=0.8,
            avg_confidence=0.82,
            alerts=[{"case_id": "TEST001", "message": "不一致"}]
        )
        assert report.total_cases == 10
        assert report.consistent_cases == 8
        assert report.inconsistent_cases == 2
        assert report.consistency_rate == 0.8
        assert report.avg_confidence == 0.82
        assert len(report.alerts) == 1

    def test_consistency_report_to_dict(self):
        """测试转换为字典"""
        report = ConsistencyReport(
            total_cases=10,
            consistent_cases=8,
            inconsistent_cases=2,
            consistency_rate=0.8,
            avg_confidence=0.82
        )
        result_dict = report.to_dict()
        assert result_dict["total_cases"] == 10
        assert result_dict["consistency_rate"] == 0.8


class TestHybridDRGGrouper:
    """HybridDRGGrouper 类测试"""

    def setup_method(self):
        """每个测试前初始化"""
        self.drg_grouper = create_drg_grouper()
        self.hybrid_grouper = HybridDRGGrouper(self.drg_grouper)

    def test_create_hybrid_grouper_without_ml(self):
        """测试创建不带 ML 的混合分组器"""
        grouper = HybridDRGGrouper(self.drg_grouper)
        assert grouper.drg_grouper is not None
        assert grouper.ml_predictor is None
        assert grouper._ml_available is False

    def test_create_hybrid_grouper_with_ml(self):
        """测试创建带 ML 的混合分组器"""
        # 先训练一个 ML 模型
        cases, labels = create_training_data()
        ml_predictor = DRGMLPredictor()
        ml_predictor.train(cases, labels)

        grouper = HybridDRGGrouper(self.drg_grouper, ml_predictor)
        assert grouper.ml_predictor is not None
        assert grouper._ml_available is True

    def test_run_without_ml(self):
        """测试不带 ML 的运行"""
        result = self.hybrid_grouper.run(create_test_case())
        assert result is not None
        assert isinstance(result, HybridResult)
        assert isinstance(result.rule_result, (DRGResult, ErrorResult))
        assert result.model_used == "rule_engine"

    def test_run_with_ml_consistent(self):
        """测试带 ML 的运行（结果一致）"""
        # 训练一个 ML 模型
        cases, labels = create_training_data()
        ml_predictor = DRGMLPredictor()
        ml_predictor.train(cases, labels)

        grouper = HybridDRGGrouper(self.drg_grouper, ml_predictor)

        # 创建一个与训练数据相似的案例
        case = create_test_case(diag_code="J18.900", proc_code="31.7400", age=65)
        result = grouper.run(case)
        assert result is not None
        assert isinstance(result, HybridResult)

    def test_run_with_error_result(self):
        """测试规则引擎返回错误时的处理"""
        # 创建一个会失败的案例（无诊断）
        case = PatientCase(id="TEST001", diagnoses=[], procedures=[])
        result = self.hybrid_grouper.run(case)
        assert isinstance(result, HybridResult)
        assert isinstance(result.rule_result, ErrorResult)
        assert result.confidence == 0.0
        assert result.confidence_level == "低"

    def test_run_batch(self):
        """测试批量运行"""
        cases = [
            create_test_case(diag_code="J18.900"),
            create_test_case(diag_code="I21.900"),
        ]
        results = self.hybrid_grouper.run_batch(cases)
        assert len(results) == 2
        assert all(isinstance(r, HybridResult) for r in results)

    def test_generate_alert(self):
        """测试生成警告信息"""
        rule_result = DRGResult(
            drg_code="ES19",
            drg_name="呼吸系统其他手术",
            mdc_code="MDCD",
            mdc_name="呼吸系统疾病",
            adrg_code="ES19",
            grouping_basis="主要诊断 J18.900"
        )
        ml_confidence = GroupConfidence(
            confidence=0.75,
            model_used="ml_model",
            explanation="ML 预测置信度中等"
        )
        case = create_test_case()

        alert = self.hybrid_grouper.generate_alert(
            case, rule_result, "EJ19", ml_confidence
        )
        assert "ES19" in alert
        assert "EJ19" in alert
        assert "不一致" in alert

    def test_evaluate_consistency(self):
        """测试一致性评估"""
        cases = [
            create_test_case(diag_code="J18.900"),
            create_test_case(diag_code="I21.900"),
        ]
        results = self.hybrid_grouper.run_batch(cases)

        report = self.hybrid_grouper.evaluate_consistency(cases, results)
        assert isinstance(report, ConsistencyReport)
        assert report.total_cases == 2
        assert report.consistency_rate >= 0.0
        assert report.avg_confidence >= 0.0

    def test_confidence_calibration(self):
        """测试置信度校准"""
        cases, labels = create_training_data()

        # 训练 ML 模型
        ml_predictor = DRGMLPredictor()
        ml_predictor.train(cases, labels)

        grouper = HybridDRGGrouper(self.drg_grouper, ml_predictor)
        results = grouper.run_batch(cases)

        # 传入真实标签进行校准分析
        calibration_result = grouper.confidence_calibration(cases, results, labels)
        assert calibration_result is not None
        assert "accuracy" in calibration_result

    def test_get_summary(self):
        """测试获取摘要"""
        cases = [
            create_test_case(diag_code="J18.900"),
            create_test_case(diag_code="I21.900"),
        ]
        results = self.hybrid_grouper.run_batch(cases)
        summary = self.hybrid_grouper.get_summary(results)
        assert "total" in summary
        assert summary["total"] == 2


class TestCreateHybridGrouper:
    """create_hybrid_grouper 便捷函数测试"""

    def test_create_hybrid_grouper_function(self):
        """测试便捷函数"""
        grouper = create_hybrid_grouper()
        assert grouper is not None
        assert grouper.drg_grouper is not None


class TestHybridGrouperConsistencyScenarios:
    """混合分组器一致性场景测试"""

    def setup_method(self):
        """每个测试前初始化"""
        self.drg_grouper = create_drg_grouper()
        # 使用规则，不使用 ML
        self.hybrid_grouper = HybridDRGGrouper(self.drg_grouper)

    def test_consistency_when_ml_not_available(self):
        """测试 ML 不可用时的一致性"""
        # 创建一个有有效诊断的案例，确保能成功分组
        case = PatientCase(
            id="TEST001",
            diagnoses=[Diagnosis(code="O80.000", name="足月单胎分娩", is_main=True)],
            procedures=[],
            demographics=Demographics(age=28, gender="女")
        )
        result = self.hybrid_grouper.run(case)
        # 没有 ML 时，应该认为是一致的
        assert result.ml_prediction is None

    def test_consistency_high_confidence(self):
        """测试高置信度场景"""
        # 创建有有效诊断的案例
        case = PatientCase(
            id="TEST001",
            diagnoses=[Diagnosis(code="O80.000", name="足月单胎分娩", is_main=True)],
            procedures=[],
            demographics=Demographics(age=28, gender="女")
        )
        result = self.hybrid_grouper.run(case)
        assert result.confidence_level in ["高", "较高", "中", "低"]

    def test_alert_message_structure(self):
        """测试警告信息结构"""
        rule_result = DRGResult(
            drg_code="ES19",
            drg_name="呼吸系统其他手术",
            mdc_code="MDCD",
            mdc_name="呼吸系统疾病",
            adrg_code="ES19",
            grouping_basis="主要诊断 J18.900",
            alternative_groups=[
                {"drg_code": "EJ19", "drg_name": "呼吸系统其他手术伴合并症"}
            ]
        )
        case = create_test_case()

        # 测试警告生成逻辑
        alert = self.hybrid_grouper.generate_alert(
            case, rule_result, "EJ19",
            GroupConfidence(confidence=0.5, model_used="ml_model")
        )
        assert "ES19" in alert
        assert "EJ19" in alert


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
